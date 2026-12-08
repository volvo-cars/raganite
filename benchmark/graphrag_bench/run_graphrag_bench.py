"""Run GraphRAG-Bench fdbab59 on Raganite, then invoke its unmodified evaluator."""

import argparse
import asyncio
import json
import logging
import math
import os
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from langchain_core.documents import Document
from openai import APIError, AuthenticationError, PermissionDeniedError, RateLimitError

from raganite.clients.llm.factory import create_chat_client, create_embedding_client
from raganite.config import RaganiteConfig
from raganite.graph.graph import KnowledgeGraph

from .answer_prompts import TASK_ADAPTIVE_PROMPT, answer_messages

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
UPSTREAM = ROOT / "upstream"
BENCHMARK_COMMIT = "fdbab5959b18c96532580877ffe27d112bccc0ec"
MODEL = "BAAI/bge-large-en-v1.5"
DEPLOYMENT = "gpt-4o-mini-2"
QUERY_PROMPT = "Represent this sentence for searching relevant passages: "
SUBSETS = {"novel": 2010, "medical": 2062}
TOP_K = 10
WORKERS = 20
ANSWER_RETRIES = 2
BLOCK_SIZE = 45_000
BLOCK_OVERLAP = 200


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def check_upstream():
    if not (UPSTREAM / ".git").exists():
        raise ValueError(f"Clone GraphRAG-Benchmark into {UPSTREAM} at {BENCHMARK_COMMIT}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=UPSTREAM, text=True).strip()
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=UPSTREAM, text=True
    )
    if commit != BENCHMARK_COMMIT or changes:
        raise ValueError(f"Use a clean GraphRAG-Benchmark checkout at {BENCHMARK_COMMIT}")


def documents_for(subset):
    corpus = json.loads((UPSTREAM / "Datasets" / "Corpus" / f"{subset}.json").read_text())
    docs = []
    for index, row in enumerate(corpus if isinstance(corpus, list) else [corpus]):
        text = row["context"]
        for part, start in enumerate(range(0, len(text), BLOCK_SIZE - BLOCK_OVERLAP)):
            docs.append(
                Document(
                    page_content=text[start : start + BLOCK_SIZE],
                    metadata={"path": f"{index:02d}-{part:03d}.txt", "title": row["corpus_name"]},
                )
            )
            if start + BLOCK_SIZE >= len(text):
                break
    return docs


def read_checkpoint(path):
    rows = {}
    if path.exists():
        with path.open(encoding="utf-8") as file:
            for line in file:
                saved = json.loads(line)
                rows[saved["position"]] = saved["row"]
    return rows


async def generate(
    graph,
    subset,
    questions,
    folder,
    answer_model,
    *,
    reuse_index=False,
):
    if not reuse_index:
        report = await graph.indexer.index_documents_async(documents_for(subset), source=subset)
        if report.failed_files:
            raise RuntimeError(
                f"{subset}: {len(report.failed_files)} index documents failed; see log"
            )
        print(
            f"{subset}: {len(report.indexed_files)} documents indexed, {len(report.skipped_files)} skipped"
        )
    checkpoint = folder / "answers.jsonl"
    failure_log = folder / "failed-answers.jsonl"
    rows = read_checkpoint(checkpoint)
    failed = set()

    async def answer(position, item):
        question = item["question"]
        passages = await graph.retriever.aretrieve(question, top_k=TOP_K)
        context = [f"{p.title}\n{p.text}" for p in passages]
        messages = answer_messages(TASK_ADAPTIVE_PROMPT, question, context)
        for attempt in range(ANSWER_RETRIES + 1):
            try:
                reply = await answer_model.ainvoke(messages, **graph.config.retrieval.llm_options)
                text = reply.text.strip()
                if text:
                    break
                if attempt == ANSWER_RETRIES:
                    return position, None, "EmptyAnswer"
            except (AuthenticationError, PermissionDeniedError):
                raise
            except APIError as exc:
                if attempt == ANSWER_RETRIES:
                    return position, None, type(exc).__name__
                await asyncio.sleep((10 if isinstance(exc, RateLimitError) else 1) * (attempt + 1))
        return (
            position,
            {
                "id": item["id"],
                "question": question,
                "question_type": item["question_type"],
                "ground_truth": item["answer"],
                "generated_answer": text,
                "context": context,
            },
            None,
        )

    # The Novel file contains a repeated ID; checkpoint using official row position.
    pending = [(i, row) for i, row in enumerate(questions) if i not in rows]
    with (
        checkpoint.open("a", encoding="utf-8") as file,
        failure_log.open("a", encoding="utf-8") as errors,
    ):
        for start in range(0, len(pending), WORKERS):
            for position, row, error in await asyncio.gather(
                *(answer(i, item) for i, item in pending[start : start + WORKERS])
            ):
                if row is None:
                    item = questions[position]
                    errors.write(
                        json.dumps(
                            {
                                "position": position,
                                "id": item["id"],
                                "question_type": item["question_type"],
                                "error": error,
                            }
                        )
                        + "\n"
                    )
                    errors.flush()
                    failed.add(position)
                    logging.warning(
                        "%s: skipped answer at row %s after two retries (%s)",
                        subset,
                        position,
                        error,
                    )
                    continue
                file.write(
                    json.dumps({"position": position, "row": row}, ensure_ascii=False) + "\n"
                )
                file.flush()
                rows[position] = row
            processed = len(rows) + len(failed)
            if processed % 100 < WORKERS or processed == len(questions):
                print(f"{subset}: {len(rows)}/{len(questions)} answers, {len(failed)} skipped")
    if len(rows) == len(questions):
        complete = []
        for i, question in enumerate(questions):
            row = rows[i]
            if (
                any(row[k] != question[k] for k in ("id", "question", "question_type"))
                or row["ground_truth"] != question["answer"]
                or not row["generated_answer"].strip()
            ):
                raise ValueError(f"{subset}: answer checkpoint does not match official row {i}")
            complete.append(row)
        write_json(folder / "evaluator-input.json", complete)
    return len(rows)


def score(folder, questions, key, *, experimental_base_url=None):
    detail = folder / "detailed-output.json"
    model_args = ["--model", "gpt-4o-mini"]
    if experimental_base_url:
        model_args = ["--model", DEPLOYMENT, "--base_url", experimental_base_url]
    subprocess.run(
        [
            str(ROOT / ".evaluator-venv/bin/python"),
            "-u",
            "-m",
            "Evaluation.generation_eval",
            "--mode",
            "API",
            *model_args,
            "--embedding_model",
            MODEL,
            "--detailed_output",
            "--data_file",
            str(folder / "evaluator-input.json"),
            "--output_file",
            str(detail),
        ],
        cwd=UPSTREAM,
        env={**os.environ, "LLM_API_KEY": key, "HF_HUB_OFFLINE": "1"},
        check=True,
    )
    results = json.loads(detail.read_text())
    submitted = json.loads((folder / "evaluator-input.json").read_text())
    categories = summarize_scores(results, questions, submitted)
    write_json(folder / "category-scores.json", categories)
    if any(c["evaluated"] != c["submitted"] for c in categories.values()):
        message = f"{folder.name}: evaluator did not score every submitted row; see category counts"
        if not experimental_base_url:
            raise RuntimeError(message)
        logging.warning(message)


def summarize_scores(results, questions, submitted):
    categories = {}
    for category in dict.fromkeys(q["question_type"] for q in questions):
        data = results.get(category, {"detailed": [], "average_scores": {}})
        categories[category] = {
            "expected": sum(q["question_type"] == category for q in questions),
            "submitted": sum(q["question_type"] == category for q in submitted),
            "evaluated": len(data["detailed"]),
            "metrics": {},
        }
        for name, key in {
            "answer_correctness": "answer_correctness",
            "rouge_l": "rouge_score",
            "coverage": "coverage_score",
            "faithfulness": "faithfulness",
        }.items():
            values = [row["metrics"].get(key) for row in data["detailed"]]
            count = sum(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
            categories[category]["metrics"][name] = {
                "score": data["average_scores"].get(key) if count else None,
                "evaluated": count,
            }
    return categories


def azure_credentials():
    env = {**dotenv_values(REPO_ROOT / ".env"), **os.environ}
    if not env.get("OPENAI_API_BASE") or not env.get("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_BASE and OPENAI_API_KEY for Azure OpenAI")
    endpoint = urlsplit(env["OPENAI_API_BASE"])
    if endpoint.scheme != "https" or not (endpoint.hostname or "").endswith(
        (".openai.azure.com", ".services.ai.azure.com", ".cognitiveservices.azure.com")
    ):
        raise ValueError("OPENAI_API_BASE must point to an Azure OpenAI resource")
    return f"https://{endpoint.netloc}/openai/v1/", env["OPENAI_API_KEY"]


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neo4j-uri", required=True, help="Dedicated loopback Neo4j Bolt URI")
    parser.add_argument("--subset", choices=SUBSETS, help="Run only this subset (default: both)")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "task-adaptive")
    parser.add_argument(
        "--reuse-index", action="store_true", help="Use an existing read-only index"
    )
    parser.add_argument("--azure-judge", action="store_true", help="Score with Azure gpt-4o-mini-2")
    parser.add_argument(
        "--generate-only", action="store_true", help="Prepare full inputs without scoring"
    )
    args = parser.parse_args()
    output = args.output.resolve()
    reuse_index = args.reuse_index
    if urlsplit(args.neo4j_uri).hostname != "127.0.0.1":
        parser.error("Use a dedicated loopback Neo4j instance")
    try:
        check_upstream()
        base_url, key = azure_credentials()
    except ValueError as exc:
        parser.error(str(exc))
    judge_key = None
    if not args.generate_only:
        judge_key = (
            key
            if args.azure_judge
            else (os.getenv("LLM_API_KEY") or dotenv_values(ROOT / ".env").get("LLM_API_KEY"))
        )
        if not judge_key:
            parser.error(
                f"Set LLM_API_KEY in the environment or {ROOT / '.env'}, or use --generate-only"
            )
    os.environ["HF_HUB_OFFLINE"] = "1"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name in ("httpx", "neo4j", "neo4j_graphrag", "sentence_transformers"):
        logging.getLogger(name).setLevel(logging.WARNING)

    if judge_key:
        evaluator = ROOT / ".evaluator-venv/bin/python"
        subprocess.run(
            [str(evaluator), "-m", "Evaluation.generation_eval", "--help"],
            cwd=UPSTREAM,
            stdout=subprocess.DEVNULL,
            check=True,
        )
    incomplete = []
    for subset, expected in SUBSETS.items():
        if args.subset and subset != args.subset:
            continue
        folder = output / subset
        if (folder / "detailed-output.json").exists():
            raise FileExistsError(f"{folder}: scores already exist; use a different --output")
        folder.mkdir(parents=True, exist_ok=True)
        run_config = folder / "run-config.json"
        evaluator_endpoint = "Azure OpenAI v1" if args.azure_judge else "https://api.openai.com/v1"
        evaluator_deployment = DEPLOYMENT if args.azure_judge else None
        if (folder / "answers.jsonl").exists():
            saved_config = json.loads(run_config.read_text()) if run_config.exists() else {}
            if (
                saved_config.get("answer_prompt") != TASK_ADAPTIVE_PROMPT
                or saved_config.get("answer_top_k") != TOP_K
            ):
                raise ValueError(f"{folder}: existing answers use a different or unknown setup")
            if judge_key:
                saved_config.update(
                    evaluator_endpoint=evaluator_endpoint, evaluator_deployment=evaluator_deployment
                )
        else:
            saved_config = None
        questions = json.loads(
            (UPSTREAM / "Datasets" / "Questions" / f"{subset}_questions.json").read_text()
        )
        if len(questions) != expected:
            raise ValueError(f"{subset}: expected {expected} questions, got {len(questions)}")
        config = RaganiteConfig(
            namespace=f"graphrag_bench_{subset}",
            embedding_dimensions=1024,
            backend={"kind": "neo4j", "uri": args.neo4j_uri, "read_only": reuse_index},
            chat={
                "provider": "azure-openai",
                "model": DEPLOYMENT,
                "options": {
                    "temperature": 0,
                    "use_responses_api": False,
                },
            },
            embeddings={
                "provider": "huggingface",
                "model": MODEL,
                "options": {
                    "encode_kwargs": {"normalize_embeddings": True, "batch_size": 8},
                    "query_encode_kwargs": {"prompt": QUERY_PROMPT, "normalize_embeddings": True},
                },
            },
            indexing={"workers": WORKERS},
            retrieval={"workers": WORKERS, "llm_options": {"temperature": 0, "max_tokens": 1024}},
        )
        write_json(
            run_config,
            saved_config
            if saved_config is not None
            else {
                "benchmark_commit": BENCHMARK_COMMIT,
                "raganite_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
                ).strip(),
                "config": config.model_dump(
                    mode="json",
                    exclude={"backend": {"uri", "username", "password", "driver_options"}},
                ),
                "evaluator_mode": "API",
                "evaluator_endpoint": evaluator_endpoint,
                "evaluator_model": "gpt-4o-mini",
                "evaluator_deployment": evaluator_deployment,
                "answer_prompt": TASK_ADAPTIVE_PROMPT,
                "context_source": "existing index" if reuse_index else "index retrieval",
                "answer_top_k": TOP_K,
                "answer_api_retries": ANSWER_RETRIES,
                "failed_answer_policy": "record_and_retry_on_resume; require all rows before scoring",
                "corpus_block_size_characters": BLOCK_SIZE,
                "corpus_block_overlap_characters": BLOCK_OVERLAP,
            },
        )
        options = {**config.chat.options, "base_url": base_url, "api_key": key}
        chat = (
            None
            if reuse_index
            else create_chat_client(config.chat.model_copy(update={"options": options}))
        )
        answer_chat = create_chat_client(
            config.chat.model_copy(update={"options": {**options, "max_retries": 0}})
        )
        embeddings = create_embedding_client(config.embeddings, dimensions=1024)
        with KnowledgeGraph(llm=chat, embeddings=embeddings, config=config) as graph:
            answered = await generate(
                graph,
                subset,
                questions,
                folder,
                answer_chat.model,
                reuse_index=reuse_index,
            )
        if answered != expected:
            incomplete.append(subset)
            logging.error(
                "%s: %s/%s answers; full input and official scoring blocked",
                subset,
                answered,
                expected,
            )
        elif judge_key:
            score(
                folder,
                questions,
                judge_key,
                experimental_base_url=base_url if args.azure_judge else None,
            )
    if incomplete:
        raise SystemExit(f"Incomplete official inputs: {', '.join(incomplete)}")


if __name__ == "__main__":
    asyncio.run(main())
