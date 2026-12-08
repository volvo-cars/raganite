# Raganite on GraphRAG-Bench

This evaluation measures Raganite's answer generation on the Medical and Novel
subsets of [GraphRAG-Bench](https://github.com/GraphRAG-Bench/GraphRAG-Benchmark).
Raganite ran both subsets **without a passage reranker**. Each subset covers
fact retrieval, complex reasoning, summarization, and creative generation.

## Results

See the [published GraphRAG-Bench results](https://graphrag-bench.github.io/).

| Subset | Total questions | Answers submitted | Answers scored | Overall correctness (0–100) |
| --- | ---: | ---: | ---: | ---: |
| Medical | 2,062 | 2,062 | 2,010 | **73.82** |
| Novel | 2,010 | 1,987 | 1,920 | **60.66** |


### Azure content filtering and exclusions

Azure OpenAI content filtering affected the evaluation. Questions without a
generated answer and submitted answers without a judge score were **excluded
from the reported scores**, not counted as incorrect:

- **Medical:** All 2,062 questions had an answer. The judge returned no score
  for 52 submitted answers.
- **Novel:** 23 questions had no generated answer and were not submitted. The
  judge returned no score for another 67 answers that were submitted.


### Category scores

All metrics are on a 0–100 scale.

| Subset | Question category | Scored | Correctness | ROUGE-L | Coverage | Faithfulness |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Medical | Fact Retrieval | 1,061 | 69.14 | 33.69 | — | — |
| Medical | Complex Reasoning | 500 | 70.66 | 19.05 | — | — |
| Medical | Contextual Summarize | 283 | 81.40 | — | 66.65 | — |
| Medical | Creative Generation | 166 | 74.06 | — | 49.05 | 66.85 |
| Novel | Fact Retrieval | 906 | 58.71 | 33.50 | — | — |
| Novel | Complex Reasoning | 594 | 51.68 | 16.35 | — | — |
| Novel | Contextual Summarize | 353 | 67.84 | — | 55.02 | — |
| Novel | Creative Generation | 67 | 64.40 | — | 41.72 | 67.53 |


## Evaluation setup

| Component | Setting |
| --- | --- |
| Upstream revision | [`fdbab59`](https://github.com/GraphRAG-Bench/GraphRAG-Benchmark/tree/fdbab5959b18c96532580877ffe27d112bccc0ec) |
| Recorded Raganite base revision | [`21c76bc`](https://github.com/volvo-cars/raganite/commit/21c76bc09908171c4b83935494555db27d0632d8) |
| Embeddings for retrieval and evaluation | `BAAI/bge-large-en-v1.5` |
| Retrieval | Up to 10 passages per answer, no reranker |
| Answer model | GPT-4o mini via Azure OpenAI, with the [task-adaptive prompt](answer_prompts.py) |
| Judge model | GPT-4o mini via the same Azure OpenAI deployment, using the unmodified upstream `Evaluation/generation_eval.py` in API mode |

Medical was scored in a single evaluator invocation. Novel was scored in one
invocation per question category, and the category outputs were combined
without changing the scores.

The reported runs used saved passages or an existing Neo4j index. The
published runner repeats the evaluation from scratch: it builds a new index,
generates answers, and invokes the pinned evaluator once per subset. Fresh
generation and judging can yield different answers, scores, or scoring
coverage. The original index and raw results are not included.

## Reproduction

### Evaluator setup

The following commands run from the repository root. The pinned evaluator
uses a separate environment because its LangChain versions differ from
Raganite's.

```sh
bench=benchmark/graphrag_bench
git clone https://github.com/GraphRAG-Bench/GraphRAG-Benchmark.git "$bench/upstream"
git -C "$bench/upstream" checkout --detach fdbab5959b18c96532580877ffe27d112bccc0ec
uv sync --locked --extra huggingface
uv venv "$bench/.evaluator-venv" --python 3.12
uv pip install --python "$bench/.evaluator-venv/bin/python" \
  'datasets==3.3.2' 'langchain-core==0.3.69' 'langchain-openai==0.3.28' \
  'langchain-community==0.3.26' 'langchain-ollama==0.3.3' \
  'rouge-score==0.1.2' sentence-transformers json5 json-repair python-dotenv
.venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("BAAI/bge-large-en-v1.5", allow_patterns=["*.json", "vocab.txt", "*.safetensors"])'
```

Set `OPENAI_API_BASE` to the Azure OpenAI resource endpoint and
`OPENAI_API_KEY` to its key, either in the shell environment or the repository
root `.env`. The runner expects GPT-4o mini to be deployed under the name
`gpt-4o-mini-2`.

### Generating a fresh run

A fresh run requires a dedicated, empty Neo4j instance. The repository's
Compose configuration defaults to port 7690.

```sh
docker compose -f benchmark/neo4j/docker-compose.yml up -d
```

Once Neo4j accepts Bolt connections, replace `your-neo4j-password` with the
password configured by `NEO4J_AUTH` in the Compose file, then run:

```sh
RAGANITE_BACKEND__PASSWORD='your-neo4j-password' \
  .venv/bin/python -u -m benchmark.graphrag_bench.run_graphrag_bench \
  --neo4j-uri bolt://127.0.0.1:7690 \
  --output benchmark/graphrag_bench/runs/fresh --azure-judge
```

`--subset medical` or `--subset novel` runs a single subset. Each scored
subset writes `run-config.json`, `evaluator-input.json`,
`detailed-output.json`, and `category-scores.json` under the output directory.
To calculate overall correctness, multiply the mean of the four
`metrics.answer_correctness.score` values in `category-scores.json` by 100.

`--generate-only` skips judging and does not require the evaluator
environment. Without `--azure-judge`, the runner uses `gpt-4o-mini` via the
public OpenAI API and reads `LLM_API_KEY` from the environment or
`benchmark/graphrag_bench/.env`.

### Resuming a run

Generation resumes from the same output folder with `--reuse-index` and the
existing benchmark index. Checkpoints use official row positions because
Novel contains a repeated ID. The generation runner requires a complete set of
answers before scoring.
