# OpenSearcher

English | [简体中文](REAMDE_zh.md)

OpenSearcher uses the Deep-KGQA pipeline to generate multi-hop question–answer pairs for deep search. Starting from a Wikidata entity, it builds a reasoning graph and uses Wikipedia passages to turn that graph into a question. The question describes intermediate entities indirectly, so a solver has to follow clues across sources. Each example retains the answer's Wikidata ID and the graph relationships used to construct it.

## How the pipeline works

| Stage | What it does | Output under `project_root` |
| --- | --- | --- |
| Build the graph | Query Wikidata for relationships that distinguish the seed entity, then expand them into a directed acyclic graph (DAG). | `dag/{qid}.json` |
| Retrieve evidence | Fetch Wikipedia text for entities in the graph through Wikipedia or a configured local service. | `wiki_pedia/{qid}.text` |
| Generate the question | Describe expanded entities in topological order, using ancestor context. Generate a base question, then rewrite it using less explicit clues, such as broader time ranges or relationships. | `item_description/`, `base_query/{qid}.json`, `fuzzy_query/{qid}.json` |

## Quick start

Run the commands below from the directory containing this README (`OpenSearcher/` in the REDSearcher repository).

### 1. Install dependencies and copy the configuration templates

```bash
python -m pip install -r requirements.txt
python -m pip install PyYAML openai
cp config/config.example.yaml config.yaml
cp config/env.example .env
```

Supply these four graph resources under `data/` before starting the engine. They are loaded at startup, including when working from existing DAGs.

- `pid2label.json`
- `pid2label_filtered.json`
- `concept.json`
- `prop_freq_less_than_3M.json`

### 2. Configure the services

Edit the relevant sections of the copied `config.yaml`. The example uses the public Wikidata SPARQL endpoint and selects Gemini for entity descriptions and question generation.

```yaml
project_root: './data'
wikidata:
  endpoint_url: 'https://query.wikidata.org/sparql'
proxy:
  enabled: false
  url: ''
qa_generation:
  description_use_gemini: true
  fuzzy_use_gemini: true
```

Set `GEMINI_ENDPOINT` and `GEMINI_API_KEY` in `.env`. The client expects an endpoint that accepts a Gemini `generateContent` request and an `api-key` header. To use a local OpenAI-compatible service for either stage, set that stage's Gemini switch to `false` and configure its endpoint, model name and token. The template lists the `DESCRIPTION_LLM_*` and `FUZZY_LLM_*` variables.

### 3. Choose a seed file

Use the included `data/seed_test_rare.jsonl` or supply a JSONL file with one Wikidata ID and label per line.

```jsonl
{"qid": "Q937", "label": "Albert Einstein"}
{"qid": "Q76", "label": "Barack Obama"}
{"qid": "Q60", "label": "New York City"}
```

### 4. Run the engine

```bash
# Build graphs, fetch Wikipedia evidence and generate questions.
./scripts/run.sh --mode full --input data/seed_test_rare.jsonl -c config.yaml

# Build graphs only.
./scripts/run.sh --mode dag --input data/seed_test_rare.jsonl -c config.yaml

# Fetch evidence and generate questions from existing graphs.
./scripts/run.sh --mode qa --dag-dir data/dag -c config.yaml
```

## Configuration reference

For the settings below, environment variables override YAML values. Values already set in the shell take precedence over the dotenv file. Local model credentials have their own precedence rule: the client uses a nonempty stage-specific YAML value first, then reads the corresponding environment variable.

| Environment variable | YAML setting | Purpose |
| --- | --- | --- |
| `GEMINI_ENDPOINT` | `gemini.url` | Generation endpoint |
| `GEMINI_API_KEY` | `gemini.api_key` | Generation service credential |
| `PROXY_URL` | `proxy.url` | Proxy address |
| `PROXY_ENABLED` | `proxy.enabled` | Enable or disable the proxy |
| `WIKIDATA_ENDPOINT` | `wikidata.endpoint_url` | Wikidata query endpoint |
| `DAG_WORKERS` | `concurrency.dag_generation_workers` | Graph construction workers |
| `WIKI_WORKERS` | `concurrency.wikipedia_workers` | Wikipedia retrieval workers |
| `QA_WORKERS` | `concurrency.qa_generation_workers` | Question generation workers |
| `LOG_LEVEL` | `logging.level` | Logging verbosity |

Pass the YAML file with `-c` or `--config_path`. To load a different dotenv file, set `dot_env` in the YAML and pass that configuration on the command line.

### Graph construction and concurrency

Choose `dfs` for depth-first expansion, `bfs` for breadth-first expansion, or `hybrid` to expand breadth-first near the root and depth-first beyond `hybrid_bfs_limit`. Strict mode verifies that a distinguishing set uniquely identifies the entity.

```yaml
dag:
  min_chain_length: 2
  default_max_chain_length: 5
  search_strategy: 'hybrid'
  hybrid_bfs_limit: 2
  strict_mode: true

concurrency:
  dag_generation_workers: 10
  wikipedia_workers: 5
  qa_generation_workers: 10
```

The multiprocessing engine uses a separate process pool for each stage. Tune each worker count to the capacity of the service that stage calls.

## Output format

The final file, `fuzzy_query/{qid}.json`, contains the generated question, its answer and the supporting graph. Here is an abbreviated example showing the question fields:

```json
{
  "answer_entity": "Albert Einstein",
  "answer_qid": "Q937",
  "base_query_reference": "Which physicist won the 1921 Nobel Prize in Physics?",
  "final_complex_query": "Which physicist received a Scandinavian prize in the early 1920s for explaining how light can eject electrons from a material?"
}
```

The same record includes `dag_file`, `reasoning_path` (head–relation–tail triples), `entity_info`, `entity_descriptions`, `expanded_nodes` and `leaf_nodes`. When the source DAG includes a Graphviz representation, the record also contains `dot_format`.

## Code layout

| Path | Role |
| --- | --- |
| `scripts/run.sh`, `src/engine_mp.py`, `src/engine.py` | Shell entry point, multiprocessing engine and threaded engine |
| `config/`, `src/config.py` | Configuration templates and loader |
| `src/graph_builder.py`, `src/graph.py`, `src/dag.py` | Graph construction and representation |
| `src/wikipedia_fetcher.py`, `src/utils/wikidata_utils.py` | Wikipedia retrieval and Wikidata queries |
| `src/qa_generate.py`, `src/prompt.py` | Generation stages and their prompts: `ITEM_DESCRIPTION_PROMPT`, `QUERY_GENERATE_PROMPT` and `QUERY_FUZZY_PROMPT` |
| `src/utils/logger.py` | Pipeline logging |

## Troubleshooting

- **Configuration file missing.** Check that the file exists, then pass its path with `-c` or set `CONFIG_PATH`.
- **Wikidata queries time out.** Reduce the graph worker count to send fewer concurrent requests, or configure a compatible local Wikidata service.
- **Resuming a run.** By default the engine skips entities that already have a final `fuzzy_query/{qid}.json` file.
