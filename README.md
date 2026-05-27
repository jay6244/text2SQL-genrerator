# Multi-Agent Text-to-SQL on Spider2-Lite

## What this project does

We built a system that takes a plain English question about a database and automatically writes, runs, and fixes SQL to answer it. Instead of one big model doing everything, we split the work into five agents that each handle one specific job. The agents are wired together using LangGraph so the flow between them is explicit.

All inference runs locally using Ollama with Mistral 7B — no API keys or internet connection needed after the initial setup.

We tested this on Spider2-Lite, a benchmark of real enterprise database questions that is significantly harder than the original Spider dataset. State-of-the-art models with GPT-4 score around 17-25% on it, so it is a realistic and challenging evaluation target.

---

## The five agents

| # | Agent | What it does |
|---|---|---|
| 1 | Schema Retrieval | Reads the database structure and finds the tables and columns most relevant to the question using sentence-transformer embeddings + lexical fallback |
| 2 | Query Planner | Before writing SQL, figures out what kind of query is needed — joins, aggregations, filters, subqueries — and produces a short plan |
| 3 | SQL Generator | Turns the plan and schema into a real SQLite query |
| 4 | Validator | Executes the query against the actual database and catches any errors |
| 5 | Critic/Refinement | Reads the error message and the broken SQL, figures out what went wrong, and rewrites the query. Loops back to Validator until it works or hits the retry limit |

---

## Evaluation results

Evaluated on 5 Spider2-Lite local benchmark cases using Mistral 7B via Ollama.

### Summary

| Metric | Result |
|---|---|
| Total cases | 5 |
| Success Rate (SQL executed without error) | 60% |
| Execution Accuracy (exact result match) | 0% |
| First-Attempt Validity | 20% |
| Average Refinements Needed | 2.0 |
| Schema Recall | 79.9% |
| Error Resolution Rate | 50% |

> Note: Execution Accuracy uses strict result-set exact matching against gold SQL output. With a 7B local model on Spider2-Lite this is expected to be low — the benchmark is designed to be hard. The more meaningful metric here is Success Rate (query executes correctly) and how well the refinement loop recovers from errors.

### Per-case breakdown

| Case | Database | SQL Executed | Refinements | Schema Recall | First Attempt Valid |
|---|---|---|---|---|---|
| local003 | E_commerce | No | 3 | 70.8% | No |
| local004 | E_commerce | No | 3 | 69.1% | No |
| local008 | Baseball | Yes | 2 | 100% | No |
| local017 | California_Traffic_Collision | Yes | 0 | 100% | Yes |
| local019 | WWE | Yes | 2 | 59.5% | No |

Full results are in `backend/evaluation_outputs/benchmark_results.json` and `benchmark_results.csv`.

---

## Requirements

- Python 3.12
- [Ollama](https://ollama.com/download) installed and running
- Spider2-Lite dataset placed at `text2sql/spider2-lite/` — download from [https://github.com/xlang-ai/Spider2](https://github.com/xlang-ai/Spider2)

---

## Setup

**Step 1 — Pull the model (once per machine)**
```bash
ollama pull mistral
```
Downloads ~4.4 GB. The schema retrieval step also uses `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) which downloads automatically on first run.

**Step 2 — Place the Spider2-Lite data**

The folder structure needs to look like this:
```
text2sql/
  spider2-lite/
    spider2-lite.jsonl
    evaluation_suite/
      gold/
        spider2lite_eval.jsonl
        sql/
    resource/
      databases/
        spider2-localdb/   ← .sqlite files go here
```

**Step 3 — Start the app**
```bash
./start.sh
```
This creates a virtual environment, installs dependencies, starts the backend on port 8000, and opens the frontend in the browser.

---

## Running the evaluation

With the project running:
```bash
cd backend
python3 evaluation.py --limit 5
```

To run all 24 available local cases (takes ~30-40 min):
```bash
python3 evaluation.py --limit 0
```

Results are written to:
- `backend/evaluation_outputs/benchmark_results.json`
- `backend/evaluation_outputs/benchmark_results.csv`

---

## Project structure

```
backend/
  agents.py        — all five agents and the LangGraph pipeline
  benchmark.py     — loads Spider2-Lite cases and resolves database paths
  evaluation.py    — runs the benchmark and writes results
  main.py          — FastAPI server with SSE streaming
  schema_meta.py   — SQLite introspection and query execution
  requirements.txt — Python dependencies
frontend/
  index.html       — single-page UI, no build step needed
start.sh           — setup and launch script
```
