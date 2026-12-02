# Agent vs. Single-Shot NL2SQL on BIRD Mini-Dev

This is the code for the plan in `Mini Project Plan Agent vs. Single-Shot NL2SQL.md`.

## Layout

| Plan component | Module |
| --- | --- |
| Data loader | `nl2sql/data.py` (+ `nl2sql/download.py` for the SQLite files) |
| Schema serializer | `nl2sql/schema.py` (`python -m nl2sql.schema` prints token lengths) |
| Executor + scorer | `nl2sql/executor.py` (read-only, timeout), `nl2sql/scoring.py` (EX, Soft-F1) |
| Single-shot runner (A, B) | `nl2sql/single_shot.py`, `nl2sql/prompts.py`, `nl2sql/sql_extract.py` |
| MCP server | `nl2sql/mcp_server.py` (FastMCP), tools in `nl2sql/tools.py` |
| Agent loop (C) | `nl2sql/agent.py`, `nl2sql/tool_backends.py` |
| Evaluation runner | `nl2sql/run_eval.py`, `nl2sql/errors.py` (automatic error categories) |
| Analysis notebook | `notebooks/analysis.ipynb`, helpers in `nl2sql/analysis.py` |
| Inspect one question | `python -m nl2sql.show results/<tag> <model> <A|B|C> <on|off> <question_id>` |
| LLM clients | `nl2sql/llm.py` (Ollama native API / vLLM), `nl2sql/tokens.py` |

All limits and decoding settings are in `nl2sql/config.py`.

## Setup

```bash
uv venv .venv -p 3.12 && uv pip install -p .venv -r requirements.txt
source .venv/bin/activate
python -m nl2sql.download            # ~800 MB zip; extracts only the SQLite databases (~1.4 GB) to data/raw/
pytest -q                            # 24 tests: toy database, scripted LLM, real MCP server

# local models
brew install ollama && ollama serve &
ollama pull qwen3.5:9b && ollama pull qwen3.5:4b
```

Thinking is turned off with `think: false` in every request. The runner talks to Ollama's
**native** `/api/chat`, not its OpenAI-compatible endpoint, because only the native API accepts
`think` and `num_ctx`. Without `num_ctx`, Ollama's small default context would silently cut off
long schemas.

## Running (milestones)

```bash
# M1: condition A, 20 questions, one model
python -m nl2sql.run_eval --models 9b --conditions A --evidence off --n 20 --tag m1

# M2: timed pilot, 20 stratified questions x all six conditions; prints hours for 200/500 questions
python -m nl2sql.run_eval --models 9b --pilot
python -m nl2sql.run_eval --models 4b --pilot          # check the smaller model's tool use too
# pilot rerun with auto-submission at the step cap (older agent folders cannot be resumed)
python -m nl2sql.run_eval --models 9b 4b --pilot --interleave --tag 2025-pilot-v2

# Step-cap test: agent only, same 20 pilot questions, 15 instead of 8 steps
# (any non-default --max-steps writes to its own folder, here results/2025-pilot-steps15)
python -m nl2sql.run_eval --models 9b --pilot --conditions C --max-steps 15

# M3 locally: full runs in interleaved order so laptop slowdowns hit all conditions alike;
# caffeinate keeps the Mac awake. Resumable: re-running the command skips finished questions.
caffeinate -i python -m nl2sql.run_eval --models 9b 4b --n 200 --interleave   # stratified subset
caffeinate -i python -m nl2sql.run_eval --models 9b 4b --interleave           # all 500

# M3 on the remote GPU with vLLM: parallel runs for accuracy and tokens ...
vllm serve Qwen/Qwen3.5-9B --enable-auto-tool-choice --tool-call-parser <parser from model card>
python -m nl2sql.run_eval --models 9b --backend vllm --base-url http://HOST:8000/v1 --workers 16
# ... plus a separate sequential, interleaved subset for latency (batching distorts per-question time)
python -m nl2sql.run_eval --models 9b --backend vllm --base-url http://HOST:8000/v1 \
    --n 50 --interleave --tag timing-vllm
```

Notes:
- Condition B reuses condition A's answers from the same folder. The runner always runs A before
  B (also within `--interleave`). Running `--conditions B` alone needs A's results in that folder.
- Do not resume an old A→B→C folder with `--interleave` (or the reverse): use a fresh `--tag`, so
  one folder holds only one run order.
- Do not mix machines (Ollama 4-bit locally vs. vLLM on the GPU) within one comparison: the
  model weights and the timing differ.

Each run writes, per model × condition × evidence setting:
- `results/<tag>/<model>__<A|B|C>__ev-<off|on>.jsonl`: one record per question (prediction,
  scores, costs, error category, `sql_history`).
- `results/<tag>/trajectories/<same name>.jsonl`: the same record plus `trajectory`, the whole
  episode: every model turn (text, tokens, latency, finish reason, any leaked reasoning), every
  tool call with its arguments and the output the model saw, the retry prompt (B), the
  last-turn reminder and the runner's auto-submission note (C). Only the schema is left out of
  the logged prompt (it is fixed per database).
- `sql_history`: every SQL the model wrote, in order, with its step and whether it ran
  (A: one entry; B: first answer and retry; C: each `run_query` and `submit_sql`).
- `results/<tag>/logs/crashes.jsonl`: questions that crashed, with tracebacks (they are
  retried when the command is run again).

`python -m nl2sql.show results/<tag> 4b C on 1505` prints one episode with its SQL history and
score (`--full` for untruncated outputs); the notebook has the same view. For the tables, open
`notebooks/analysis.ipynb` and set `RESULTS` to the tag.

Useful flags: `--interleave` (for timing comparisons; see below), `--version 2025|2026`, `--tool-backend mcp|local`, `--max-steps`,
`--presence-penalty`, `--question-ids 12 40 77`, `--no-token-count`, `--no-submit-at-cap`.

## Design decisions

- **Dataset version.** The Hugging Face dataset was re-released on 2026-10-27 with reviewed
  annotations. Its split is 8 simple / 32 moderate / 460 challenging, and 135 questions have no
  evidence. The plan's 148/250/102 split is the original 2025 release, which the repo keeps under
  `archive/`. `--version 2025` (the default) loads the original release and `--version 2026` loads
  the reviewed one. Both use the same SQLite databases. The repo revision is pinned in `config.py`.
- **Scoring.** EX follows the official BIRD metric: the predicted and gold result rows are compared
  as sets. If the gold query has an `ORDER BY` at the top level (not inside a subquery), the rows
  are compared as ordered lists, as the plan specifies. Soft-F1 re-implements the Mini-Dev
  `evaluation_f1.py`. Gold queries run once with a 60 s timeout and are cached in
  `data/gold_cache/`. Questions whose gold query fails are excluded from accuracy.
- **Partial-credit metrics.** Every result line also stores `soft_f1` (BIRD's official Soft-F1:
  cell overlap, predicted row i matched with gold row i, so row order matters) and an
  order-insensitive row-level F1 (`row_f1`, `row_precision`, `row_recall`, `row_tp/fp/fn`). The
  notebook shows the per-question mean (macro) and pooled (micro) row-F1. Micro is dominated by
  questions with large results, so use macro as the headline. Score older files again with
  `python -m nl2sql.rescore results/<tag>` (keeps a `.bak`; never on a folder a run is writing to).
- **Retry (B).** B reuses condition A's answer instead of calling the model again. Ollama is not
  deterministic at temperature 0, and in the pilot two separate first calls gave different SQL on
  2 of 20 questions. If A's query raises an error, times out, or contains no SQL, the error is
  sent back once. A query that runs but returns a wrong result is not retried. B's cost includes
  A's call. The runner always runs A before B; `--independent-b` restores the old behaviour.
- **Timing.** Latency measured on a laptop is noisy (heat throttling, other processes), so tokens
  and calls are the main cost metrics. Each record also stores Ollama's own compute time
  (`server_prompt_eval_s`, `server_eval_s`, `server_load_s`). This excludes HTTP and tool time,
  and decode tokens/s shows whether the machine slowed down; the notebook plots it over time.
  With `--interleave`, the runner shuffles the questions and runs all six condition × evidence
  units of a question back to back in random order (A always before B), sequentially. A
  slowdown then affects all conditions equally instead of mostly the agent, which runs last.
  Records get a `run_order` index. Use `--interleave` for runs whose timing you want to compare.
- **Step cap.** `--max-steps N` with N other than 8 writes to `<tag>-stepsN`, so the 8-step
  agent results are never resumed into or mixed with it.
- **Agent (C).**
  - Up to 8 LLM calls. Every tool call in a step is executed.
  - On the last step a message asks the model to call `submit_sql` (no extra model call).
  - If a reply has no tool call, the model is nudged and the reply uses up a step.
  - Malformed calls, repeated identical calls, and calls the model writes as text instead of
    native tool calls are all counted.
  - If the model has not called `submit_sql` when the cap is reached, the runner submits for it,
    without another model call: the last `run_query` SQL that ran without error, or the last
    one it tried if none ran. `final_answer_source` records `submit_sql`, `auto_last_ok_query`
    or `auto_last_query` (`None` if the agent never wrote a query; that counts as wrong).
    `submitted` stays true only for the model's own submissions, and wrong auto-submitted
    answers get the hint "auto-submitted at step cap". Agent folders written before this
    (without auto-submission) refuse to be resumed; use a new `--tag`. `--no-submit-at-cap`
    turns it off.
- **Tools.** The six tools from the plan, all read-only. `distinct_values` takes an optional
  `contains` substring filter, because columns with thousands of values would otherwise show
  only the 50 most frequent. The MCP server and the in-process backend run the same code, and a
  test checks that both give identical outputs. The runner uses MCP by default
  (`--tool-backend mcp`).
- **Token counts.** Ollama's `prompt_eval_count` leaves out prompt prefixes it has cached, which
  are the shared schema and the agent's growing history. The runner therefore also counts prompt
  tokens with the Qwen tokenizer (`prompt_tokens_counted`), and the analysis uses that count. It
  falls back to chars/4 if `transformers` or the tokenizer is unavailable.
