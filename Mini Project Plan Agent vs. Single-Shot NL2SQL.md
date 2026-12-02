# Mini Project Plan: Agent vs. Single-Shot NL2SQL

Nov 30, 2026 · @Isabelle Mohr

## Goal

Compare two ways of answering natural-language questions over a SQL database with the same small open model: one single-shot prompt with the full schema, and a tool-using agent that explores the database before answering.

**Research questions**

1. **Accuracy:** does the agent reach higher execution accuracy than single-shot prompting?
2. **Cost:** how many more tokens, LLM calls and seconds does the agent need per question?
3. **Failure modes:** which errors does each approach make, and which errors does exploration fix?
4. **Hints vs. exploration:** do BIRD's evidence hints and database exploration substitute for each other or add up?

**Hypothesis:** on BIRD, where values are messy and must be looked up, the agent helps most on moderate and challenging questions and when no evidence hint is given; with hints, the gap narrows. The agent costs several times more, and small models may lose part of the gain through tool-use errors.

## Setup

One benchmark, two models, identical settings in both conditions, so that the only difference is the method.

| Item | Choice |
| --- | --- |
| Benchmark | BIRD Mini-Dev (SQLite): 500 questions over 11 databases, labelled simple (148) / moderate (250) / challenging (102); use all 500, or a stratified \~200 if time is short |
| Why BIRD, not Spider | Real, messy database values that must be looked up; optional evidence hints per question; still far from solved, so no ceiling effect |
| Data | Questions, evidence and gold SQL from Hugging Face (`birdsql/bird_mini_dev`); SQLite databases from the separate BIRD download |
| Models | **Qwen3.5-9B** (main) and **Qwen3.5-4B** (smaller): same family, so size is the only difference; reliable native tool calling; Apache 2.0 |
| Thinking mode | Off for every run (on by default in Qwen3.5), so cost metrics measure the method, not hidden reasoning tokens |
| Hardware | Locally on the MacBook Air (24 GB RAM) via Ollama (`qwen3.5:9b`, `qwen3.5:4b`, 4-bit, MLX backend), through its OpenAI-compatible API; remote GPU with vLLM as fallback |
| Decoding | Temperature 0, fixed seed, same system instructions where possible; add a small presence penalty if the pilot shows repetition loops |
| Agent limits | Max 8 steps; query results capped at 20 rows; 10 s timeout per query |

Open question: whether the full BIRD schema fits comfortably in the single-shot prompt for both models. The pilot run (milestone 2) answers it, along with the time per question.

## Conditions

Three methods, each run without and with BIRD's evidence hints: 6 runs per model. The retry condition separates the benefit of error feedback from the benefit of exploring the database.

| Condition | Input to the model | LLM calls |
| --- | --- | --- |
| **A. Single-shot** | Full schema (`CREATE TABLE` statements) + question → SQL | 1 |
| **B. Single-shot + retry** | As A; if the SQL fails to execute, the error message is sent back once | 1–2 |
| **C. Agent** | Question only; the model calls database tools, then submits a final SQL | up to 8 |
| **× Evidence** | Each of A, B, C once without and once with the question's evidence hint added to the prompt | same |

**Agent tools** (MCP-style SQLite server, read-only):

- `list_tables()` → table names
- `describe_table(name)` → columns, types, keys
- `sample_rows(table, n)` → a few example rows
- `distinct_values(table, column)` → values for grounding literals
- `run_query(sql)` → first 20 rows or the error
- `submit_sql(sql)` → final answer, ends the loop

## What to implement

Eight components, built in this order; each can be tested on its own before the next.

- [ ] **Data loader:** load BIRD Mini-Dev (question, evidence, gold SQL, difficulty), optionally sample a stratified subset, map each `db_id` to its SQLite file
- [ ] **Schema serializer:** turn a database into `CREATE TABLE` text for condition A/B; measure its token length per database
- [ ] **Executor + scorer:** run SQL read-only with a timeout; compare predicted vs. gold results (order-insensitive unless the gold query has `ORDER BY`); optional Soft-F1 for partial credit
- [ ] **Single-shot runner:** prompt template with an evidence on/off switch, SQL extraction from the output, optional single retry (condition B)
- [ ] **MCP server:** the six read-only tools above, e.g. with the Python MCP SDK (FastMCP)
- [ ] **Agent loop:** tool calling until `submit_sql` or the step limit, with the same evidence switch; log the full trajectory
- [ ] **Evaluation runner:** run every model × condition × evidence setting, write one JSONL line per question (predicted SQL, correct, tokens in/out, latency, LLM calls, tool calls, error)
- [ ] **Analysis notebook:** results table, breakdown by difficulty and evidence, error categories, 2–3 example trajectories

## Metrics and outputs

Execution accuracy is the main metric; everything else explains it or prices it.

| Metric | Definition | Answers |
| --- | --- | --- |
| Execution accuracy | Predicted and gold SQL return the same result | RQ1, RQ4 |
| Soft-F1 (optional) | Partial credit for overlapping result rows (BIRD Mini-Dev metric) | RQ1 |
| Valid SQL rate | Share of predictions that execute without error | RQ1, RQ3 |
| Tokens per question | Prompt + completion tokens, summed over all calls | RQ2 |
| Latency per question | Wall-clock seconds | RQ2 |
| LLM calls / tool calls | Count per question (agent: also step-limit hits) | RQ2, RQ3 |

Every metric is reported per model × condition × evidence setting and broken down by BIRD difficulty (simple / moderate / challenging).

**Main outputs:** one results table (rows = model × condition, columns = without / with evidence), one chart of accuracy by difficulty, one chart of accuracy vs. tokens (cost–benefit), one error-category breakdown.

## Error analysis

Label every failed question with one category; assign automatically where possible, then check \~30 failures per condition by hand.

| Category | Example | Detect |
| --- | --- | --- |
| Invalid SQL | Syntax error, unknown function | Automatic (execution error) |
| Schema linking | Wrong or invented table/column | Automatic ("no such column/table") + manual |
| Value grounding | `'france'` instead of `'France'`, wrong code for a category | Manual |
| Dirty data handling | Missing type cast or cleanup (e.g. salary stored as text with symbols) | Manual |
| Query structure | Missing join, wrong aggregation or grouping, missing nesting | Manual |
| Tool misuse (agent) | Malformed tool call, repeated identical calls, no `submit_sql` | Automatic from trajectory |
| Step limit (agent) | Still exploring after 8 steps | Automatic |
| Gold annotation error | The prediction is right but the gold SQL is wrong | Manual |

Key comparisons: which A/B failures does C fix, which new failures does C introduce, and which failures disappear once the evidence hint is given.

## Milestones

Four milestones, each with a clear done-when; dates to be set against the course deadline.

1. **Baseline running:** Ollama running both models locally (thinking off); data loader, schema serializer, executor and condition A work on 20 questions.
   - Done when: execution accuracy is computed end to end for one model.
2. **Agent running:** MCP server and agent loop (condition C), plus the retry variant (condition B), work on the same 20 questions.
   - Done when: trajectories are logged and the agent submits SQL on most questions; a timed pilot of 20 questions through all six conditions with Qwen3.5-9B gives the time per question, which decides between running \~200 questions locally and moving to the remote GPU.
3. **Full runs:** 500 (or \~200) questions × 2 models × 3 conditions × 2 evidence settings.
   - Done when: one complete JSONL file per run and the results table is filled.
4. **Analysis and write-up:** error labels, charts, example trajectories, discussion of RQ1–3.
   - Done when: the notebook runs top to bottom and answers each research question.

## Risks, stretch goals, deliverables

**Risks and fallbacks**

| Risk | Fallback |
| --- | --- |
| Small model fails at tool calling | Pick models with native tool calling; validate calls as JSON; report tool misuse as a finding |
| Full BIRD schema exceeds the context window in single-shot | Report it as a result; optionally add schema pruning as a variant |
| BIRD gold SQL contains errors (one 2026 study reports a 52.8% annotation error rate in Mini-Dev) | Treat absolute scores as approximate; compare conditions relatively; label "gold annotation error" in the error analysis |
| Runs too slow on available hardware | Decide from the pilot timing: run the stratified \~200 subset locally (e.g. overnight), or serve the same two models with vLLM on the remote GPU, which can process many questions in parallel |
| Execution match counts lucky matches | Spot-check correct answers by hand |

**Stretch goals (only if time allows)**

- Fine-tuned GPT-2 as an extra row: a trained small model vs. prompting vs. agent
- Schema-pruned single-shot: give only the relevant tables, to test whether the agent's gain is just shorter context
- BIRD Mini-Interact: a multi-turn variant where the agent can also ask clarifying questions

**Deliverables**

- Notebook with code, results table, charts and discussion
- JSONL run logs and 2–3 annotated example trajectories

## Sources

- [BIRD paper (Li et al., 2023)](https://arxiv.org/abs/2305.03111) and [BIRD website and leaderboard](https://bird-bench.github.io)
- [BIRD Mini-Dev repository](https://github.com/bird-bench/mini_dev) and [Mini-Dev on Hugging Face](https://huggingface.co/datasets/birdsql/bird_mini_dev)
- [Pervasive Annotation Errors Break Text-to-SQL Benchmarks and Leaderboards (Jin et al., 2026)](https://arxiv.org/abs/2601.08778)
- [BIRD Mini-Interact on Hugging Face](https://huggingface.co/datasets/birdsql/mini-interact)
- [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B) (thinking mode, tool calling, vLLM setup)
- [Qwen 3.5 on Apple Silicon via MLX](https://willitrunai.com/blog/qwen-3-5-mlx-apple-silicon-guide) (memory and speed on MacBook Air)
