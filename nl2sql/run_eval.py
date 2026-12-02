"""Evaluation runner: every model x condition x evidence setting, one JSONL line per question.

Examples
  # milestone 1: condition A on 20 questions with the 9B model
  python -m nl2sql.run_eval --models 9b --conditions A --evidence off --n 20

  # milestone 2 pilot: 20 questions through all six conditions, timed
  python -m nl2sql.run_eval --models 9b --pilot

  # full runs (resumable; re-running skips finished questions)
  python -m nl2sql.run_eval --models 9b 4b --n 200
  python -m nl2sql.run_eval --models 9b 4b --backend vllm --base-url http://gpu:8000/v1 --workers 16

Output: results/<tag>/<model>__<condition>__ev-<on|off>.jsonl  (+ trajectories/ alongside)
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from . import config
from .agent import run_agent
from .data import Example, db_paths, load_minidev, stratified_sample
from .errors import categorize
from .executor import ExecResult, execute_sql
from .llm import LLMResponse, make_client
from .scoring import score
from .single_shot import run_single_shot
from .tool_backends import make_backend


# ---- gold results (executed once, cached on disk) ---------------------------------------------

def gold_results(examples: list[Example], paths: dict[str, Path], cache_file: Path) -> dict[int, ExecResult]:
    cache: dict[int, ExecResult] = {}
    if cache_file.exists():
        cache = pickle.loads(cache_file.read_bytes())
    todo = [e for e in examples if e.question_id not in cache or not cache[e.question_id].ok]
    for ex in tqdm(todo, desc="gold SQL", disable=not todo):
        cache[ex.question_id] = execute_sql(paths[ex.db_id], ex.gold_sql, timeout=config.GOLD_TIMEOUT_S)
    if todo:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        # atomic: two jobs (e.g. one per model on the cluster) may write the cache at the same time
        tmp = cache_file.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(pickle.dumps(cache))
        os.replace(tmp, cache_file)
    failed = [q for q in (e.question_id for e in examples) if not cache[q].ok]
    if failed:
        print(f"[warn] {len(failed)} gold queries failed and will be excluded from accuracy: {failed[:10]}")
    return cache


# ---- one question ------------------------------------------------------------------------------

class _Backends(threading.local):
    """Per-thread cache of tool backends (one MCP server per thread and database)."""

    def __init__(self):
        self.by_db = {}


def load_first_answers(out_dir: Path, model_key: str, use_evidence: bool) -> dict[int, LLMResponse]:
    """Condition A's answers (same model and evidence setting) as LLMResponses, for B to reuse."""
    path = run_file(out_dir, model_key, "A", use_evidence)
    traj_path = out_dir / "trajectories" / path.name
    if not path.exists() or not traj_path.exists():
        return {}
    texts = {}
    for line in traj_path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        texts[r["question_id"]] = r["trajectory"][-1]["content"]
    answers = {}
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        q = r["question_id"]
        if q in texts:
            answers[q] = LLMResponse(
                content=texts[q], prompt_tokens=r["prompt_tokens"],
                completion_tokens=r["completion_tokens"],
                prompt_tokens_counted=r.get("prompt_tokens_counted"), latency=r["llm_latency"],
                prompt_eval_s=r.get("server_prompt_eval_s"), eval_s=r.get("server_eval_s"),
                load_s=r.get("server_load_s"),
                message={"role": "assistant", "content": texts[q]})
    return answers


def run_one(ex: Example, condition: str, use_evidence: bool, llm, db: Path, gold: ExecResult,
            tool_backend: str, backends: _Backends, all_backends: list, lock: threading.Lock,
            agent_kw: dict, first: LLMResponse | None = None) -> dict:
    if condition in ("A", "B"):
        out = run_single_shot(ex, llm, db, use_evidence, retry=(condition == "B"),
                              first=first if condition == "B" else None)
    else:
        tb = backends.by_db.get(ex.db_id)
        if tb is None:
            tb = backends.by_db[ex.db_id] = make_backend(tool_backend, db)
            with lock:
                all_backends.append(tb)
        out = run_agent(ex, llm, tb, use_evidence, **agent_kw)

    pred = execute_sql(db, out["pred_sql"], timeout=config.SCORE_TIMEOUT_S) if out["pred_sql"] else None
    rec = {
        "question_id": ex.question_id, "db_id": ex.db_id, "difficulty": ex.difficulty,
        "condition": condition, "evidence": use_evidence, "has_evidence": bool(ex.evidence),
        "question": ex.question, "gold_sql": ex.gold_sql,
        **{k: v for k, v in out.items() if k != "trajectory"},
        **score(pred, gold, ex.gold_sql),
        "exec_error": (pred.error if pred else None),
        "timed_out": bool(pred and pred.timed_out),
        "pred_rows_n": len(pred.rows) if pred and pred.ok else None,
        "pred_cols_n": len(pred.columns) if pred and pred.ok else None,
        "gold_rows_n": len(gold.rows) if gold.ok else None,
        "gold_cols_n": len(gold.columns) if gold.ok else None,
    }
    rec["error_category"], rec["error_hint"] = categorize(rec)
    return rec, out["trajectory"]


# ---- one run (model x condition x evidence) -----------------------------------------------------

def run_file(out_dir: Path, model_key: str, condition: str, use_evidence: bool) -> Path:
    return out_dir / f"{model_key}__{condition}__ev-{'on' if use_evidence else 'off'}.jsonl"


def _done_ids(path: Path) -> set[int]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text().splitlines():
        try:
            done.add(json.loads(line)["question_id"])
        except (json.JSONDecodeError, KeyError):
            pass  # partial last line after a crash
    return done


def _write_record(rec: dict, traj, f, ft, model_key: str, run: str, meta: dict | None) -> None:
    rec.update({"model": model_key, "run": run,
                "timestamp": datetime.now(timezone.utc).isoformat(), **(meta or {})})
    f.write(json.dumps(rec, default=str) + "\n")
    f.flush()
    # The trajectory file repeats the full record, so one line has everything about a question.
    ft.write(json.dumps({**rec, "trajectory": traj}, default=str) + "\n")
    ft.flush()


def _log_crash(out_dir: Path, model_key: str, condition: str, use_evidence: bool, qid: int,
               error: str, tb: str) -> None:
    (out_dir / "logs").mkdir(exist_ok=True)
    with open(out_dir / "logs" / "crashes.jsonl", "a") as f:
        f.write(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(),
                            "model": model_key, "condition": condition, "evidence": use_evidence,
                            "question_id": qid, "error": error, "traceback": tb}) + "\n")


def _check_resume(path: Path, condition: str, agent_kw: dict | None) -> None:
    """Refuse to append agent records to a file written with a different step cap or end-of-episode
    rule (older files have no submit_at_cap field: they never auto-submitted)."""
    if condition != "C" or not path.exists():
        return
    kw = agent_kw or {}
    new = (kw.get("max_steps", config.MAX_STEPS), kw.get("submit_at_cap", True))
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        old = (r.get("max_steps", config.MAX_STEPS), r.get("submit_at_cap", False))
        if old != new:
            raise SystemExit(f"{path} was written with (max_steps, submit_at_cap) = {old}, this run "
                             f"uses {new}. Use a new --tag instead of resuming into it.")
        return


def _first_from_record(rec: dict, traj: list) -> LLMResponse:
    """Condition A's answer, just produced, as an LLMResponse for B to reuse."""
    text = traj[-1]["content"]
    return LLMResponse(content=text, prompt_tokens=rec["prompt_tokens"],
                       completion_tokens=rec["completion_tokens"],
                       prompt_tokens_counted=rec.get("prompt_tokens_counted"),
                       latency=rec["llm_latency"], prompt_eval_s=rec.get("server_prompt_eval_s"),
                       eval_s=rec.get("server_eval_s"), load_s=rec.get("server_load_s"),
                       message={"role": "assistant", "content": text})


def run_condition(examples, paths, golds, llm, model_key, condition, use_evidence, out_dir,
                  workers=1, tool_backend="mcp", agent_kw=None, meta=None, reuse_a=True) -> Path:
    path = run_file(out_dir, model_key, condition, use_evidence)
    traj_path = out_dir / "trajectories" / path.name
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    _check_resume(path, condition, agent_kw)
    done = _done_ids(path)
    todo = [e for e in examples if e.question_id not in done]
    desc = f"{model_key} {condition} ev-{'on' if use_evidence else 'off'}"
    if not todo:
        print(f"{desc}: all {len(examples)} done")
        return path

    lock = threading.Lock()
    backends, all_backends = _Backends(), []
    firsts: dict[int, LLMResponse] = {}
    if condition == "B" and reuse_a:
        firsts = load_first_answers(out_dir, model_key, use_evidence)
        missing = [e.question_id for e in todo if e.question_id not in firsts]
        if missing:
            print(f"[warn] {desc}: no condition-A answer for {len(missing)} questions; "
                  "B calls the model itself for those (run A first to avoid this)")

    def task(ex):
        try:
            return run_one(ex, condition, use_evidence, llm, paths[ex.db_id], golds[ex.question_id],
                           tool_backend, backends, all_backends, lock, agent_kw or {},
                           firsts.get(ex.question_id))
        except Exception as e:  # keep the run going; the failure is logged and retried on resume
            return {"question_id": ex.question_id, "_crash": f"{type(e).__name__}: {e}",
                    "_traceback": traceback.format_exc()}, None

    # Order by database so each MCP server / schema is reused while it is warm.
    todo.sort(key=lambda e: (e.db_id, e.question_id))
    crashes = 0
    try:
        with open(path, "a") as f, open(traj_path, "a") as ft, \
                ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(task, ex) for ex in todo]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
                rec, traj = fut.result()
                if "_crash" in rec:
                    crashes += 1
                    tqdm.write(f"[crash] q{rec['question_id']}: {rec['_crash']}")
                    _log_crash(out_dir, model_key, condition, use_evidence, rec["question_id"],
                               rec["_crash"], rec["_traceback"])
                    continue
                _write_record(rec, traj, f, ft, model_key, path.stem, meta)
    finally:
        for tb in all_backends:
            tb.close()
    if crashes:
        print(f"[warn] {crashes} questions crashed in {desc}; re-run the same command to retry them "
              f"(details in {out_dir / 'logs' / 'crashes.jsonl'})")
    return path


def interleaved_order(examples, units, done: dict, seed: int) -> list[tuple]:
    """Blocked random order: questions shuffled; each question's pending (condition, evidence)
    units run back to back in random order, with A always before B of the same evidence setting.
    Slow drift of the machine (heat, background load) then hits all conditions alike, and the
    conditions of one question run under nearly the same machine state."""
    rng = random.Random(seed)
    qs = list(examples)
    rng.shuffle(qs)
    order = []
    for ex in qs:
        block = [u for u in units if ex.question_id not in done[u]]
        rng.shuffle(block)
        for ev in (False, True):
            if ("A", ev) in block and ("B", ev) in block:
                ia, ib = block.index(("A", ev)), block.index(("B", ev))
                if ib < ia:
                    block[ia], block[ib] = block[ib], block[ia]
        order += [(ex, cond, ev) for cond, ev in block]
    return order


def run_interleaved(examples, paths, golds, llm, model_key, conditions, evidences, out_dir,
                    tool_backend="mcp", agent_kw=None, meta=None, reuse_a=True, seed=config.SEED):
    """Run all condition x evidence settings of one model in a blocked random order (sequential).
    Writes the same per-run files as run_condition, so resuming and analysis work unchanged."""
    units = [(c, ev) for c in sorted(conditions) for ev in evidences]
    files = {u: run_file(out_dir, model_key, *u) for u in units}
    (out_dir / "trajectories").mkdir(parents=True, exist_ok=True)
    for (cond, _), path in files.items():
        _check_resume(path, cond, agent_kw)
    done = {u: _done_ids(files[u]) for u in units}
    order = interleaved_order(examples, units, done, seed)
    if not order:
        print(f"{model_key}: all interleaved runs done")
        return
    firsts = {ev: load_first_answers(out_dir, model_key, ev) if reuse_a else {} for ev in evidences}
    start_idx = sum(len(d) for d in done.values())
    lock = threading.Lock()
    backends, all_backends = _Backends(), []
    handles = {}
    crashes = 0
    try:
        for u, path in files.items():
            handles[u] = (open(path, "a"), open(out_dir / "trajectories" / path.name, "a"))
        for i, (ex, cond, ev) in enumerate(tqdm(order, desc=f"{model_key} interleaved"), start_idx):
            first = firsts[ev].get(ex.question_id) if cond == "B" else None
            try:
                rec, traj = run_one(ex, cond, ev, llm, paths[ex.db_id], golds[ex.question_id],
                                    tool_backend, backends, all_backends, lock, agent_kw or {}, first)
            except Exception as e:
                crashes += 1
                tqdm.write(f"[crash] q{ex.question_id} {cond} ev={ev}: {type(e).__name__}: {e}")
                _log_crash(out_dir, model_key, cond, ev, ex.question_id,
                           f"{type(e).__name__}: {e}", traceback.format_exc())
                continue
            if cond == "A" and reuse_a:
                firsts[ev][ex.question_id] = _first_from_record(rec, traj)
            rec["run_order"] = i
            f, ft = handles[(cond, ev)]
            _write_record(rec, traj, f, ft, model_key, files[(cond, ev)].stem, meta)
    finally:
        for f, ft in handles.values():
            f.close()
            ft.close()
        for tb in all_backends:
            tb.close()
    if crashes:
        print(f"[warn] {crashes} units crashed; re-run the same command to retry them "
              f"(details in {out_dir / 'logs' / 'crashes.jsonl'})")


def summarize(out_dir: Path) -> None:
    import pandas as pd

    rows = []
    for p in sorted(out_dir.glob("*.jsonl")):
        df = pd.read_json(p, lines=True)
        if df.empty:
            continue
        valid = df[df["correct"].notna()]
        rows.append({
            "run": p.stem, "n": len(df),
            "EX%": 100 * valid["correct"].astype(float).mean(),
            "valid%": 100 * df["valid_sql"].mean(),
            "tokens": (df["prompt_tokens_counted"].fillna(df["prompt_tokens"])
                       + df["completion_tokens"]).mean(),
            "llm_calls": df["llm_calls"].mean(),
            "sec/q": df["latency"].mean(),
        })
    if rows:
        print(pd.DataFrame(rows).round(2).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["9b"], help="keys of config.MODELS or raw model names")
    ap.add_argument("--conditions", nargs="+", default=list(config.CONDITIONS), choices=config.CONDITIONS)
    ap.add_argument("--evidence", nargs="+", default=["off", "on"], choices=["off", "on"])
    ap.add_argument("--n", type=int, default=None, help="stratified subset size (default: all 500)")
    ap.add_argument("--pilot", action="store_true", help="20 stratified questions, all conditions, timed")
    ap.add_argument("--question-ids", type=int, nargs="+", default=None)
    ap.add_argument("--version", default=config.DEFAULT_VERSION, choices=list(config.HF_FILES))
    ap.add_argument("--data-file", default=None, help="local mini_dev_sqlite.json(l) instead of HF")
    ap.add_argument("--db-root", default=None)
    ap.add_argument("--backend", default="ollama", choices=["ollama", "vllm", "openai"])
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--tool-backend", default="mcp", choices=["mcp", "local"])
    ap.add_argument("--workers", type=int, default=1, help=">1 only makes sense with vLLM")
    ap.add_argument("--max-steps", type=int, default=config.MAX_STEPS)
    ap.add_argument("--no-submit-at-cap", action="store_true",
                    help="agent: no answer if the model never calls submit_sql (default: submit its "
                         "last working run_query SQL at the cap)")
    ap.add_argument("--presence-penalty", type=float, default=config.PRESENCE_PENALTY)
    ap.add_argument("--interleave", action="store_true",
                    help="run each question's conditions back to back in random order (sequential), "
                         "so machine slowdowns affect all conditions alike; for timing comparisons")
    ap.add_argument("--independent-b", action="store_true",
                    help="B makes its own first call instead of reusing condition A's answer")
    ap.add_argument("--no-token-count", action="store_true", help="skip local tokenizer counting")
    ap.add_argument("--tag", default=None, help="results sub-folder (default: <version>[-pilot])")
    ap.add_argument("--seed", type=int, default=config.SEED)
    a = ap.parse_args(argv)

    examples = load_minidev(a.version, a.data_file)
    if a.question_ids:
        examples = [e for e in examples if e.question_id in set(a.question_ids)]
    elif a.pilot:
        examples = stratified_sample(examples, 20, a.seed)
    elif a.n:
        examples = stratified_sample(examples, a.n, a.seed)
    paths = db_paths(examples, a.db_root)
    tag = a.tag or (f"{a.version}-pilot" if a.pilot else a.version)
    if a.max_steps != config.MAX_STEPS and "C" in a.conditions and f"steps{a.max_steps}" not in tag:
        # keep runs with another step cap apart: resuming would otherwise reuse the old agent files
        tag += f"-steps{a.max_steps}"
    out_dir = config.RESULTS_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    golds = gold_results(examples, paths, config.DATA_DIR / "gold_cache" / f"{a.version}.pkl")
    (out_dir / "questions.json").write_text(json.dumps([e.question_id for e in examples]))

    agent_kw = {"max_steps": a.max_steps, "submit_at_cap": not a.no_submit_at_cap}
    t_start = time.perf_counter()
    for model_key in a.models:
        llm = make_client(model_key, a.backend, a.base_url, count_tokens=not a.no_token_count,
                          seed=a.seed, presence_penalty=a.presence_penalty)
        meta = {"llm": llm.model, "backend": a.backend, "version": a.version,
                "max_steps": a.max_steps, "submit_at_cap": not a.no_submit_at_cap,
                "tool_backend": a.tool_backend}
        meta.update({"b_reuses_a": not a.independent_b, "interleaved": a.interleave})
        if a.interleave:
            if a.workers > 1:
                print("[warn] --interleave runs sequentially; ignoring --workers")
            run_interleaved(examples, paths, golds, llm, model_key, a.conditions,
                            [ev == "on" for ev in a.evidence], out_dir, a.tool_backend, agent_kw,
                            meta, not a.independent_b, a.seed)
            continue
        for cond in sorted(a.conditions):  # A before B: B reuses A's answers
            for ev in a.evidence:
                run_condition(examples, paths, golds, llm, model_key, cond, ev == "on", out_dir,
                              a.workers, a.tool_backend, agent_kw, meta, not a.independent_b)
    print(f"\nTotal wall time: {(time.perf_counter() - t_start) / 60:.1f} min. Results in {out_dir}\n")
    summarize(out_dir)
    if a.pilot:
        import pandas as pd

        df = pd.concat([pd.read_json(p, lines=True) for p in out_dir.glob("*.jsonl")])
        per_q = df.groupby(["model", "condition", "evidence"])["latency"].mean()
        print("\nPilot: mean seconds per question\n" + per_q.round(1).to_string())
        for model, s in per_q.groupby(level=0):
            for n in (200, 500):
                print(f"{model}: ~{s.sum() * n / 3600:.1f} h for {n} questions x {len(s)} runs")


if __name__ == "__main__":
    main()
