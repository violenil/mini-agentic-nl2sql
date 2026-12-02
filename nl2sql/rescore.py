"""Re-score existing result files with the current scoring code (e.g. after adding a metric).

    python -m nl2sql.rescore results/2025-pilot results/2025-pilot-steps15

Re-executes each record's pred_sql (gold results come from the cache), recomputes every score
field and the error category, and rewrites the JSONL. The original file is kept as *.jsonl.bak.
Do not run it on a folder that a run is still writing to.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from tqdm import tqdm

from . import config
from .data import db_paths, load_minidev
from .errors import categorize
from .executor import execute_sql
from .run_eval import gold_results
from .scoring import score


def rescore_dir(results_dir: Path, db_root=None) -> None:
    for path in sorted(Path(results_dir).glob("*.jsonl")):
        recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        if not recs:
            continue
        version = str(recs[0].get("version", config.DEFAULT_VERSION))
        examples = {e.question_id: e for e in load_minidev(version)}
        exs = [examples[r["question_id"]] for r in recs]
        paths = db_paths(exs, db_root)
        golds = gold_results(exs, paths, config.DATA_DIR / "gold_cache" / f"{version}.pkl")
        out = []
        for r in tqdm(recs, desc=path.name):
            ex = examples[r["question_id"]]
            db = paths[ex.db_id]
            pred = execute_sql(db, r["pred_sql"], timeout=config.SCORE_TIMEOUT_S) if r.get("pred_sql") else None
            gold = golds[ex.question_id]
            r.update(score(pred, gold, ex.gold_sql))
            r.update({"exec_error": pred.error if pred else None,
                      "timed_out": bool(pred and pred.timed_out),
                      "pred_rows_n": len(pred.rows) if pred and pred.ok else None,
                      "pred_cols_n": len(pred.columns) if pred and pred.ok else None,
                      "gold_rows_n": len(gold.rows) if gold.ok else None,
                      "gold_cols_n": len(gold.columns) if gold.ok else None})
            r["error_category"], r["error_hint"] = categorize(r)
            out.append(r)
        shutil.copy(path, path.with_suffix(".jsonl.bak"))
        path.write_text("".join(json.dumps(r, default=str) + "\n" for r in out))
        _update_trajectories(path.parent / "trajectories" / path.name, out)


def _update_trajectories(traj_path: Path, recs: list[dict]) -> None:
    """Copy the new scores into the trajectory file, whose lines repeat the record."""
    if not traj_path.exists():
        return
    by_q = {r["question_id"]: r for r in recs}
    lines = []
    for l in traj_path.read_text().splitlines():
        if not l.strip():
            continue
        t = json.loads(l)
        lines.append({**t, **by_q.get(t["question_id"], {}), "trajectory": t["trajectory"]})
    shutil.copy(traj_path, traj_path.with_suffix(".jsonl.bak"))
    traj_path.write_text("".join(json.dumps(t, default=str) + "\n" for t in lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--db-root", default=None)
    a = ap.parse_args()
    for d in a.dirs:
        rescore_dir(d, a.db_root)
