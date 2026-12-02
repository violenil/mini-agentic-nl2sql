"""Fetch and cache everything a run needs, so that runs work offline (e.g. on cluster nodes).

    python -m nl2sql.prepare                 # 2025 version, both models
    python -m nl2sql.prepare --models 9b

1. the SQLite databases (skipped if already there),
2. the BIRD Mini-Dev questions from Hugging Face (into the HF cache),
3. the Qwen tokenizers used for token counting (into the HF cache),
4. the gold results of all questions (data/gold_cache/<version>.pkl; takes a few minutes).

Afterwards, HF_HUB_OFFLINE=1 can be set for the runs.
"""
from __future__ import annotations

import argparse

from . import config
from .data import db_paths, find_db_root, load_minidev
from .run_eval import gold_results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default=config.DEFAULT_VERSION, choices=list(config.HF_FILES))
    ap.add_argument("--models", nargs="+", default=list(config.MODELS), choices=list(config.MODELS))
    a = ap.parse_args(argv)

    try:
        root = find_db_root()
        print(f"[1/4] databases found in {root}")
    except FileNotFoundError:
        from .download import download
        print("[1/4] downloading the databases ...")
        download()

    examples = load_minidev(a.version)
    print(f"[2/4] {len(examples)} questions ({a.version}) cached")

    from .tokens import TokenCounter
    for m in a.models:
        tc = TokenCounter(config.MODELS[m]["hf"])
        if tc.tok is None:
            raise SystemExit(f"tokenizer for {m} could not be loaded (see the warning above)")
        print(f"[3/4] tokenizer {config.MODELS[m]['hf']} cached")

    paths = db_paths(examples)
    golds = gold_results(examples, paths, config.DATA_DIR / "gold_cache" / f"{a.version}.pkl")
    ok = sum(g.ok for g in golds.values() if g is not None)
    print(f"[4/4] gold results cached: {ok}/{len(examples)} ran")


if __name__ == "__main__":
    main()
