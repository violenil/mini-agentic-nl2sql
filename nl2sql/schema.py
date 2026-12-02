"""Schema serializer for conditions A/B: the database as CREATE TABLE text.

    python -m nl2sql.schema            # token length of every Mini-Dev schema
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

from .executor import connect_ro


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@lru_cache(maxsize=64)
def serialize_schema(db: str | Path, sample_rows: int = 0) -> str:
    """CREATE TABLE statements as stored in sqlite_master (they keep BIRD's column comments,
    keys and foreign keys). sample_rows > 0 appends example rows per table as SQL comments."""
    conn = connect_ro(db)
    try:
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        parts = []
        for name, ddl in tables:
            block = (ddl or f"CREATE TABLE {_q(name)} ()").strip().rstrip(";") + ";"
            if sample_rows:
                cur = conn.execute(f"SELECT * FROM {_q(name)} LIMIT {int(sample_rows)}")
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
                lines = [f"/* {len(rows)} example rows from {name}:", "  " + " | ".join(cols)]
                lines += ["  " + " | ".join(str(v)[:60] for v in r) for r in rows]
                block += "\n" + "\n".join(lines) + " */"
            parts.append(block)
        return "\n\n".join(parts)
    finally:
        conn.close()


def schema_report(db_paths: dict[str, Path], counter=None) -> "list[dict]":
    """Characters and tokens of each database's serialized schema."""
    from .tokens import TokenCounter

    counter = counter or TokenCounter()
    out = []
    for db_id, path in db_paths.items():
        text = serialize_schema(str(path))
        out.append({"db_id": db_id, "chars": len(text), "tokens": counter.count_text(text),
                    "tokenizer": counter.name})
    return out


if __name__ == "__main__":
    from .data import db_paths, load_minidev
    from .tokens import TokenCounter

    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-model", default=None, help="HF tokenizer, e.g. Qwen/Qwen3.5-9B")
    ap.add_argument("--db-root", default=None)
    a = ap.parse_args()
    paths = db_paths(load_minidev(), a.db_root)
    rows = schema_report(paths, TokenCounter(a.hf_model))
    for r in sorted(rows, key=lambda r: -r["tokens"]):
        print(f"{r['db_id']:28s} {r['chars']:>8,d} chars {r['tokens']:>8,d} tokens ({r['tokenizer']})")
