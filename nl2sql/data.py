"""Data loader: BIRD Mini-Dev questions + mapping from db_id to the SQLite file."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from . import config


@dataclass(frozen=True)
class Example:
    question_id: int
    db_id: str
    question: str
    evidence: str
    gold_sql: str
    difficulty: str  # simple | moderate | challenging

    def to_dict(self) -> dict:
        return asdict(self)


def _read_json_or_jsonl(path: Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
        return data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_minidev(
    version: str = config.DEFAULT_VERSION,
    local_file: str | Path | None = None,
) -> list[Example]:
    """Load the 500 SQLite Mini-Dev questions.

    version: "2025" (original release; simple/moderate/challenging = 148/250/102) or
             "2026" (reviewed re-release, mostly 'challenging', trimmed evidence).
    local_file: read this JSON/JSONL instead of downloading (e.g. the mini_dev_sqlite.json
                from the BIRD zip).
    """
    if local_file is None:
        from huggingface_hub import hf_hub_download

        local_file = hf_hub_download(
            config.HF_DATASET,
            config.HF_FILES[version],
            repo_type="dataset",
            revision=config.HF_REVISION,
        )
    rows = _read_json_or_jsonl(Path(local_file))
    return [
        Example(
            question_id=int(r["question_id"]),
            db_id=r["db_id"],
            question=r["question"].strip(),
            evidence=(r.get("evidence") or "").strip(),
            gold_sql=r["SQL"].strip(),
            difficulty=r["difficulty"],
        )
        for r in rows
    ]


def stratified_sample(examples: list[Example], n: int, seed: int = config.SEED) -> list[Example]:
    """Sample n examples keeping the difficulty proportions (largest-remainder rounding)."""
    if n >= len(examples):
        return list(examples)
    by_diff: dict[str, list[Example]] = defaultdict(list)
    for ex in examples:
        by_diff[ex.difficulty].append(ex)
    total = len(examples)
    quotas = {d: n * len(v) / total for d, v in by_diff.items()}
    counts = {d: int(q) for d, q in quotas.items()}
    leftover = n - sum(counts.values())
    for d in sorted(quotas, key=lambda d: quotas[d] - counts[d], reverse=True)[:leftover]:
        counts[d] += 1
    rng = random.Random(seed)
    sample: list[Example] = []
    for d in sorted(by_diff):
        sample.extend(rng.sample(by_diff[d], counts[d]))
    return sorted(sample, key=lambda e: e.question_id)


def find_db_root(base: str | Path = config.RAW_DIR) -> Path:
    """Find the folder that contains <db_id>/<db_id>.sqlite (e.g. .../MINIDEV/dev_databases)."""
    base = Path(base)
    hits = [p for p in base.rglob("*.sqlite") if p.stem == p.parent.name and "__MACOSX" not in p.parts]
    if not hits:
        raise FileNotFoundError(
            f"No BIRD SQLite databases under {base}. Run: python -m nl2sql.download"
        )
    return hits[0].parent.parent


def db_path(db_id: str, db_root: str | Path | None = None) -> Path:
    root = Path(db_root) if db_root else find_db_root()
    path = root / db_id / f"{db_id}.sqlite"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def db_paths(examples: list[Example], db_root: str | Path | None = None) -> dict[str, Path]:
    root = Path(db_root) if db_root else find_db_root()
    return {db: db_path(db, root) for db in sorted({e.db_id for e in examples})}
