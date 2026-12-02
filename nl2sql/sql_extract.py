"""Pull the SQL query out of a model's free-text answer."""
from __future__ import annotations

import re

_FENCE_SQL = re.compile(r"```\s*sql\s*\n(.*?)```", re.S | re.I)
_FENCE_ANY = re.compile(r"```[a-zA-Z]*\s*\n?(.*?)```", re.S)
_START = re.compile(r"\b(WITH|SELECT)\b", re.I)


def clean_sql(sql: str) -> str:
    sql = re.sub(r"^\s*--[^\n]*\n", "", sql.strip())  # leading comment lines
    sql = sql.strip().rstrip(";").strip()
    # Keep only the first statement if several were written.
    parts = [p for p in _split_statements(sql) if p.strip()]
    return parts[0].strip() if parts else ""


def _split_statements(sql: str) -> list[str]:
    out, buf, quote = [], [], None
    for ch in sql:
        if quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"', "`"):
            quote = ch
        elif ch == ";":
            out.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    out.append("".join(buf))
    return out


def extract_sql(text: str) -> str | None:
    """Last ```sql block; else last fenced block; else from the first SELECT/WITH onwards."""
    if not text:
        return None
    blocks = _FENCE_SQL.findall(text) or _FENCE_ANY.findall(text)
    if blocks:
        sql = clean_sql(blocks[-1])
        return sql or None
    m = _START.search(text)
    if m:
        sql = clean_sql(text[m.start():])
        return sql or None
    return None
