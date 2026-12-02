"""The six read-only database tools for the agent (condition C).

The implementations live here so that the MCP server (mcp_server.py) and the in-process
backend (tool_backends.py) execute exactly the same code. TOOL_SPECS is the single source of
the tool definitions shown to the model, whichever backend executes them.
"""
from __future__ import annotations

from pathlib import Path

from . import config
from .executor import connect_ro, execute_sql


class ToolError(Exception):
    """A tool was called with bad arguments; the message goes back to the model."""


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _cell(v) -> str:
    s = "NULL" if v is None else str(v)
    return s if len(s) <= config.CELL_CHARS else s[: config.CELL_CHARS] + "..."


def format_table(columns: list[str], rows: list[tuple], note: str = "") -> str:
    lines = [" | ".join(columns)] + [" | ".join(_cell(v) for v in r) for r in rows]
    if note:
        lines.append(note)
    return "\n".join(lines)


class SQLiteTools:
    def __init__(self, db: str | Path, row_cap: int = config.ROW_CAP,
                 distinct_cap: int = config.DISTINCT_CAP, timeout: float = config.QUERY_TIMEOUT_S):
        self.db = Path(db)
        self.row_cap = row_cap
        self.distinct_cap = distinct_cap
        self.timeout = timeout
        conn = connect_ro(self.db)
        try:
            self._tables = [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name")]
            self._columns = {t: [r[1] for r in conn.execute(f"PRAGMA table_info({_q(t)})")]
                             for t in self._tables}
        finally:
            conn.close()

    # -- name resolution (case-insensitive, like SQLite) ----------------------------------------
    def _table(self, name: str) -> str:
        name = (name or "").strip().strip('`"[]')
        for t in self._tables:
            if t.lower() == name.lower():
                return t
        raise ToolError(f"no such table: {name!r}. Tables: {', '.join(self._tables)}")

    def _column(self, table: str, name: str) -> str:
        name = (name or "").strip().strip('`"[]')
        for c in self._columns[table]:
            if c.lower() == name.lower():
                return c
        raise ToolError(f"no such column {name!r} in {table}. Columns: {', '.join(self._columns[table])}")

    def _query(self, sql: str, params=()) -> tuple[list[str], list[tuple]]:
        res = execute_sql(self.db, sql, timeout=self.timeout, max_rows=self.row_cap * 10, params=params)
        if not res.ok:
            raise ToolError(res.error)
        return res.columns, res.rows

    # -- tools ---------------------------------------------------------------------------------
    def list_tables(self) -> str:
        return "\n".join(self._tables)

    def describe_table(self, name: str) -> str:
        t = self._table(name)
        conn = connect_ro(self.db)
        try:
            cols = conn.execute(f"PRAGMA table_info({_q(t)})").fetchall()
            fks = conn.execute(f"PRAGMA foreign_key_list({_q(t)})").fetchall()
            ddl = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
                               (t,)).fetchone()[0]
        finally:
            conn.close()
        lines = [f"Table {t}:"]
        for _, cname, ctype, notnull, _default, pk in cols:
            flags = [f for f, on in (("PRIMARY KEY", pk), ("NOT NULL", notnull)) if on]
            lines.append(f"  {cname} {ctype or ''} {' '.join(flags)}".rstrip())
        for fk in fks:  # (id, seq, table, from, to, ...)
            lines.append(f"  FOREIGN KEY ({fk[3]}) REFERENCES {fk[2]}({fk[4] or '?'})")
        # BIRD's DDL contains inline comments describing columns; keep them when present.
        if ddl and "--" in ddl:
            lines.append("Original definition:\n" + ddl)
        return "\n".join(lines)

    def sample_rows(self, table: str, n: int = 3) -> str:
        t = self._table(table)
        n = max(1, min(int(n or 3), self.row_cap))
        cols, rows = self._query(f"SELECT * FROM {_q(t)} LIMIT {n}")
        return format_table(cols, rows)

    def distinct_values(self, table: str, column: str, contains: str | None = None) -> str:
        t = self._table(table)
        c = self._column(t, column)
        where, params = "", ()
        if contains:
            where, params = f" WHERE CAST({_q(c)} AS TEXT) LIKE ?", (f"%{contains}%",)
        _, total = self._query(f"SELECT COUNT(DISTINCT {_q(c)}) FROM {_q(t)}{where}", params)
        _, rows = self._query(
            f"SELECT {_q(c)}, COUNT(*) AS n FROM {_q(t)}{where} GROUP BY {_q(c)} "
            f"ORDER BY n DESC LIMIT {self.distinct_cap}", params)
        n_total = total[0][0]
        head = f"{n_total} distinct values in {t}.{c}" + (f" containing {contains!r}" if contains else "")
        if n_total > self.distinct_cap:
            head += f" (showing the {self.distinct_cap} most frequent)"
        return head + ":\n" + "\n".join(f"{_cell(v)!s}  ({n} rows)" for v, n in rows)

    def run_query(self, sql: str) -> str:
        res = execute_sql(self.db, sql, timeout=self.timeout, max_rows=self.row_cap)
        if not res.ok:
            return f"ERROR: {res.error}"
        note = f"(only the first {self.row_cap} rows are shown)" if res.truncated else f"({len(res.rows)} rows)"
        return format_table(res.columns, res.rows, note)

    def submit_sql(self, sql: str) -> str:
        return "Submitted."

    def call(self, name: str, args: dict) -> str:
        """Dispatch a tool call; bad calls return an error string instead of raising."""
        fn = TOOL_IMPLS.get(name)
        if fn is None:
            raise ToolError(f"unknown tool {name!r}. Available: {', '.join(TOOL_IMPLS)}")
        try:
            return fn(self, **args)
        except TypeError as e:
            raise ToolError(f"bad arguments for {name}: {e}") from e


TOOL_IMPLS = {
    "list_tables": SQLiteTools.list_tables,
    "describe_table": SQLiteTools.describe_table,
    "sample_rows": SQLiteTools.sample_rows,
    "distinct_values": SQLiteTools.distinct_values,
    "run_query": SQLiteTools.run_query,
    "submit_sql": SQLiteTools.submit_sql,
}


def _fn(name, description, props=None, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props or {}, "required": list(required)}}}


TOOL_SPECS = [
    _fn("list_tables", "List the names of all tables in the database."),
    _fn("describe_table", "Show the columns, types, primary key and foreign keys of a table.",
        {"name": {"type": "string", "description": "Table name"}}, ["name"]),
    _fn("sample_rows", f"Show the first n rows of a table (at most {config.ROW_CAP}).",
        {"table": {"type": "string"}, "n": {"type": "integer", "description": "Number of rows, default 3"}},
        ["table"]),
    _fn("distinct_values",
        f"List the distinct values of a column with their frequencies (at most {config.DISTINCT_CAP}). "
        "Use it to find how a value is spelled in the data. Optionally keep only values containing "
        "a substring (case-insensitive).",
        {"table": {"type": "string"}, "column": {"type": "string"},
         "contains": {"type": "string", "description": "Optional substring filter"}},
        ["table", "column"]),
    _fn("run_query",
        f"Execute a read-only SQLite query and see the first {config.ROW_CAP} rows or the error.",
        {"sql": {"type": "string"}}, ["sql"]),
    _fn("submit_sql", "Submit the final SQL query that answers the question. This ends the task.",
        {"sql": {"type": "string"}}, ["sql"]),
]
TOOL_NAMES = [t["function"]["name"] for t in TOOL_SPECS]
