"""MCP server exposing the six read-only SQLite tools (FastMCP, stdio transport).

    python -m nl2sql.mcp_server --db data/raw/.../financial/financial.sqlite

It can also be plugged into any MCP client (e.g. Claude Desktop, MCP Inspector) for manual
exploration. The agent loop talks to it through tool_backends.MCPToolBackend.
"""
from __future__ import annotations

import argparse

from mcp.server.fastmcp import FastMCP

from .tools import SQLiteTools, ToolError


def build_server(db: str) -> FastMCP:
    tools = SQLiteTools(db)
    mcp = FastMCP("bird-sqlite")

    def guard(fn, *a, **kw) -> str:
        try:
            return fn(*a, **kw)
        except ToolError as e:
            return f"TOOL_ERROR: {e}"

    @mcp.tool()
    def list_tables() -> str:
        """List the names of all tables in the database."""
        return guard(tools.list_tables)

    @mcp.tool()
    def describe_table(name: str) -> str:
        """Show the columns, types, primary key and foreign keys of a table."""
        return guard(tools.describe_table, name)

    @mcp.tool()
    def sample_rows(table: str, n: int = 3) -> str:
        """Show the first n rows of a table."""
        return guard(tools.sample_rows, table, n)

    @mcp.tool()
    def distinct_values(table: str, column: str, contains: str | None = None) -> str:
        """List distinct values of a column with frequencies, optionally filtered by substring."""
        return guard(tools.distinct_values, table, column, contains)

    @mcp.tool()
    def run_query(sql: str) -> str:
        """Execute a read-only SQLite query and return the first rows or the error."""
        return guard(tools.run_query, sql)

    @mcp.tool()
    def submit_sql(sql: str) -> str:
        """Submit the final SQL query. The client ends the episode on this call."""
        return tools.submit_sql(sql)

    return mcp


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    build_server(ap.parse_args().db).run(transport="stdio")
