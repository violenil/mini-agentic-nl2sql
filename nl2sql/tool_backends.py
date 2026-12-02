"""How the agent executes tool calls.

* LocalToolBackend - calls tools.SQLiteTools in-process (fast; used for tests and as fallback).
* MCPToolBackend   - spawns nl2sql.mcp_server over stdio and calls tools through the MCP
                     protocol. Same implementations, so results are identical; the MCP path
                     shows the setup works with a standard tool protocol.

Both expose .call(name, args) -> str and raise tools.ToolError for invalid calls.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import sys
import threading
from pathlib import Path

from .tools import TOOL_NAMES, SQLiteTools, ToolError


class LocalToolBackend:
    def __init__(self, db: str | Path):
        self.tools = SQLiteTools(db)

    def call(self, name: str, args: dict) -> str:
        return self.tools.call(name, args)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class MCPToolBackend:
    """Synchronous wrapper around an MCP stdio client running on a private event loop.

    The whole client session lives inside one long-running task (anyio requires the context
    managers to be entered and exited in the same task); calls are passed in through a queue.
    """

    def __init__(self, db: str | Path, startup_timeout: float = 30):
        self.db = str(db)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._ready: concurrent.futures.Future = concurrent.futures.Future()
        self._queue: asyncio.Queue | None = None
        self._main = asyncio.run_coroutine_threadsafe(self._serve(), self._loop)
        try:
            self.server_tools = self._ready.result(timeout=startup_timeout)
        except Exception:
            self.close()
            raise
        missing = set(TOOL_NAMES) - set(self.server_tools)
        if missing:
            raise RuntimeError(f"MCP server lacks tools: {missing}")

    async def _serve(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(command=sys.executable,
                                       args=["-m", "nl2sql.mcp_server", "--db", self.db],
                                       cwd=str(Path(__file__).resolve().parent.parent))
        try:
            async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                self._queue = asyncio.Queue()
                self._ready.set_result([t.name for t in listed.tools])
                while True:
                    item = await self._queue.get()
                    if item is None:
                        break
                    name, args, fut = item
                    try:
                        res = await session.call_tool(name, args)
                        text = "\n".join(getattr(c, "text", "") for c in res.content)
                        fut.set_result((bool(res.isError), text))
                    except Exception as e:  # transport problems
                        fut.set_exception(e)
        except Exception as e:
            if not self._ready.done():
                self._ready.set_exception(e)
            raise

    def call(self, name: str, args: dict, timeout: float = 120) -> str:
        if name not in TOOL_NAMES:
            raise ToolError(f"unknown tool {name!r}. Available: {', '.join(TOOL_NAMES)}")
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._loop.call_soon_threadsafe(self._queue.put_nowait, (name, args, fut))
        is_error, text = fut.result(timeout=timeout)
        if is_error:  # FastMCP reports argument-validation failures this way
            raise ToolError(text.strip() or f"tool {name} failed")
        if text.startswith("TOOL_ERROR: "):  # invalid call (bad table/column name, ...)
            raise ToolError(text[len("TOOL_ERROR: "):])
        return text

    def close(self):
        if self._queue is not None:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, None)
            try:
                self._main.result(timeout=10)
            except Exception:
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_backend(kind: str, db: str | Path):
    if kind == "local":
        return LocalToolBackend(db)
    if kind == "mcp":
        return MCPToolBackend(db)
    raise ValueError(kind)
