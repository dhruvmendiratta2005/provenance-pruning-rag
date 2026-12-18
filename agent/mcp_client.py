"""One MCP client session connected to all three servers at once (US1.1).

    async with MultiServerClient() as client:
        tools = await client.list_tools()
        result = await client.call("sql", "search_facts", {"query": "Christopher Nolan", "k": 3})
"""
from __future__ import annotations

import json
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from provenance.ids import SERVERS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVER_MODULES = {
    "docs": "mcp_servers.docs_server",
    "sql": "mcp_servers.sql_server",
    "web": "mcp_servers.web_server",
}
SEARCH_TOOL = {"docs": "search_documents", "sql": "search_facts", "web": "web_search"}


class ToolError(RuntimeError):
    pass


class MultiServerClient:
    def __init__(self, servers=SERVERS, env: dict | None = None):
        self.servers = list(servers)
        self.env = {**os.environ, **(env or {})}
        self.sessions: dict[str, ClientSession] = {}

    async def __aenter__(self) -> "MultiServerClient":
        self._stack = AsyncExitStack()
        try:
            for name in self.servers:
                params = StdioServerParameters(command=sys.executable, args=["-m", SERVER_MODULES[name]],
                                               cwd=str(PROJECT_ROOT), env=self.env)
                read, write = await self._stack.enter_async_context(stdio_client(params))
                session = await self._stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                self.sessions[name] = session
        except BaseException:
            await self._stack.aclose()
            raise
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    async def list_tools(self) -> dict[str, list[str]]:
        return {n: [t.name for t in (await s.list_tools()).tools] for n, s in self.sessions.items()}

    async def call(self, server: str, tool: str, args: dict) -> dict:
        res = await self.sessions[server].call_tool(tool, args)
        if getattr(res, "is_error", False):
            raise ToolError(f"{server}.{tool} failed: {res.content[0].text if res.content else ''}")
        structured = getattr(res, "structured_content", None)
        if structured:
            return structured
        return json.loads(res.content[0].text)

    async def search_all(self, query: str, k: int = 5) -> dict[str, dict]:
        """Run each server's main search tool with the same query."""
        return {n: await self.call(n, SEARCH_TOOL[n], {"query": query, "k": k}) for n in self.sessions}
