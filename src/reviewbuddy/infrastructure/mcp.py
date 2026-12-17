"""Connect operator-configured MCP servers to the review agent."""

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from hashlib import sha256
from os import getenv
from string import Template
from typing import Any

from httpx2 import AsyncClient, Timeout
from langchain_core.tools import StructuredTool
from mcp import Client, StdioServerParameters, Tool
from mcp.client import Transport
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import EmbeddedResource, TextContent, TextResourceContents
from pydantic import SecretStr

from ..application.ports import ReviewFailure
from ..config import McpServerConfig, McpStdioServerConfig

logger = logging.getLogger(__name__)


def _resolve_environment(settings: Mapping[str, SecretStr]) -> dict[str, str]:
    values = {}
    for key, setting in settings.items():
        template = Template(setting.get_secret_value())
        if not template.is_valid():
            raise ReviewFailure("an environment template is invalid")
        variables = {}
        for name in template.get_identifiers():
            value = getenv(name)
            if not value:
                raise ReviewFailure(f"environment variable {name} is missing or empty")
            variables[name] = value
        values[key] = template.substitute(variables)
    return values


async def _connect(stack: AsyncExitStack, config: McpServerConfig) -> Client:
    timeout = config.timeout_seconds
    transport: Transport | StdioServerParameters
    if isinstance(config, McpStdioServerConfig):
        transport = StdioServerParameters(
            command=config.command,
            args=list(config.args),
            env=_resolve_environment(config.env),
        )
    else:
        headers = _resolve_environment(config.headers)
        if config.transport == "sse":
            transport = sse_client(config.url, headers=headers, timeout=timeout)
        else:
            http_client = await stack.enter_async_context(
                AsyncClient(headers=headers, timeout=Timeout(timeout, read=300))
            )
            transport = streamable_http_client(config.url, http_client=http_client)
    return await stack.enter_async_context(
        Client(transport, read_timeout_seconds=timeout)
    )


async def _discover(
    client: Client, include_tools: tuple[str, ...] | None
) -> list[Tool]:
    page = await client.list_tools()
    tools = list(page.tools)
    while page.next_cursor is not None:
        page = await client.list_tools(cursor=page.next_cursor)
        tools.extend(page.tools)
    if include_tools is None:
        return tools
    allowed = set(include_tools)
    if allowed.difference(tool.name for tool in tools):
        raise ReviewFailure("one or more tools in include_tools were not advertised")
    return [tool for tool in tools if tool.name in allowed]


def _agent_tool(
    server: str, client: Client, tool: Tool, timeout: float
) -> StructuredTool:
    loop = asyncio.get_running_loop()
    name = f"mcp_{server}_{tool.name}"
    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
    if name != safe_name or len(name) > 64:
        suffix = sha256(name.encode()).hexdigest()[:12]
        safe_name = f"{safe_name[:51]}_{suffix}"

    async def invoke(arguments: dict[str, Any]) -> str:
        try:
            async with asyncio.timeout(timeout):
                result = await client.call_tool(tool.name, arguments)
        except Exception as error:
            logger.warning(
                "MCP server %s tool request failed (%s)", server, type(error).__name__
            )
            return "The MCP tool request failed or timed out."

        text = []
        for item in result.content:
            if isinstance(item, TextContent):
                text.append(item.text)
            elif isinstance(item, EmbeddedResource) and isinstance(
                item.resource, TextResourceContents
            ):
                text.append(item.resource.text)
        if not text and result.structured_content is not None:
            text.append(json.dumps(result.structured_content, ensure_ascii=False))
        content = "\n".join(text)
        if result.is_error:
            return f"The MCP tool reported an error. {content}".rstrip()
        return content or "The MCP tool returned no text or structured data."

    def call(**arguments: Any) -> str:
        # LangGraph runs synchronous models in a worker thread while MCP stays on this loop.
        return asyncio.run_coroutine_threadsafe(invoke(arguments), loop).result()

    async def acall(**arguments: Any) -> str:
        return await invoke(arguments)

    return StructuredTool.from_function(
        func=call,
        coroutine=acall,
        name=safe_name,
        description=tool.description
        or f"Call MCP tool {tool.name} on server {server}.",
        args_schema=tool.input_schema,
    )


@asynccontextmanager
async def open_mcp_tools(
    servers: Mapping[str, McpServerConfig],
) -> AsyncIterator[tuple[StructuredTool, ...]]:
    """Keep every server connected for one agent run and close them in reverse order."""
    stack = AsyncExitStack()
    tools = {}
    try:
        for name, config in servers.items():
            try:
                async with asyncio.timeout(config.timeout_seconds):
                    client = await _connect(stack, config)
                    discovered = await _discover(client, config.include_tools)
                for tool in discovered:
                    function = _agent_tool(name, client, tool, config.timeout_seconds)
                    if function.name in tools:
                        raise ReviewFailure("a tool name was advertised more than once")
                    tools[function.name] = function
            except ReviewFailure as error:
                raise ReviewFailure(f"MCP server {name}: {error}.") from None
            except Exception as error:
                logger.warning(
                    "MCP server %s setup failed (%s)", name, type(error).__name__
                )
                raise ReviewFailure(
                    f"MCP server {name} could not connect or discover tools."
                ) from None
        yield tuple(tools.values())
    finally:
        # Close normally so transport task groups do not wrap an agent exception.
        try:
            await stack.aclose()
        except Exception as error:
            logger.warning(
                "Could not close the MCP connections (%s)", type(error).__name__
            )
