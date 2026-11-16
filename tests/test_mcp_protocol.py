"""Talk to the server over MCP: in-process, and as a stdio subprocess."""
from __future__ import annotations

import asyncio
import shutil
import sys

import pytest
from mcp import Client, StdioServerParameters

from cu2sycl_mcp import server

TOOLS = {"translate_cuda", "translate_project", "explain_diagnostic", "check_compile",
         "list_supported_features"}


async def _exercise(client: Client) -> None:
    tools = await client.list_tools()
    assert {t.name for t in tools.tools} == TOOLS
    schema = next(t for t in tools.tools if t.name == "translate_cuda").input_schema
    assert schema["required"] == ["source"]
    assert set(schema["properties"]["warp"]["enum"]) == {"faithful", "fast"}

    # workflow guidance: translate_project first, keep the runtime and its queue
    desc = {t.name: t.description for t in tools.tools}
    tp = desc["translate_project"]
    assert tp.startswith("Default first step for porting any CUDA project")
    assert "more than one file" in tp and "Returns:" in tp
    for s in ("sycl::default_selector_v", "in_order", "default stream", "Keep"):
        assert s in tp and s in client.instructions, s
    assert "translate_project" in desc["translate_cuda"]
    assert "call translate_project FIRST" in client.instructions

    r = await client.call_tool("translate_cuda", {"source": "__global__ void k(int* a) { a[threadIdx.x] = 1; }\n"})
    assert not r.is_error
    assert "sycl::nd_item" in r.structured_content["sycl_source"]

    r = await client.call_tool("explain_diagnostic", {"code": "UNKNOWN-KERNEL"})
    assert r.structured_content["known"]

    r = await client.call_tool("translate_project", {"path": "/definitely/not/allowed", "out_dir": "/x"})
    assert r.is_error and "outside the allowed" in r.content[0].text

    res = await client.list_resources()
    assert [str(x.uri) for x in res.resources] == [server.GUIDE_URI]
    text = (await client.read_resource(server.GUIDE_URI)).contents[0].text
    assert "cu2sycl" in text

    prompts = await client.list_prompts()
    assert [p.name for p in prompts.prompts] == ["port_cuda_project"]


def test_in_process():
    async def run():
        async with Client(server.mcp) as client:
            await _exercise(client)
    asyncio.run(run())


def test_stdio_subprocess(tmp_path):
    exe = shutil.which("cu2sycl-mcp")
    cmd, args = (exe, []) if exe else (sys.executable, ["-m", "cu2sycl_mcp.server"])
    params = StdioServerParameters(command=cmd, args=args, cwd=str(tmp_path))

    async def run():
        async with Client(params, read_timeout_seconds=60) as client:
            await _exercise(client)
    asyncio.run(run())
