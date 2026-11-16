"""Talk to the server over MCP: in-process, and as a stdio subprocess."""
from __future__ import annotations

import asyncio
import json
import shutil
import sys

from mcp import Client, StdioServerParameters

from cu2sycl_mcp import server

TOOLS = {"translate_project", "translate_cuda", "check_compile"}


async def _exercise(client: Client) -> None:
    tools = await client.list_tools()
    assert {t.name for t in tools.tools} == TOOLS
    for t in tools.tools:
        assert t.output_schema is None                       # text results, no structured duplicate
        assert '"title"' not in json.dumps(t.input_schema)   # pydantic titles stripped
    schema = next(t for t in tools.tools if t.name == "translate_project").input_schema
    assert schema["required"] == ["path", "out_dir"]
    assert "--warp=fast" in schema["properties"]["flags"]["description"]

    desc = {t.name: t.description for t in tools.tools}
    assert "Use first for any CUDA port" in desc["translate_project"]
    assert "keep it" in desc["translate_project"]
    assert "translate_project" in desc["translate_cuda"]
    assert "call translate_project first" in client.instructions

    r = await client.call_tool("translate_cuda", {"source": "__global__ void k(int* a) { a[threadIdx.x] = 1; }\n"})
    assert not r.is_error and r.structured_content is None and len(r.content) == 1
    head, _, body = r.content[0].text.partition("\n\n")
    assert json.loads(head)["output"] == "kernel.cpp" and "sycl::nd_item" in body

    r = await client.call_tool("translate_project", {"path": "/definitely/not/allowed", "out_dir": "/x"})
    assert r.is_error and "outside the allowed" in r.content[0].text

    r = await client.call_tool("translate_cuda", {"source": "x", "flags": ["--bogus"]})
    assert r.is_error and "unknown flag '--bogus'" in r.content[0].text

    res = await client.list_resources()
    assert [str(x.uri) for x in res.resources] == [server.GUIDE_URI]
    assert "translate_project" in (await client.read_resource(server.GUIDE_URI)).contents[0].text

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
