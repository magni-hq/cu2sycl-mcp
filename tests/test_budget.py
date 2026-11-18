"""Pin the context cost an agent pays for this server.

Tool schemas and server instructions are in the model's context on every turn; the
guide, prompt and results are paid each time they are read. Sizes are in
"tokens" approximated as characters / 4 (close to o200k for this English/JSON mix,
and needs no tokenizer download). Raising a budget should be a deliberate choice.
"""
from __future__ import annotations

import asyncio
import json

from mcp import Client

from cu2sycl_mcp import core, server

from .test_tools import LIBS, SAXPY, WARP, make_project


def tokens(s: str) -> float:
    return len(s) / 4


def _listing() -> tuple[list[dict], str]:
    async def run():
        async with Client(server.mcp) as c:
            tools = (await c.list_tools()).tools
            return [t.model_dump(by_alias=True, exclude_none=True, mode="json") for t in tools], c.instructions
    return asyncio.run(run())


def test_every_turn_budget():
    tools, instructions = _listing()
    per = {t["name"]: tokens(json.dumps(t)) for t in tools}
    assert max(per.values()) <= 260, per
    assert sum(per.values()) <= 620, per          # o200k: 2,039 before the token pass, 633 after
    assert tokens(instructions) <= 50


def test_guide_and_prompt_budget():
    assert tokens(server.guide()) <= 580
    assert tokens(server.port_cuda_project("src/project", "out/project")) <= 90


def test_result_budgets(tmp_path, monkeypatch):
    monkeypatch.setenv(core.ROOTS_ENV, str(tmp_path))
    r = server.translate_project(str(make_project(tmp_path)), str(tmp_path / "out"))
    assert tokens(r) <= 300 + tokens(str(tmp_path)) * 2, r       # paths scale with where you are
    # translate_cuda: the SYCL text itself plus a small header
    for src in (SAXPY, WARP, LIBS):
        out = server.translate_cuda(src)
        head, _, body = out.partition("\n\n")
        hand_port = len(json.loads(head).get("hand_port", {}))   # ~35 tokens per library
        assert tokens(head) <= 60 + 140 * head.count('"fix"') + 8 * head.count(".cpp:") + 35 * hand_port, head
        assert body and len(out) < len(body) + len(head) + 3


def test_no_boilerplate_on_clean_results(tmp_path, monkeypatch):
    monkeypatch.setenv(core.ROOTS_ENV, str(tmp_path))
    head = server.translate_cuda(SAXPY).partition("\n\n")[0]
    assert set(json.loads(head)) == {"output", "include"}


def test_large_project_result_budget(tmp_path, monkeypatch):
    """60 files, each with library calls: one hand_port entry, not growing with the file count."""
    monkeypatch.setenv(core.ROOTS_ENV, str(tmp_path))
    src = tmp_path / "big"
    src.mkdir()
    for i in range(60):
        (src / f"op{i:02d}.cu").write_text(
            "#include <cusparse.h>\n"
            f"__global__ void k{i}(float* a) {{ a[threadIdx.x] += 1; }}\n"
            f"void run{i}(float* d) {{ cusparseHandle_t h; cusparseCreate(&h); k{i}<<<1, 32>>>(d); }}\n")
    (src / "main.cu").write_text("int main() { return 0; }\n")
    text = server.translate_project(str(src), str(tmp_path / "out"))
    r = json.loads(text)
    build = tokens(json.dumps(r["build"]))                       # one name per compile unit
    assert tokens(text) - build <= 350 + tokens(str(tmp_path)) * 2, text
