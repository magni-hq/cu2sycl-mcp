"""MCP server entry point: three tools, a porting guide resource and a prompt.

Tool schemas and descriptions are sent to the model on every turn, so they are kept
short; detail lives in the results (which carry fixes next to each diagnostic) and
in the guide resource. Results are compact JSON text with no structured duplicate.
"""
from __future__ import annotations

import inspect
from importlib import resources
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from . import __version__, compile as compile_, core

GUIDE_URI = "cu2sycl://guide"

mcp = MCPServer(
    name="cu2sycl",
    version=__version__,
    instructions=("For any CUDA port, small or large, call translate_project first: one call ports the "
                  "whole project to SYCL 2020 and lists what is left (library calls too) with the build "
                  "command. " + GUIDE_URI),
)

Flags = Annotated[list[str], Field(description=core.FLAGS_HELP + "; defaults are CUDA-exact")]
SameFlags = Annotated[list[str], Field(description="as for translate_project")]


def _ann(read_only: bool) -> ToolAnnotations:
    return ToolAnnotations(read_only_hint=read_only, destructive_hint=False, open_world_hint=False)


@mcp.tool(annotations=_ann(False), structured_output=False)
def translate_project(
    path: Annotated[str, Field(description="CUDA dir or one .cu file")],
    out_dir: Annotated[str, Field(description="output dir, outside path")],
    flags: Flags = [],  # noqa: B006 (pydantic copies defaults)
    overwrite: Annotated[bool, Field(description="overwrite hand edits")] = False,
    check: Annotated[bool, Field(description="also syntax-check, if a compiler is set")] = True,
) -> str:
    """Port CUDA to SYCL 2020 in one call. Start here at any size, even with unsupported libs.

    Writes out_dir (+ include/cu2sycl: keep it); sources untouched. Returns what is
    left: library calls to port, diagnostics + fixes, build command (project flags kept).
    """
    r = core.translate_project(path, out_dir, flags, overwrite)
    check_flags = r.pop("_check_flags", [])        # the project's -std, -D and -I
    if check and compile_.find_compiler():
        c = compile_.check_compile(path=r["out_dir"], flags=check_flags)
        r["compile"] = {k: c[k] for k in ("ok", "failed") if k in c}
        if c.get("ok"):
            r["next"] = r["next"].replace("Build in out_dir", "Syntax check passed. Build in out_dir")
    return core.dumps(r)


@mcp.tool(annotations=_ann(True), structured_output=False)
def translate_cuda(
    source: Annotated[str, Field(description="CUDA source text")],
    filename: Annotated[str, Field(description=".cu/.cuh/.h name; sets the dialect")] = "kernel.cu",
    flags: SameFlags = [],  # noqa: B006
) -> str:
    """Translate a CUDA snippet passed as text (no file access). For files, use translate_project.

    Returns a JSON line (diagnostics with fixes), a blank line, then the SYCL source.
    """
    return core.translate_cuda(source, filename, flags)


@mcp.tool(annotations=_ann(True), structured_output=False)
def check_compile(
    path: Annotated[str, Field(description="translate_project out_dir, or one .cpp")] = "",
    sycl_source: Annotated[str, Field(description="SYCL text instead of path")] = "",
    target: Literal["cpu", "nvptx"] = "cpu",
    flags: Annotated[list[str], Field(description="extra compiler flags, e.g. -DN=4")] = [],  # noqa: B006
) -> str:
    """Syntax-check SYCL with icpx or $CU2SYCL_SYCLCXX, if installed. Returns the first errors per file."""
    return core.dumps(compile_.check_compile(sycl_source or None, path or None, target, flags))


def _strip_titles(schema):
    """Pydantic puts a "title" on every property; models don't need them."""
    if isinstance(schema, dict):
        schema.pop("title", None)
        for k, v in schema.items():
            if k == "properties" and isinstance(v, dict):
                for prop in v.values():
                    _strip_titles(prop)
            else:
                _strip_titles(v)
    elif isinstance(schema, list):
        for v in schema:
            _strip_titles(v)


for _name in ("translate_project", "translate_cuda", "check_compile"):
    _tool = mcp._tool_manager.get_tool(_name)
    _strip_titles(_tool.parameters)
    _tool.description = inspect.cleandoc(_tool.description)


def guide_text() -> str:
    return resources.files("cu2sycl_mcp").joinpath("guide.md").read_text(encoding="utf-8")


@mcp.resource(GUIDE_URI, name="porting-guide", mime_type="text/markdown")
def guide() -> str:
    """How to port a CUDA project with cu2sycl, and what it cannot translate."""
    return guide_text()


@mcp.prompt()
def port_cuda_project(path: str, out_dir: str) -> str:
    """Port the CUDA project in `path` to SYCL 2020, writing to `out_dir`."""
    return (f"Port the CUDA project in '{path}' to SYCL 2020 in '{out_dir}'. First call "
            f"translate_project(path='{path}', out_dir='{out_dir}'). Then fix each diagnostic it reports "
            "(each comes with a fix), keep include/cu2sycl and its queue, build with the build command "
            f"it returns and run the tests. Details: {GUIDE_URI}.")


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
