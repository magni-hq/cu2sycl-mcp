"""MCP server entry point: registers the cu2sycl tools, guide resource and prompt."""
from __future__ import annotations

from importlib import resources
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from . import __version__, catalog, compile as compile_, core

GUIDE_URI = "cu2sycl://guide"

mcp = MCPServer(
    name="cu2sycl",
    version=__version__,
    instructions=(
        "Translate CUDA C++ to SYCL 2020 with cu2sycl. Use translate_cuda for a single source string "
        "and translate_project for a directory (cross-file analysis; preferred for real projects). "
        "explain_diagnostic explains diagnostic codes; list_supported_features lists what cannot be "
        f"translated. Read {GUIDE_URI} for the porting workflow."
    ),
)

Warp = Annotated[core.WarpMode, Field(description="faithful: CUDA-exact shuffle semantics; fast: raw SYCL sub-group ops")]
Index = Annotated[core.IndexType, Field(description="faithful: 32-bit unsigned thread indices like CUDA; native: size_t")]
Shared = Annotated[core.SharedMode, Field(description="group-local: group_local_memory (DPC++); accessor: portable local_accessor")]
Plain = Annotated[bool, Field(description="emit q.parallel_for/q.memcpy instead of event-free cu2sycl::launch wrappers")]
NoUnroll = Annotated[bool, Field(description="do not add '#pragma unroll' to constant loops over per-thread arrays")]

RO = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)


@mcp.tool(annotations=RO)
def translate_cuda(
    source: Annotated[str, Field(description="CUDA source text")],
    filename: Annotated[str, Field(description="file name; .cu/.cuh/.h decides the dialect and labels diagnostics")] = "kernel.cu",
    warp: Warp = "faithful",
    index_type: Index = "faithful",
    shared: Shared = "group-local",
    plain_launch: Plain = False,
    no_unroll: NoUnroll = False,
) -> dict[str, Any]:
    """Translate one CUDA source to SYCL 2020.

    Returns the SYCL text, diagnostics (level, code, line, message) and the runtime
    include directory to pass with -I. Kernels or device functions defined in other
    files are not visible here; use translate_project for multi-file code.
    """
    return core.translate_cuda(source, filename, warp, index_type, shared, plain_launch, no_unroll)


@mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True,
                                      open_world_hint=False))
def translate_project(
    path: Annotated[str, Field(description="directory with the CUDA sources (.cu .cuh and C++ headers/sources)")],
    out_dir: Annotated[str, Field(description="directory to write the SYCL output to; must not overlap `path`")],
    warp: Warp = "faithful",
    index_type: Index = "faithful",
    shared: Shared = "group-local",
    plain_launch: Plain = False,
    no_unroll: NoUnroll = False,
    include_runtime: Annotated[bool, Field(description="also write include/cu2sycl/*.hpp to out_dir")] = True,
    include_notes: Annotated[bool, Field(description="also list note-level diagnostics")] = False,
) -> dict[str, Any]:
    """Translate a CUDA source tree with cross-file analysis and write it to out_dir.

    .cu becomes .cpp and .cuh becomes .hpp, with the directory layout kept. Both paths
    must lie inside the allowed directories (CU2SYCL_MCP_ROOTS, default: the server's
    working directory). Returns a per-file summary and the diagnostics.
    """
    return core.translate_project(path, out_dir, warp, index_type, shared, plain_launch, no_unroll,
                                  include_runtime, include_notes)


@mcp.tool(annotations=RO)
def explain_diagnostic(
    code: Annotated[str, Field(description="diagnostic code such as PARTIAL-MASK or UNKNOWN-KERNEL")],
) -> dict[str, Any]:
    """Explain a cu2sycl diagnostic code and how to fix the CUDA source or the SYCL output."""
    return catalog.explain(code)


@mcp.tool(annotations=ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                                      open_world_hint=False))
def check_compile(
    sycl_source: Annotated[str | None, Field(description="SYCL source text to check (e.g. from translate_cuda)")] = None,
    out_dir: Annotated[str | None, Field(description="output directory of translate_project; every .cpp is checked")] = None,
    target: Annotated[Literal["cpu", "nvptx"], Field(description="cpu (SPIR-V, CPU/Intel GPU) or nvptx (NVIDIA via DPC++)")] = "cpu",
    timeout: Annotated[int, Field(description="per-file timeout in seconds", ge=1, le=3600)] = 300,
) -> dict[str, Any]:
    """Syntax-check SYCL output with a local SYCL compiler (icpx on PATH, or CU2SYCL_SYCLCXX).

    Pass exactly one of sycl_source or out_dir. If no compiler is installed the result
    has available=false; that is not an error in the code.
    """
    return compile_.check_compile(sycl_source, out_dir, target, timeout)


@mcp.tool(annotations=RO)
def list_supported_features() -> dict[str, Any]:
    """List the CUDA constructs cu2sycl translates, approximates and does not support, and its options."""
    return catalog.FEATURES


def guide_text() -> str:
    return resources.files("cu2sycl_mcp").joinpath("guide.md").read_text(encoding="utf-8")


@mcp.resource(GUIDE_URI, name="porting-guide", title="Porting a CUDA project with cu2sycl",
              mime_type="text/markdown")
def guide() -> str:
    """Step-by-step guide to porting a CUDA project to SYCL with cu2sycl."""
    return guide_text()


@mcp.prompt(title="Port a CUDA project to SYCL")
def port_cuda_project(path: str, out_dir: str) -> str:
    """Port the CUDA project in `path` to SYCL 2020, writing to `out_dir`."""
    return (f"Port the CUDA project in '{path}' to SYCL 2020 with the cu2sycl tools, writing the "
            f"output to '{out_dir}'. Follow this guide:\n\n{guide_text()}\n"
            "Report the translated files, every warning or error with its explanation and suggested "
            "fix, and the result of check_compile if a compiler is available.")


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
