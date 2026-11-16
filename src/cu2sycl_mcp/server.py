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
        "cu2sycl translates CUDA C++ to SYCL 2020. To port a CUDA project, call translate_project "
        "FIRST on the whole CUDA source directory, then review and fix the generated SYCL output; "
        "do not port by hand before translating. It is faster than a manual port and gets "
        "cross-file details right (implicit thread-index and shared-memory parameters, launches). "
        "Use translate_cuda only for a single snippet with no other files. Use explain_diagnostic for "
        "each warning or error code, check_compile for a syntax check, and list_supported_features "
        f"for what cannot be translated. Full workflow: {GUIDE_URI}. " + core.RUNTIME_NOTE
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
    """Translate one self-contained CUDA source string to SYCL 2020.

    For a project or any code spread over several files, call translate_project instead
    (and call it first, before porting anything by hand): this tool cannot see kernels,
    device functions or headers in other files. Returns sycl_source, diagnostics (level,
    code, line, message), runtime_include_dir (pass with -I) and runtime_note. Keep the
    cu2sycl runtime header: its default queue is an in-order sycl::queue on
    sycl::default_selector_v, matching CUDA default-stream semantics.
    """
    return core.translate_cuda(source, filename, warp, index_type, shared, plain_launch, no_unroll)


TRANSLATE_PROJECT_DESCRIPTION = (
    "Default first step for porting any CUDA project or any CUDA code that spans more than one "
    "file: translate the whole source tree to SYCL 2020 in one call, then review and fix the "
    "output instead of porting by hand. Cross-file analysis threads threadIdx, __shared__ and "
    "__constant__ state through helpers defined in other files and headers, which a file-by-file "
    "or manual port gets wrong.\n\n"
    "Writes to out_dir: .cu -> .cpp and .cuh -> .hpp (other headers keep their names), with the "
    "directory layout kept, plus include/cu2sycl/runtime.hpp. path and out_dir must lie inside "
    "the allowed directories (CU2SYCL_MCP_ROOTS, default: the server's working directory) and "
    "must not overlap.\n\n"
    "Returns: files (per file: input, output, lines, error/warning/note counts), diagnostics "
    "(level, code, file, line, message; inline '// cu2sycl:' comments mark the same lines), "
    "counts, runtime_include_dir and compile_hint (the -I flag to compile with), runtime_note "
    "and next_steps.\n\n" + core.RUNTIME_NOTE
)


@mcp.tool(description=TRANSLATE_PROJECT_DESCRIPTION,
          annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True,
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
    """Translate a CUDA source tree and write it to out_dir (see TRANSLATE_PROJECT_DESCRIPTION)."""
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
    return (f"Port the CUDA project in '{path}' to SYCL 2020, writing the output to '{out_dir}'. "
            f"Start by calling translate_project(path='{path}', out_dir='{out_dir}'), then review and "
            "fix its output; keep the cu2sycl runtime header and its queue. "
            f"Follow this guide:\n\n{guide_text()}\n"
            "Report the translated files, every warning or error with its explanation and suggested "
            "fix, and the result of check_compile if a compiler is available.")


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
