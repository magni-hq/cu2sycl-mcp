"""Tool implementations. Thin wrappers over cu2sycl; no translation logic lives here.

Every function returns plain JSON-serializable data and raises ``ValueError`` or
``PermissionError`` subclasses of ``ToolError`` for bad input, so the MCP layer
reports their message to the client as a tool error.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path, PurePath
from typing import Literal

import cu2sycl
from cu2sycl import Options, translate_sources
from mcp.server.mcpserver.exceptions import ToolError


class InvalidInput(ToolError, ValueError):
    """Bad arguments; reported to the client as a tool error with this message."""


class PathRefused(ToolError, PermissionError):
    """A path outside the allowlist, or an output that would overlap the input."""

WarpMode = Literal["faithful", "fast"]
IndexType = Literal["faithful", "native"]
SharedMode = Literal["group-local", "accessor"]

# Same file sets as the cu2sycl CLI: CUDA sources are translated, C++ sources and
# headers are analysed and rewritten too (they may contain device code).
CUDA_EXTS = {".cu", ".cuh"}
CXX_EXTS = {".h", ".hpp", ".hh", ".cpp", ".cc", ".cxx", ".inl"}

RUNTIME_DIR = Path(cu2sycl.__file__).resolve().parent / "runtime"
RUNTIME_HEADER = RUNTIME_DIR / "cu2sycl" / "runtime.hpp"

# What the generated code's queue is (checked against cu2sycl/runtime.hpp). Agents
# that could not tell tended to delete the runtime and rewrite the queue setup.
RUNTIME_NOTE = (
    "Keep the cu2sycl runtime headers (include/cu2sycl/*.hpp) and the generated queue code; "
    "they are part of the output, not scaffolding to replace. cu2sycl::default_queue() is a "
    "sycl::queue on the device chosen by sycl::default_selector_v, created with "
    "sycl::property::queue::in_order(), so commands run in submission order like CUDA's "
    "default stream. Each cudaStream_t is another in-order sycl::queue on the same device "
    "and context. Choose the device at run time with ONEAPI_DEVICE_SELECTOR (e.g. "
    "ONEAPI_DEVICE_SELECTOR=opencl:cpu) instead of editing the code."
)

ROOTS_ENV = "CU2SYCL_MCP_ROOTS"
MAX_SOURCE_BYTES = 8 * 1024 * 1024
MAX_PROJECT_FILES = 5000
MAX_PROJECT_BYTES = 128 * 1024 * 1024


def make_options(warp: str = "faithful", index_type: str = "faithful", shared: str = "group-local",
                 plain_launch: bool = False, no_unroll: bool = False) -> Options:
    if warp not in ("faithful", "fast"):
        raise InvalidInput(f"warp must be 'faithful' or 'fast', not {warp!r}")
    if index_type not in ("faithful", "native"):
        raise InvalidInput(f"index_type must be 'faithful' or 'native', not {index_type!r}")
    if shared not in ("group-local", "accessor"):
        raise InvalidInput(f"shared must be 'group-local' or 'accessor', not {shared!r}")
    return Options(index_type=index_type, warp=warp, shared=shared,
                   eventless=not plain_launch, unroll=not no_unroll)


def _diag_dict(d, root: Path | None = None) -> dict:
    file = d.file
    if root is not None and file:
        try:
            file = Path(file).resolve().relative_to(root).as_posix()
        except ValueError:
            pass
    return {"level": d.level, "code": d.code, "file": file, "line": d.line, "message": d.message}


def _counts(diags: list[dict]) -> dict:
    return {lvl: sum(1 for d in diags if d["level"] == lvl) for lvl in ("error", "warning", "note")}


def _needed_headers(text: str) -> list[str]:
    hdrs = []
    for name in ("runtime.hpp", "cucomplex.hpp", "fp8.hpp"):
        if f'"cu2sycl/{name}"' in text or f"<cu2sycl/{name}>" in text:
            hdrs.append(str(RUNTIME_DIR / "cu2sycl" / name))
    return hdrs


# ---------------------------------------------------------------------------
# translate_cuda
# ---------------------------------------------------------------------------

def translate_cuda(source: str, filename: str = "kernel.cu", warp: str = "faithful",
                   index_type: str = "faithful", shared: str = "group-local",
                   plain_launch: bool = False, no_unroll: bool = False) -> dict:
    if len(source.encode("utf-8", errors="surrogateescape")) > MAX_SOURCE_BYTES:
        raise InvalidInput(f"source is larger than {MAX_SOURCE_BYTES} bytes; use translate_project")
    # The name only selects the dialect (.cu vs .cuh vs C++) and labels diagnostics;
    # it is never used to touch the filesystem.
    name = PurePath(filename.replace("\\", "/")).name or "kernel.cu"
    opts = make_options(warp, index_type, shared, plain_launch, no_unroll)
    results, diags = translate_sources({name: source}, opts)
    r = results[0]
    dl = [_diag_dict(d) for d in diags.items]
    return {
        "output_filename": r.out_path.name,
        "sycl_source": r.text,
        "diagnostics": dl,
        "counts": _counts(dl),
        "runtime_include_dir": str(RUNTIME_DIR),
        "runtime_headers": _needed_headers(r.text),
        "compile_hint": f'icpx -fsycl -I "{RUNTIME_DIR}" {r.out_path.name}',
        "runtime_note": RUNTIME_NOTE,
    }


# ---------------------------------------------------------------------------
# path allowlist
# ---------------------------------------------------------------------------

def allowed_roots() -> list[Path]:
    """Directories the server may read from and write to.

    ``CU2SYCL_MCP_ROOTS`` holds an ``os.pathsep``-separated list; without it, the
    server's working directory is the only root.
    """
    raw = os.environ.get(ROOTS_ENV, "")
    parts = [p for p in raw.split(os.pathsep) if p.strip()]
    if not parts:
        parts = [os.getcwd()]
    return [Path(p).expanduser().resolve() for p in parts]


def _within(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


def check_allowed(path: str | os.PathLike, what: str) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = Path.cwd() / p
    p = p.resolve()
    roots = allowed_roots()
    if not any(_within(p, r) for r in roots):
        raise PathRefused(
            f"{what} '{p}' is outside the allowed directories ({', '.join(map(str, roots))}). "
            f"Set {ROOTS_ENV} to permit other locations.")
    return p


# ---------------------------------------------------------------------------
# translate_project
# ---------------------------------------------------------------------------

def translate_project(*args, **kwargs) -> dict:
    try:
        return _translate_project(*args, **kwargs)
    except ToolError:
        raise
    except OSError as e:
        raise ToolError(f"file system error: {e}") from e


def _translate_project(path: str, out_dir: str, warp: str = "faithful", index_type: str = "faithful",
                      shared: str = "group-local", plain_launch: bool = False,
                      no_unroll: bool = False, include_runtime: bool = True,
                      include_notes: bool = False) -> dict:
    src = check_allowed(path, "input path")
    out = check_allowed(out_dir, "output directory")
    if not src.is_dir():
        raise InvalidInput(f"input path '{src}' is not a directory")
    if _within(out, src) or _within(src, out):
        raise PathRefused(
            f"output directory '{out}' overlaps the input directory '{src}'; "
            "choose an output directory outside the input tree so sources are never overwritten")
    if out.exists() and not out.is_dir():
        raise InvalidInput(f"output path '{out}' exists and is not a directory")
    opts = make_options(warp, index_type, shared, plain_launch, no_unroll)

    files = sorted(x for x in src.rglob("*")
                   if x.is_file() and x.suffix.lower() in CUDA_EXTS | CXX_EXTS
                   and not any(part.startswith(".") for part in x.relative_to(src).parts))
    if not files:
        raise InvalidInput(f"no CUDA/C++ sources (.cu .cuh .h .hpp .cpp ...) found under '{src}'")
    if len(files) > MAX_PROJECT_FILES:
        raise InvalidInput(f"{len(files)} files found; the limit is {MAX_PROJECT_FILES}")
    total = sum(f.stat().st_size for f in files)
    if total > MAX_PROJECT_BYTES:
        raise InvalidInput(f"project is {total} bytes; the limit is {MAX_PROJECT_BYTES}")

    sources = {str(f): f.read_text(encoding="utf-8-sig", errors="surrogateescape") for f in files}
    results, diags = translate_sources(sources, opts)
    all_diags = [_diag_dict(d, src) for d in diags.items]

    summary = []
    for r in results:
        rel_in = Path(r.path).resolve().relative_to(src)
        rel_out = rel_in.with_name(r.out_path.name)
        dst = out / rel_out
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(r.text, encoding="utf-8", errors="surrogateescape", newline="")
        fd = [d for d in all_diags if d["file"] == rel_in.as_posix()]
        summary.append({"input": rel_in.as_posix(), "output": rel_out.as_posix(),
                        "lines": r.text.count("\n") + 1, **_counts(fd)})
    if include_runtime:
        shutil.copytree(RUNTIME_DIR, out / "include", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))

    return {
        "input_dir": str(src),
        "out_dir": str(out),
        "files": summary,
        "diagnostics": [d for d in all_diags if include_notes or d["level"] != "note"],
        "counts": _counts(all_diags),
        "runtime_include_dir": str(out / "include") if include_runtime else str(RUNTIME_DIR),
        "compile_hint": f'icpx -fsycl -I "{out / "include"}" <file>.cpp'
                        if include_runtime else f'icpx -fsycl -I "{RUNTIME_DIR}" <file>.cpp',
        "runtime_note": RUNTIME_NOTE,
        "next_steps": (
            "Review the files with warnings or errors first (explain_diagnostic gives the fix for "
            "each code), fix the CUDA source and re-run translate_project, or edit the SYCL output "
            "in place. Then compile with the include directory above (check_compile can do a "
            "syntax check) and run the program's own tests."
        ),
    }
