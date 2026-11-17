"""Optional syntax/semantic check of SYCL output with a locally installed SYCL compiler."""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .core import MANIFEST, RUNTIME_DIR, InvalidInput, check_allowed

COMPILER_ENV = "CU2SYCL_SYCLCXX"
FLAGS_ENV = "CU2SYCL_SYCLCXX_FLAGS"
TARGET_FLAGS = {
    "cpu": [],  # the default SPIR-V target, JIT-compiled for CPU/Intel GPU devices
    # -nocudalib: a syntax check needs no libdevice, and without it DPC++ fails with
    # "cannot find libdevice" when no CUDA toolkit is installed
    "nvptx": ["-fsycl-targets=nvptx64-nvidia-cuda", "-nocudalib"],
}
TIMEOUT = 600
MAX_ERRORS = 10      # first compiler errors reported per file (the first ones matter)
MAX_LINE = 300
_ERROR = re.compile(r"(?:error|fatal error):", re.I)


def find_compiler() -> list[str] | None:
    """The SYCL compiler command: ``$CU2SYCL_SYCLCXX`` (a path, or a command with
    arguments such as ``wsl -d Ubuntu /opt/dpcpp/bin/clang++``), else ``icpx`` on PATH."""
    env = os.environ.get(COMPILER_ENV, "").strip()
    if env:
        if os.path.isfile(env):
            return [env]
        cmd = shlex.split(env, posix=os.name != "nt")
        cmd = [c.strip('"') for c in cmd]
        if cmd and (os.path.isfile(cmd[0]) or shutil.which(cmd[0])):
            return cmd
        return None
    icpx = shutil.which("icpx")
    return [icpx] if icpx else None


def _errors(output: str) -> tuple[int, list[str]]:
    lines = [ln.strip() for ln in output.splitlines() if _ERROR.search(ln)]
    return len(lines), [ln[:MAX_LINE] for ln in lines[:MAX_ERRORS]]


def _run(cmd: list[str], cwd: Path) -> dict | None:
    """None when the file compiled; otherwise what went wrong."""
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=TIMEOUT,
                           encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {"errors": 1, "first": [f"timed out after {TIMEOUT} s"]}
    except OSError as e:
        return {"errors": 1, "first": [f"could not run compiler: {e}"]}
    if p.returncode == 0:
        return None
    out = p.stdout + p.stderr
    n, first = _errors(out)
    if not first:  # failed without a diagnostic line (linker, driver): show the start
        first = [ln[:MAX_LINE] for ln in out.strip().splitlines()[:MAX_ERRORS]]
    return {"errors": max(n, 1), "first": first}


def _manifest_units(out_dir: Path) -> list[Path]:
    """The compilation units translate_project recorded (files #included by others
    are not compiled on their own)."""
    try:
        units = json.loads((out_dir / MANIFEST).read_text(encoding="utf-8"))["units"]
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return []
    return [out_dir / u for u in units if (out_dir / u).is_file()]


def check_compile(sycl_source: str | None = None, path: str | None = None, target: str = "cpu",
                  flags: list[str] | None = None) -> dict:
    if (sycl_source is None) == (path is None):
        raise InvalidInput("pass exactly one of sycl_source or path")
    if target not in TARGET_FLAGS:
        raise InvalidInput(f"target must be one of {'|'.join(TARGET_FLAGS)}, not {target!r}")
    if path is not None:
        p = check_allowed(path, "path")
        if p.is_dir():
            root = p
            srcs = _manifest_units(p) or \
                sorted(x for x in p.rglob("*.cpp") if x.relative_to(p).parts[0] != "include")
        elif p.is_file():
            root, srcs = p.parent, [p]
        else:
            raise InvalidInput(f"{p} does not exist")
        if not srcs:
            raise InvalidInput(f"no .cpp files under {p}")
    cc = find_compiler()
    if cc is None:
        return {"ok": None, "error": f"no SYCL compiler: put icpx on PATH or set {COMPILER_ENV} "
                                     "to a DPC++ clang++ (or e.g. 'wsl -d <distro> /path/clang++')"}
    base = ["-fsycl", "-std=c++17", "-fsyntax-only", *TARGET_FLAGS[target],
            *shlex.split(os.environ.get(FLAGS_ENV, ""), posix=os.name != "nt"), *(flags or [])]
    head = {"compiler": Path(cc[-1]).name, "target": target}

    if sycl_source is not None:
        with tempfile.TemporaryDirectory(prefix="cu2sycl-mcp-") as tmp:
            Path(tmp, "kernel.cpp").write_text(sycl_source, encoding="utf-8")
            shutil.copytree(RUNTIME_DIR, Path(tmp, "include"), ignore=shutil.ignore_patterns("__pycache__"))
            # relative paths so a compiler running under WSL sees the same files
            r = _run([*cc, *base, "-I", "include", "kernel.cpp"], Path(tmp))
        return {"ok": r is None, **head, **({"failed": {"kernel.cpp": r}} if r else {})}

    tmp = None
    if (root / "include" / "cu2sycl" / "runtime.hpp").is_file():
        inc = "include"
    else:
        tmp = tempfile.mkdtemp(prefix="cu2sycl-mcp-inc-")
        shutil.copytree(RUNTIME_DIR, Path(tmp, "include"), ignore=shutil.ignore_patterns("__pycache__"))
        inc = str(Path(tmp, "include"))
    rels = [s.relative_to(root).as_posix() for s in srcs]
    try:
        with ThreadPoolExecutor(max_workers=max(1, min(4, os.cpu_count() or 1, len(rels)))) as ex:
            results = list(ex.map(lambda rel: _run([*cc, *base, "-I", inc, "-I", ".", rel], root), rels))
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    failed = {rel: r for rel, r in zip(rels, results) if r is not None}
    return {"ok": not failed, **head, "passed": len(rels) - len(failed), **({"failed": failed} if failed else {})}
