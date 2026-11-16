"""Optional syntax/semantic check of SYCL output with a locally installed SYCL compiler."""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

from .core import RUNTIME_DIR, InvalidInput, check_allowed

COMPILER_ENV = "CU2SYCL_SYCLCXX"
FLAGS_ENV = "CU2SYCL_SYCLCXX_FLAGS"
TARGET_FLAGS = {
    "cpu": [],  # the default SPIR-V target, JIT-compiled for CPU/Intel GPU devices
    # -nocudalib: a syntax check needs no libdevice, and without it DPC++ fails with
    # "cannot find libdevice" when no CUDA toolkit is installed
    "nvptx": ["-fsycl-targets=nvptx64-nvidia-cuda", "-nocudalib"],
}
MAX_LOG = 20000


def find_compiler() -> list[str] | None:
    """The SYCL compiler command: ``$CU2SYCL_SYCLCXX`` (a path, or a command with
    arguments such as ``wsl /opt/dpcpp/bin/clang++``), else ``icpx`` on PATH."""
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


def _tail(s: str) -> str:
    return s if len(s) <= MAX_LOG else "...(truncated)...\n" + s[-MAX_LOG:]


def _run(cmd: list[str], cwd: Path, timeout: int) -> dict:
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": None, "output": f"timed out after {timeout} s"}
    except OSError as e:
        return {"ok": False, "returncode": None, "output": f"could not run compiler: {e}"}
    return {"ok": p.returncode == 0, "returncode": p.returncode, "output": _tail(p.stdout + p.stderr)}


def check_compile(sycl_source: str | None = None, out_dir: str | None = None, target: str = "cpu",
                  timeout: int = 300) -> dict:
    if (sycl_source is None) == (out_dir is None):
        raise InvalidInput("pass exactly one of sycl_source or out_dir")
    if target not in TARGET_FLAGS:
        raise InvalidInput(f"target must be one of {sorted(TARGET_FLAGS)}, not {target!r}")
    if out_dir is not None:
        root = check_allowed(out_dir, "output directory")
        if not root.is_dir():
            raise InvalidInput(f"'{root}' is not a directory")
    cc = find_compiler()
    if cc is None:
        return {
            "available": False,
            "ok": None,
            "message": "no SYCL compiler available: install Intel oneAPI (icpx on PATH) or set "
                       f"{COMPILER_ENV} to a DPC++ clang++ (or a command such as 'wsl /path/to/clang++').",
        }
    flags = ["-fsycl", "-std=c++17", "-fsyntax-only", *TARGET_FLAGS[target],
             *shlex.split(os.environ.get(FLAGS_ENV, ""), posix=os.name != "nt")]

    if sycl_source is not None:
        with tempfile.TemporaryDirectory(prefix="cu2sycl-mcp-") as tmp:
            Path(tmp, "kernel.cpp").write_text(sycl_source, encoding="utf-8")
            shutil.copytree(RUNTIME_DIR, Path(tmp, "include"), ignore=shutil.ignore_patterns("__pycache__"))
            # relative paths so a compiler running under WSL sees the same files
            r = _run([*cc, *flags, "-I", "include", "kernel.cpp"], Path(tmp), timeout)
        return {"available": True, "compiler": cc, "target": target, "ok": r["ok"],
                "files": [{"file": "kernel.cpp", **r}]}

    inc = "include" if (root / "include" / "cu2sycl" / "runtime.hpp").is_file() else None
    srcs = sorted(p for p in root.rglob("*.cpp") if "include" not in p.relative_to(root).parts[:1])
    if not srcs:
        raise InvalidInput(f"no .cpp files under '{root}'")
    if inc is None:
        tmp = tempfile.mkdtemp(prefix="cu2sycl-mcp-inc-")
        shutil.copytree(RUNTIME_DIR, Path(tmp, "include"), ignore=shutil.ignore_patterns("__pycache__"))
        inc = str(Path(tmp, "include"))
    try:
        files = []
        for s in srcs:
            rel = s.relative_to(root).as_posix()
            files.append({"file": rel, **_run([*cc, *flags, "-I", inc, "-I", ".", rel], root, timeout)})
    finally:
        if inc != "include":
            shutil.rmtree(Path(inc).parent, ignore_errors=True)
    return {"available": True, "compiler": cc, "target": target,
            "ok": all(f["ok"] for f in files), "files": files}
