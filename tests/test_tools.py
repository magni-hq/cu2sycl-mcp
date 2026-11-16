"""Call each tool function directly."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from cu2sycl_mcp import catalog, compile as compile_, core, server

SAXPY = """\
__global__ void saxpy(int n, float a, const float* x, float* y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + y[i];
}

int main() {
  float *x, *y;
  cudaMalloc(&x, 1024 * sizeof(float));
  cudaMalloc(&y, 1024 * sizeof(float));
  saxpy<<<4, 256>>>(1024, 2.0f, x, y);
  cudaDeviceSynchronize();
  cudaFree(x);
  cudaFree(y);
  return 0;
}
"""

WARP = """\
__global__ void k(float* v) {
  float x = v[threadIdx.x];
  x += __shfl_down_sync(0x0000ffff, x, 1);
  v[threadIdx.x] = x;
}
"""


@pytest.fixture
def roots(tmp_path, monkeypatch):
    """Restrict the allowlist to tmp_path."""
    monkeypatch.setenv(core.ROOTS_ENV, str(tmp_path))
    return tmp_path


def make_project(root: Path) -> Path:
    src = root / "cuda"
    (src / "kernels").mkdir(parents=True)
    (src / "kernels" / "scale.cuh").write_text(
        "#pragma once\n__device__ float twice(float v) { return 2.0f * v; }\n"
        "__global__ void scale(float* a, int n) {\n"
        "  int i = blockIdx.x * blockDim.x + threadIdx.x;\n  if (i < n) a[i] = twice(a[i]);\n}\n")
    (src / "main.cu").write_text(
        '#include "kernels/scale.cuh"\nint main() {\n  float* d;\n  cudaMalloc(&d, 64 * sizeof(float));\n'
        "  scale<<<1, 64>>>(d, 64);\n  undefined_kernel<<<1, 1>>>(d);\n  cudaFree(d);\n}\n")
    return src


# --------------------------------------------------------------------------- translate_cuda

def test_translate_cuda_round_trip():
    r = server.translate_cuda(SAXPY)
    out = r["sycl_source"]
    assert r["output_filename"] == "kernel.cpp"
    assert "#include <sycl/sycl.hpp>" in out
    assert "__global__" not in out and "<<<" not in out and "threadIdx" not in out
    assert "sycl::nd_item<1>" in out and "item.get_global_id(0)" in out
    assert "sycl::malloc_device" in out and "sycl::free(" in out
    assert r["counts"] == {"error": 0, "warning": 0, "note": 0}
    assert Path(r["runtime_headers"][0]).name == "runtime.hpp"
    assert Path(r["runtime_headers"][0]).is_file()
    assert Path(r["runtime_include_dir"], "cu2sycl", "runtime.hpp").is_file()


def test_translate_cuda_diagnostics_have_line_numbers():
    r = server.translate_cuda(WARP, filename="warp.cu")
    d = [x for x in r["diagnostics"] if x["code"] == "PARTIAL-MASK"]
    assert d and d[0]["level"] == "warning" and d[0]["line"] == 3 and d[0]["file"] == "warp.cu"
    assert r["counts"]["warning"] >= 1


def test_translate_cuda_options():
    faithful = server.translate_cuda(WARP)["sycl_source"]
    fast = server.translate_cuda(WARP, warp="fast")["sycl_source"]
    assert faithful != fast
    plain = server.translate_cuda(SAXPY, plain_launch=True)["sycl_source"]
    assert "cu2sycl::launch" not in plain and "parallel_for" in plain
    native = server.translate_cuda(SAXPY, index_type="native")["sycl_source"]
    assert "unsigned(item.get_global_id(0))" not in native


def test_translate_cuda_header_and_filename_sanitised():
    r = server.translate_cuda("__device__ int f() { return threadIdx.x; }\n", filename="../../x/k.cuh")
    assert r["output_filename"] == "k.hpp"


def test_translate_cuda_rejects_bad_option():
    with pytest.raises(ValueError):
        core.translate_cuda(SAXPY, warp="sloppy")


# --------------------------------------------------------------------------- translate_project

def test_translate_project_writes_tree(roots):
    src = make_project(roots)
    out = roots / "sycl"
    r = server.translate_project(str(src), str(out))
    files = {f["input"]: f for f in r["files"]}
    assert set(files) == {"main.cu", "kernels/scale.cuh"}
    assert files["main.cu"]["output"] == "main.cpp"
    assert files["kernels/scale.cuh"]["output"] == "kernels/scale.hpp"
    hdr = (out / "kernels" / "scale.hpp").read_text()
    # cross-file analysis: the helper and the kernel get the nd_item
    assert "sycl::nd_item<1>" in hdr and "__global__" not in hdr
    assert "<<<" not in (out / "main.cpp").read_text()
    assert (out / "include" / "cu2sycl" / "runtime.hpp").is_file()
    codes = {d["code"]: d for d in r["diagnostics"]}
    assert codes["UNKNOWN-KERNEL"]["file"] == "main.cu"
    assert files["main.cu"]["warning"] >= 1
    # inputs untouched
    assert (src / "main.cu").read_text().count("<<<") == 2


def test_translate_project_relative_paths(roots, monkeypatch):
    make_project(roots)
    monkeypatch.chdir(roots)
    r = server.translate_project("cuda", "out", include_runtime=False)
    assert Path(r["out_dir"]) == (roots / "out").resolve()
    assert not (roots / "out" / "include").exists()


def test_translate_project_refuses_outside_allowlist(roots, tmp_path_factory):
    src = make_project(roots)
    other = tmp_path_factory.mktemp("elsewhere")
    with pytest.raises(PermissionError, match="outside the allowed"):
        server.translate_project(str(src), str(other / "out"))
    with pytest.raises(PermissionError, match="outside the allowed"):
        server.translate_project(str(make_project(other)), str(roots / "out"))


def test_translate_project_refuses_dotdot_escape(roots):
    src = make_project(roots)
    with pytest.raises(PermissionError):
        server.translate_project(str(src), str(roots / ".." / "escaped"))


@pytest.mark.parametrize("out", ["", "sub", ".."])
def test_translate_project_never_writes_into_input(roots, out):
    src = make_project(roots)
    target = (src / out) if out else src
    before = sorted(p.relative_to(src) for p in src.rglob("*"))
    with pytest.raises(PermissionError, match="overlaps"):
        server.translate_project(str(src), str(target))
    assert sorted(p.relative_to(src) for p in src.rglob("*")) == before


def test_translate_project_default_root_is_cwd(tmp_path, monkeypatch, tmp_path_factory):
    monkeypatch.delenv(core.ROOTS_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    assert core.allowed_roots() == [tmp_path.resolve()]
    other = tmp_path_factory.mktemp("other")
    with pytest.raises(PermissionError):
        server.translate_project(str(make_project(other)), str(tmp_path / "out"))


def test_translate_project_multiple_roots(tmp_path_factory, monkeypatch):
    a, b = tmp_path_factory.mktemp("a"), tmp_path_factory.mktemp("b")
    monkeypatch.setenv(core.ROOTS_ENV, os.pathsep.join([str(a), str(b)]))
    r = server.translate_project(str(make_project(a)), str(b / "out"))
    assert len(r["files"]) == 2


def test_translate_project_errors(roots):
    with pytest.raises(ValueError, match="not a directory"):
        server.translate_project(str(roots / "missing"), str(roots / "out"))
    (roots / "empty").mkdir()
    with pytest.raises(ValueError, match="no CUDA"):
        server.translate_project(str(roots / "empty"), str(roots / "out"))


# --------------------------------------------------------------------------- explain_diagnostic

@pytest.mark.parametrize("code", sorted(catalog.DIAGNOSTICS))
def test_explain_every_code(code):
    r = server.explain_diagnostic(code.lower())
    assert r["known"] and r["code"] == code and r["meaning"] and r["fix"]
    assert r["level"] in ("note", "warning", "error")


@pytest.mark.parametrize("spelling", ["UNKNOWN-KERNEL", "unknown_kernel", " Unknown Kernel ", "[UNKNOWN-KERNEL]"])
def test_explain_spellings(spelling):
    r = server.explain_diagnostic(spelling)
    assert r["known"] and r["code"] == "UNKNOWN-KERNEL" and "translate_project" in r["fix"]


def test_explain_unknown_code():
    r = server.explain_diagnostic("NOPE")
    assert not r["known"] and "PARTIAL-MASK" in r["known_codes"]


def test_catalog_covers_cu2sycl_codes():
    """Every code cu2sycl can emit has an explanation."""
    import re

    import cu2sycl
    src = Path(cu2sycl.__file__).parent
    text = "".join(p.read_text(encoding="utf-8") for p in src.glob("*.py"))
    # the code is the first all-caps string literal of each diags.note/warn/error call,
    # which may span several lines
    found = re.findall(r"diags\.(?:note|warn|error)\([^\"]{0,200}?\"([A-Z][A-Z0-9]+(?:-[A-Z0-9]+)*)\"",
                       text, re.S)
    calls = len(re.findall(r"diags\.(?:note|warn|error)\(", text))
    assert len(found) == calls, f"a diagnostic call without a recognisable code ({len(found)} of {calls})"
    emitted = set(found)
    assert "UNKNOWN-KERNEL" in emitted
    assert emitted <= set(catalog.DIAGNOSTICS), emitted - set(catalog.DIAGNOSTICS)


# --------------------------------------------------------------------------- list_supported_features

def test_list_supported_features():
    r = server.list_supported_features()
    unsupported = " ".join(r["unsupported"]).lower()
    for word in ("texture", "cublas", "thrust", "dynamic parallelism", "ptx"):
        assert word in unsupported
    assert set(r["options"]) == {"warp", "index_type", "shared", "plain_launch", "no_unroll"}


# --------------------------------------------------------------------------- check_compile

def test_check_compile_no_compiler(monkeypatch):
    monkeypatch.setenv(compile_.COMPILER_ENV, "")
    monkeypatch.setattr(compile_.shutil, "which", lambda name: None)
    r = server.check_compile(sycl_source="int main() {}")
    assert r["available"] is False and r["ok"] is None and "no SYCL compiler" in r["message"]


def test_check_compile_missing_env_compiler(monkeypatch, tmp_path):
    monkeypatch.setenv(compile_.COMPILER_ENV, str(tmp_path / "nope" / "clang++"))
    assert server.check_compile(sycl_source="x")["available"] is False


FAKE_CC = """\
import sys
from pathlib import Path
src = [a for a in sys.argv[1:] if a.endswith(".cpp")][0]
inc = sys.argv[sys.argv.index("-I") + 1]
assert Path(inc, "cu2sycl", "runtime.hpp").is_file(), inc
assert "-fsycl" in sys.argv
text = Path(src).read_text()
nvptx = "-fsycl-targets=nvptx64-nvidia-cuda" in sys.argv
assert nvptx == ("NVPTX" in text or "BROKEN" in text), sys.argv
assert nvptx == ("-nocudalib" in sys.argv), sys.argv
if "BROKEN" in text:
    print(f"{src}:1:1: error: broken", file=sys.stderr)
    sys.exit(1)
"""


@pytest.fixture
def fake_cc(tmp_path, monkeypatch):
    script = tmp_path / "fake_cc.py"
    script.write_text(FAKE_CC)
    monkeypatch.setattr(compile_, "find_compiler", lambda: [sys.executable, str(script)])
    return script


def test_check_compile_source(fake_cc):
    ok = server.check_compile(sycl_source=server.translate_cuda(SAXPY)["sycl_source"])
    assert ok["available"] and ok["ok"] and ok["files"][0]["returncode"] == 0
    assert server.check_compile(sycl_source="// NVPTX", target="nvptx")["ok"]
    bad = server.check_compile(sycl_source="BROKEN", target="nvptx")
    assert bad["ok"] is False and "error: broken" in bad["files"][0]["output"]


def test_check_compile_out_dir(fake_cc, roots):
    out = roots / "sycl"
    server.translate_project(str(make_project(roots)), str(out))
    r = server.check_compile(out_dir=str(out))
    assert r["ok"] and [f["file"] for f in r["files"]] == ["main.cpp"]


def test_check_compile_argument_validation(roots, tmp_path_factory):
    with pytest.raises(ValueError):
        server.check_compile()
    with pytest.raises(ValueError):
        server.check_compile(sycl_source="x", out_dir=str(roots))
    with pytest.raises(PermissionError):
        server.check_compile(out_dir=str(tmp_path_factory.mktemp("outside")))


# --------------------------------------------------------------------------- guide

def test_guide_and_prompt():
    assert "translate_project" in server.guide()
    p = server.port_cuda_project("src", "out")
    assert "'src'" in p and "explain_diagnostic" in p


# --------------------------------------------------------------------------- workflow guidance

def _says_keep_runtime(text: str) -> None:
    for s in ("sycl::default_selector_v", "in_order", "default stream", "Keep"):
        assert s in text, s


def test_runtime_note_matches_runtime_header():
    """The queue description we give agents is what cu2sycl's runtime really does."""
    hdr = core.RUNTIME_HEADER.read_text(encoding="utf-8")
    assert "default_queue()" in hdr
    assert "sycl::default_selector_v" in hdr
    assert "sycl::property::queue::in_order()" in hdr
    _says_keep_runtime(core.RUNTIME_NOTE)


def test_results_carry_runtime_note(roots):
    _says_keep_runtime(server.translate_cuda(SAXPY)["runtime_note"])
    r = server.translate_project(str(make_project(roots)), str(roots / "sycl"))
    _says_keep_runtime(r["runtime_note"])
    assert "explain_diagnostic" in r["next_steps"]


def test_guide_recommends_translate_first():
    g = server.guide()
    head = g[:600]
    assert "call `translate_project` first" in head and "review and fix" in head
    assert g.index("translate_project") < g.index("list_supported_features")
    _says_keep_runtime(g.replace("Keep it", "Keep"))
    p = server.port_cuda_project("src", "out")
    assert "Start by calling translate_project(path='src', out_dir='out')" in p
