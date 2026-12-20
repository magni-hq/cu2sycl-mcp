"""Call each tool function directly."""
from __future__ import annotations

import json
import os
import re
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
  int same = __match_any_sync(0x0000ffff, threadIdx.x / 2);
  float x = v[threadIdx.x];
  x += __shfl_down_sync(0xffffffff, x, 1);
  v[threadIdx.x] = x + same;
}
"""

LIBS = """#include <cudnn.h>
#include <cusparse.h>
texture<float, 1> tex;
__global__ void k(float* o) { o[threadIdx.x] = tex1Dfetch(tex, threadIdx.x); }
int main() {
  cudnnHandle_t h;
  cudnnCreate(&h);
  cusparseHandle_t s;
  cusparseCreate(&s);
  int n;
  cusparseXcsrgeam2Nnz(s, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, &n, 0);
  float* d;
  k<<<1, 32>>>(d);
}
"""


def tcuda(src: str, **kw) -> tuple[dict, str]:
    """translate_cuda's text result split into (header, SYCL source)."""
    out = server.translate_cuda(src, **kw)
    head, sep, body = out.partition("\n\n")
    assert sep
    return json.loads(head), body


def tproj(*args, **kw) -> dict:
    return json.loads(server.translate_project(*args, **kw))


def codes(r: dict) -> dict[str, dict]:
    return {g["code"]: g for g in r.get("diagnostics", [])}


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
    (src / "Makefile").write_text("all:\n\tnvcc main.cu\n")
    return src


# --------------------------------------------------------------------------- translate_cuda

def test_translate_cuda_round_trip():
    head, out = tcuda(SAXPY)
    assert head["output"] == "kernel.cpp"
    assert out.startswith("#include <sycl/sycl.hpp>")
    assert "__global__" not in out and "<<<" not in out and "threadIdx" not in out
    assert "sycl::nd_item<1>" in out and "item.get_global_id(0)" in out
    assert re.search(r"malloc_device|usm_malloc", out) and re.search(r"sycl::free\(|usm_free\(", out)
    assert "diagnostics" not in head and "warnings" not in head      # nothing to report: nothing sent
    inc = head["include"].removeprefix("-I ")
    assert Path(inc, "cu2sycl", "runtime.hpp").is_file()


def test_translate_cuda_diagnostics_grouped_with_fix():
    head, _ = tcuda(WARP, filename="warp.cu")
    g = codes(head)["PARTIAL-MASK"]
    assert g["level"] == "warning" and g["n"] == 1 and g["at"][0].startswith("warp.cu:2: ")
    assert g["fix"] == catalog.DIAGNOSTICS["PARTIAL-MASK"]["fix"]
    assert head["warnings"] == 1


def test_translate_cuda_flags():
    faithful = tcuda(WARP)[1]
    assert tcuda(WARP, flags=["--warp=fast"])[1] != faithful
    assert tcuda(WARP, flags=["--warp", "fast"])[1] == tcuda(WARP, flags=["--warp=fast"])[1]
    plain = tcuda(SAXPY, flags=["--plain-launch"])[1]
    assert "cu2sycl::launch" not in plain and "parallel_for" in plain
    assert "unsigned(item.get_global_id(0))" not in tcuda(SAXPY, flags=["--index-type=native"])[1]


@pytest.mark.parametrize("flags,msg", [(["--warp=sloppy"], "--warp must be one of"),
                                       (["--fast"], "unknown flag"), (["--shared"], "--shared must be")])
def test_translate_cuda_rejects_bad_flags(flags, msg):
    with pytest.raises(core.InvalidInput, match=msg):
        server.translate_cuda(SAXPY, flags=flags)


def test_translate_cuda_header_and_filename_sanitised():
    head, _ = tcuda("__device__ int f() { return threadIdx.x; }\n", filename="../../x/k.cuh")
    assert head["output"] == "k.hpp"


def test_untranslated_cuda_is_reported():
    head, _ = tcuda(LIBS)
    c = codes(head)
    found = " ".join(c["UNTRANSLATED"]["at"])
    # non-library leftovers stay UNTRANSLATED, with output-file lines and the fix
    for name in ("texture<", "tex1Dfetch"):
        assert name in found, name
    assert c["UNTRANSLATED"]["at"][0].startswith("kernel.cpp:")
    # library calls: one hand_port entry per library, no UNSUPPORTED-LIB error per header
    assert "UNSUPPORTED-LIB" not in c and "errors" not in head
    hp = head["hand_port"]
    assert set(hp) == {"cuDNN", "cuSPARSE"}
    assert set(hp["cuDNN"]["calls"].split()) == {"cudnnHandle_t", "cudnnCreate"}
    # the cuSPARSE shim covers cusparseCreate: only the call it lacks is listed
    assert hp["cuSPARSE"]["calls"] == "cusparseXcsrgeam2Nnz"
    assert hp["cuDNN"]["at"].startswith("kernel.cpp:") and "oneDNN" in hp["cuDNN"]["to"]
    assert "cudnn" not in found and "cusparse" not in found


def test_hand_port_keeps_the_rest_of_the_project(tmp_path, monkeypatch):
    """A refused library does not sink the result: the kernels translate, the rest is listed."""
    monkeypatch.setenv(core.ROOTS_ENV, str(tmp_path))
    src = tmp_path / "p"
    src.mkdir()
    (src / "main.cu").write_text(
        "#include <cudnn.h>\n#include <nccl.h>\n"
        "__global__ void scale(float* x, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; "
        "if (i < n) x[i] *= 2; }\n"
        "int main() { cudnnHandle_t h; cudnnCreate(&h); ncclComm_t c; ncclCommInitAll(&c, 1, 0); "
        "float* x; cudaMalloc(&x, 256); scale<<<1, 64>>>(x, 64); cudnnDestroy(h); return 0; }\n")
    (src / "util.cu").write_text("#include <cudnn.h>\nvoid s(cudnnTensorDescriptor_t* d) "
                                 "{ cudnnCreateTensorDescriptor(d); }\n")
    r = tproj(str(src), str(tmp_path / "out"), check=False)
    out = (tmp_path / "out" / "main.cpp").read_text()
    assert "__global__" not in out and "threadIdx" not in out     # the kernels are translated
    hp = r["hand_port"]
    assert set(hp) == {"cuDNN", "NCCL"}
    at = hp["cuDNN"]["at"].split()
    assert len(at) == 2 and at[0].startswith("main.cpp:") and at[1].startswith("util.cpp:"), hp
    for name in ("cudnnHandle_t", "cudnnCreate", "cudnnDestroy", "cudnnCreateTensorDescriptor"):
        assert name in hp["cuDNN"]["calls"]
    assert "ncclCommInitAll" in hp["NCCL"]["calls"]
    assert "errors" not in r and r["next"].startswith("All other code is translated")


def test_hand_port_unit():
    items = [("error", "UNSUPPORTED-LIB", "a.cu", 0, "<cusparse.h>: cuSPARSE has no SYCL mapping"),
             ("error", "UNSUPPORTED-LIB", "a.cu", 3, "cub::DeviceSelect::Unique is not provided"),
             ("warning", "UNTRANSLATED", "a.cpp", 9, "cusparse.h"),
             ("warning", "UNTRANSLATED", "a.cpp", 12, "cusparseCreate"),
             ("warning", "UNTRANSLATED", "b.cpp", 4, "cusparseSpMV"),
             ("warning", "UNTRANSLATED", "a.cpp", 20, "tex1Dfetch"),
             ("warning", "UNTRANSLATED", "a.cpp", 21, "cuda_runtime.h"),
             ("warning", "UNTRANSLATED", "a.cpp", 22, "mma.h"),
             ("warning", "UNTRANSLATED", "a.cpp", 23, "cuModuleLoad"),
             ("warning", "SPIN-WAIT", "a.cu", 5, "while (f)")]
    rest, hp = core.split_libraries(items)
    assert [it[4] for it in rest] == ["tex1Dfetch", "cuda_runtime.h", "while (f)"]
    assert hp["cuSPARSE"] == {"calls": "cusparseCreate cusparseSpMV", "at": "a.cpp:12 b.cpp:4",
                              "to": core.PORT_TO["cuSPARSE"]}
    assert hp["CUB"]["calls"] == "cub::DeviceSelect::Unique" and "at" not in hp["CUB"]
    assert hp["WMMA"]["calls"] == "mma.h" and hp["WMMA"]["at"] == "a.cpp:22"
    assert "cuModuleLoad" in hp["CUDA driver API"]["calls"]


def test_hand_port_caps_names_and_files():
    items = [("warning", "UNTRANSLATED", f"f{i}.cpp", 1, f"thrust::op{i}") for i in range(12)]
    _, hp = core.split_libraries(items)
    assert hp["Thrust"]["calls"].endswith("+4 more") and hp["Thrust"]["at"].endswith("+9 files")


def test_untranslated_no_false_positives():
    clean = """\
// threadIdx.x and cublasCreate in a comment; "thrust::sort" in a string
const char* s = "cudaMalloc threadIdx.x";
void host() { dim3 blockDim(8, 8); int n = blockDim.x * 2; int blockDimX = 3; }
__global__ void k(float* a) { a[threadIdx.x] = 0; }
int main() { float* a; cudaMalloc(&a, 4); k<<<1, 1>>>(a); cudaFree(a); }
"""
    head, _ = tcuda(clean)
    assert "UNTRANSLATED" not in codes(head), head


def test_untranslated_nvrtc_and_driver_api():
    src = ('#include <nvrtc.h>\nint main() { nvrtcProgram p; nvrtcCreateProgram(&p, "", 0, 0, 0, 0);\n'
           "CUmodule m; cuModuleLoadData(&m, 0); }\n")
    hp = tcuda(src)[0]["hand_port"]
    found = hp["NVRTC"]["calls"] + " " + hp["CUDA driver API"]["calls"]
    for name in ("nvrtcProgram", "nvrtcCreateProgram", "CUmodule", "cuModuleLoadData"):
        assert name in found, name


HAZARDS = """\
__device__ int table[3] = {1, 2, 3};
__device__ float addf(float* a, float v) {
  int* p = (int*)a; int old = *p, assumed;
  do { assumed = old; old = atomicCAS(p, assumed, __float_as_int(v + __int_as_float(assumed))); } while (assumed != old);
  return __int_as_float(old);
}
__global__ void chain(volatile int* flags, int* lock, int n) {
  if (threadIdx.x == 0) {
    while (flags[blockIdx.x] == 0) ;
    while (atomicCAS(lock, 0, 1) != 0) { __nanosleep(100); }
    int v;
    do { v = atomicAdd(&lock[1], 0); } while (v < n);
    for (int i = 0; i < n; i++) { }
    while (n-- > 0) {}
    long long t = clock64() + 100; while (clock64() < t) ;
  }
}
void host(int* f) { while (f[0] == 0); }
int main() {
  cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
  int blocks = p.multiProcessorCount * (p.maxThreadsPerMultiProcessor / 256);
  int nb; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, chain, 256, 0);
}
"""


def test_hazards_unit():
    assert core.hazards(HAZARDS) == [
        ("RESIDENCY", 21, "maxThreadsPerMultiProcessor"),
        ("RESIDENCY", 22, "cudaOccupancyMaxActiveBlocksPerMultiprocessor"),
        ("SPIN-WAIT", 9, "while (flags[blockIdx.x] == 0)"),
        ("SPIN-WAIT", 10, "while (atomicCAS(lock, 0, 1) != 0)"),
        ("SPIN-WAIT", 12, "while (v < n)")]
    assert core.hazards(SAXPY) == []


def test_hazards_inline_ptx_and_activemask():
    src = (
        "__device__ unsigned addc(unsigned a, unsigned b) {\n"
        '  unsigned r; asm volatile("add.cc.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }\n'
        "__global__ void k(int* o) { o[0] = __popc(__activemask()) + addc(1, 2); }\n"
        'void host() { asm("nop"); }\n')
    assert core.hazards(src) == [("ACTIVEMASK", 3, "__activemask()"),
                                 ("INLINE-PTX", 2, "asm statement (line 2)")]
    c = codes(tcuda(src)[0])
    assert "__NVPTX__" in c["INLINE-PTX"]["fix"] and c["ACTIVEMASK"]["n"] == 1


def test_group_says_shared_text_once_and_summarises_names():
    items = [("warning", "U", f"f{i}.cpp", 1, f"name{i % 2}") for i in range(20)]
    items += [("error", "L", "a.cu", 0, f"<h{i}.h>: lib{i} has no SYCL mapping in cu2sycl; calls are left as is")
              for i in range(3)]
    groups, _ = core.group(items)
    lib, u = groups
    assert lib["at"][0] == "a.cu: <h0.h>: lib0" and lib["each"].startswith("has no SYCL mapping")
    assert u["most"] == {"name0": 10, "name1": 10} and "each" not in u


def test_same_name_across_units(roots):
    src = roots / "progs"
    src.mkdir()
    for f, v in (("a.cu", 1), ("b.cu", 2)):
        (src / f).write_text(
            f"static __device__ float h(float x) {{ return x * {v}; }}\n"
            f"__global__ void k(float* o) {{ o[threadIdx.x] = h({v}); }}\n"
            "int main() { float* d; cudaMalloc(&d, 4); k<<<1, 1>>>(d); }\n")
    (src / "common.cuh").write_text("__device__ float g(float x) { return x; }\n")
    r = tproj(str(src), str(roots / "progs_out"))
    g = codes(r)["SAME-NAME"]
    assert g["at"] == ["a.cu: k also in b.cu"] and "separate programs" in g["fix"]
    assert isinstance(r["build"], list) and len(r["build"]) == 2
    assert core.same_names({"one.cu": SAXPY}) == []


def test_build_standard_follows_build_files_and_cxx20(roots):
    assert core.cxx_standard([], False) == 17
    assert core.cxx_standard(["set(CMAKE_CUDA_STANDARD 20)"], False) == 20
    assert core.cxx_standard(["NVCCFLAGS = -std=c++14 -O3"], False) == 17
    assert core.cxx_standard(["target_compile_features(x PUBLIC cxx_std_23)"], False) == 23
    assert core.cxx_standard([], True) == 20
    src = roots / "c20"
    src.mkdir()
    (src / "main.cu").write_text(SAXPY)
    (src / "CMakeLists.txt").write_text("set(CMAKE_CXX_STANDARD 20)\n")
    assert tproj(str(src), str(roots / "c20out"))["build"].startswith("icpx -fsycl -std=c++20 ")


def test_project_flags_unit(tmp_path):
    (tmp_path / "inc").mkdir()
    make = ("# -DCOMMENTED -fopenmp in a comment is ignored\n"
            "NVCCFLAGS = -O3 -arch=sm_80 -Xcompiler -fopenmp -DUSE_FAST -DN=1024 -D__CUDA_NO_HALF__ "
            "-I inc -Imissing -I$(CUDA)/include -I/usr/local/cuda/include\n"
            "LIBS = -lm -lcublas -lcudart -lnvToolsExt -lz -pthread -lgomp\n")
    pf = core.project_flags([make], tmp_path)
    assert pf == {"cflags": ["-O3", "-DUSE_FAST", "-DN=1024", "-Iinc"],
                  "libs": ["-lm", "-lz", "-pthread"], "openmp": True}
    cm = "find_package(OpenMP REQUIRED)\nadd_definitions(-DDOUBLE)\ntarget_link_libraries(a OpenMP::OpenMP_CXX)\n"
    assert core.project_flags([cm]) == {"cflags": ["-DDOUBLE"], "libs": [], "openmp": True}
    assert core.project_flags(["CFLAGS = -O2 # -fopenmp\n"])["openmp"] is False
    # cmake options, nvcc -lineinfo and per-variant macros are not compiler flags to copy
    mk = ("all:\n\tcmake -S . -B b -DENABLE_X=ON -DCMAKE_BUILD_TYPE=Release\n"
          "a:\n\tnvcc -O2 -lineinfo -DK=128 -DSHARED a.cu -lz\nb:\n\tnvcc -O2 -DK=256 -DSHARED a.cu\n")
    assert core.project_flags([mk]) == {"cflags": ["-O2", "-DSHARED"], "libs": ["-lz"], "openmp": False,
                                        "variants": ["K"]}


def test_cmake_include_directories_are_kept(tmp_path):
    for d in ("include", "src", "lib/inc", "third"):
        (tmp_path / d).mkdir(parents=True)
    top = ("include_directories(${CMAKE_SOURCE_DIR}/include)\n"
           "target_include_directories(app PUBLIC \"${CMAKE_CURRENT_SOURCE_DIR}/src\" ${OTHER}/x)\n"
           "target_include_directories(app SYSTEM PRIVATE third)\n"
           "if(USE_EXTRA)\n  include_directories(extra)\nendif()\n")
    sub = "target_include_directories(lib PUBLIC inc ${PROJECT_SOURCE_DIR}/include missing)\n"
    pf = core.project_flags([top, sub], tmp_path, [".", "lib"])
    assert pf["cflags"] == ["-Iinclude", "-Isrc", "-Ithird", "-Ilib/inc"]


def test_build_scripts_c_files_and_fast_math(tmp_path, monkeypatch):
    """build.sh is read like a Makefile; plain C files are copied and built with gcc;
    nvcc fast math gets a note that never suggests flushing denormals."""
    monkeypatch.setenv(core.ROOTS_ENV, str(tmp_path))
    src = tmp_path / "p"
    (src / "tools").mkdir(parents=True)
    (src / "main.cu").write_text(
        "#include <omp.h>\n#include \"ref.h\"\n__global__ void k(float* x) { x[threadIdx.x] = 1; }\n"
        "int main() { float* x; cudaMalloc(&x, 4); k<<<1, 1>>>(x); return ref(); }\n")
    (src / "ref.h").write_text("int ref();\n")
    (src / "ref.c").write_text("#include \"ref.h\"\nint ref() {\n#pragma omp parallel for\n"
                               "for (int i = 0; i < 4; i++) {}\nreturn 0; }\n")
    (src / "tools" / "oracle.c").write_text("#include <math.h>\nint main(void) { return (int)sqrt(4.0); }\n")
    (src / "build.sh").write_text("#!/bin/bash\nset -e\nnvcc -O3 -use_fast_math -Xcompiler -fopenmp -DFAST "
                                  "main.cu ref.c -o app\ngcc -O2 -o build/oracle tools/oracle.c -lm\n")
    (src / "run.sh").write_text("#!/bin/bash\n./app -DNOT_A_FLAG\n")      # runs programs only
    # a test script that rebuilds a variant is not the build
    (src / "check.sh").write_text("#!/bin/bash\nls -la\nnvcc -DFAST=0 -DDEBUG main.cu -o dbg\n")
    r = tproj(str(src), str(tmp_path / "out"), check=False)
    out = tmp_path / "out"
    assert (out / "ref.c").read_text() == (src / "ref.c").read_text()
    assert (out / "tools" / "oracle.c").exists()
    assert r["files"]["tools/oracle.c"] == "tools/oracle.c"
    assert "ref.c" not in r.get("not_translated", []) and "build.sh" in r["not_translated"]
    assert r["build"] == ["gcc -fopenmp -O3 -DFAST -c ref.c",
                          "icpx -fsycl -std=c++17 -I include -O3 -DFAST main.cpp ref.o -lm -lgomp",
                          "gcc -O3 -DFAST -o tools/oracle tools/oracle.c -lm"]
    assert "Port the build files" in r["next"] and "-fgpu-flush-denormals-to-zero" in r["next"]
    assert "Do not add -fgpu-flush-denormals-to-zero" in r["next"]
    assert "--use-fast-math" in r["next"]
    # the flag is accepted, and changes the math functions
    fast = tcuda("__global__ void f(float* x) { x[0] = expf(x[0]); }\n", flags=["--use-fast-math"])[1]
    assert fast != tcuda("__global__ void f(float* x) { x[0] = expf(x[0]); }\n")[1]


def test_build_keeps_host_flags_and_compiles_openmp_files_with_gxx():
    texts = {"main.cpp": "#include <sycl/sycl.hpp>\nint main() {}\n",
             "ref.cpp": "#pragma omp parallel for\nfor (;;) {}\n"}
    pf = {"cflags": ["-O3", "-DN=4"], "libs": ["-lm"], "openmp": True}
    cmds = core.build_commands(["main.cpp", "ref.cpp"], texts, 17, pf)
    assert cmds == ["g++ -std=c++17 -fopenmp -O3 -DN=4 -c ref.cpp",
                    "icpx -fsycl -std=c++17 -I include -O3 -DN=4 main.cpp ref.o -lm -lgomp"]
    # OpenMP inside a SYCL file stays with the SYCL compiler
    texts["main.cpp"] += '#include "sub/reference.h"\n'
    texts["sub/reference.h"] = '#include "../omp.hpp"\n'
    texts["omp.hpp"] = "#pragma omp parallel\n"
    assert "-fopenmp main.cpp" in core.build_commands(["main.cpp", "ref.cpp"], texts, 17, pf)[1]
    assert core._uses_omp("main.cpp", texts) and not core._uses_omp("missing.cpp", texts)
    # no OpenMP: one command with the flags, as before
    pf["openmp"] = False
    assert core.build_commands(["main.cpp", "ref.cpp"], texts, 17, pf) == \
        "icpx -fsycl -std=c++17 -I include -O3 -DN=4 main.cpp ref.cpp -lm"


def test_translate_project_build_follows_the_makefile(roots):
    src = roots / "omp"
    src.mkdir()
    (src / "main.cu").write_text(SAXPY.replace("int main", "void ref(float*, int);\nint main"))
    (src / "ref.cpp").write_text("void ref(float* a, int n) {\n#pragma omp parallel for\n"
                                 "for (int i = 0; i < n; i++) a[i] = 0; }\n")
    (src / "Makefile").write_text("CFLAGS = -O3 -fopenmp -DCHECK\nmain: main.cu ref.cpp\n\tnvcc $(CFLAGS) -Xcompiler -fopenmp $^\n")
    r = tproj(str(src), str(roots / "ompout"), check=False)
    assert r["build"] == ["g++ -std=c++17 -fopenmp -O3 -DCHECK -c ref.cpp",
                          "icpx -fsycl -std=c++17 -I include -O3 -DCHECK main.cpp ref.o -lgomp"], r["build"]
    assert "_check_flags" not in r and "needs icpx" not in r["next"]
    # the usual HeCBench layout: OpenMP reference code inside the .cu file itself
    (src / "main.cu").write_text(SAXPY.replace("int main() {", "int main() {\n#pragma omp parallel\n{}\n"))
    (src / "ref.cpp").unlink()
    r = tproj(str(src), str(roots / "ompout2"), check=False)
    assert r["build"] == "icpx -fsycl -std=c++17 -I include -O3 -DCHECK -fopenmp main.cpp", r["build"]
    assert "OpenMP in SYCL files needs icpx" in r["next"]


def test_make_conditionals_follow_the_defaults():
    make = ("DEBUG = no\nVERIFY ?= yes\nCFLAGS := -O2\n"
            "ifeq ($(DEBUG),yes)\n  CFLAGS += -g -DDEBUG\nelse\n  CFLAGS += -DNDEBUG\nendif\n"
            "ifeq ($(VERIFY),yes)\n  CFLAGS += -DVERIFY -Xcompiler -fopenmp\nendif\n"
            "ifdef USE_MPI\n  CFLAGS += -DMPI\nendif\n"
            "ifneq ($(DEBUG),no)\n  CFLAGS += -DNOPE\nelse ifeq ($(VERIFY),yes)\n  CFLAGS += -DELSEIF\nendif\n")
    assert core.project_flags([make]) == {"cflags": ["-O2", "-DNDEBUG", "-DVERIFY", "-DELSEIF"],
                                          "libs": [], "openmp": True}
    cmake = ("cmake_minimum_required(VERSION 3.18)\nset(CMAKE_BUILD_TYPE Release)\n"
             "if(USE_DOUBLE)\n  add_definitions(-DUSE_DOUBLE)\nendif()\nadd_definitions(-DALWAYS)\n")
    assert core.project_flags([cmake]) == {"cflags": ["-O3", "-DALWAYS"], "libs": [], "openmp": False}


def test_hazards_reported_against_the_source():
    head, _ = tcuda(HAZARDS)
    c = codes(head)
    assert c["SPIN-WAIT"]["at"][0] == "kernel.cu:9: while (flags[blockIdx.x] == 0)"
    assert "resident" in c["SPIN-WAIT"]["fix"] and "hard-code" in c["RESIDENCY"]["fix"]


def test_leftovers_unit():
    assert core.leftovers("int x = threadIdx.x;\n__shared__ float s[4];\nk<<<1,1>>>();") == [
        (1, "threadIdx.x"), (2, "__shared__"), (3, "<<<")]
    assert core.leftovers("/* threadIdx.x */ int threadIdx_x;") == []


# --------------------------------------------------------------------------- translate_project

def test_translate_project_writes_tree(roots):
    src = make_project(roots)
    out = roots / "sycl"
    r = tproj(str(src), str(out))
    assert r["files"] == {"kernels/scale.cuh": "kernels/scale.hpp", "main.cu": "main.cpp"}
    hdr = (out / "kernels" / "scale.hpp").read_text()
    # cross-file analysis: the helper and the kernel get the nd_item
    assert "sycl::nd_item<1>" in hdr and "__global__" not in hdr
    assert (out / "include" / "cu2sycl" / "runtime.hpp").is_file()
    assert r["build"] == "icpx -fsycl -std=c++17 -I include main.cpp" and "build command" in r["next"]
    g = codes(r)["UNKNOWN-KERNEL"]
    assert g["at"][0].startswith("main.cu:6: ") and "translate_project" in g["fix"]
    assert r["warnings"] >= 1
    assert r["not_translated"] == ["Makefile"] and "build files" in r["next"]
    # inputs untouched
    assert (src / "main.cu").read_text().count("<<<") == 2


def test_translate_project_clean_result_is_small(roots):
    src = roots / "p"
    src.mkdir()
    (src / "a.cu").write_text(SAXPY)
    r = tproj(str(src), str(roots / "out"))
    assert set(r) == {"out_dir", "files", "runtime", "build", "next"}


def test_translate_project_large_lists_rule_not_files(roots):
    src = roots / "big"
    (src / "k").mkdir(parents=True)
    for i in range(core.MAX_LISTED + 1):
        (src / "k" / f"k{i}.cuh").write_text(f"__global__ void k{i}(float* a) {{ a[threadIdx.x] = {i}; }}\n")
    (src / "main.cu").write_text("int main() { return 0; }\n")
    r = tproj(str(src), str(roots / "bigout"))
    assert "files" not in r and r["files_written"] == core.MAX_LISTED + 2
    assert r["paths"] == "same as the input, .cu->.cpp .cuh->.hpp"
    assert (roots / "bigout" / "k" / "k3.hpp").is_file()


def test_translate_project_single_file(roots):
    src = make_project(roots)
    r = tproj(str(src / "main.cu"), str(roots / "one"))
    assert r["files"] == {"main.cu": "main.cpp"}
    assert (roots / "one" / "main.cpp").is_file()
    with pytest.raises(core.PathRefused, match="input file's directory"):
        server.translate_project(str(src / "main.cu"), str(src))


def test_translate_project_keeps_edited_outputs(roots):
    src = make_project(roots)
    out = roots / "sycl"
    tproj(str(src), str(out))
    again = tproj(str(src), str(out))                   # unchanged re-run is fine
    assert "not_overwritten" not in again and len(again["files"]) == 2
    edited = out / "main.cpp"
    edited.write_text("// hand fix\n")
    r = tproj(str(src), str(out))
    assert r["not_overwritten"] == ["main.cpp"] and "overwrite=true" in r["not_overwritten_why"]
    assert r["files"] == {"kernels/scale.cuh": "kernels/scale.hpp"}
    assert edited.read_text() == "// hand fix\n"
    r = tproj(str(src), str(out), overwrite=True)
    assert "not_overwritten" not in r and "<<<" not in edited.read_text() and "launch" in edited.read_text()


def test_translate_project_keeps_unrelated_files(roots):
    src = make_project(roots)
    out = roots / "sycl"
    out.mkdir()
    (out / "main.cpp").write_text("mine")
    r = tproj(str(src), str(out))
    assert r["not_overwritten"] == ["main.cpp"] and (out / "main.cpp").read_text() == "mine"


def test_translate_project_hides_notes(roots):
    src = roots / "p"
    src.mkdir()
    (src / "a.cu").write_text("__global__ void k(float* v) { v[0] = __shfl_down(v[0], 1); }\n")
    r = tproj(str(src), str(roots / "out"))
    assert r["notes_hidden"] == 1 and "LEGACY-SHFL" not in codes(r)
    full = core.translate_project(str(src), str(roots / "out2"), include_notes=True)
    assert "LEGACY-SHFL" in codes(full)


def test_translate_project_relative_paths(roots, monkeypatch):
    make_project(roots)
    monkeypatch.chdir(roots)
    r = tproj("cuda", "out")
    assert Path(r["out_dir"]) == (roots / "out").resolve()


def test_translate_project_refuses_outside_allowlist(roots, tmp_path_factory):
    src = make_project(roots)
    other = tmp_path_factory.mktemp("elsewhere")
    with pytest.raises(core.PathRefused, match="outside the allowed"):
        server.translate_project(str(src), str(other / "out"))
    with pytest.raises(core.PathRefused, match="outside the allowed"):
        server.translate_project(str(make_project(other)), str(roots / "out"))


def test_relative_refusal_names_server_directory(roots, monkeypatch, tmp_path_factory):
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))
    with pytest.raises(core.PathRefused, match="relative paths resolve against the server's directory"):
        server.translate_project("cuda", str(roots / "out"))


def test_translate_project_refuses_dotdot_escape(roots):
    src = make_project(roots)
    with pytest.raises(core.PathRefused):
        server.translate_project(str(src), str(roots / ".." / "escaped"))


@pytest.mark.parametrize("out", ["", "sub", ".."])
def test_translate_project_never_writes_into_input(roots, out):
    src = make_project(roots)
    target = (src / out) if out else src
    before = sorted(p.relative_to(src) for p in src.rglob("*"))
    with pytest.raises(core.PathRefused, match="overlaps"):
        server.translate_project(str(src), str(target))
    assert sorted(p.relative_to(src) for p in src.rglob("*")) == before


def test_translate_project_default_root_is_cwd(tmp_path, monkeypatch, tmp_path_factory):
    monkeypatch.delenv(core.ROOTS_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    assert core.allowed_roots() == [tmp_path.resolve()]
    other = tmp_path_factory.mktemp("other")
    with pytest.raises(core.PathRefused):
        server.translate_project(str(make_project(other)), str(tmp_path / "out"))


def test_translate_project_multiple_roots(tmp_path_factory, monkeypatch):
    a, b = tmp_path_factory.mktemp("a"), tmp_path_factory.mktemp("b")
    monkeypatch.setenv(core.ROOTS_ENV, os.pathsep.join([str(a), str(b)]))
    assert len(tproj(str(make_project(a)), str(b / "out"))["files"]) == 2


def test_translate_project_errors(roots):
    with pytest.raises(core.InvalidInput, match="does not exist"):
        server.translate_project(str(roots / "missing"), str(roots / "out"))
    (roots / "empty").mkdir()
    with pytest.raises(core.InvalidInput, match="no CUDA"):
        server.translate_project(str(roots / "empty"), str(roots / "out"))
    (roots / "notes.txt").write_text("x")
    with pytest.raises(core.InvalidInput, match="not a CUDA"):
        server.translate_project(str(roots / "notes.txt"), str(roots / "out"))


# --------------------------------------------------------------------------- diagnostics catalog

@pytest.mark.parametrize("code", sorted(catalog.DIAGNOSTICS))
def test_catalog_entries(code):
    d = catalog.DIAGNOSTICS[code]
    assert d["level"] in ("note", "warning", "error") and d["meaning"] and d["fix"]


def test_catalog_covers_cu2sycl_codes():
    """Every code cu2sycl can emit has a fix."""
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


def test_group_orders_errors_first_and_caps_sites():
    items = [("warning", "W", "a.cu", i, "m") for i in range(1, 12)] + [("error", "E", "a.cu", 0, "bad")]
    groups, hidden = core.group(items)
    assert [g["code"] for g in groups] == ["E", "W"] and hidden == 0
    assert groups[0]["at"] == ["a.cu: bad"]
    assert groups[1]["n"] == 11 and len(groups[1]["at"]) == core.MAX_SITES + 1 and groups[1]["at"][-1] == "+3 more"


# --------------------------------------------------------------------------- check_compile

def ccomp(**kw) -> dict:
    return json.loads(server.check_compile(**kw))


def test_check_compile_no_compiler(monkeypatch):
    monkeypatch.setenv(compile_.COMPILER_ENV, "")
    monkeypatch.setattr(compile_.shutil, "which", lambda name: None)
    r = ccomp(sycl_source="int main() {}")
    assert r["ok"] is None and "no SYCL compiler" in r["error"]


def test_check_compile_missing_env_compiler(monkeypatch, tmp_path):
    monkeypatch.setenv(compile_.COMPILER_ENV, str(tmp_path / "nope" / "clang++"))
    assert ccomp(sycl_source="x")["ok"] is None


FAKE_CC = """\
import sys
from pathlib import Path
src = [a for a in sys.argv[1:] if a.endswith(".cpp")][0]
inc = sys.argv[sys.argv.index("-I") + 1]
assert Path(inc, "cu2sycl", "runtime.hpp").is_file(), inc
assert "-fsycl" in sys.argv and "-fsyntax-only" in sys.argv
text = Path(src).read_text()
nvptx = "-fsycl-targets=nvptx64-nvidia-cuda" in sys.argv
assert nvptx == ("-nocudalib" in sys.argv), sys.argv
if "NEEDS_FLAG" in text and "-DOK=1" not in sys.argv:
    print(f"{src}:1:1: error: OK undefined", file=sys.stderr)
    sys.exit(1)
if "BROKEN" in text:
    for i in range(30):
        print(f"{src}:{i + 1}:1: error: broken {i}", file=sys.stderr)
        print("    some context line", file=sys.stderr)
    print("30 errors generated.", file=sys.stderr)
    sys.exit(1)
"""


@pytest.fixture
def fake_cc(tmp_path, monkeypatch):
    script = tmp_path / "fake_cc.py"
    script.write_text(FAKE_CC)
    monkeypatch.setattr(compile_, "find_compiler", lambda: [sys.executable, str(script)])
    return script


def test_check_compile_source(fake_cc):
    sycl = tcuda(SAXPY)[1]
    assert ccomp(sycl_source=sycl) == {"ok": True, "compiler": "fake_cc.py", "target": "cpu"}
    assert ccomp(sycl_source=sycl, target="nvptx")["ok"]
    bad = ccomp(sycl_source="BROKEN")
    f = bad["failed"]["kernel.cpp"]
    assert bad["ok"] is False and f["errors"] == 30 and len(f["first"]) == compile_.MAX_ERRORS
    assert f["first"][0] == "kernel.cpp:1:1: error: broken 0"    # the first errors, not the tail


def test_check_compile_flags(fake_cc):
    assert ccomp(sycl_source="NEEDS_FLAG")["ok"] is False
    assert ccomp(sycl_source="NEEDS_FLAG", flags=["-DOK=1"])["ok"] is True


def test_check_compile_path(fake_cc, roots):
    out = roots / "sycl"
    tproj(str(make_project(roots)), str(out))
    assert ccomp(path=str(out)) == {"ok": True, "compiler": "fake_cc.py", "target": "cpu", "passed": 1}
    (out / "main.cpp").write_text("BROKEN")
    r = ccomp(path=str(out))
    assert r["ok"] is False and r["passed"] == 0 and list(r["failed"]) == ["main.cpp"]
    (out / "main.cpp").write_text("ok")
    # without a manifest every .cpp outside include/ is a unit
    (out / ".cu2sycl-manifest.json").unlink()
    (out / "extra.cpp").write_text("BROKEN")
    r = ccomp(path=str(out))
    assert r["passed"] == 1 and list(r["failed"]) == ["extra.cpp"]


def test_compile_units_skip_included_sources(roots):
    src = roots / "inc"
    src.mkdir()
    (src / "kernels.cu").write_text("__global__ void k(float* a) { a[threadIdx.x] = 0; }\n")
    (src / "main.cu").write_text('#include "kernels.cu"\nint main() { float* a; k<<<1, 1>>>(a); }\n')
    (src / "util.cpp").write_text("int u() { return 1; }\n")
    r = tproj(str(src), str(roots / "inc_out"))
    assert r["build"].endswith(" main.cpp util.cpp")       # kernels.cu is #included, not compiled


def test_translate_project_check_compiles_units(fake_cc, roots):
    src = str(make_project(roots))
    r = json.loads(server.translate_project(src, str(roots / "chk")))
    assert r["compile"] == {"ok": True} and "Syntax check passed" in r["next"]
    r = json.loads(server.translate_project(src, str(roots / "chk2"), check=False))
    assert "compile" not in r


def test_translate_project_check_uses_the_project_flags(fake_cc, roots):
    src = roots / "flagged"
    src.mkdir()
    (src / "main.cu").write_text("// NEEDS_FLAG\n" + SAXPY)
    r = json.loads(server.translate_project(str(src), str(roots / "f1")))
    assert r["compile"]["ok"] is False
    (src / "Makefile").write_text("NVCCFLAGS = -DOK=1\n")
    r = json.loads(server.translate_project(str(src), str(roots / "f2")))
    assert r["compile"] == {"ok": True} and "-DOK=1" in r["build"]


def test_check_compile_argument_validation(roots, tmp_path_factory):
    with pytest.raises(core.InvalidInput):
        server.check_compile()
    with pytest.raises(core.InvalidInput):
        server.check_compile(sycl_source="x", path=str(roots))
    with pytest.raises(core.PathRefused):
        server.check_compile(path=str(tmp_path_factory.mktemp("outside")))


# --------------------------------------------------------------------------- workflow guidance

def _says_keep_runtime(text: str) -> None:
    for s in ("sycl::default_selector_v", "in_order", "default stream", "Keep", "ONEAPI_DEVICE_SELECTOR"):
        assert s in text, s


def test_runtime_note_matches_runtime_header():
    """The queue description we give agents is what cu2sycl's runtime really does."""
    hdr = core.RUNTIME_HEADER.read_text(encoding="utf-8")
    assert "default_queue()" in hdr
    assert "sycl::default_selector_v" in hdr
    assert "sycl::property::queue::in_order()" in hdr
    _says_keep_runtime(core.RUNTIME_NOTE)


def test_project_result_carries_runtime_note(roots):
    _says_keep_runtime(tproj(str(make_project(roots)), str(roots / "sycl"))["runtime"])


def test_guide_and_prompt():
    g = server.guide()
    assert g.index("**Translate first.**") < 300 and "translate_project(path, out_dir)" in g
    _says_keep_runtime(g)
    for word in ("textures", "cuBLAS", "Thrust", "cuDNN", "dynamic parallelism", "PTX", "--warp=fast"):
        assert word in g
    p = server.port_cuda_project("src", "out")
    assert "First call translate_project(path='src', out_dir='out')" in p and server.GUIDE_URI in p


def test_build_one_command_per_program(roots):
    src = roots / "variants"
    src.mkdir()
    (src / "common.cu").write_text("__global__ void k(int* a) { a[threadIdx.x] = 1; }\n")
    (src / "main.cu").write_text("int main() { return 0; }\n")
    (src / "main-um.cu").write_text("// int main() in a comment\nint main(int argc, char** argv) { return 0; }\n")
    r = tproj(str(src), str(roots / "variants_out"))
    assert r["build"] == [core.BUILD + "common.cpp main-um.cpp", core.BUILD + "common.cpp main.cpp"]
