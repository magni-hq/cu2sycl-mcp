# Porting a CUDA project to SYCL with cu2sycl

cu2sycl translates CUDA C++ (runtime API) into standard SYCL 2020. The output keeps
the original formatting and comments and needs only the small header-only runtime
`cu2sycl/runtime.hpp`.

## 1. Check the project fits

Call `list_supported_features`. Search the sources for what cu2sycl cannot translate:
textures/surfaces, `<<<` launches inside `__global__`/`__device__` code (dynamic
parallelism), `grid_group`/`this_grid().sync()`, cuBLAS/cuFFT/cuRAND/thrust/CUB,
inline `asm(...)` PTX, the driver API (`cu*` functions), `__half` arithmetic. These
need to be rewritten in the CUDA source first, or replaced by hand afterwards
(for example cuBLAS by oneMKL, thrust by oneDPL).

## 2. Translate the whole tree at once

Use `translate_project(path=<cuda source dir>, out_dir=<new dir>)`, not file by
file: cross-file analysis is what threads `threadIdx`, `__shared__` and
`__constant__` state through helper functions defined in other files and headers.
`.cu` becomes `.cpp`, `.cuh` becomes `.hpp`, other headers keep their names, and
`include/cu2sycl/*.hpp` is written next to them. The output directory must not
overlap the input directory.

Defaults are CUDA-faithful. Switches:
- `warp="fast"`: raw SYCL sub-group shuffles (drop CUDA's out-of-range semantics).
- `index_type="native"`: `size_t` thread indices instead of 32-bit unsigned.
- `shared="accessor"`: portable `local_accessor` instead of DPC++ `group_local_memory`.
- `plain_launch=True`: plain `q.parallel_for`/`q.memcpy` instead of `cu2sycl::launch`.
- `no_unroll=True`: no added `#pragma unroll`.

## 3. Work through the diagnostics

Errors mean the construct cannot be expressed in SYCL; warnings mean review is
needed; notes are informational. Call `explain_diagnostic(code)` for each distinct
code. The output also carries the diagnostics as inline `// cu2sycl:` comments at
the affected lines. Prefer fixing the CUDA source and re-translating over
hand-editing the output, so the port can be regenerated.

`UNKNOWN-KERNEL` usually means a file is missing from the translated tree.

## 4. Compile and run

```
icpx -fsycl -I <out_dir>/include <out_dir>/*.cpp -o app                    # CPU / Intel GPU
clang++ -fsycl -fsycl-targets=nvptx64-nvidia-cuda -I <out_dir>/include ...  # NVIDIA via DPC++
```

`check_compile(out_dir=...)` runs a syntax check if a SYCL compiler is installed
(`icpx` on PATH, or `CU2SYCL_SYCLCXX`). Then run the program's own tests and
compare results against the CUDA build.
