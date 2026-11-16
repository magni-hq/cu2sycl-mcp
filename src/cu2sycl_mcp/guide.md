# Porting a CUDA project to SYCL with cu2sycl

**Default workflow: call `translate_project` first, then review and fix its output.**
Do not start by porting files by hand. Run the translator on the whole CUDA source
directory, then spend your effort on the diagnostics and on testing. This is faster
than a manual port, and it gets cross-file details right that are easy to miss by
hand.

cu2sycl translates CUDA C++ (runtime API) into standard SYCL 2020. The output keeps
the original formatting and comments and needs only the small header-only runtime
`cu2sycl/runtime.hpp`.

## 1. Translate the whole tree, first

Call `translate_project(path=<cuda source dir>, out_dir=<new dir>)` before anything
else. Use it for every multi-file port. Don't translate file by file: cross-file
analysis is what threads `threadIdx`, `__shared__` and `__constant__` state through
helper functions defined in other files and headers.

`.cu` becomes `.cpp`, `.cuh` becomes `.hpp`, other headers keep their names, and
`include/cu2sycl/*.hpp` is written next to them. The output directory must not
overlap the input directory. The result lists every file with its warning and
error counts, then the diagnostics, the `-I` include directory, and next steps.

Use `translate_cuda` only for a single self-contained snippet.

Defaults are CUDA-faithful. Switches:
- `warp="fast"`: raw SYCL sub-group shuffles (drop CUDA's out-of-range semantics).
- `index_type="native"`: `size_t` thread indices instead of 32-bit unsigned.
- `shared="accessor"`: portable `local_accessor` instead of DPC++ `group_local_memory`.
- `plain_launch=True`: plain `q.parallel_for`/`q.memcpy` instead of `cu2sycl::launch`.
- `no_unroll=True`: no added `#pragma unroll`.

## 2. Keep the runtime header and its queue

`include/cu2sycl/runtime.hpp` is part of the translation. Keep it, along with the
generated `cu2sycl::default_queue()` / `cu2sycl::launch` code. Don't replace them
with your own queue setup. What it creates:

- `cu2sycl::default_queue()` is a `sycl::queue` on the device picked by
  `sycl::default_selector_v`, created with `sycl::property::queue::in_order()`.
  Commands run in submission order, like CUDA's default stream.
- Each `cudaStream_t` becomes another in-order `sycl::queue` on the same device and
  context. `cudaDeviceSynchronize` waits for all of them.
- To run on a different device, set `ONEAPI_DEVICE_SELECTOR` at run time (for
  example `ONEAPI_DEVICE_SELECTOR=opencl:cpu` or `cuda:gpu`). Don't edit the code.

## 3. Work through the diagnostics

Errors mean the construct cannot be expressed in SYCL; warnings mean review is
needed; notes are informational. Call `explain_diagnostic(code)` for each distinct
code. The output also carries the diagnostics as inline `// cu2sycl:` comments at
the affected lines. Fixing the CUDA source and re-running `translate_project` keeps
the port regenerable. Small, local fixes can be made in the SYCL output directly.

`UNKNOWN-KERNEL` usually means a file is missing from the translated tree.

Call `list_supported_features` to see what cu2sycl cannot translate: textures and
surfaces, dynamic parallelism, grid-wide cooperative groups, cuBLAS, cuFFT, cuRAND,
thrust and CUB, inline PTX, the driver API, `__half` arithmetic. Code that uses
these needs rewriting, either in the CUDA source before translating or in the
output (for example cuBLAS → oneMKL, thrust → oneDPL).

## 4. Compile and run

```
icpx -fsycl -I <out_dir>/include <out_dir>/*.cpp -o app                    # CPU / Intel GPU
clang++ -fsycl -fsycl-targets=nvptx64-nvidia-cuda -I <out_dir>/include ...  # NVIDIA via DPC++
```

`check_compile(out_dir=...)` runs a syntax check if a SYCL compiler is installed
(`icpx` on PATH, or `CU2SYCL_SYCLCXX`). Then run the program's own tests and
compare the results with the CUDA build.
