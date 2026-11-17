# Porting CUDA to SYCL with cu2sycl

1. **Translate first.** Call `translate_project(path, out_dir)` on the whole CUDA
   source directory (or one `.cu` file) before changing anything by hand. Its
   cross-file analysis threads `threadIdx`, `__shared__` and `__constant__` through
   helpers in other files; a manual or file-by-file port gets this wrong.
2. **Fix the diagnostics.** Each code in the result comes with its `fix`. `errors`
   cannot be expressed in SYCL as written; `warnings` need review. `UNTRANSLATED`
   lists CUDA names still in the output. Edit the SYCL output, or fix the CUDA source
   and translate again. A re-run never overwrites files you edited unless you pass
   `overwrite=true`.
3. **Keep the runtime.** `include/cu2sycl/*.hpp` and the generated
   `cu2sycl::default_queue()`/`cu2sycl::launch` code are part of the port.
   `default_queue()` is an `in_order` `sycl::queue` on `sycl::default_selector_v`,
   with CUDA default stream semantics. Each stream is another in-order queue on the
   same device. Pick the device with `ONEAPI_DEVICE_SELECTOR` (e.g. `opencl:cpu`,
   `cuda:gpu`).
4. **Build and test.** Run the result's `build` command in `out_dir` (only
   compilation units; an `#include`d `.cu` is not compiled alone) with the
   original build's `-D`/`-I` flags; for NVIDIA add
   `-fsycl-targets=nvptx64-nvidia-cuda`. `compile` holds syntax-check errors when
   a compiler is set up. Then run the program's own tests.

**Not supported** (port by hand): textures/surfaces, dynamic parallelism,
grid-wide cooperative groups, cuFFT/cuRAND/cuSPARSE/thrust (use oneMKL/oneDPL),
inline PTX, the driver API, CUDA graphs. cuBLAS (handles, GEMM family), CUB
(block scan/reduce/load/store, device reduce/scan/sort) and `__half`/bf16 are
covered by shims in `include/cu2sycl`; `UNTRANSLATED` lists what they miss.

**Approximated:**
- Warp masks are taken as full (PARTIAL-MASK).
- `__activemask()` is taken as the full warp.
- `__CUDA_ARCH__` checks become device-only.

**Flags** (defaults are CUDA-exact):
- `--warp=fast`: raw sub-group shuffles.
- `--index-type=native`: `size_t` indices.
- `--shared=accessor`: portable `local_accessor` instead of the DPC++ `group_local_memory` extension.
- `--plain-launch`: plain `q.parallel_for`.
- `--no-unroll`: no added `#pragma unroll`.
