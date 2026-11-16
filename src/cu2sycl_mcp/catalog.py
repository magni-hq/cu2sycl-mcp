"""Static knowledge about cu2sycl: diagnostic codes and the supported CUDA feature set.

The codes and their wording follow the diagnostics emitted by cu2sycl
(``cu2sycl/analysis.py`` and ``cu2sycl/translate.py``).
"""
from __future__ import annotations

import re

DIAGNOSTICS: dict[str, dict[str, str]] = {
    "SHM-GROUPLOCAL": {
        "level": "note",
        "meaning": "A __shared__ array could not be hoisted to a local_accessor at the launch site "
                   "(for example its size depends on a deduced template parameter), so it is allocated "
                   "inside the kernel with sycl::ext::oneapi::group_local_memory. The device function "
                   "receives the nd_item to reach its group.",
        "fix": "Nothing is required when compiling with DPC++/icpx (the default --shared group-local mode). "
               "For portable SYCL 2020 output, make the array size a constant known at the launch site, "
               "then translate with shared='accessor'.",
    },
    "HD-IMPLICIT": {
        "level": "warning",
        "meaning": "A __host__ __device__ function uses device-only state (threadIdx, __shared__, "
                   "__constant__/__device__ globals). cu2sycl adds implicit parameters for the device "
                   "path, so the host overload no longer has what it needs.",
        "fix": "Split the function into a __device__ version and a host version, or pass the device-only "
               "values in as ordinary parameters before translating.",
    },
    "MANAGED-GLOBAL": {
        "level": "warning",
        "meaning": "A __managed__ global variable is translated to a device symbol. SYCL has no managed "
                   "global variables, so host code cannot read or write it directly.",
        "fix": "Replace the __managed__ global with memory from cudaMallocManaged (translated to "
               "sycl::malloc_shared), or copy to/from the symbol explicitly with cudaMemcpyToSymbol / "
               "cudaMemcpyFromSymbol around host accesses.",
    },
    "DYN-PARALLELISM": {
        "level": "error",
        "meaning": "A kernel is launched from device code (CUDA dynamic parallelism). SYCL cannot launch "
                   "kernels from inside a kernel.",
        "fix": "Restructure the algorithm so the host launches the child kernels (for example one launch "
               "per level, or a single flattened launch over all work items), then translate again.",
    },
    "COOP-GRID": {
        "level": "error",
        "meaning": "A grid-wide cooperative-groups construct (grid_group, this_grid, grid.sync, "
                   "multi-grid) has no SYCL 2020 equivalent.",
        "fix": "Split the kernel at each grid.sync() into separate kernel launches; the in-order queue "
               "provides the grid-wide barrier between them.",
    },
    "DEVICE-API": {
        "level": "warning",
        "meaning": "A CUDA runtime API call (cudaMalloc, cudaMemcpyAsync, ...) appears in device code. "
                   "SYCL device code cannot call the runtime.",
        "fix": "Move the call to host code, or pre-allocate the memory on the host and pass a pointer "
               "into the kernel.",
    },
    "LEGACY-SHFL": {
        "level": "note",
        "meaning": "A deprecated non-_sync warp shuffle (__shfl, __shfl_down, ...) was translated as its "
                   "_sync form with a full mask.",
        "fix": "No action needed. Optionally update the CUDA source to the __shfl_*_sync forms.",
    },
    "PARTIAL-MASK": {
        "level": "warning",
        "meaning": "A warp intrinsic uses a mask that cu2sycl cannot prove is the full warp. SYCL "
                   "sub-group operations always involve the whole sub-group, so the mask is treated as full.",
        "fix": "Check that all 32 lanes reach the call (no divergence before it). If only some lanes "
               "participate, restructure so every lane calls the intrinsic and inactive lanes "
               "contribute an identity value. A full-mask literal or a named full-mask constant "
               "(FULL_MASK, 0xffffffff) avoids the warning.",
    },
    "ACTIVEMASK": {
        "level": "warning",
        "meaning": "__activemask() is replaced by 0xffffffff: SYCL cannot query which sub-group lanes are "
                   "active.",
        "fix": "Make sure the code calls __activemask() only where the whole warp is converged, or "
               "rewrite the logic to not depend on the active-lane set.",
    },
    "UNSUPPORTED-WARP": {
        "level": "warning",
        "meaning": "A warp-level intrinsic outside the supported set (shuffles, ballot/any/all/uni, "
                   "__match_any/all_sync, __reduce_*_sync, __syncwarp, __activemask) has no SYCL "
                   "equivalent and was left untranslated.",
        "fix": "Replace it in the CUDA source with ballot/shuffle based code, or hand-edit the SYCL "
               "output using sycl::sub_group operations.",
    },
    "NOOP": {
        "level": "note",
        "meaning": "A CUDA runtime API call with no SYCL meaning (cache configuration, cudaSetDevice(0), "
                   "profiler start/stop, ...) was removed and evaluates to success (0).",
        "fix": "No action needed unless the program relied on a side effect of that call.",
    },
    "DEVICE-ATTR": {
        "level": "warning",
        "meaning": "cudaDeviceGetAttribute was called with an attribute that SYCL cannot query; the "
                   "result is set to 0.",
        "fix": "Check how the value is used. Replace it with a sensible constant, or query a related "
               "property with sycl::device::get_info in the SYCL output.",
    },
    "UNSUPPORTED-API": {
        "level": "warning",
        "meaning": "A CUDA runtime API function is not translated and stays in the output, which will not "
                   "compile without CUDA headers.",
        "fix": "Rewrite the call with an equivalent supported API in the CUDA source (for example use "
               "cudaMemcpy instead of an unusual variant), or replace it by hand in the SYCL output.",
    },
    "LAUNCH-CONFIG": {
        "level": "error",
        "meaning": "A kernel launch <<<...>>> has no grid/block configuration that cu2sycl could parse.",
        "fix": "Write the launch as kernel<<<grid, block[, shmem[, stream]]>>>(args) with explicit "
               "grid and block expressions.",
    },
    "UNKNOWN-KERNEL": {
        "level": "warning",
        "meaning": "A kernel is launched but its definition was not among the translated sources, so "
                   "cu2sycl cannot tell which implicit parameters (nd_item, shared memory, symbols) it needs.",
        "fix": "Translate the file that defines the kernel together with the launching file (use "
               "translate_project on the whole source tree) so cross-file analysis can see it.",
    },
    "LAUNCH-EXPR": {
        "level": "warning",
        "meaning": "A kernel launch is used inside an expression (for example as an operand of a comma "
                   "or ternary operator). The translation may not be valid there.",
        "fix": "Move the launch into its own statement.",
    },
    "DYN-SMEM-SIZE": {
        "level": "warning",
        "meaning": "The kernel uses extern __shared__ (dynamic shared memory) but the launch passes no "
                   "shared-memory size, so a 1-element allocation is used.",
        "fix": "Pass the dynamic shared-memory size as the third launch parameter: "
               "kernel<<<grid, block, bytes>>>(...). Verify the CUDA program does this too; a missing size "
               "is also a bug in CUDA.",
    },
    "CUDA-ARCH": {
        "level": "warning",
        "meaning": "A preprocessor condition compares __CUDA_ARCH__ with a version number. SYCL has no "
                   "architecture version macro, so the comparison is replaced by "
                   "defined(__SYCL_DEVICE_ONLY__): the device branch is always taken.",
        "fix": "Check that the device branch is correct for every target you build for. If the "
               "fallback branch matters, select it with your own macro.",
    },
}

LEVELS = {
    "note": "Informational: the translation is complete and correct; the note explains a choice.",
    "warning": "The output compiles in most cases but needs review, or a construct was approximated.",
    "error": "The construct cannot be expressed in SYCL; the output will not compile or run correctly "
             "until the CUDA source is restructured.",
}

FEATURES: dict[str, object] = {
    "supported": [
        "__global__/__device__/__host__ functions, templates, lambdas, functors, classes with device methods",
        "Kernel launches <<<grid, block, shmem, stream>>> (1-D/2-D/3-D, inferred smallest nd_range)",
        "threadIdx/blockIdx/blockDim/gridDim/warpSize, global-id idiom recognition",
        "Implicit state threading through device-function call chains, across files and headers",
        "__shared__ arrays (static and extern/dynamic, aliased, volatile), __constant__ and __device__ globals",
        "__syncthreads, __syncthreads_count/and/or, __threadfence variants",
        "Warp shuffles (exact out-of-range and width semantics), ballot, vote, reduce intrinsics",
        "cooperative_groups thread_block, thread_block_tile, tiled_partition, reduce, coalesced_threads",
        "Atomics (atomicAdd/Sub/Min/Max/And/Or/Xor/Exch/CAS/Inc/Dec) on global and shared memory",
        "Math functions mapped to SYCL builtins when types are proven; CUDA vector types and dim3",
        "Runtime API: cudaMalloc/Free/Memcpy/Memset (incl. Async, 2-D, ToSymbol/FromSymbol), "
        "cudaMallocHost/Managed, streams, events and elapsed time, device properties, error checking",
        "cuComplex.h (cu2sycl/cucomplex.hpp) and cuda_fp8.h conversions (cu2sycl/fp8.hpp)",
        "Preprocessor: #if 0 regions, __CUDA_ARCH__, macros containing CUDA constructs",
    ],
    "unsupported": [
        "Textures and surfaces",
        "Dynamic parallelism (kernel launches from device code)",
        "Grid-wide cooperative groups (grid_group, this_grid().sync(), multi-grid)",
        "CUDA libraries: cuBLAS, cuFFT, cuRAND, cuSPARSE, thrust, CUB, NCCL",
        "Inline PTX (asm volatile)",
        "The CUDA driver API (cu* functions, modules, contexts)",
        "__half / half arithmetic and fp8 arithmetic (fp8 conversions are supported)",
        "__constant__ variable templates",
        "CUDA graphs",
    ],
    "approximated": [
        "Warp masks are assumed to be full; a partial mask produces a PARTIAL-MASK warning",
        "__activemask() is assumed to be the full warp",
        "__CUDA_ARCH__ version comparisons become device-only checks",
        "Overloaded device functions share implicit parameters by name (no full C++ semantic analysis)",
    ],
    "options": {
        "warp": "faithful (default): CUDA-exact shuffle semantics; fast: raw SYCL sub-group operations",
        "index_type": "faithful (default): 32-bit unsigned thread indices like CUDA; native: size_t",
        "shared": "group-local (default): group_local_memory (DPC++ extension); accessor: portable "
                  "SYCL 2020 local_accessor hoisted to the launch",
        "plain_launch": "emit q.parallel_for/q.submit/q.memcpy instead of the event-free cu2sycl::launch wrappers",
        "no_unroll": "do not add '#pragma unroll' to constant loops over per-thread arrays",
    },
    "compilers": "Output targets SYCL 2020 compilers: Intel oneAPI icpx and open-source DPC++ clang++ "
                 "(-fsycl), on CPU, Intel GPU and NVIDIA (nvptx64) targets.",
}


def explain(code: str) -> dict:
    # accept "[PARTIAL-MASK]", "partial_mask", "partial mask" ...
    key = re.sub(r"[\s_]+", "-", code.strip().strip("[]").strip()).upper()
    if key in DIAGNOSTICS:
        d = DIAGNOSTICS[key]
        return {"code": key, "known": True, **d, "level_meaning": LEVELS[d["level"]]}
    return {
        "code": key,
        "known": False,
        "message": f"'{code}' is not a cu2sycl diagnostic code.",
        "known_codes": sorted(DIAGNOSTICS),
    }
