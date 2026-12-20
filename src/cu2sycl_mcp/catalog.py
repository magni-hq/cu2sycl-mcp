"""cu2sycl diagnostic codes: what each means and how to fix it.

The codes follow the diagnostics emitted by cu2sycl (``cu2sycl/analysis.py`` and
``cu2sycl/translate.py``), plus UNTRANSLATED, RESIDENCY, SPIN-WAIT and INLINE-PTX (and
ACTIVEMASK when cu2sycl does not report it), which cu2sycl-mcp adds. Results carry
the ``fix`` text next to each code; ``meaning`` documents the code for maintainers.
"""
from __future__ import annotations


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
    "WARP-WIDTH": {
        "level": "note",
        "meaning": "With --sub-group-size N, says whether this kernel runs with N-lane sub-groups or keeps "
                   "32 lanes, and why.",
        "fix": "No action needed. To let a kernel switch, write its lane-dependent code in terms of "
               "warpSize, or name the project's own constant with --warp-size-symbol.",
    },
    "ACTIVEMASK": {
        "level": "warning",
        "meaning": "__activemask() is exact only on NVIDIA targets; elsewhere it returns 0xffffffff, "
                   "since SYCL cannot query which sub-group lanes are active (counts of active lanes "
                   "become the full sub-group).",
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
        "fix": "Check how the value is used. Query a related property with sycl::device::get_info in "
               "the SYCL output; do not hard-code a per-GPU limit, since it differs between devices.",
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
    "UNTRANSLATED": {
        "level": "warning",
        "meaning": "A CUDA name (runtime or library API, texture, __half, kernel syntax) is still in "
                   "the output: cu2sycl does not support it or could not parse the code around it. "
                   "Reported by cu2sycl-mcp, which scans the translated text.",
        "fix": "Lines are in the output file. Port by hand: cuFFT/cuRAND/cuSPARSE and cuBLAS beyond "
               "the include/cu2sycl shim -> oneMKL, thrust -> oneDPL, CUB beyond the shim -> SYCL "
               "group algorithms, textures -> plain loads, NVRTC/driver-API kernels -> ordinary "
               "kernels compiled into the program. "
               "Leftover __global__/threadIdx/<<< means cu2sycl could not parse that code (simplify "
               "it and re-translate) or it sits in an inactive #if branch (ignore).",
    },
    "CXX20": {
        "level": "note",
        "meaning": "The source uses C++20 (concepts, requires); the translation keeps it.",
        "fix": "Build with -std=c++20 (translate_project's build command already does).",
    },
    "INLINE-PTX": {
        "level": "warning",
        "meaning": "A device function contains inline assembly (PTX). cu2sycl keeps it as written; it "
                   "compiles only for NVIDIA targets. Reported by cu2sycl-mcp from the CUDA source.",
        "fix": "For other devices rewrite it in C++ (carry chains with 64-bit or unsigned __int128 "
               "arithmetic, funnel shifts with shifts, lane/warp registers with sub_group queries); "
               "keep the asm under #if defined(__NVPTX__) only as an NVIDIA fast path.",
    },
    "SAME-NAME": {
        "level": "warning",
        "meaning": "A non-static kernel or device function is defined in several compilation units. "
                   "cu2sycl analyses the project as one program, so the definitions can be merged. "
                   "Reported by cu2sycl-mcp from the CUDA source.",
        "fix": "If these files are separate programs (one main each), translate each program on its "
               "own (translate_project on a directory holding only its files). If they are one "
               "program, CUDA would not link either: make all but one static.",
    },
    "DEVICE-RECURSION": {
        "level": "warning",
        "meaning": "A device function calls itself. SYCL device code cannot recurse; DPC++ rejects it.",
        "fix": "Rewrite it as a loop, or with an explicit stack in a fixed-size local array, then "
               "translate again.",
    },
    "DEVICE-VIRTUAL": {
        "level": "error",
        "meaning": "A virtual function is called in device code. SYCL device code has no virtual dispatch.",
        "fix": "Replace the class hierarchy in device code with a type tag and a switch, or with "
               "templates (one kernel per concrete type).",
    },
    "HOST-MAPPED": {
        "level": "warning",
        "meaning": "cudaHostGetDevicePointer on pageable host memory: the device can reach it only "
                   "where it supports system USM.",
        "fix": "Allocate the buffer with cudaHostAlloc/cudaMallocHost (translated to host USM), or "
               "check the call's status and fall back to a device copy.",
    },
    "LAUNCH-PP": {
        "level": "warning",
        "meaning": "A kernel launch has #if/#ifdef lines between its arguments; every argument is kept "
                   "as written.",
        "fix": "Check that the launch passes the right arguments in the configuration you build. "
               "Simplest: move the #if outside the launch, with one full launch per branch.",
    },
    "NOT-CXX": {
        "level": "warning",
        "meaning": "A file could not be tokenised as C/C++ (for example a generated or non-C++ file "
                   "with a C++ extension), so it was not translated.",
        "fix": "If it is part of the program, port it by hand; otherwise ignore it.",
    },
    "UNSUPPORTED-LIB": {
        "level": "error",
        "meaning": "A CUDA library (or part of one) that cu2sycl has no SYCL mapping for; its calls are "
                   "left in the output.",
        "fix": "Port those calls by hand, on the device: cuDNN -> oneDNN, NCCL -> oneCCL, CUB "
               "device-wide algorithms the shim lacks -> oneDPL or SYCL group algorithms, sparse "
               "cuSOLVER -> oneMKL sparse or a device solver. translate_project and translate_cuda "
               "report these per library in hand_port instead of as diagnostics.",
    },
    "COND-SYMBOL": {
        "level": "note",
        "meaning": "A __device__/__constant__ symbol exists only when certain macros are defined; the "
                   "translation targets the build without them, so its uses under that condition get "
                   "no implicit parameter.",
        "fix": "If the program is built with those macros, translate with the same -D definitions "
               "in effect (define them in the source or pass them on), or pass the symbol by hand.",
    },
    "HD-ITEM-LINEAR": {
        "level": "warning",
        "meaning": "A function queries its nd_item itself, and a kernel that reaches it uses warp "
                   "operations with a multi-dimensional block, so it is launched with the block "
                   "flattened: there threadIdx.x is the linear thread index and threadIdx.y/.z are 0.",
        "fix": "Pass the thread indices into the function as parameters, or rebuild them from the "
               "linear index with the block's dimensions.",
    },
    "KERNEL-PTR": {
        "level": "note",
        "meaning": "The address of a kernel is taken; it now names the host launch stub that cu2sycl "
                   "generates for that kernel.",
        "fix": "Nothing to do if the pointer is only launched or compared; code that passes it to "
               "cudaFuncGetAttributes-style queries needs a hand port.",
    },
    "VAR-TEMPLATE-SYMBOL": {
        "level": "warning",
        "meaning": "A templated __constant__/__device__ variable is used with the kernel's template "
                   "parameters; the launch assumes the kernel's parameter names match.",
        "fix": "Check that the launch passes the right specialisation; if not, name the variable "
               "with explicit template arguments in the kernel.",
    },
    "RESIDENCY": {
        "level": "warning",
        "meaning": "The code asks how many threads or blocks fit on a multiprocessor at once (occupancy). "
                   "SYCL has no such query; cu2sycl's runtime returns an estimate. Reported by "
                   "cu2sycl-mcp from the CUDA source.",
        "fix": "Keep the runtime's estimate or derive the value from sycl::device::get_info "
               "(max_compute_units, max_work_group_size); never hard-code a per-GPU figure, it differs "
               "between GPUs. If correctness needs every work-group resident at once (see SPIN-WAIT), "
               "size the grid so it stays below that bound on any device.",
    },
    "SPIN-WAIT": {
        "level": "warning",
        "meaning": "A device loop waits for memory that another thread or block writes (a flag, lock "
                   "or counter). SYCL guarantees no forward progress between work-groups, or between "
                   "lanes of a sub-group. Reported by cu2sycl-mcp from the CUDA source.",
        "fix": "It hangs if the writer is not running: launch no more work-groups than can be resident "
               "at once (see RESIDENCY), or split the kernel at the wait into separate launches. Take a "
               "lock with one lane per sub-group. Run the tests with a timeout.",
    },
    "CUDA-ARCH": {
        "level": "warning",
        "meaning": "A preprocessor condition compares __CUDA_ARCH__ with a version number. SYCL has no "
                   "architecture version macro, so the comparison is replaced by "
                   "defined(__SYCL_DEVICE_ONLY__): the device branch is always taken.",
        "fix": "Check that the device branch is correct for every target you build for. If the "
               "fallback branch matters, select it with your own macro.",
    },
    "VERSION-GUARD": {
        "level": "warning",
        "meaning": "A preprocessor condition tests CUDA_VERSION/CUDART_VERSION/__CUDACC_VER_*__, which "
                   "the SYCL build does not define, so the pre-version branch is kept.",
        "fix": "Usually nothing: the kept branch is translated like any other code. Act only if it fails "
               "to compile or its tests fail; then make the CUDA source take the newer branch and "
               "translate again.",
    },
    "ID-RANGE-INT": {
        "level": "warning",
        "meaning": "A launch may have more than INT_MAX work-items; DPC++ assumes global ids fit in an "
                   "int and aborts such a launch at run time.",
        "fix": "Build with -fno-sycl-id-queries-fit-in-int if the launch really is that large.",
    },
    "LAUNCH-WRAPPER": {
        "level": "warning",
        "meaning": "A host function that launches a kernel passed to it (a launch wrapper) could not be "
                   "inlined at a call site, so that launch is not translated.",
        "fix": "Call the kernel directly with <<<...>>> at that site, or make the kernel argument a "
               "known __global__ function, then translate again.",
    },
    "FNPTR-RUNTIME": {
        "level": "error",
        "meaning": "Device code calls through a function pointer whose value is only known at run time; "
                   "SYCL device code cannot call through function pointers.",
        "fix": "Make the function a template parameter, a constexpr table, or a switch over an enum, "
               "then translate again.",
    },
    "FNPTR-UNTYPED": {
        "level": "warning",
        "meaning": "The address of a device function that needs implicit parameters (nd_item, local "
                   "memory) is taken through a pointer type cu2sycl cannot see, so calls through it do "
                   "not pass them.",
        "fix": "Declare the pointer with a typedef/using of the function type, or call the function "
               "directly, then translate again.",
    },
}
