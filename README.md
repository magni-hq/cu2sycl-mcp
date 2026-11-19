# cu2sycl-mcp

An [MCP](https://modelcontextprotocol.io) server that lets AI assistants such as
Claude Code and Claude Desktop port CUDA code to SYCL 2020 with
[cu2sycl](https://github.com/amw720386/cuda-to-sycl), a CUDA → SYCL
source-to-source translator.

The server is a thin wrapper: all translation is done by the `cu2sycl` package.
It runs over stdio.

## Does it help?

Yes, on large projects. In the latest pre-registered evaluation, agents ported fresh,
sealed CUDA code that nobody had tuned on: 10 projects of 1k–22k lines and 15 programs of
275–1.6k lines. Each was ported three ways: by an agent alone ("raw"), by an agent with
this server available, and by an agent told to call `translate_project` first. Every port
was built and run next to CUDA on an NVIDIA L4, and counted only if its output matched
CUDA's
([full results](https://github.com/amw720386/cuda-to-sycl/blob/main/bench/results/agentport.md),
"Final evaluation 4"):

| set | arm | ports that match CUDA | speed vs CUDA (geomean) | agent minutes (median) | tokens (median) |
|---|---|---|---|---|---|
| large (10) | raw agent | 8 | 0.89x | 7.3 | 176k |
| large (10) | agent + this server | **10** | 1.13x | 7.2 | 129k |
| large (10) | agent, translate first | 9 | 1.10x | **4.8** | **127k** |
| small (15) | raw agent | 15 | 0.96x | 3.3 | 95k |
| small (15) | agent + this server | 15 | **1.01x** | 3.3 | 98k |
| small (15) | agent, translate first | 15 | 0.95x | **2.3** | 102k |

On large projects, agents using the server got more ports right, produced faster code and
used about 27% fewer tokens. On small programs all three were correct. The evaluation
before this one showed the same ordering on large projects (raw 6, server 7,
translate-first 9 of 10). The sets are small, so read the differences as indicative, not
conclusive.

## Tools

| tool | what it does |
|---|---|
| `translate_project(path, out_dir, flags=[], overwrite=false, check=true)` | The main tool. Translates a CUDA directory (cross-file analysis) or a single `.cu` file and writes the SYCL tree plus `include/cu2sycl/` to `out_dir`. Returns the files written, library calls to port by hand (`hand_port`, per library), diagnostics grouped by code with a fix for each, the `build` command (only the compilation units: a `.cu` that another file `#include`s is not compiled on its own), files it did not translate (build files, data), and next steps. With a SYCL compiler configured, it also syntax-checks the build units and returns any errors in `compile`, so one call ends in either "syntax check passed" or the errors left to fix. |
| `translate_cuda(source, filename="kernel.cu", flags=[])` | Translates a CUDA snippet passed as text, without file access. Returns a one-line JSON header (diagnostics with fixes), a blank line, then the SYCL source. |
| `check_compile(path="", sycl_source="", target="cpu"\|"nvptx", flags=[])` | Syntax-checks a translated directory (its build units), a `.cpp` file or SYCL text with a local SYCL compiler, if one is installed. Returns the first errors of each failing file. |

There is also a resource, `cu2sycl://guide` (how to port a CUDA project, and what
cu2sycl cannot translate), and a prompt, `port_cuda_project(path, out_dir)`.

`flags` are the cu2sycl command-line translation flags. The defaults are CUDA-exact:

| flag | effect |
|---|---|
| `--warp=fast` | raw SYCL sub-group shuffles instead of CUDA-exact out-of-range semantics |
| `--index-type=native` | `size_t` thread indices instead of 32-bit unsigned |
| `--shared=accessor` | portable `local_accessor` instead of DPC++ `group_local_memory` |
| `--plain-launch` | `q.parallel_for`/`q.memcpy` instead of the event-free `cu2sycl::launch` wrappers |
| `--no-unroll` | no added `#pragma unroll` |

### Designed for agents

* **Small context cost.** About 680 tokens (o200k) of tool schemas and instructions
  are loaded on every turn. Results are compact JSON text with no duplicate structured
  copy. Diagnostics are grouped by code and carry their fix, so no follow-up call is
  needed. A test pins these budgets.
* **Translate first.** The instructions and descriptions tell assistants to call
  `translate_project` first, then fix what it reports, rather than porting by hand.
  They also say to keep the cu2sycl runtime: its default queue is an in-order
  `sycl::queue` on `sycl::default_selector_v`, matching CUDA's default stream. The
  device is chosen at run time with `ONEAPI_DEVICE_SELECTOR`.
* **Nothing silently left over.** The translated text is scanned for CUDA that
  cu2sycl does not handle. cu2sycl's plain-SYCL shims cover most of cuBLAS,
  cuSPARSE, dense cuSOLVER, cuFFT, cuRAND, Thrust, CUB and WMMA. Library calls they
  miss, and libraries with no shim (cuDNN, NCCL, NVRTC, the driver API), come back
  in `hand_port`: one entry per library with the calls, the first line in each
  output file and what to port them to. An unsupported library never stops the
  rest of the project from being translated. Other leftovers (textures, kernel
  syntax after a parse problem) are reported as `UNTRANSLATED` with their line in
  the output file.
* **Run-time hazards are flagged.** Code that translates cleanly but can hang or
  break on another GPU is reported against the CUDA source: `RESIDENCY` for
  occupancy queries (SYCL can only estimate them, so hard-coding a per-GPU value
  is wrong), and `SPIN-WAIT` for device loops that wait on another thread or block
  (SYCL guarantees no forward progress between work-groups). Also `INLINE-PTX`
  (asm in device code compiles only for NVIDIA), `ACTIVEMASK` and `SAME-NAME`
  (a non-static kernel or device function defined in several compilation units,
  usually separate programs that should be translated one at a time).
* **The build command follows the project.** It keeps the original build's `-O`
  level, `-D` macros, `-I` directories and non-CUDA libraries as the Makefile's
  default configuration (its `ifeq`/`ifdef` defaults), CMake (including
  `include_directories`) or a `build.sh`-style script sets them. A macro the build
  gives a different value per program is left out and named in `next`. Plain C
  files are copied unchanged and built with `gcc`, as objects linked in or as their
  own program. When the original build uses nvcc fast math, `next` says how to match
  it with `--use-fast-math` and warns against `-fgpu-flush-denormals-to-zero`, which
  also zeroes fp16 subnormals on NVIDIA. It uses
  `-std=c++20`/`23` when the build files or the code ask for it, and one command
  per program. With OpenMP, files without SYCL code are compiled with
  `g++ -fopenmp` and linked in, because DPC++ `clang++` ships no OpenMP runtime;
  host reference code built without it runs much slower. The syntax check uses
  the same `-std`, `-D` and `-I`.
* **Library ports stay on the device.** `hand_port` and its next step say that
  a host fallback (host LAPACK, host loops, one work-group) is a large slowdown.
* **Large projects stay cheap.** Above 15 files, the result gives the file count and
  the renaming rule instead of one entry per file. Text every site of a diagnostic
  shares is given once (`each`), and many sites with few distinct names come with
  a count per name (`most`), so the result does not grow with the project.
* **Hand fixes are safe.** `translate_project` records what it wrote in
  `out_dir/.cu2sycl-manifest.json`. A re-run does not overwrite a file that has
  changed since then (or that it did not write) unless `overwrite=true` is passed.

## Install

Python 3.10 or newer. cu2sycl is not on PyPI, so install it first.

From GitHub (both repositories are private, so git needs access to them):

```bash
pip install "cu2sycl @ git+https://github.com/amw720386/cuda-to-sycl.git"
pip install "cu2sycl-mcp @ git+https://github.com/amw720386/cu2sycl-mcp.git"
```

For development, with both repositories checked out side by side:

```bash
git clone https://github.com/amw720386/cuda-to-sycl.git
git clone https://github.com/amw720386/cu2sycl-mcp.git
cd cu2sycl-mcp
python -m venv .venv
.venv/bin/pip install -e ../cuda-to-sycl -e ".[test]"     # Windows: .venv\Scripts\pip
.venv/bin/python -m pytest -q
```

This installs the `cu2sycl-mcp` command. Use its absolute path (for example
`/home/me/cu2sycl-mcp/.venv/bin/cu2sycl-mcp`, or `...\.venv\Scripts\cu2sycl-mcp.exe`
on Windows) when it is not on `PATH`.

## Register the server

### Claude Code

Run this from the project you want to port. The server may then read and write
inside that directory:

```bash
claude mcp add cu2sycl -- cu2sycl-mcp
```

To allow other directories, or a fixed set of them:

```bash
claude mcp add cu2sycl -e CU2SYCL_MCP_ROOTS=/path/to/cuda-src:/path/to/sycl-out -- cu2sycl-mcp
```

The same as JSON (for `claude mcp add-json` or a project `.mcp.json`):

```json
{
  "mcpServers": {
    "cu2sycl": {
      "type": "stdio",
      "command": "cu2sycl-mcp",
      "env": { "CU2SYCL_MCP_ROOTS": "/path/to/cuda-src:/path/to/sycl-out" }
    }
  }
}
```

### Claude Desktop

Add the server to `claude_desktop_config.json` (Settings → Developer → Edit Config;
on macOS `~/Library/Application Support/Claude/claude_desktop_config.json`, on
Windows `%APPDATA%\Claude\claude_desktop_config.json`) and restart Claude Desktop.
Claude Desktop does not start servers in your project directory, so set
`CU2SYCL_MCP_ROOTS` and use the absolute path to the command:

```json
{
  "mcpServers": {
    "cu2sycl": {
      "command": "/home/me/cu2sycl-mcp/.venv/bin/cu2sycl-mcp",
      "env": { "CU2SYCL_MCP_ROOTS": "/home/me/projects" }
    }
  }
}
```

On Windows, use `C:\\...\\.venv\\Scripts\\cu2sycl-mcp.exe` as the command and
separate several roots with `;`.

## Configuration

| variable | meaning |
|---|---|
| `CU2SYCL_MCP_ROOTS` | Directories that `translate_project` and `check_compile` may read and write, separated by `:` (`;` on Windows). Default: the server's working directory. |
| `CU2SYCL_SYCLCXX` | SYCL compiler for `check_compile` and `translate_project(check=true)`: a path such as `/opt/dpcpp/bin/clang++`, or a command such as `wsl /home/me/dpcpp/bin/clang++`. Default: `icpx` on `PATH`. |
| `CU2SYCL_SYCLCXX_FLAGS` | Extra flags for `check_compile`. |

`check_compile(target="nvptx")` adds `-nocudalib`, so the NVIDIA syntax check works
without a CUDA toolkit (libdevice).

On Windows with DPC++ installed inside WSL, name the distribution in
`CU2SYCL_SYCLCXX`. Otherwise `wsl` uses the default distribution, which may not have
the toolchain:

```json
"env": { "CU2SYCL_SYCLCXX": "wsl -d Ubuntu-24.04 /home/<user>/toolchains/dpcpp-v7.2.0/bin/clang++" }
```

`check_compile` passes the compiler relative paths for `sycl_source`, so they also
work inside WSL. For `path`, the directory must be reachable from WSL
(for example under `C:\`, which WSL mounts as `/mnt/c`) and contain the `include/`
directory that `translate_project` writes by default.

## Safety

* `translate_project` and `check_compile(path=...)` refuse paths outside the
  allowed roots. Paths are resolved first, so `..` and symlinks cannot escape.
* `translate_project` refuses an output directory that is inside, equal to, or
  contains the input directory, so it never overwrites the CUDA sources. For a
  single-file input, the output directory may not be the file's own directory. In
  an existing output directory, it replaces only files it wrote itself and that have
  not changed since.
* `translate_cuda` works on the text it is given and never touches the file
  system; `filename` only selects the dialect (`.cu`, `.cuh`, C++ header).
* `check_compile` runs the configured compiler with `-fsyntax-only`; it produces no
  binaries.
* Relative paths resolve against the server's working directory. A refusal says so;
  agents should pass absolute paths.

## Tests

```bash
python -m pytest -q
```

The tests call each tool function directly. They cover a CUDA kernel round trip,
the path-allowlist refusals, overwrite protection and the leftover-CUDA scan, and
`tests/test_budget.py` pins the token budgets. They also start the server in-process and as a stdio
subprocess, and list and call its tools over MCP. `check_compile` is tested with a
stand-in compiler. Compiling with a real SYCL compiler is not part of the test suite.

## License

MIT. cu2sycl itself is licensed under Apache-2.0.
