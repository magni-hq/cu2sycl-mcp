# cu2sycl-mcp

An [MCP](https://modelcontextprotocol.io) server that lets AI assistants such as
Claude Code and Claude Desktop port CUDA code to SYCL 2020 with
[cu2sycl](https://github.com/amw720386/cuda-to-sycl), a CUDA → SYCL
source-to-source translator.

The server is a thin wrapper: all translation is done by the `cu2sycl` package.
It runs over stdio.

## Tools

| tool | what it does |
|---|---|
| `translate_cuda(source, filename="kernel.cu", warp, index_type, shared, plain_launch, no_unroll)` | Translate one CUDA source string. Returns the SYCL text, diagnostics (`level`, `code`, `file`, `line`, `message`) and the runtime include directory. |
| `translate_project(path, out_dir, ..., include_runtime=True, include_notes=False)` | Translate a directory with cross-file analysis, write the output tree plus `include/cu2sycl/runtime.hpp`, and return a per-file summary and diagnostics. |
| `explain_diagnostic(code)` | What a cu2sycl diagnostic code (for example `PARTIAL-MASK`) means and how to fix it. |
| `check_compile(sycl_source=None, out_dir=None, target="cpu"\|"nvptx")` | Syntax-check SYCL output with a local SYCL compiler, if one is installed. Otherwise returns `available: false`. |
| `list_supported_features()` | Supported, approximated and unsupported CUDA constructs, and the translation options. |

The server instructions and tool descriptions tell assistants to call
`translate_project` first and then review and fix the output, rather than porting by
hand. They also say to keep the cu2sycl runtime header: its default queue is an
in-order `sycl::queue` on `sycl::default_selector_v`, matching CUDA's default stream.
The device is chosen at run time with `ONEAPI_DEVICE_SELECTOR`.

It also provides the resource `cu2sycl://guide` (how to port a CUDA project with
cu2sycl) and the prompt `port_cuda_project(path, out_dir)`.

The translation options match the cu2sycl command line:

| option | values | CLI flag |
|---|---|---|
| `warp` | `faithful` (CUDA-exact shuffles, default), `fast` | `--warp` |
| `index_type` | `faithful` (32-bit unsigned indices, default), `native` (`size_t`) | `--index-type` |
| `shared` | `group-local` (default), `accessor` (portable `local_accessor`) | `--shared` |
| `plain_launch` | `false` (default) / `true` | `--plain-launch` |
| `no_unroll` | `false` (default) / `true` | `--no-unroll` |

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
| `CU2SYCL_SYCLCXX` | SYCL compiler for `check_compile`: a path such as `/opt/dpcpp/bin/clang++`, or a command such as `wsl /home/me/dpcpp/bin/clang++`. Default: `icpx` on `PATH`. |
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
work inside WSL. For `out_dir`, the output directory must be reachable from WSL
(for example under `C:\`, which WSL mounts as `/mnt/c`) and contain the `include/`
directory that `translate_project` writes by default.

## Safety

* `translate_project` and `check_compile(out_dir=...)` refuse paths outside the
  allowed roots. Paths are resolved first, so `..` and symlinks cannot escape.
* `translate_project` refuses an output directory that is inside, equal to, or
  contains the input directory, so it never overwrites the CUDA sources. Files in
  an existing output directory are overwritten.
* `translate_cuda` works on the text it is given and never touches the file
  system; `filename` only selects the dialect (`.cu`, `.cuh`, C++ header).
* `check_compile` runs the configured compiler with `-fsyntax-only`; it produces no
  binaries.

## Tests

```bash
python -m pytest -q
```

The tests call each tool function directly (including a CUDA kernel round trip and
the path-allowlist refusals). They also start the server in-process and as a stdio
subprocess, and list and call its tools over MCP. `check_compile` is tested with a
stand-in compiler. Compiling with a real SYCL compiler is not part of the test suite.

## License

MIT. cu2sycl itself is licensed under Apache-2.0.
