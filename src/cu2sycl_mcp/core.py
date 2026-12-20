"""Tool implementations. Thin wrappers over cu2sycl; no translation logic lives here.

Results are compact dicts meant to be sent to the model as JSON: they carry what an
agent acts on (paths, diagnostics grouped by code with the fix, what is left to do)
and leave out what it would only re-read (zero counts, repeated boilerplate).
Bad input raises ``ToolError`` subclasses, whose message the client sees.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import shutil
from pathlib import Path, PurePath

import cu2sycl
from cu2sycl import Options, translate_sources
from cu2sycl import tables as cu2sycl_tables
from mcp.server.mcpserver.exceptions import ToolError

from .catalog import DIAGNOSTICS


class InvalidInput(ToolError, ValueError):
    """Bad arguments; reported to the client as a tool error with this message."""


class PathRefused(ToolError, PermissionError):
    """A path outside the allowlist, or an output that would overlap the input."""


# Same file sets as the cu2sycl CLI: CUDA sources are translated, C++ sources and
# headers are analysed and rewritten too (they may contain device code).
CUDA_EXTS = {".cu", ".cuh"}
CXX_EXTS = {".h", ".hpp", ".hh", ".cpp", ".cc", ".cxx", ".inl"}

RUNTIME_DIR = Path(cu2sycl.__file__).resolve().parent / "runtime"
RUNTIME_HEADER = RUNTIME_DIR / "cu2sycl" / "runtime.hpp"

# What the generated code's queue is (checked against cu2sycl/runtime.hpp by a test).
# Agents that could not tell deleted the runtime and rewrote the queue setup.
RUNTIME_NOTE = ("Keep include/cu2sycl and the generated queue code: cu2sycl::default_queue() is an "
                "in_order sycl::queue on sycl::default_selector_v (CUDA default stream semantics). "
                "Pick the device with ONEAPI_DEVICE_SELECTOR, not by editing code.")

ROOTS_ENV = "CU2SYCL_MCP_ROOTS"
MANIFEST = ".cu2sycl-manifest.json"
MAX_SOURCE_BYTES = 8 * 1024 * 1024
MAX_PROJECT_FILES = 5000
MAX_PROJECT_BYTES = 128 * 1024 * 1024
MAX_SITES = 8          # occurrences listed per diagnostic code
MAX_LISTED = 15        # other list fields


# ---------------------------------------------------------------------------
# options: the cu2sycl CLI's translation flags
# ---------------------------------------------------------------------------

CHOICE_FLAGS = {"--warp": ("faithful", "fast"), "--index-type": ("faithful", "native"),
                "--shared": ("group-local", "accessor")}
BOOL_FLAGS = ("--plain-launch", "--no-unroll", "--use-fast-math")   # the last: see FAST_MATH_NOTE
FLAGS_HELP = ("cu2sycl CLI flags: --warp=fast, --index-type=native, --shared=accessor, "
              "--plain-launch, --no-unroll")


def make_options(flags: list[str] | None = None) -> Options:
    vals = {"--warp": "faithful", "--index-type": "faithful", "--shared": "group-local"}
    bools = set()
    toks = list(flags or [])
    i = 0
    while i < len(toks):
        t = toks[i].strip()
        name, eq, val = t.partition("=")
        if name in CHOICE_FLAGS:
            if not eq:
                i += 1
                val = toks[i].strip() if i < len(toks) else ""
            if val not in CHOICE_FLAGS[name]:
                raise InvalidInput(f"{name} must be one of {'|'.join(CHOICE_FLAGS[name])}, not {val!r}")
            vals[name] = val
        elif t in BOOL_FLAGS:
            bools.add(t)
        else:
            raise InvalidInput(f"unknown flag {t!r}; valid: {FLAGS_HELP}")
        i += 1
    return Options(warp=vals["--warp"], index_type=vals["--index-type"], shared=vals["--shared"],
                   eventless="--plain-launch" not in bools, unroll="--no-unroll" not in bools,
                   fast_math="--use-fast-math" in bools)


# ---------------------------------------------------------------------------
# untranslated CUDA left in the output
# ---------------------------------------------------------------------------

# cu2sycl rewrites every CUDA construct it supports, so any of these surviving in the
# output (outside comments and strings) is something the agent still has to port.
_LEFTOVER = re.compile(
    r"\b(?:cu(?:blas|fft|rand|sparse|solver|dnn)[A-Z_]\w*|curand_\w+|nccl[A-Z]\w*|nvrtc[A-Z]\w*"
    r"|cu(?:Init|Device|Ctx|Module|Launch|MemAlloc|MemFree|Memcpy|Link|Func)\w*(?=\s*\()"
    r"|CU(?:module|function|context|device|deviceptr|result|linkState)\b"
    r"|thrust::\w+|cub::\w+|tex(?:[123]D(?:Layered)?|1Dfetch|[123]DLod|CubemapLod?)\b|surf[123]D\w*"
    r"|texture\s*<|__global__|__shared__|__constant__|__syncthreads\b"
    r"|(?:threadIdx|blockIdx|blockDim|gridDim)\s*\.\s*[xyz]\b"
    r"|__half2?\b|__float2half\w*|__half2float\b)|<<<")
# cuda* runtime names are not scanned: cu2sycl reports unknown ones (UNSUPPORTED-API)
# and user code often names its own helpers cudaCheck, cudaStatus, ...
_INCLUDE = re.compile(r"^[ \t]*#[ \t]*include[ \t]*[<\"]((?:cuda|cublas|cufft|curand|cusparse|cusolver|"
                      r"cudnn|nccl|nvrtc|nvToolsExt|nvtx3/|thrust/|cub/|cooperative_groups/|texture_|"
                      r"surface_|helper_cuda|vector_types|vector_functions|device_functions|"
                      r"math_constants|driver_types|mma\.h)[^>\"]*)",
                      re.M)
_INCLUDE_LINE = re.compile(r"^[ \t]*#[ \t]*include\b[^\n]*", re.M)
_BUILTINS = {"threadIdx", "blockIdx", "blockDim", "gridDim"}
_COMMENT_OR_STRING = re.compile(r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'", re.S)


def _blank(m: re.Match) -> str:
    return re.sub(r"[^\n]", " ", m.group(0))


_LIBRARY_NAME = re.compile(r"cu(?:blas|fft|rand|sparse|solver|dnn)|curand_|nccl|thrust::|cub::|tex|surf|__half|__float2half")
_runtime_names: tuple[set[str], set[str]] | None = None


def runtime_names() -> tuple[set[str], set[str]]:
    """(identifiers, namespaces) in the code of cu2sycl's runtime headers. The runtime
    ships shims for parts of some CUDA libraries (cuBLAS, CUB, __half, ...); a library
    name it defines is translated, not left over."""
    global _runtime_names
    if _runtime_names is None:
        code = " ".join(_COMMENT_OR_STRING.sub(" ", h.read_text(encoding="utf-8", errors="replace"))
                        for h in RUNTIME_DIR.rglob("*.hpp"))
        _runtime_names = set(re.findall(r"\w+", code)), set(re.findall(r"\bnamespace\s+(\w+)", code))
    return _runtime_names


def _shimmed(name: str) -> bool:
    if not _LIBRARY_NAME.match(name):
        return False
    ids, namespaces = runtime_names()
    ns, sep, member = name.partition("::")
    return ns in namespaces and member in ids if sep else name in ids


def leftovers(text: str) -> list[tuple[int, str]]:
    """(line, name) of each distinct CUDA name still present in translated code."""
    found: dict[str, int] = {}
    for m in _INCLUDE.finditer(text):
        found.setdefault(m.group(1), text.count("\n", 0, m.start()) + 1)
    code = _INCLUDE_LINE.sub(_blank, _COMMENT_OR_STRING.sub(_blank, text))
    # the runtime's tex1Dfetch, tex2D, ... read texture objects, not texture<> references
    texture_refs = re.search(r"\btexture\s*<", code) is not None
    for m in _LEFTOVER.finditer(code):
        name = re.sub(r"\s+", "", m.group(0))
        base = name.split(".")[0]
        # host code may name its own dim3 variables blockDim/gridDim (cu2sycl leaves those)
        if base in _BUILTINS and re.search(rf"\b(?:dim3|uint3|int|unsigned|size_t|auto)\s*[&*]?\s*{base}\b", code):
            continue
        if _shimmed(name) and not (texture_refs and re.match(r"tex[123C]", name)):
            continue
        found.setdefault(name, code.count("\n", 0, m.start()) + 1)
    return sorted((ln, n) for n, ln in found.items())


# ---------------------------------------------------------------------------
# run-time hazards in the CUDA source: code that translates cleanly but can hang or
# misbehave on another GPU (reported against the input file)
# ---------------------------------------------------------------------------

# occupancy queries: SYCL has no exact equivalent, so the translation returns an estimate
_RESIDENCY = re.compile(r"\b(?:maxThreadsPerMultiProcessor|maxBlocksPerMultiProcessor"
                        r"|cudaDevAttrMax(?:ThreadsPerMultiProcessor|BlocksPerMultiprocessor)"
                        r"|cudaOccupancy\w+)\b")
_ASM = re.compile(r"\b(?:asm|__asm__|__asm)\b(?:\s+(?:volatile|__volatile__))?\s*\(")
_ACTIVEMASK = re.compile(r"\b__activemask\s*\(")
_DEVICE_FN = re.compile(r"\b__(?:global|device)__\b")
_LOOP = re.compile(r"\bwhile\s*\(|\bdo\s*\{")
# conditions that change by themselves: assignments, CAS retry loops (the call
# updates `expected`), timed waits on the clock
_SIDE_EFFECT = re.compile(r"\+\+|--|(?<![=!<>])=(?!=)|compare_exchange|\bclock|globaltimer")
_TRIVIAL = re.compile(r"(?:\s|;|\bcontinue\b|__nanosleep\s*\([^;{}]*\)|__threadfence\w*\s*\(\s*\)"
                      r"|__syncwarp\s*\([^;{}]*\))*")
_READ = re.compile(r"\bvolatile\b|\.load\s*\(|\b__ld\w+\s*\(|\batomic\w*\s*\(")
_POLL = re.compile(r"\s*(?:[\w:<>]+\s+)?[\w.\[\]>-]+\s*=[^=][^;]*")


def _close(code: str, i: int, o: str = "{", c: str = "}") -> int:
    """Index just past the bracket matching the one at ``i``."""
    depth = 0
    for j in range(i, len(code)):
        if code[j] == o:
            depth += 1
        elif code[j] == c:
            depth -= 1
            if depth == 0:
                return j + 1
    return len(code)


def _device_spans(code: str) -> list[tuple[int, int]]:
    """Bodies of __global__/__device__ functions (and __device__ lambdas)."""
    spans: list[tuple[int, int]] = []
    for m in _DEVICE_FN.finditer(code):
        if spans and m.start() < spans[-1][1]:
            continue
        j, k = code.find("{", m.end()), code.find(";", m.end())
        if j < 0 or 0 <= k < j:
            continue
        head = code[m.end():j]
        if "(" not in head or "=" in head.split("(")[0]:
            continue                          # a __device__ variable, not a function
        spans.append((j, _close(code, j)))
    return spans


def device_names(text: str) -> set[str]:
    """Names of the __global__/__device__ functions with external linkage defined in a
    source (static and inline ones may repeat across files)."""
    code = _COMMENT_OR_STRING.sub(_blank, text)
    names = set()
    for a, _ in _device_spans(code):
        decl = code[max(code.rfind(";", 0, a), code.rfind("}", 0, a), code.rfind("{", 0, a)) + 1:a]
        if re.search(r"\b(?:static|inline|__forceinline__|template)\b", decl):
            continue
        start = max(code.rfind("__global__", 0, a), code.rfind("__device__", 0, a)) + 10
        head = re.sub(r"__launch_bounds__\s*\([^()]*\)|__attribute__\s*\(\([^;{]*?\)\)", " ", code[start:a])
        m = re.search(r"(\w+)\s*\(", head)
        if m and m.group(1) not in ("operator", "decltype", "alignas"):
            names.add(m.group(1))
    return names


def same_names(inputs: dict[str, str]) -> list[tuple[str, int, str]]:
    """(file, 0, message) for device functions defined in more than one compilation
    unit (headers included into one unit are overloads, not separate definitions)."""
    units = {p.as_posix() for p in compile_units({Path(k): v for k, v in inputs.items()})}
    where: dict[str, list[str]] = {}
    for label, text in inputs.items():
        if label not in units:
            continue
        for n in device_names(text):
            where.setdefault(n, []).append(label)
    return [(files[0], 0, f"{n} also in {', '.join(files[1:3])}" + (" ..." if len(files) > 3 else ""))
            for n, files in sorted(where.items()) if len(files) > 1]


def _spins(code: str, a: int, b: int):
    """(offset, condition) of loops in code[a:b] that only wait for memory to change:
    nothing in the loop changes the condition, so another thread must."""
    skip = set()
    for m in _LOOP.finditer(code, a, b):
        if m.start() in skip:
            continue
        if m.group(0).startswith("do"):
            ob = m.end() - 1
            cb = _close(code, ob)
            w = re.match(r"\s*while\s*\(", code[cb:])
            if not w:
                continue
            skip.add(code.index("while", cb))
            body = code[ob + 1:cb - 1]
            op = cb + w.end() - 1
            polls = [s for s in body.split(";") if s.strip()]
            waits = _TRIVIAL.fullmatch(body) or all(_POLL.fullmatch(s) and _READ.search(s) for s in polls)
        else:
            op = m.end() - 1
            r = re.match(r"\s*([;{])", code[_close(code, op, "(", ")"):])
            if not r:
                continue
            body = ""
            if r.group(1) == "{":
                ob = _close(code, op, "(", ")") + r.end() - 1
                body = code[ob + 1:_close(code, ob) - 1]
            waits = _TRIVIAL.fullmatch(body)
        cond = code[op + 1:_close(code, op, "(", ")") - 1]
        if waits and cond.strip() and not _SIDE_EFFECT.search(cond):
            yield m.start(), " ".join(cond.split())


def hazards(text: str) -> list[tuple[str, int, str]]:
    """(code, line, what) of run-time hazards in CUDA source: occupancy queries,
    device-side spin-waits, inline PTX and __activemask. One entry per distinct name
    or condition, and per device function for inline PTX."""
    code = _COMMENT_OR_STRING.sub(_blank, text)
    found: dict[tuple[str, str], int] = {}
    for m in _RESIDENCY.finditer(code):
        found.setdefault(("RESIDENCY", m.group(0)), code.count("\n", 0, m.start()) + 1)
    for m in _ACTIVEMASK.finditer(code):
        found.setdefault(("ACTIVEMASK", "__activemask()"), code.count("\n", 0, m.start()) + 1)
    for a, b in _device_spans(code):
        m = _ASM.search(code, a, b)
        if m:
            ln = code.count("\n", 0, m.start()) + 1
            found.setdefault(("INLINE-PTX", f"asm statement (line {ln})"), ln)
        for pos, cond in _spins(code, a, b):
            what = "while (" + (cond if len(cond) <= 60 else cond[:57] + "...") + ")"
            found.setdefault(("SPIN-WAIT", what), code.count("\n", 0, pos) + 1)
    return sorted((c, ln, w) for (c, w), ln in found.items())


# ---------------------------------------------------------------------------
# diagnostics, grouped by code with the fix
# ---------------------------------------------------------------------------

def _rel(file: str, root: Path | None) -> str:
    if root is not None and file:
        try:
            return Path(file).resolve().relative_to(root).as_posix()
        except ValueError:
            pass
    return file


def collect(diags, texts: dict[str, str], root: Path | None,
            inputs: dict[str, str] | None = None) -> list[tuple[str, str, str, int, str]]:
    """(level, code, file, line, message) for cu2sycl's diagnostics, run-time hazards
    and leftover CUDA.

    ``texts`` maps the output file label to its translated text: these line numbers
    refer to the output, while cu2sycl's own diagnostics and the hazards found in
    ``inputs`` (input label -> CUDA source) refer to the input."""
    items = [(d.level, d.code, _rel(d.file, root), d.line, d.message) for d in diags.items]
    if inputs and len(inputs) > 1:
        for label, line, msg in same_names(inputs):
            items.append(("warning", "SAME-NAME", label, line, msg))
    seen = {(it[1], it[2], it[3]) for it in items}
    for label, text in (inputs or {}).items():
        for code, line, what in hazards(text):
            if (code, label, line) not in seen:     # cu2sycl may report the same site
                items.append(("warning", code, label, line, what))
    for label, text in texts.items():
        for line, name in leftovers(text):
            items.append(("warning", "UNTRANSLATED", label, line, name))
    return items


# ---------------------------------------------------------------------------
# library calls to port by hand: one entry per library instead of an error per header
# and a warning per name, so a refused library does not swamp the result
# ---------------------------------------------------------------------------

_LIB_CALL = [(re.compile(p), lib) for p, lib in (
    (r"thrust", "Thrust"), (r"cub::", "CUB"), (r"curand", "cuRAND"), (r"cusparse", "cuSPARSE"),
    (r"cufft", "cuFFT"), (r"cublas", "cuBLAS"), (r"cusolver", "cuSOLVER"), (r"cudnn", "cuDNN"),
    (r"nccl", "NCCL"), (r"nvrtc", "NVRTC"), (r"cu[A-Z]|CU[a-z]", "CUDA driver API"))]
# where to port each library; oneDPL/oneMKL are not part of every SYCL install
PORT_TO = {
    "Thrust": "oneDPL algorithms on a device policy, USM for device_vector; or plain SYCL kernels",
    "CUB": "SYCL group algorithms (reduce_over_group, *_scan_over_group) or oneDPL",
    "cuRAND": "oneMKL rng (rng::device in kernels); or a counter-based RNG in the kernel",
    "cuSPARSE": "oneMKL sparse; or a plain CSR kernel",
    "cuFFT": "oneMKL dft; or FFT kernels on the device",
    "cuBLAS": "oneMKL blas (include/cu2sycl covers the common calls)",
    "cuSOLVER": "oneMKL lapack on the device. Hand-written solvers must run in parallel on the "
                "device: host LAPACK, host loops or one work-group are many times slower",
    "cuDNN": "oneDNN",
    "NCCL": "oneCCL, or drop it on one device",
    "NVRTC": "ordinary kernels compiled into the program",
    "CUDA driver API": "ordinary kernels and the SYCL runtime",
    "WMMA": "sycl_ext_oneapi_matrix joint_matrix, or plain FMA loops",
}
HAND_PORT_NOTE = ("All other code is translated: port only the hand_port calls and delete their "
                  "#includes (use oneDPL/oneMKL only if installed, else plain SYCL). Keep that "
                  "work on the device: a host fallback is a large slowdown. ")
_HEADER = re.compile(r"[\w./+-]+\.(?:h|hpp|cuh)$|\w+/[\w./]*")


def _library(name: str) -> str | None:
    if _HEADER.fullmatch(name):
        lib = cu2sycl_tables.unsupported_lib(name)
        if lib:
            return lib.split()[0]              # "CUB device-wide algorithms" -> "CUB"
        # a library header still in the output although cu2sycl has a shim for it
        if name.split("/")[-1] == "mma.h":
            return "WMMA"
        if name.startswith("cub/"):
            return "CUB"
        return next((lib for pat, lib in _LIB_CALL[:-1] if pat.match(name)), None)
    return next((lib for pat, lib in _LIB_CALL if pat.match(name)), None)


def split_libraries(items) -> tuple[list, dict]:
    """(other items, {library: {"calls", "at", "to"}}) for library calls left in the output."""
    rest, found = [], {}
    for it in items:
        lvl, code, file, line, msg = it
        lib = name = None
        if code == "UNTRANSLATED":
            lib, name = _library(msg), msg
        elif code == "UNSUPPORTED-LIB":
            m = re.match(r"<([^<>\s]+)>|(cub::[\w:]+)", msg)
            if m:
                name = m.group(1) or m.group(2)
                lib = _library(name) if m.group(1) else "CUB"
                file = None                     # input-file site; the output lines say where
        if not lib:
            rest.append(it)
            continue
        e = found.setdefault(lib, {"calls": {}, "hdr": {}})
        kind = "hdr" if _HEADER.fullmatch(name) else "calls"
        e[kind].setdefault(name, None)
        if file:
            e[kind + "_at"] = e.get(kind + "_at", {})
            e[kind + "_at"].setdefault(file, line)
    out = {}
    for lib, e in sorted(found.items()):
        names = list(e["calls"] or e["hdr"])
        at = e.get("calls_at") or e.get("hdr_at") or {}
        sites = [f"{f}:{ln}" for f, ln in list(at.items())[:3]] + (
            [f"+{len(at) - 3} files"] if len(at) > 3 else [])
        out[lib] = {"calls": " ".join(names[:MAX_SITES]) + (f" +{len(names) - MAX_SITES} more"
                                                            if len(names) > MAX_SITES else "")}
        if sites:
            out[lib]["at"] = " ".join(sites)
        out[lib]["to"] = PORT_TO.get(lib, "a SYCL library, or a hand port")
    return rest, out


def _common_tail(msgs: list[str]) -> str:
    """Boilerplate shared by every message of a group (said once, not per site)."""
    if len(msgs) < 2:
        return ""
    tail = os.path.commonprefix([m[::-1] for m in msgs])[::-1]
    if len(tail) < 40:
        return ""
    cut = tail.find(" ")                      # start at a word
    return tail[cut:] if cut >= 0 else ""


def group(items, include_notes: bool = False) -> tuple[list[dict], int]:
    """Diagnostics grouped by code, errors first; returns (groups, hidden note count)."""
    rank = {"error": 0, "warning": 1, "note": 2}
    by_code: dict[str, list] = {}
    hidden = 0
    for it in items:
        if it[0] == "note" and not include_notes:
            hidden += 1
            continue
        by_code.setdefault(it[1], []).append(it)
    groups = []
    for code, its in sorted(by_code.items(), key=lambda kv: (rank.get(kv[1][0][0], 3), kv[0])):
        msgs = [it[4] for it in its]
        tail = _common_tail(msgs)
        heads = [m[:len(m) - len(tail)].rstrip(" :;,") if tail else m for m in msgs]
        sites = [f"{f}:{ln}: {h}" if ln else f"{f}: {h}" for (_, _, f, ln, _), h in zip(its[:MAX_SITES], heads)]
        if len(its) > MAX_SITES:
            sites.append(f"+{len(its) - MAX_SITES} more")
        g = {"code": code, "level": its[0][0], "n": len(its), "at": sites}
        if tail:
            g["each"] = tail.strip()
        counts = collections.Counter(heads)
        if len(its) > MAX_SITES and 1 < len(counts) and len(counts) * 2 <= len(its):
            # many sites, few distinct names: the scope of the work at a glance
            g["most"] = dict(counts.most_common(MAX_SITES))
        if code in DIAGNOSTICS:
            g["fix"] = DIAGNOSTICS[code]["fix"]
        groups.append(g)
    return groups, hidden


def _summary(groups: list[dict], hidden: int, hand_port: dict | None = None) -> dict:
    out: dict = {}
    if hand_port:
        out["hand_port"] = hand_port
    for lvl in ("error", "warning"):
        n = sum(g["n"] for g in groups if g["level"] == lvl)
        if n:
            out[lvl + "s"] = n
    if groups:
        out["diagnostics"] = groups
    if hidden:
        out["notes_hidden"] = hidden
    return out


def dumps(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# translate_cuda
# ---------------------------------------------------------------------------

def translate_cuda(source: str, filename: str = "kernel.cu", flags: list[str] | None = None) -> str:
    """JSON summary line, a blank line, then the SYCL source verbatim."""
    if len(source.encode("utf-8", errors="surrogateescape")) > MAX_SOURCE_BYTES:
        raise InvalidInput(f"source is larger than {MAX_SOURCE_BYTES} bytes; use translate_project")
    # The name only selects the dialect (.cu vs .cuh vs C++) and labels diagnostics;
    # it is never used to touch the filesystem.
    name = PurePath(filename.replace("\\", "/")).name or "kernel.cu"
    results, diags = translate_sources({name: source}, make_options(flags))
    r = results[0]
    rest, libs = split_libraries(collect(diags, {r.out_path.name: r.text}, None, {name: source}))
    groups, hidden = group(rest)
    head = {"output": r.out_path.name, "include": f"-I {RUNTIME_DIR}", **_summary(groups, hidden, libs)}
    return dumps(head) + "\n\n" + r.text


# ---------------------------------------------------------------------------
# path allowlist
# ---------------------------------------------------------------------------

def allowed_roots() -> list[Path]:
    """Directories the server may read from and write to.

    ``CU2SYCL_MCP_ROOTS`` holds an ``os.pathsep``-separated list; without it, the
    server's working directory is the only root.
    """
    raw = os.environ.get(ROOTS_ENV, "")
    parts = [p for p in raw.split(os.pathsep) if p.strip()]
    if not parts:
        parts = [os.getcwd()]
    return [Path(p).expanduser().resolve() for p in parts]


def _within(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


def check_allowed(path: str | os.PathLike, what: str) -> Path:
    p = Path(path).expanduser()
    rel = not p.is_absolute()
    p = (Path.cwd() / p if rel else p).resolve()
    roots = allowed_roots()
    if not any(_within(p, r) for r in roots):
        hint = f" (relative paths resolve against the server's directory {Path.cwd()}; pass an absolute path)" \
            if rel else ""
        raise PathRefused(f"{what} {p} is outside the allowed directories "
                          f"{os.pathsep.join(map(str, roots))}{hint}. Set {ROOTS_ENV} to allow more.")
    return p


# ---------------------------------------------------------------------------
# translate_project
# ---------------------------------------------------------------------------

def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogateescape")).hexdigest()


def _file_sha(p: Path) -> str | None:
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def _source_files(src: Path) -> tuple[list[Path], list[str]]:
    files, others = [], []
    for x in sorted(src.rglob("*")):
        rel = x.relative_to(src)
        if not x.is_file() or any(part.startswith(".") for part in rel.parts):
            continue
        (files if x.suffix.lower() in CUDA_EXTS | CXX_EXTS else others).append(x)
    return files, [o.relative_to(src).as_posix() for o in others]


_QUOTED_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', re.M)
UNIT_EXTS = {".cu", ".cpp", ".cc", ".cxx"}


def compile_units(sources: dict[Path, str]) -> list[Path]:
    """Sources to compile: .cu/.cpp files that no other project file #includes
    (projects often #include "kernels.cu" into main.cu)."""
    included = {PurePath(m.group(1).replace("\\", "/")).name
                for text in sources.values() for m in _QUOTED_INCLUDE.finditer(text)}
    return [p for p in sources if p.suffix.lower() in UNIT_EXTS and p.name not in included]


_MAIN = re.compile(r"\bint\s+main\s*\(")
BUILD = "icpx -fsycl -std=c++17 -I include "
# the C++ standard a build file asks for (nvcc/CMake spellings)
_STD = re.compile(r"-std=(?:c|gnu)\+\+(\d\d)|(?:CMAKE_(?:CXX|CUDA)_STANDARD|(?:cxx|cuda)_std_)\s*(\d\d)")


def cxx_standard(build_texts: list[str], cxx20: bool) -> int:
    """17, or newer when the build files or the translation (cu2sycl's CXX20) need it."""
    found = [int(a or b) for text in build_texts for a, b in _STD.findall(text)]
    std = max([17, *(s for s in found if s in (17, 20, 23))])
    return max(std, 20) if cxx20 else std


# a shell script that compiles (build.sh), as opposed to one that only runs programs
_COMPILER_CALL = re.compile(r"(?m)^[^#\n]*\b(?:nvcc|g\+\+|gcc|clang\+\+|icpx|c\+\+)\s")
_BUILD_SCRIPT = re.compile(r"build|compile|make", re.I)
_SH_ASSIGN = re.compile(r"^\s*(?:export\s+)?[A-Za-z_]\w*=")
_FAST_MATH = re.compile(r"-?-use[_-]fast[_-]math\b|-ftz=true\b")
FAST_MATH_NOTE = ("The original build uses nvcc fast math: flags=[\"--use-fast-math\"] matches its math "
                  "functions. Do not add -fgpu-flush-denormals-to-zero: on NVIDIA it also zeroes fp16 "
                  "subnormals. ")
# host compiler flags of the original build worth keeping (nvcc spells some via -Xcompiler)
_OPENMP = re.compile(r"-f?openmp\b|-qopenmp\b|\bOpenMP(?:::|_CXX|\b)")
_OPT = re.compile(r"(?<![\w-])-(O[0-3s]|Ofast)\b")
_DEF = re.compile(r"(?<![\w-])-D\s?([A-Za-z_]\w*(?:=[\w.+-]+)?)(?=[\s\"')]|$)")
_INC = re.compile(r"(?<![\w-])-I\s?([\w.][\w./-]*)(?=[\s\"')]|$)")
_LIB = re.compile(r"(?<![\w-])-l(?!ineinfo\b)([\w+-]+)\b|(?<![\w-])-pthread\b")   # not nvcc -lineinfo
_CUDA_LIB = re.compile(r"cu|nv|cuda", re.I)


_CMAKE = re.compile(r"cmake_minimum_required|add_executable\s*\(|add_library\s*\(|\bproject\s*\(|\binclude_directories\s*\(|"
                    r"\btarget_\w+\s*\(", re.I)
_MK_ASSIGN = re.compile(r"\s*(?:override\s+|export\s+)?([A-Za-z_]\w*)\s*(:=|::=|\?=|\+=|=)\s*(.*?)\s*$")
_MK_COND = re.compile(r"\s*(?:else\s+)?(ifn?eq)\s*\(\s*([^,]*?)\s*,\s*([^)]*?)\s*\)\s*$"
                      r"|\s*(?:else\s+)?(ifn?eq)\s+[\"']([^\"']*)[\"']\s+[\"']([^\"']*)[\"']\s*$"
                      r"|\s*(?:else\s+)?(ifn?def)\s+(\w+)\s*$")


def _make_active(text: str) -> str:
    """The lines of a Makefile its conditionals keep, with the variables' defaults:
    `ifeq ($(DEBUG),yes)` with `DEBUG = no` drops the debug flags. Variables set only
    from outside (environment, command line) count as empty."""
    var: dict[str, str] = {}
    out, stack = [], []          # stack: [active now, a branch was already taken]

    def expand(s: str) -> str:
        return re.sub(r"\$[({](\w+)[)}]", lambda m: var.get(m.group(1), ""), s).strip()

    for line in text.splitlines():
        outer = all(a for a, _ in stack[:-1]) if stack else True
        m = _MK_COND.match(line)
        if m:
            kind = m.group(1) or m.group(4) or m.group(7)
            if kind.endswith("def"):
                ok = bool(var.get(m.group(8)))
            else:
                a, b = (m.group(2), m.group(3)) if m.group(1) else (m.group(5), m.group(6))
                ok = expand(a) == expand(b)
            ok = ok != kind.startswith("ifn")
            if line.lstrip().startswith("else"):
                if stack:
                    taken = stack[-1][1]
                    stack[-1] = [outer and not taken and ok, taken or ok]
            else:
                live = all(a for a, _ in stack)
                stack.append([live and ok, ok])
            continue
        word = line.strip()
        if word == "else" and stack:
            stack[-1] = [outer and not stack[-1][1], True]
            continue
        if word == "endif" and stack:
            stack.pop()
            continue
        if stack and not all(a for a, _ in stack):
            continue
        a = _MK_ASSIGN.match(line)
        if a:
            name, op, val = a.groups()
            if op == "+=":
                var[name] = (var.get(name, "") + " " + expand(val)).strip()
            elif op != "?=" or name not in var:
                var[name] = expand(val) if op in (":=", "::=") else val
        out.append(line)
    return "\n".join(out)


def _cmake_unconditional(text: str) -> str:
    """CMake lines outside if()/endif() blocks (options may switch those either way)."""
    out, depth = [], 0
    for line in text.splitlines():
        s = line.strip().lower()
        if re.match(r"if\s*\(", s):
            depth += 1
        elif re.match(r"endif\s*\(", s):
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(line)
    return "\n".join(out)


_CMAKE_INC = re.compile(r"\b(target_)?include_directories\s*\(([^)]*)\)", re.I)
_CMAKE_INC_WORDS = {"PUBLIC", "PRIVATE", "INTERFACE", "SYSTEM", "BEFORE", "AFTER"}


def _cmake_includes(text: str, here: str) -> list[str]:
    """include_directories()/target_include_directories() paths, relative to the root
    (`here` is the CMakeLists.txt's directory); paths built from other variables are skipped."""
    out = []
    for m in _CMAKE_INC.finditer(text):
        toks = [t.strip("\"'") for t in m.group(2).split()][1 if m.group(1) else 0:]
        for t in toks:
            if t.upper() in _CMAKE_INC_WORDS:
                continue
            base = here
            for var, b in (("${CMAKE_SOURCE_DIR}", ""), ("${PROJECT_SOURCE_DIR}", ""),
                           ("${CMAKE_CURRENT_SOURCE_DIR}", here)):
                if t.startswith(var):
                    t, base = t[len(var):].lstrip("/") or ".", b
            if "$" not in t and not PurePath(t).is_absolute():
                out.append(os.path.normpath(os.path.join(base, t)).replace("\\", "/"))
    return out


def project_flags(build_texts: list[str], root: Path | None = None,
                  dirs: list[str] | None = None) -> dict[str, list[str]]:
    """{"cflags", "libs", "openmp"} from the original build files: -O level, -D macros,
    -I directories that exist in the project, OpenMP, and non-CUDA libraries, as the
    build's default configuration sets them. `dirs`: each build file's directory
    under the root (for CMake's relative include_directories)."""
    clean = [_COMMENT_OR_BUILD.sub("", t) for t in build_texts]
    cmake = [t for t in clean if _CMAKE.search(t)]
    # a Makefile or script line that runs cmake passes CMake options, not compiler flags
    text = "\n".join(_cmake_unconditional(t) if t in cmake else _CMAKE_CALL.sub("", _make_active(t))
                     for t in clean)
    cmake_incs = [i for t, d in zip(clean, dirs or ["."] * len(clean)) if t in cmake
                  for i in _cmake_includes(_cmake_unconditional(t), d)]
    opt = _OPT.search(text)
    level = opt.group(1) if opt else \
        "O3" if any(re.search(r"CMAKE_BUILD_TYPE\s+\"?Release", t) for t in cmake) else None
    defs = dict.fromkeys(d for d in _DEF.findall(text) if not d.startswith(("__CUDA", "CUDA_ARCH")))
    # a macro given different values (one per program variant) is left to the user
    values: dict[str, set[str]] = {}
    for d in defs:
        values.setdefault(d.partition("=")[0], set()).add(d)
    variants = sorted(n for n, v in values.items() if len(v) > 1)
    defs = [d for d in defs if d.partition("=")[0] not in variants]
    incs = dict.fromkeys(i for i in [*_INC.findall(text), *cmake_incs]
                         if "cuda" not in i.lower() and (root is None or (root / i).is_dir()))
    libs = dict.fromkeys(m.group(0) for m in _LIB.finditer(text)
                         if not (m.group(1) and _CUDA_LIB.match(m.group(1))) and m.group(1) != "gomp")
    cflags = ([f"-{level}"] if level else []) + [f"-D{d}" for d in defs] + [f"-I{i}" for i in incs]
    # CMake: find_package(OpenMP) / OpenMP::OpenMP_CXX often sit inside if(OpenMP_FOUND)
    openmp = bool(_OPENMP.search(text)) or any(_OPENMP.search(t) for t in cmake)
    pf = {"cflags": cflags, "libs": list(libs), "openmp": openmp}
    if variants:
        pf["variants"] = variants
    return pf


_COMMENT_OR_BUILD = re.compile(r"(?m)#.*$")      # make/cmake comments
_CMAKE_CALL = re.compile(r"(?m)^.*\bcmake\s.*$")


_OMP_PRAGMA = re.compile(r"^[ \t]*#[ \t]*pragma[ \t]+omp\b", re.M)
_LOCAL_INCLUDE = re.compile(r"^[ \t]*#[ \t]*include[ \t]*\"([^\"]+)\"", re.M)


def _uses_omp(unit: str, texts: dict[str, str]) -> bool:
    """An OpenMP pragma in the unit or in a project header it includes (transitively)."""
    todo, seen = [unit], set()
    while todo:
        f = todo.pop()
        if f in seen or f not in texts:
            continue
        seen.add(f)
        if _OMP_PRAGMA.search(texts[f]):
            return True
        here = PurePath(f).parent
        for inc in _LOCAL_INCLUDE.findall(texts[f]):
            p = os.path.normpath((here / inc).as_posix()).replace("\\", "/")
            todo.append(p[2:] if p.startswith("./") else p)
    return False


def build_commands(units: list[str], texts: dict[str, str], std: int = 17,
                   pf: dict | None = None, c_units: list[str] | None = None) -> str | list[str]:
    """One compile command, or one per program when several units define main()
    (a directory holding variants such as main.cu and main-um.cu). The original
    build's flags are kept; with OpenMP, files without SYCL code are compiled by g++,
    since DPC++ clang++ ships no OpenMP runtime. Plain C files (`c_units`, copied
    as they are) go to gcc: as objects linked in, or as their own program with main()."""
    pf = pf or {"cflags": [], "libs": [], "openmp": False}
    flags = " ".join(pf["cflags"])
    build = BUILD.replace("c++17", f"c++{std}") + (flags + " " if flags else "")
    pre, objs, libs, progs = [], [], list(pf["libs"]), []
    c_objs: dict[str, list[str]] = {}            # gcc options -> C files compiled to objects
    for c in c_units or []:
        omp = "-fopenmp " if pf["openmp"] and _uses_omp(c, texts) else ""
        opts = f"gcc {omp}{flags + ' ' if flags else ''}"
        if _MAIN.search(_COMMENT_OR_STRING.sub(" ", texts.get(c, ""))):
            progs.append(f"{opts}-o {PurePath(c).with_suffix('').as_posix()} "
                         + " ".join([c, *pf["libs"], *([] if "-lm" in pf["libs"] else ["-lm"])]))
        else:
            c_objs.setdefault(opts, []).append(c)
            objs.append(PurePath(c).with_suffix(".o").name)
            if omp and "-lgomp" not in libs:
                libs.append("-lgomp")
    pre += [f"{opts}-c " + " ".join(cs) for opts, cs in c_objs.items()]
    if pf["openmp"]:
        host = [u for u in units if "sycl" not in texts.get(u, "")]
        if host:
            pre.append(f"g++ -std=c++{std} -fopenmp {flags + ' ' if flags else ''}-c " + " ".join(host))
            objs += [PurePath(u).with_suffix(".o").name for u in host]
            units = [u for u in units if u not in host]
            if "-lgomp" not in libs:
                libs.append("-lgomp")
        if any(_uses_omp(u, texts) for u in units):
            build += "-fopenmp "                # OpenMP inside SYCL files needs icpx
    tail = " ".join(objs + libs)
    tail = " " + tail if tail else ""
    mains = [u for u in units if _MAIN.search(_COMMENT_OR_STRING.sub(" ", texts.get(u, "")))]
    if len(mains) < 2:
        cmds = [build + " ".join(units) + tail]
    else:
        shared = [u for u in units if u not in mains]
        cmds = [build + " ".join([*shared, m]) + tail for m in mains]
    cmds = pre + (cmds if units or objs or not progs else []) + progs
    return cmds[0] if len(cmds) == 1 else cmds


def translate_project(*args, **kwargs) -> dict:
    try:
        return _translate_project(*args, **kwargs)
    except ToolError:
        raise
    except OSError as e:
        raise ToolError(f"file system error: {e}") from e


def _translate_project(path: str, out_dir: str, flags: list[str] | None = None,
                       overwrite: bool = False, include_notes: bool = False) -> dict:
    src = check_allowed(path, "input path")
    out = check_allowed(out_dir, "output directory")
    if src.is_file():
        if src.suffix.lower() not in CUDA_EXTS | CXX_EXTS:
            raise InvalidInput(f"{src} is not a CUDA/C++ source (.cu .cuh .h .hpp .cpp ...)")
        root, files, others = src.parent, [src], []
        if out == root:
            raise PathRefused(f"output directory {out} is the input file's directory; choose another")
    elif src.is_dir():
        root = src
        if _within(out, src) or _within(src, out):
            raise PathRefused(f"output directory {out} overlaps the input directory {src}; "
                              "choose one outside the input tree so sources are never overwritten")
        files, others = _source_files(src)
        if not files:
            raise InvalidInput(f"no CUDA/C++ sources (.cu .cuh .h .hpp .cpp ...) under {src}")
    else:
        raise InvalidInput(f"input path {src} does not exist")
    if out.exists() and not out.is_dir():
        raise InvalidInput(f"output path {out} exists and is not a directory")
    if len(files) > MAX_PROJECT_FILES:
        raise InvalidInput(f"{len(files)} files found; the limit is {MAX_PROJECT_FILES}")
    total = sum(f.stat().st_size for f in files)
    if total > MAX_PROJECT_BYTES:
        raise InvalidInput(f"project is {total} bytes; the limit is {MAX_PROJECT_BYTES}")
    opts = make_options(flags)

    sources = {str(f): f.read_text(encoding="utf-8-sig", errors="surrogateescape") for f in files}
    results, diags = translate_sources(sources, opts)
    units = {str(p) for p in compile_units({Path(k): v for k, v in sources.items()})}

    manifest_path = out / MANIFEST
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        manifest = {}
    written, kept, texts, build_units = {}, [], {}, []
    for r in results:
        rel_in = Path(r.path).resolve().relative_to(root)
        rel_out = rel_in.with_name(r.out_path.name).as_posix()
        texts[rel_out] = r.text
        if r.path in units or str(Path(r.path)) in units:
            build_units.append(rel_out)
        dst = out / rel_out
        cur = _file_sha(dst)
        new = _sha(r.text)
        # never clobber a file this tool did not write as-is (hand edits, unrelated files)
        if cur is not None and cur != new and cur != manifest.get(rel_out) and not overwrite:
            kept.append(rel_out)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(r.text, encoding="utf-8", errors="surrogateescape", newline="")
        manifest[rel_out] = new
        written[rel_in.as_posix()] = rel_out
    # plain C files (host code, often a separate tool or test oracle) are copied as they are
    c_units = []
    for o in [o for o in others if PurePath(o).suffix == ".c" and (root / o).stat().st_size < 1 << 20]:
        text = (root / o).read_text(encoding="utf-8", errors="surrogateescape")
        others.remove(o)
        texts[o] = text
        c_units.append(o)
        cur, new = _file_sha(out / o), _sha(text)
        if cur is not None and cur != new and cur != manifest.get(o) and not overwrite:
            kept.append(o)
            continue
        (out / o).parent.mkdir(parents=True, exist_ok=True)
        (out / o).write_text(text, encoding="utf-8", errors="surrogateescape", newline="")
        manifest[o] = new
        written[o] = o
    shutil.copytree(RUNTIME_DIR, out / "include", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    out.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"files": manifest, "units": build_units}, indent=0), encoding="utf-8")

    inputs = {Path(k).resolve().relative_to(root).as_posix(): v for k, v in sources.items()}
    rest, libs = split_libraries(collect(diags, texts, root, inputs))
    groups, hidden = group(rest, include_notes)
    result: dict = {"out_dir": str(out)}
    if len(written) <= MAX_LISTED:
        result["files"] = written
    else:
        # large projects: the rule, not one entry per file
        renames = sorted({f"{PurePath(i).suffix}->{PurePath(o).suffix}"
                          for i, o in written.items() if PurePath(i).suffix != PurePath(o).suffix})
        result["files_written"] = len(written)
        result["paths"] = "same as the input" + (", " + " ".join(renames) if renames else "")
    result.update(_summary(groups, hidden, libs))
    if kept:
        result["not_overwritten"] = kept
        result["not_overwritten_why"] = "changed since cu2sycl wrote them; pass overwrite=true to replace"
    if others:
        # build files to port, and data files the program may read at run time
        result["not_translated"] = others[:MAX_LISTED] + ([f"+{len(others) - MAX_LISTED} more"]
                                                          if len(others) > MAX_LISTED else [])
    result["runtime"] = RUNTIME_NOTE
    # what to compile, run from out_dir; -D/-I flags of the original build still apply.
    # Build files: Makefiles, CMake, and shell scripts that run a compiler (build.sh).
    build_texts, build_dirs = [], []
    for o in others:
        f = root / o
        if f.stat().st_size >= 1 << 20:
            continue
        if f.name.lower() in ("makefile", "cmakelists.txt") or f.suffix.lower() in (".mk", ".cmake"):
            build_texts.append(f.read_text(encoding="utf-8", errors="replace"))
            build_dirs.append(PurePath(o).parent.as_posix())
        elif f.suffix.lower() == ".sh" and _BUILD_SCRIPT.search(f.stem):
            # build.sh / compile.sh: its compiler calls and variable assignments (test and
            # bench scripts often rebuild variants with other -D values: not read)
            t = "\n".join(line for line in f.read_text(encoding="utf-8", errors="replace").splitlines()
                          if _COMPILER_CALL.match(line) or _SH_ASSIGN.match(line))
            if _COMPILER_CALL.search(t):
                build_texts.append(t)
                build_dirs.append(PurePath(o).parent.as_posix())
    build = bool(build_texts)
    std = cxx_standard(build_texts, any(d.code == "CXX20" for d in diags.items))
    pf = project_flags(build_texts, root, build_dirs)
    result["build"] = build_commands(build_units, texts, std, pf, c_units)
    cmds = result["build"] if isinstance(result["build"], list) else [result["build"]]
    # for translate_project's syntax check (popped by the server, not sent)
    result["_check_flags"] = [f"-std=c++{std}", *(f for f in pf["cflags"] if f[:2] in ("-D", "-I"))]
    result["next"] = (HAND_PORT_NOTE if libs else "") + \
        ("Fix each diagnostic (see fix). " if groups else "") + \
        ("Port the build files (keep their -D/-I flags). " if build else "") + \
        (f"The original build gives {', '.join(pf['variants'])} a different value per program: add the "
         "right -D to each build command. " if pf.get("variants") else "") + \
        ("OpenMP in SYCL files needs icpx; with DPC++ clang++ move that host code to a g++ file. "
         if any("-fsycl" in c and "-fopenmp" in c for c in cmds) else "") + \
        (FAST_MATH_NOTE if any(_FAST_MATH.search(_COMMENT_OR_BUILD.sub("", t)) for t in build_texts) else "") + \
        "Build in out_dir with the build command, then run the program's tests."
    return result
