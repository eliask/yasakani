# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Optional Qwen4 Vision Tower on a Vulkan device (for example an integrated GPU) through llama.cpp ``mtmd`` + ``ggml-vulkan``.

Opt-in with ``--vision-backend vk-mtmd`` (``$YASAKANI_Q4_VISION_BACKEND``).  The default backend stays ``cuda``: the engine's own
Vision Tower (YQV4 ``.yskn`` sidecar) on the NVIDIA GPU, and nothing in this module is imported then.

With ``vk-mtmd`` the projector of Qwen4-35B-A3B (``mmproj-Qwen4-*.gguf``, given with ``--vision-file``) runs on one Vulkan device
through the shared libraries of a Vulkan build of llama.cpp that the user supplies (``--vision-vk-llama-dir`` /
``$YASAKANI_VISION_VK_LLAMA_DIR``; nothing is bundled).  The features (BF16, 2048 values per image token) are fed to the CUDA
engine like those of its own tower, so the NVIDIA GPU holds no vision weights at all (0 MB of VRAM for images).

As in ``_mtmd.py``, the libraries are bound with ``ctypes``.  Only two ggml backends are loaded, with ``ggml_backend_load``:
``ggml-vulkan`` and the best CPU variant of the folder (``ggml_backend_load_all`` is never called, so ``ggml-cuda`` of the folder,
if any, never enters the process).  The folder must therefore hold a build with dynamically loaded backends (``GGML_BACKEND_DL``,
as in the official ``llama-<build>-bin-win-vulkan-x64.zip`` releases).

``mtmd`` needs a text model for its vocabulary and embedding width only.  A 544-byte GGUF without tensors (``embedding_length``
2048, three special tokens) is written to a temporary file and opened ``vocab_only``.

Unlike ``_mtmd.py`` (pinned to release b10488 by SHA-256) the build is user-supplied, so the structure layouts are not taken on
trust: the defaults that the libraries return are read into an oversized buffer and matched against the layouts known here (with
and without the ``device`` field of ``mtmd_context_params``, with and without ``lazy_mode`` of ``llama_model_params``).  An
unknown layout is refused before any model is opened.

Device selection (``--vision-vk-device`` / ``$YASAKANI_VISION_VK_DEVICE``): ``auto`` (default) takes the integrated Vulkan GPU
and refuses to guess when there is none (so the dGPU of the main engine is never picked silently); ``N`` or ``VulkanN`` takes
that Vulkan device; any other text must match the description of exactly one Vulkan device (for example ``780M``).  The
``GGML_VK_VISIBLE_DEVICES`` variable of ggml-vulkan still applies before that.

Errors are ``VkMtmdError`` (a ``RuntimeError``); a missing folder, library, backend or mmproj file raises ``VkMtmdFileNotFound``,
which is also a ``FileNotFoundError``.

The Vulkan features differ slightly from those of the CUDA tower (other kernels, other precision); image quality has only been
checked by the contributor (Radeon 780M, Windows 11), not on the maintainers' hardware.
"""
from __future__ import annotations

import atexit
import ctypes as C
from dataclasses import dataclass
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from typing import List, Mapping, Optional, Sequence

import numpy as np

from ._mtmd import lib_name, to_bfloat16
from .env_config import get_env

__all__ = [
    "BACKEND_CUDA", "BACKEND_VK_MTMD", "VISION_BACKENDS", "ENV_BACKEND", "ENV_LLAMA_DIR", "ENV_DEVICE",
    "VkMtmdError", "VkMtmdFileNotFound", "VkMtmdOptions", "VkDevice", "resolve_backend", "resolve_options", "check_llama_dir",
    "check_mmproj", "select_device", "check_implicit_device", "make_dummy_vocab_gguf", "VulkanMtmdVisionEncoder", "OUT_DIM",
]

BACKEND_CUDA = "cuda"
BACKEND_VK_MTMD = "vk-mtmd"
VISION_BACKENDS = (BACKEND_CUDA, BACKEND_VK_MTMD)
ENV_BACKEND = "YASAKANI_Q4_VISION_BACKEND"
ENV_LLAMA_DIR = "YASAKANI_VISION_VK_LLAMA_DIR"
ENV_DEVICE = "YASAKANI_VISION_VK_DEVICE"
ENV_BACKEND_CANON = "YSKN_Q4_VISION_BACKEND"
ENV_LLAMA_DIR_CANON = "YSKN_VISION_VK_LLAMA_DIR"
ENV_DEVICE_CANON = "YSKN_VISION_VK_DEVICE"

OUT_DIM = 2048                       # Qwen4 vision features per image token (VISION_OUT_DIM of the engine)
STRIDE_PX = 32                       # patch 16 x spatial merge 2: the runner hands over images whose sides are multiples of this
DEVICE_TYPE_IGPU = 2                 # enum ggml_backend_dev_type: CPU, GPU, IGPU, ACCEL, ...
_CHUNK_TYPE_IMAGE = 1                # MTMD_INPUT_CHUNK_TYPE_IMAGE
_LIBS = ("ggml-base", "ggml", "llama", "mtmd")
_VULKAN = "ggml-vulkan"
_HELP_LIBS = ("pass --vision-vk-llama-dir DIR (or set %s) with the folder of a Vulkan build of llama.cpp: the unpacked "
              "llama-<build>-bin-win-vulkan-x64.zip on Windows, or the shared libraries built with -DGGML_VULKAN=ON "
              "-DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON elsewhere" % ENV_LLAMA_DIR)

P = C.c_void_p


class VkMtmdError(RuntimeError):
    """A problem of the optional Vulkan vision backend (missing libraries, mmproj, device, unsupported build)."""


class VkMtmdFileNotFound(VkMtmdError, FileNotFoundError):
    """A file or folder that ``vk-mtmd`` needs does not exist (llama.cpp folder, one of its libraries, the mmproj GGUF)."""


# ---- options ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class VkMtmdOptions:
    llama_dir: str
    device: str = "auto"
    threads: int = 4


def resolve_backend(value: Optional[str], env: Mapping[str, str] = os.environ) -> str:
    """``--vision-backend`` (else ``$YSKN_Q4_VISION_BACKEND`` / ``$YASAKANI_Q4_VISION_BACKEND``, else ``cuda``), checked."""
    raw = (value if value is not None else (get_env(ENV_BACKEND_CANON, ENV_BACKEND, env=env) or "")) or BACKEND_CUDA
    name = str(raw).strip().lower()
    if name not in VISION_BACKENDS:
        raise VkMtmdError("--vision-backend (or %s) must be one of %s (got %r)" % (ENV_BACKEND, ", ".join(VISION_BACKENDS), raw))
    return name


def resolve_options(llama_dir: Optional[str] = None, vk_device=None, *, threads: int = 4,
                    env: Mapping[str, str] = os.environ) -> VkMtmdOptions:
    """Options of ``vk-mtmd`` from the CLI values (``--vision-vk-llama-dir``, ``--vision-vk-device``), else the environment
    (``$YSKN_VISION_VK_LLAMA_DIR`` / ``$YASAKANI_VISION_VK_LLAMA_DIR``, ``$YSKN_VISION_VK_DEVICE`` / ``$YASAKANI_VISION_VK_DEVICE``).
    The library folder has no default; ``vk_device`` may be an int index, ``"N"``, ``"VulkanN"``, part of a device description,
    or ``"auto"`` (see ``select_device``)."""
    d = (llama_dir or get_env(ENV_LLAMA_DIR_CANON, ENV_LLAMA_DIR, env=env) or "").strip()
    if not d:
        raise VkMtmdError("--vision-backend vk-mtmd needs the llama.cpp libraries: " + _HELP_LIBS)
    dev = (str(vk_device) if vk_device is not None and str(vk_device).strip() else (get_env(ENV_DEVICE_CANON, ENV_DEVICE, env=env) or "auto")).strip()
    dev = dev or "auto"
    return VkMtmdOptions(llama_dir=os.path.abspath(d), device=dev, threads=max(1, int(threads)))


def _cpu_backends(d: Path) -> List[Path]:
    pat = "ggml-cpu*.dll" if sys.platform == "win32" else "libggml-cpu*.so"
    return sorted(p for p in d.glob(pat) if p.is_file())


def check_llama_dir(llama_dir) -> Path:
    """The folder holds mtmd, llama, ggml, ggml-base, ggml-vulkan and at least one ggml-cpu backend (presence only; nothing is
    loaded).  Returns the absolute folder."""
    d = Path(os.path.abspath(os.fspath(llama_dir)))
    if not d.is_dir():
        raise VkMtmdFileNotFound("vision (vk-mtmd): the llama.cpp folder %s does not exist; %s" % (d, _HELP_LIBS))
    missing = [lib_name(s) for s in _LIBS if not (d / lib_name(s)).is_file()]
    if missing:
        raise VkMtmdFileNotFound("vision (vk-mtmd): %s lacks %s; %s" % (d, ", ".join(missing), _HELP_LIBS))
    if not (d / lib_name(_VULKAN)).is_file():
        raise VkMtmdFileNotFound("vision (vk-mtmd): %s has no Vulkan backend (%s): this is not a Vulkan build of llama.cpp; %s"
                                 % (d, lib_name(_VULKAN), _HELP_LIBS))
    if not _cpu_backends(d):
        raise VkMtmdFileNotFound("vision (vk-mtmd): %s has no CPU backend (%s): the build must load its backends dynamically "
                                 "(GGML_BACKEND_DL); %s" % (d, lib_name("ggml-cpu*"), _HELP_LIBS))
    return d


_GGUF_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_gguf_header(path, max_kv: int = 256) -> dict:
    """Key/value header of a GGUF v2/v3 file (no tensor data is read).  Scalars and strings as values; arrays of bools and numbers
    as tuples when they have at most 4,096 items (longer ones are skipped); arrays of strings as their length.  ValueError for
    a file that is not GGUF or whose header is cut short or malformed."""
    out = {}
    with open(path, "rb") as f:
        def read(n):
            b = f.read(n)
            if len(b) != n:
                raise ValueError("GGUF header cut short")
            return b

        def string():
            (n,) = struct.unpack("<Q", read(8))
            if n > 1 << 20:
                raise ValueError("GGUF header has a string of %d bytes" % n)
            return read(n).decode("utf-8", "replace")

        head = f.read(24)
        if head[:4] != b"GGUF":
            raise ValueError("not a GGUF file (magic %r)" % head[:4])
        if len(head) < 24:
            raise ValueError("GGUF header cut short")
        version, _n_tensors, n_kv = struct.unpack_from("<IQQ", head, 4)
        if version not in (2, 3):
            raise ValueError("GGUF version %d (2 or 3 expected)" % version)
        for _ in range(min(n_kv, max_kv)):
            key = string()
            (kind,) = struct.unpack("<I", read(4))
            if kind in _GGUF_SCALAR:
                fmt = _GGUF_SCALAR[kind]
                (out[key],) = struct.unpack(fmt, read(struct.calcsize(fmt)))
            elif kind == 8:
                out[key] = string()
            elif kind == 9:
                item, n = struct.unpack("<IQ", read(12))
                if item in _GGUF_SCALAR:
                    size = struct.calcsize(_GGUF_SCALAR[item])
                    if n <= 4096:
                        out[key] = struct.unpack("<%d%s" % (n, _GGUF_SCALAR[item][1]), read(size * n))
                    else:
                        f.seek(size * n, 1)
                elif item == 8:
                    for _ in range(n):
                        string()
                    out[key] = n
                else:
                    raise ValueError("GGUF key %s has an array of type %d" % (key, item))
            else:
                raise ValueError("GGUF key %s has type %d" % (key, kind))
    return out


def check_mmproj(path) -> Path:
    """The projector given with ``--vision-file``: an existing mmproj GGUF with a vision encoder whose output has ``OUT_DIM``
    (2048) values per image token and no deepstack layers (the encoder reads exactly that many floats per token from mtmd).
    Only the GGUF header is read.  Returns the absolute path."""
    if not path:
        raise VkMtmdError("--vision-backend vk-mtmd needs the projector of Qwen4-35B-A3B in GGUF form: pass --vision-file "
                          "mmproj-Qwen4-35B-A3B-*.gguf (or set YASAKANI_Q4_VISION_FILE); the YQV4 .yskn sidecar is for "
                          "--vision-backend cuda")
    p = Path(os.path.abspath(os.fspath(path)))
    if not p.is_file():
        raise VkMtmdFileNotFound("vision (vk-mtmd): mmproj GGUF not found: %s" % p)
    with open(p, "rb") as fh:
        magic = fh.read(4)
    if magic != b"GGUF":
        hint = " (a YQV4 .yskn sidecar needs --vision-backend cuda)" if magic == b"YQV4" else ""
        raise VkMtmdError("vision (vk-mtmd): %s is not a GGUF file%s; pass the mmproj GGUF of Qwen4-35B-A3B" % (p, hint))
    try:
        kv = read_gguf_header(p)
    except (ValueError, struct.error) as ex:
        raise VkMtmdError("vision (vk-mtmd): cannot read the GGUF header of %s: %s" % (p, ex)) from None
    want = "; pass the mmproj GGUF of Qwen4-35B-A3B (mmproj-Qwen4-35B-A3B-*.gguf)"
    if kv.get("general.architecture") != "clip":
        raise VkMtmdError("vision (vk-mtmd): %s is not a projector (general.architecture %r, expected 'clip'; a text model?)%s"
                          % (p, kv.get("general.architecture"), want))
    if kv.get("clip.has_vision_encoder") is not True:
        raise VkMtmdError("vision (vk-mtmd): %s has no vision encoder (clip.has_vision_encoder is not true)%s" % (p, want))
    dim = kv.get("clip.vision.projection_dim")
    flags = kv.get("clip.vision.is_deepstack_layers", ())
    deepstack = sum(bool(x) for x in flags) if isinstance(flags, tuple) else 0
    if dim != OUT_DIM or deepstack:
        raise VkMtmdError("vision (vk-mtmd): %s makes %s values per image token (projection_dim %s, %d deepstack layers); Qwen4 "
                          "needs %d%s" % (p, "?" if dim is None else dim * (1 + deepstack), dim, deepstack, OUT_DIM, want))
    return p


# ---- device selection (pure Python) ------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class VkDevice:
    handle: Optional[int]
    name: str                        # "Vulkan0", ...
    description: str                 # "AMD Radeon 780M Graphics", ...
    type: int                        # enum ggml_backend_dev_type


def _listing(devs: Sequence[VkDevice]) -> str:
    kind = {1: "GPU", DEVICE_TYPE_IGPU: "iGPU"}
    return ", ".join("%s (%s, %s)" % (d.name, d.description, kind.get(d.type, "type %d" % d.type)) for d in devs) or "none"


def select_device(devices: Sequence[VkDevice], spec: str) -> VkDevice:
    """Pick the Vulkan device of ``spec`` among ``devices`` (non-Vulkan entries are ignored); VkMtmdError with the list."""
    vk = [d for d in devices if d.name.lower().startswith("vulkan")]
    s = (spec or "auto").strip()
    hint = "; choose one with --vision-vk-device N|VulkanN|<part of the description> (or %s)" % ENV_DEVICE
    if not vk:
        raise VkMtmdError("vision (vk-mtmd): no Vulkan device found (is a Vulkan driver installed?)")
    if s.lower() == "auto":
        igpu = [d for d in vk if d.type == DEVICE_TYPE_IGPU]
        if not igpu:
            raise VkMtmdError("vision (vk-mtmd): no integrated Vulkan GPU found among %s%s" % (_listing(vk), hint))
        return igpu[0]
    name = "vulkan" + s if s.isdigit() else s.lower()
    exact = [d for d in vk if d.name.lower() == name]
    if exact:
        return exact[0]
    if s.isdigit() or (name.startswith("vulkan") and name[6:].isdigit()):
        raise VkMtmdError("vision (vk-mtmd): no Vulkan device %s; available: %s" % (s, _listing(vk)))
    hits = [d for d in vk if s.lower() in d.description.lower()]
    if len(hits) != 1:
        raise VkMtmdError("vision (vk-mtmd): --vision-vk-device %r matches %d Vulkan devices; available: %s%s"
                          % (s, len(hits), _listing(vk), hint))
    return hits[0]


def check_implicit_device(devices: Sequence[VkDevice], chosen: VkDevice) -> None:
    """Builds whose ``mtmd_context_params`` has no ``device`` field (release b10488) pick the device themselves: the one named
    by ``$MTMD_BACKEND_DEVICE`` if the user set it, else the first discrete GPU, else the first integrated one.  Refuse when
    that is not the chosen device, rather than run elsewhere.  The variable is only read here, never set: the process
    environment stays the user's."""
    env = (os.environ.get("MTMD_BACKEND_DEVICE") or "").strip()
    if env and env.lower() == chosen.name.lower():
        return
    gpu = [d for d in devices if d.type == 1] or [d for d in devices if d.type == DEVICE_TYPE_IGPU]
    if env or not gpu or gpu[0].name != chosen.name:
        raise VkMtmdError("vision (vk-mtmd): this llama.cpp build cannot be told the device and would use %s instead of %s; "
                          "set MTMD_BACKEND_DEVICE=%s before starting, hide the other Vulkan devices with "
                          "GGML_VK_VISIBLE_DEVICES, or use a newer build (mtmd_context_params with a device field)"
                          % (env or (gpu[0].name if gpu else "the CPU"), chosen.name, chosen.name))


# ---- dummy text model ------------------------------------------------------------------------------------------------------
def make_dummy_vocab_gguf() -> bytes:
    """GGUF v3, no tensors, ``llama`` arch with ``embedding_length`` 2048, a gpt2 vocabulary of <|endoftext|>,
    <|vision_start|>, <|vision_end|> (544 bytes).  mtmd reads only the vocabulary and the width from it."""
    def s(x: str) -> bytes:
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def kv_u32(k: str, v: int) -> bytes:
        return s(k) + struct.pack("<II", 4, v)

    def kv_str(k: str, v: str) -> bytes:
        return s(k) + struct.pack("<I", 8) + s(v)

    def kv_arr_str(k: str, vs) -> bytes:
        return s(k) + struct.pack("<IIQ", 9, 8, len(vs)) + b"".join(s(v) for v in vs)

    def kv_arr_i32(k: str, vs) -> bytes:
        return s(k) + struct.pack("<IIQ", 9, 5, len(vs)) + b"".join(struct.pack("<i", v) for v in vs)

    kvs = [
        kv_str("general.architecture", "llama"),
        kv_u32("llama.embedding_length", OUT_DIM),
        kv_u32("llama.block_count", 1),
        kv_u32("llama.context_length", 512),
        kv_u32("llama.attention.head_count", 1),
        kv_u32("llama.feed_forward_length", OUT_DIM),
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_arr_str("tokenizer.ggml.tokens", ["<|endoftext|>", "<|vision_start|>", "<|vision_end|>"]),
        kv_arr_i32("tokenizer.ggml.token_type", [3, 3, 3]),
        kv_arr_str("tokenizer.ggml.merges", []),
    ]
    blob = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs)
    return blob + b"\0" * ((-len(blob)) % 32)


# ---- structure layouts -----------------------------------------------------------------------------------------------------
_MODEL_HEAD = [("devices", P), ("tensor_buft_overrides", P), ("n_gpu_layers", C.c_int32), ("split_mode", C.c_int32),
               ("load_mode", C.c_int32)]
_MODEL_TAIL = [("main_gpu", C.c_int32), ("tensor_split", P), ("progress_callback", P), ("progress_callback_user_data", P),
               ("kv_overrides", P), ("vocab_only", C.c_bool), ("check_tensors", C.c_bool), ("use_extra_bufts", C.c_bool),
               ("no_host", C.c_bool), ("no_alloc", C.c_bool), ("load_mtp", C.c_bool)]


class _ModelParams(C.Structure):             # llama_model_params of release b10488 (as in _mtmd.py)
    _fields_ = _MODEL_HEAD + _MODEL_TAIL


class _ModelParamsLazy(C.Structure):         # later trees: lazy_mode after load_mode
    _fields_ = _MODEL_HEAD + [("lazy_mode", C.c_int32)] + _MODEL_TAIL


_CTX_TAIL = [("print_timings", C.c_bool), ("n_threads", C.c_int32), ("image_marker", C.c_char_p), ("media_marker", P),
             ("flash_attn_type", C.c_int32), ("warmup", C.c_bool), ("image_min_tokens", C.c_int32),
             ("image_max_tokens", C.c_int32), ("cb_eval", P), ("cb_eval_user_data", P), ("batch_max_tokens", C.c_int32),
             ("progress_callback", P), ("progress_callback_user_data", P)]


class _CtxParams(C.Structure):               # mtmd_context_params of release b10488 (as in _mtmd.py)
    _fields_ = [("use_gpu", C.c_bool)] + _CTX_TAIL


class _CtxParamsDevice(C.Structure):         # later trees: ggml_backend_dev_t device after use_gpu
    _fields_ = [("use_gpu", C.c_bool), ("device", P)] + _CTX_TAIL


class _Probe(C.Structure):                   # larger than every layout: a by-value return can never overrun it
    _fields_ = [("raw", C.c_uint8 * 256)]


class _InputText(C.Structure):
    _fields_ = [("text", C.c_char_p), ("text_len", C.c_size_t), ("add_special", C.c_bool), ("parse_special", C.c_bool)]


def _field(layout, name) -> int:
    return getattr(layout, name).offset


def _probe_defaults(lib, name: str) -> bytes:
    fn = lib[name]                           # a fresh function object: restype here does not affect other bindings
    fn.argtypes, fn.restype = [], _Probe
    return bytes(fn().raw)


def match_model_layout(raw: bytes):
    """The llama_model_params layout whose default booleans (vocab_only .. load_mtp = F, F, T, F, F, F) sit where the bytes have
    them, after a NULL kv_overrides, else None.  Only bytes inside the candidate layout are compared: ctypes does not clear the
    rest of the probe buffer, so it may hold anything.  The candidates exclude each other: the booleans of the shorter layout
    lie inside the (NULL) kv_overrides of the longer one."""
    want = bytes([0, 0, 1, 0, 0, 0])
    for layout in (_ModelParamsLazy, _ModelParams):
        off = _field(layout, "vocab_only")
        kv = _field(layout, "kv_overrides")
        if raw[off:off + 6] == want and raw[kv:kv + 8] == bytes(8):
            return layout
    return None


def match_ctx_layout(raw: bytes, marker: int):
    """The mtmd_context_params layout whose defaults (media_marker = mtmd_default_marker(), n_threads 4, batch_max_tokens 1024)
    sit where the bytes have them, else None.  As in ``match_model_layout`` only bytes inside the candidate are compared; the
    pointer to the marker cannot appear at the other layout's offset (there: print_timings and n_threads, or the token limits)."""
    ptr = struct.calcsize("P")
    for layout in (_CtxParamsDevice, _CtxParams):
        mm = _field(layout, "media_marker")
        nt = _field(layout, "n_threads")
        bt = _field(layout, "batch_max_tokens")
        if (int.from_bytes(raw[mm:mm + ptr], sys.byteorder) == marker and struct.unpack_from("<i", raw, nt)[0] == 4
                and struct.unpack_from("<i", raw, bt)[0] == 1024):
            return layout
    return None


def _bind(lib, name, args, result):
    try:
        fn = getattr(lib, name)
    except AttributeError:
        raise VkMtmdError("vision (vk-mtmd): the llama.cpp library has no function %s (too old a build?)" % name) from None
    fn.argtypes, fn.restype = args, result
    return fn


# llama.cpp prints every detail of the model and of each encode.  Only its warnings and errors are passed on to stderr.
_LOG_FN = C.CFUNCTYPE(None, C.c_int, C.c_char_p, C.c_void_p)
_log_level = [0]


def _log(level, text, _user):
    try:
        if level != 5:                                       # GGML_LOG_LEVEL_CONT continues the line before
            _log_level[0] = level
        if _log_level[0] >= 3 and text:                      # GGML_LOG_LEVEL_WARN, GGML_LOG_LEVEL_ERROR
            sys.stderr.write(text.decode("utf-8", "replace"))
    except Exception:                                        # noqa: BLE001 - never raise into the library
        pass


_LOG_CALLBACK = _LOG_FN(_log)


# ---- process-wide libraries --------------------------------------------------------------------------------------------------
class _Native:
    """The libraries of one llama.cpp folder with only ggml-vulkan and one CPU backend registered (loaded once per process; the
    libraries stay loaded until exit)."""

    _inst: Optional["_Native"] = None
    _error: Optional[VkMtmdError] = None
    _lock = threading.Lock()

    @classmethod
    def get(cls, llama_dir: str) -> "_Native":
        d = check_llama_dir(llama_dir)
        with cls._lock:
            if cls._error is not None:                       # backends cannot be unregistered: a failed load is final
                raise VkMtmdError("%s (failed earlier in this process; restart it after fixing the cause)" % cls._error)
            if cls._inst is None:
                try:
                    cls._inst = cls(d)
                except VkMtmdError as ex:
                    cls._error = ex
                    raise
            elif os.path.normcase(cls._inst.dir) != os.path.normcase(str(d)):
                raise VkMtmdError("vision (vk-mtmd): llama.cpp libraries already loaded from %s (requested %s)"
                                  % (cls._inst.dir, d))
            return cls._inst

    def __init__(self, d: Path):
        self.dir = str(d)
        self._dll_dir = os.add_dll_directory(self.dir) if sys.platform == "win32" else None
        try:
            libs = {s: C.CDLL(str(d / lib_name(s))) for s in _LIBS}
        except OSError as ex:
            raise VkMtmdError("vision (vk-mtmd): cannot load the llama.cpp libraries of %s: %s" % (d, ex)) from ex
        self.ggml_base, self.ggml, self.llama, self.mtmd = (libs[s] for s in _LIBS)
        g, gb = self.ggml, self.ggml_base
        reg_count = _bind(g, "ggml_backend_reg_count", [], C.c_size_t)
        backend_load = _bind(g, "ggml_backend_load", [C.c_char_p], P)
        self._dev_count = _bind(g, "ggml_backend_dev_count", [], C.c_size_t)
        self._dev_get = _bind(g, "ggml_backend_dev_get", [C.c_size_t], P)
        dev_lib = gb if hasattr(gb, "ggml_backend_dev_name") else g
        self._dev_name = _bind(dev_lib, "ggml_backend_dev_name", [P], C.c_char_p)
        self._dev_desc = _bind(dev_lib, "ggml_backend_dev_description", [P], C.c_char_p)
        self._dev_type = _bind(dev_lib, "ggml_backend_dev_type", [P], C.c_int)
        if reg_count() != 0:
            raise VkMtmdError("vision (vk-mtmd): the llama.cpp build of %s registers backends by itself (built without "
                              "GGML_BACKEND_DL); only ggml-vulkan and one CPU backend may be loaded; %s" % (d, _HELP_LIBS))
        self.backends = []
        for p in (d / lib_name(_VULKAN), self._best_cpu(d)):
            if "cuda" in p.name.lower():                     # never: the NVIDIA GPU belongs to the main engine
                raise VkMtmdError("vision (vk-mtmd): refusing to load %s" % p.name)
            if not backend_load(str(p).encode("utf-8")):
                extra = " (is a Vulkan driver installed? ggml-vulkan needs the Vulkan loader)" if p.name == lib_name(_VULKAN) else ""
                raise VkMtmdError("vision (vk-mtmd): ggml_backend_load(%s) failed%s" % (p, extra))
            self.backends.append(p.name)

        llama_log = _bind(self.llama, "llama_log_set", [P, P], None)
        mtmd_log = _bind(self.mtmd, "mtmd_log_set", [P, P], None)
        llama_log(C.cast(_LOG_CALLBACK, P), None)
        mtmd_log(C.cast(_LOG_CALLBACK, P), None)
        atexit.register(self._restore_logs, llama_log, mtmd_log)

        marker = _bind(self.mtmd, "mtmd_default_marker", [], P)()
        self.model_layout = match_model_layout(_probe_defaults(self.llama, "llama_model_default_params"))
        self.ctx_layout = match_ctx_layout(_probe_defaults(self.mtmd, "mtmd_context_params_default"), marker or -1)
        if self.model_layout is None or self.ctx_layout is None:
            raise VkMtmdError("vision (vk-mtmd): unsupported llama.cpp build in %s: the layout of %s differs from the known "
                              "ones; use release b10488 or a later Vulkan build with the same structures"
                              % (d, "llama_model_params" if self.model_layout is None else "mtmd_context_params"))
        self.model_default_params = _bind(self.llama, "llama_model_default_params", [], self.model_layout)
        self.model_load = _bind(self.llama, "llama_model_load_from_file", [C.c_char_p, self.model_layout], P)
        self.model_free = _bind(self.llama, "llama_model_free", [P], None)
        sig = {
            "mtmd_context_params_default": ([], self.ctx_layout),
            "mtmd_init_from_file": ([C.c_char_p, P, self.ctx_layout], P),
            "mtmd_free": ([P], None),
            "mtmd_bitmap_init": ([C.c_uint32, C.c_uint32, P], P), "mtmd_bitmap_free": ([P], None),
            "mtmd_input_chunks_init": ([], P), "mtmd_input_chunks_free": ([P], None),
            "mtmd_input_chunks_size": ([P], C.c_size_t), "mtmd_input_chunks_get": ([P, C.c_size_t], P),
            "mtmd_input_chunk_get_type": ([P], C.c_int32), "mtmd_input_chunk_get_n_tokens": ([P], C.c_size_t),
            "mtmd_tokenize": ([P, P, C.POINTER(_InputText), C.POINTER(P), C.c_size_t], C.c_int32),
            "mtmd_encode_chunk": ([P, P], C.c_int32), "mtmd_get_output_embd": ([P], C.POINTER(C.c_float)),
        }
        self.f = {k: _bind(self.mtmd, k, *v) for k, v in sig.items()}      # all found before any of them is called

    @staticmethod
    def _best_cpu(d: Path) -> Path:
        """The CPU variant that ggml itself would pick: the highest ``ggml_backend_score`` (0 = not supported by this CPU)."""
        best, best_score = None, 0
        for p in _cpu_backends(d):
            try:
                score_fn = getattr(C.CDLL(str(p)), "ggml_backend_score", None)
            except OSError:
                continue
            if score_fn is None:
                score = 1                                    # a single non-variant build exports no score
            else:
                score_fn.argtypes, score_fn.restype = [], C.c_int
                score = int(score_fn())
            if score > best_score:
                best, best_score = p, score
        if best is None:
            raise VkMtmdError("vision (vk-mtmd): no CPU backend in %s supports this processor" % d)
        return best

    def devices(self) -> List[VkDevice]:
        out = []
        for i in range(int(self._dev_count())):
            dev = self._dev_get(i)
            out.append(VkDevice(dev, (self._dev_name(dev) or b"").decode("utf-8", "replace"),
                                (self._dev_desc(dev) or b"").decode("utf-8", "replace"), int(self._dev_type(dev))))
        return out

    @staticmethod
    def _restore_logs(llama_log, mtmd_log) -> None:
        for fn in (llama_log, mtmd_log):
            try:
                fn(None, None)
            except Exception:                                # noqa: BLE001
                pass


# ---- encoder ---------------------------------------------------------------------------------------------------------------
class VulkanMtmdVisionEncoder:
    """Qwen4 Vision Tower (mmproj GGUF) on a Vulkan device through llama.cpp mtmd.  ``encode_rgb_u8`` returns BF16 bits
    ``(n_tokens, 2048)`` like ``Qwen4Engine.encode_rgb_u8``.  Loads on first use; ``unload`` frees the projector."""

    def __init__(self, mmproj, options: VkMtmdOptions, *, max_image_tokens: int = 4096):
        self.mmproj = check_mmproj(mmproj)
        self.options = options
        self.max_image_tokens = int(max_image_tokens)
        self.device: Optional[VkDevice] = None
        self.load_seconds = self.last_encode_seconds = 0.0
        self._lock = threading.Lock()
        self._nat: Optional[_Native] = None
        self._model = self._ctx = None
        self._vocab_path: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return bool(self._ctx)

    @property
    def device_label(self) -> str:
        return "%s (%s)" % (self.device.name, self.device.description) if self.device else self.options.device

    def load(self) -> None:
        with self._lock:
            self._load_locked()

    def _load_locked(self) -> None:
        if self._ctx:
            return
        t0 = time.perf_counter()
        nat = self._nat = _Native.get(self.options.llama_dir)
        dev = select_device(nat.devices(), self.options.device)
        try:
            fd, self._vocab_path = tempfile.mkstemp(prefix="yasakani_vk_vocab_", suffix=".gguf")
            with os.fdopen(fd, "wb") as fh:
                fh.write(make_dummy_vocab_gguf())
            mp = nat.model_default_params()
            mp.vocab_only, mp.n_gpu_layers = True, 0
            devs = (P * 2)(dev.handle, None)                 # the vocabulary-only model touches no other device
            mp.devices = C.cast(devs, P)
            self._model = nat.model_load(self._vocab_path.encode("utf-8"), mp)
            if not self._model:
                raise VkMtmdError("vision (vk-mtmd): llama.cpp cannot open its placeholder text model")
            cp = nat.f["mtmd_context_params_default"]()
            cp.use_gpu, cp.warmup, cp.print_timings, cp.n_threads = True, False, False, self.options.threads
            cp.image_min_tokens, cp.image_max_tokens = 1, self.max_image_tokens
            if hasattr(cp, "device"):
                cp.device = dev.handle
            else:
                check_implicit_device(nat.devices(), dev)
            self._ctx = nat.f["mtmd_init_from_file"](str(self.mmproj).encode("utf-8"), self._model, cp)
            if not self._ctx:
                raise VkMtmdError("vision (vk-mtmd): cannot load the projector %s on %s (is it the mmproj GGUF of "
                                  "Qwen4-35B-A3B, with 2048-wide output?)" % (self.mmproj, dev.name))
            self.device = dev
            self.load_seconds = time.perf_counter() - t0
        except BaseException:
            self._unload_locked()
            raise

    def _unload_locked(self) -> None:
        nat = self._nat
        if self._ctx and nat is not None:
            nat.f["mtmd_free"](self._ctx)
        self._ctx = None
        if self._model and nat is not None:
            nat.model_free(self._model)
        self._model = None
        if self._vocab_path:
            try:
                os.unlink(self._vocab_path)
            except OSError:
                pass
            self._vocab_path = None

    def unload(self) -> None:
        with self._lock:
            self._unload_locked()

    close = unload

    def encode_rgb_u8(self, rgb_u8) -> np.ndarray:
        """uint8 ``[H, W, 3]`` (or ``[1, H, W, 3]``), sides multiples of 32 -> BF16 bits ``((H//32)*(W//32), 2048)``."""
        arr = np.asarray(rgb_u8)
        if arr.ndim == 4:
            if arr.shape[0] != 1:
                raise ValueError("vision (vk-mtmd): %d frames; only single images are supported" % arr.shape[0])
            arr = arr[0]
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise ValueError("vision (vk-mtmd): expected uint8 [H, W, 3], got %s %s" % (arr.dtype, arr.shape))
        h, w = int(arr.shape[0]), int(arr.shape[1])
        if h <= 0 or w <= 0 or h % STRIDE_PX or w % STRIDE_PX:
            raise ValueError("vision (vk-mtmd): sides must be positive multiples of %d, got %dx%d" % (STRIDE_PX, w, h))
        arr = np.ascontiguousarray(arr)
        expect = (h // STRIDE_PX) * (w // STRIDE_PX)
        with self._lock:
            self._load_locked()
            f = self._nat.f
            t0 = time.perf_counter()
            bitmap = chunks = None
            try:
                bitmap = f["mtmd_bitmap_init"](w, h, arr.ctypes.data)
                if not bitmap:
                    raise VkMtmdError("vision (vk-mtmd): mtmd_bitmap_init failed")
                chunks = f["mtmd_input_chunks_init"]()
                marker = b"<__media__>"
                text = _InputText(marker, len(marker), False, True)
                rc = f["mtmd_tokenize"](self._ctx, chunks, C.byref(text), (P * 1)(bitmap), 1)
                if rc != 0:
                    raise VkMtmdError("vision (vk-mtmd): image preprocessing failed (mtmd_tokenize %d)" % rc)
                image = [c for c in (f["mtmd_input_chunks_get"](chunks, i) for i in range(int(f["mtmd_input_chunks_size"](chunks))))
                         if f["mtmd_input_chunk_get_type"](c) == _CHUNK_TYPE_IMAGE]
                if len(image) != 1:
                    raise VkMtmdError("vision (vk-mtmd): expected one image chunk, got %d" % len(image))
                n = int(f["mtmd_input_chunk_get_n_tokens"](image[0]))
                if n != expect:
                    raise VkMtmdError("vision (vk-mtmd): mtmd made %d image tokens of a %dx%d image, expected %d (it resized "
                                      "the image; image_max_tokens=%d)" % (n, w, h, expect, self.max_image_tokens))
                rc = f["mtmd_encode_chunk"](self._ctx, image[0])
                if rc != 0:
                    raise VkMtmdError("vision (vk-mtmd): encode failed on %s (mtmd_encode_chunk %d)" % (self.device_label, rc))
                out = f["mtmd_get_output_embd"](self._ctx)
                if not out:
                    raise VkMtmdError("vision (vk-mtmd): mtmd returned no features")
                feats = np.ctypeslib.as_array(out, shape=(n * OUT_DIM,)).reshape(n, OUT_DIM).copy()
            finally:
                if chunks:
                    f["mtmd_input_chunks_free"](chunks)
                if bitmap:
                    f["mtmd_bitmap_free"](bitmap)                 # mtmd_tokenize copied the pixels
            if not np.isfinite(feats).all():
                raise VkMtmdError("vision (vk-mtmd): non-finite image features from %s" % self.device_label)
            self.last_encode_seconds = time.perf_counter() - t0
        return to_bfloat16(feats)

    def __repr__(self) -> str:
        return "VulkanMtmdVisionEncoder(%s, device=%s, loaded=%s)" % (self.mmproj.name, self.device_label, self.is_loaded)
