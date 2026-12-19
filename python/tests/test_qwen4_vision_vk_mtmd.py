# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests of the optional Qwen4 ``--vision-backend vk-mtmd`` backend (``yasakani.qwen4_vision_vk``).

``ctypes.CDLL`` is replaced by ``unittest.mock`` fakes: no llama.cpp / mtmd / ggml-vulkan library, Vulkan driver or GPU is
needed, and nothing native is loaded.  Run with ``PYTHONPATH=<repo>/python`` and ``CUDA_VISIBLE_DEVICES=""``.
"""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from yasakani import qwen4_vision_vk as vk
from yasakani._mtmd import lib_name
from yasakani._native import YasakaniError

_ENV_KEYS = (vk.ENV_BACKEND, vk.ENV_LLAMA_DIR, vk.ENV_DEVICE, "MTMD_BACKEND_DEVICE", "YASAKANI_Q4_VISION_FILE")


# ---- fixtures ----------------------------------------------------------------------------------------------------------------
def _gguf(path: Path, kvs) -> Path:
    """Minimal GGUF v3 header (no tensors) with the given (key, kind, value) entries."""
    def s(x: str) -> bytes:
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    body = b""
    for key, kind, value in kvs:
        body += s(key) + struct.pack("<I", kind)
        if kind == 8:
            body += s(value)
        elif kind == 7:
            body += struct.pack("<?", value)
        elif kind == 4:
            body += struct.pack("<I", value)
        else:
            raise ValueError(kind)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + body)
    return path


def _mmproj(path: Path, dim: int = vk.OUT_DIM) -> Path:
    return _gguf(path, [("general.architecture", 8, "clip"), ("clip.has_vision_encoder", 7, True),
                        ("clip.vision.projection_dim", 4, dim)])


def _llama_dir(root: Path, skip=()) -> Path:
    """A folder with empty stand-ins of the libraries ``check_llama_dir`` looks for (minus ``skip`` stems)."""
    d = root / "llama"
    d.mkdir()
    for stem in ("ggml-base", "ggml", "llama", "mtmd", "ggml-vulkan", "ggml-cpu-x64"):
        if stem not in skip:
            (d / lib_name(stem)).write_bytes(b"")
    return d


_DEVICES = [  # (handle, name, description, ggml_backend_dev_type)
    (0x1000, b"Vulkan0", b"NVIDIA GeForce RTX 3090", 1),
    (0x2000, b"Vulkan1", b"AMD Radeon 780M Graphics", vk.DEVICE_TYPE_IGPU),
    (0x3000, b"CPU", b"AMD Ryzen 7 8700G", 0),
]


class _FakeLlama:
    """``ctypes.CDLL`` stand-in: one MagicMock per library, wired like a Vulkan build of llama.cpp (b10488+ with the
    ``device`` field of mtmd_context_params).  Records the parameters the encoder hands to llama.cpp / mtmd."""

    MARKER = 0x7F00AA
    MODEL = 0x5100
    CTX = 0x5200
    BITMAP = 0x5300
    CHUNKS = 0x5400
    CHUNK = 0x5500

    def __init__(self, devices=_DEVICES, ctx_layout=vk._CtxParamsDevice):
        self.libs = {}
        self.loaded_paths = []
        self.devices = list(devices)
        self.ctx_layout = ctx_layout
        self.model_devices = None          # devices list given to llama_model_load_from_file (read during the call)
        self.model_params = None
        self.ctx_params = None
        self.n_tokens = 0
        self.features = None               # float32 buffer returned by mtmd_get_output_embd (kept alive here)

    # ctypes.CDLL(path) -> fake library
    def __call__(self, path, *a, **k):
        self.loaded_paths.append(str(path))
        stem = Path(str(path)).name
        lib = self.libs.get(stem)
        if lib is None:
            lib = self.libs[stem] = mock.MagicMock(name=stem)
            self._wire(stem, lib)
        return lib

    def lib(self, stem: str):
        return self.libs[lib_name(stem)]

    def _wire(self, stem, lib):
        if stem == lib_name("ggml"):
            lib.ggml_backend_reg_count.return_value = 0
            lib.ggml_backend_load.return_value = 0xBAC
            lib.ggml_backend_dev_count.return_value = len(self.devices)
            lib.ggml_backend_dev_get.side_effect = lambda i: self.devices[i][0]
        elif stem == lib_name("ggml-base"):
            by_handle = {d[0]: d for d in self.devices}
            lib.ggml_backend_dev_name.side_effect = lambda h: by_handle[h][1]
            lib.ggml_backend_dev_description.side_effect = lambda h: by_handle[h][2]
            lib.ggml_backend_dev_type.side_effect = lambda h: by_handle[h][3]
        elif stem.startswith(lib_name("ggml-cpu").split(".")[0]) or "ggml-cpu" in stem:
            lib.ggml_backend_score.return_value = 10
        elif stem == lib_name("llama"):
            mp = vk._ModelParams()
            mp.use_extra_bufts = True                        # defaults: vocab_only..load_mtp = F, F, T, F, F, F
            lib.__getitem__.return_value.return_value = mock.Mock(raw=bytes(mp) + b"\xee" * (256 - ctypes.sizeof(mp)))
            lib.llama_model_default_params.side_effect = lambda: self._model_defaults()
            lib.llama_model_load_from_file.side_effect = self._model_load
        elif stem == lib_name("mtmd"):
            lib.mtmd_default_marker.return_value = self.MARKER
            cp = self._ctx_defaults()
            lib.__getitem__.return_value.return_value = mock.Mock(raw=bytes(cp) + b"\xee" * (256 - ctypes.sizeof(cp)))
            lib.mtmd_context_params_default.side_effect = self._ctx_defaults
            lib.mtmd_init_from_file.side_effect = self._init_ctx
            lib.mtmd_bitmap_init.return_value = self.BITMAP
            lib.mtmd_input_chunks_init.return_value = self.CHUNKS
            lib.mtmd_tokenize.return_value = 0
            lib.mtmd_input_chunks_size.return_value = 1
            lib.mtmd_input_chunks_get.return_value = self.CHUNK
            lib.mtmd_input_chunk_get_type.return_value = 1         # MTMD_INPUT_CHUNK_TYPE_IMAGE
            lib.mtmd_input_chunk_get_n_tokens.side_effect = lambda c: self.n_tokens
            lib.mtmd_encode_chunk.return_value = 0
            lib.mtmd_get_output_embd.side_effect = self._output

    @staticmethod
    def _model_defaults():
        mp = vk._ModelParams()
        mp.use_extra_bufts = True
        return mp

    def _ctx_defaults(self):
        cp = self.ctx_layout()
        cp.media_marker, cp.n_threads, cp.batch_max_tokens = self.MARKER, 4, 1024
        cp.use_gpu = True
        return cp

    def _model_load(self, path, mp):
        self.model_params = mp
        arr = ctypes.cast(mp.devices, ctypes.POINTER(ctypes.c_void_p))   # alive during the call only
        self.model_devices = [arr[0], arr[1]]
        assert Path(path.decode("utf-8")).is_file()                    # the dummy vocab GGUF exists while loading
        return self.MODEL

    def _init_ctx(self, path, model, cp):
        self.ctx_params = cp
        assert model == self.MODEL
        return self.CTX

    def _output(self, ctx):
        n = self.n_tokens
        self.features = (ctypes.c_float * (n * vk.OUT_DIM))(*np.linspace(-2.0, 2.0, n * vk.OUT_DIM, dtype=np.float32))
        return ctypes.cast(self.features, ctypes.POINTER(ctypes.c_float))


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        env = mock.patch.dict(os.environ, {})
        env.start()
        self.addCleanup(env.stop)
        for k in _ENV_KEYS:
            os.environ.pop(k, None)
        # the process-wide library singleton must start empty in every test
        for attr in ("_inst", "_error"):
            p = mock.patch.object(vk._Native, attr, None)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(vk.atexit, "register")
        p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def fake_ctypes(self, fake=None):
        fake = fake or _FakeLlama()
        p = mock.patch.object(vk.C, "CDLL", side_effect=fake)
        p.start()
        self.addCleanup(p.stop)
        if sys.platform == "win32":
            q = mock.patch.object(vk.os, "add_dll_directory", return_value=mock.Mock())
            q.start()
            self.addCleanup(q.stop)
        return fake


# ---- missing mmproj ----------------------------------------------------------------------------------------------------------
class MissingMmprojTests(_Base):
    def test_no_vision_file_says_how_to_fix(self):
        with self.assertRaises(vk.VkMtmdError) as cm:
            vk.check_mmproj(None)
        msg = str(cm.exception)
        self.assertIn("--vision-file", msg)
        self.assertIn("mmproj", msg)
        self.assertIn("YASAKANI_Q4_VISION_FILE", msg)

    def test_nonexistent_mmproj_is_file_not_found(self):
        missing = self.root / "mmproj-Qwen4-35B-A3B-BF16.gguf"
        with self.assertRaises(vk.VkMtmdFileNotFound) as cm:
            vk.check_mmproj(missing)
        self.assertIsInstance(cm.exception, FileNotFoundError)
        self.assertIn("mmproj GGUF not found", str(cm.exception))
        self.assertIn(str(missing), str(cm.exception))

    def test_encoder_constructor_checks_mmproj_before_touching_ctypes(self):
        fake = self.fake_ctypes()
        opts = vk.VkMtmdOptions(llama_dir=str(_llama_dir(self.root)))
        with self.assertRaises(vk.VkMtmdFileNotFound):
            vk.VulkanMtmdVisionEncoder(self.root / "nope.gguf", opts)
        self.assertEqual(fake.loaded_paths, [])

    def test_yqv4_sidecar_points_to_cuda_backend(self):
        p = self.root / "qwen4_vision_q8.yskn"
        p.write_bytes(b"YQV4" + b"\0" * 60)
        with self.assertRaises(vk.VkMtmdError) as cm:
            vk.check_mmproj(p)
        self.assertIn("--vision-backend cuda", str(cm.exception))

    def test_wrong_projection_dim_is_refused(self):
        p = _mmproj(self.root / "mmproj-other.gguf", dim=4096)
        with self.assertRaises(vk.VkMtmdError) as cm:
            vk.check_mmproj(p)
        self.assertIn("2048", str(cm.exception))


# ---- missing shared libraries ------------------------------------------------------------------------------------------------
class MissingLibraryTests(_Base):
    def test_missing_folder(self):
        with self.assertRaises(vk.VkMtmdFileNotFound) as cm:
            vk.check_llama_dir(self.root / "no-such-llama")
        self.assertIn("--vision-vk-llama-dir", str(cm.exception))
        self.assertIn(vk.ENV_LLAMA_DIR, str(cm.exception))

    def test_missing_mtmd_library(self):
        d = _llama_dir(self.root, skip=("mtmd",))
        with self.assertRaises(vk.VkMtmdFileNotFound) as cm:
            vk.check_llama_dir(d)
        self.assertIn(lib_name("mtmd"), str(cm.exception))
        self.assertIn("--vision-vk-llama-dir", str(cm.exception))

    def test_missing_ggml_vulkan_library(self):
        d = _llama_dir(self.root, skip=("ggml-vulkan",))
        with self.assertRaises(vk.VkMtmdFileNotFound) as cm:
            vk.check_llama_dir(d)
        msg = str(cm.exception)
        self.assertIn(lib_name("ggml-vulkan"), msg)
        self.assertIn("not a Vulkan build", msg)

    def test_missing_cpu_backend(self):
        d = _llama_dir(self.root, skip=("ggml-cpu-x64",))
        with self.assertRaises(vk.VkMtmdFileNotFound) as cm:
            vk.check_llama_dir(d)
        self.assertIn("GGML_BACKEND_DL", str(cm.exception))

    def test_no_llama_dir_given(self):
        with self.assertRaises(vk.VkMtmdError) as cm:
            vk.resolve_options(None, None, env={})
        self.assertIn("--vision-vk-llama-dir", str(cm.exception))

    def test_unloadable_library_is_wrapped_and_sticky(self):
        d = _llama_dir(self.root)
        p = mock.patch.object(vk.C, "CDLL", side_effect=OSError("[WinError 126] module not found"))
        p.start()
        self.addCleanup(p.stop)
        if sys.platform == "win32":
            q = mock.patch.object(vk.os, "add_dll_directory", return_value=mock.Mock())
            q.start()
            self.addCleanup(q.stop)
        with self.assertRaises(vk.VkMtmdError) as cm:
            vk._Native.get(str(d))
        self.assertIn("cannot load the llama.cpp libraries", str(cm.exception))
        with self.assertRaises(vk.VkMtmdError) as cm2:                 # a failed load is final for the process
            vk._Native.get(str(d))
        self.assertIn("failed earlier", str(cm2.exception))

    def test_cli_wraps_missing_library_as_yasakani_error(self):
        from yasakani import qwen4_cli
        d = _llama_dir(self.root, skip=("ggml-vulkan",))
        args = argparse.Namespace(vision_backend="vk-mtmd", vision_vk_device=None, vision_vk_llama_dir=str(d))
        with self.assertRaises(YasakaniError) as cm:
            qwen4_cli.vision_backend_options(args)
        self.assertIn(lib_name("ggml-vulkan"), str(cm.exception))

    def test_ggml_vulkan_load_failure_mentions_driver(self):
        fake = _FakeLlama()
        self.fake_ctypes(fake)
        d = _llama_dir(self.root)
        fake(str(d / lib_name("ggml")))                                # create, then make ggml_backend_load fail
        fake.lib("ggml").ggml_backend_load.return_value = 0
        with self.assertRaises(vk.VkMtmdError) as cm:
            vk._Native.get(str(d))
        self.assertIn("Vulkan driver", str(cm.exception))


# ---- device selection --------------------------------------------------------------------------------------------------------
class DeviceSelectionTests(_Base):
    DEVS = [vk.VkDevice(h, n.decode(), d.decode(), t) for h, n, d, t in _DEVICES]

    def test_auto_picks_integrated_gpu(self):
        self.assertEqual(vk.select_device(self.DEVS, "auto").name, "Vulkan1")

    def test_index_name_and_description(self):
        self.assertEqual(vk.select_device(self.DEVS, "0").name, "Vulkan0")
        self.assertEqual(vk.select_device(self.DEVS, "Vulkan1").name, "Vulkan1")
        self.assertEqual(vk.select_device(self.DEVS, "780M").name, "Vulkan1")

    def test_unknown_index_lists_devices(self):
        with self.assertRaises(vk.VkMtmdError) as cm:
            vk.select_device(self.DEVS, "7")
        self.assertIn("Vulkan0", str(cm.exception))
        self.assertIn("Vulkan1", str(cm.exception))

    def test_auto_without_igpu_refuses_to_guess(self):
        with self.assertRaises(vk.VkMtmdError) as cm:
            vk.select_device(self.DEVS[:1], "auto")
        self.assertIn("--vision-vk-device", str(cm.exception))

    def test_cli_and_env_forwarding(self):
        d = str(_llama_dir(self.root))
        self.assertEqual(vk.resolve_options(d, "Vulkan1", env={}).device, "Vulkan1")
        self.assertEqual(vk.resolve_options(d, None, env={vk.ENV_DEVICE: "780M"}).device, "780M")
        self.assertEqual(vk.resolve_options(d, "0", env={vk.ENV_DEVICE: "780M"}).device, "0")  # CLI wins
        self.assertEqual(vk.resolve_options(d, None, env={}).device, "auto")

        from yasakani import qwen4_cli
        args = argparse.Namespace(vision_backend="vk-mtmd", vision_vk_device="1", vision_vk_llama_dir=d)
        backend, opts = qwen4_cli.vision_backend_options(args)
        self.assertEqual(backend, "vk-mtmd")
        self.assertEqual(opts.device, "1")
        self.assertEqual(opts.llama_dir, os.path.abspath(d))

    def test_selected_device_reaches_llama_and_mtmd(self):
        fake = self.fake_ctypes()
        d = _llama_dir(self.root)
        enc = vk.VulkanMtmdVisionEncoder(_mmproj(self.root / "mmproj.gguf"), vk.VkMtmdOptions(str(d), device="0"))
        enc.load()
        self.addCleanup(enc.unload)
        self.assertEqual(enc.device.name, "Vulkan0")
        self.assertEqual(fake.ctx_params.device, 0x1000)               # mtmd_context_params.device
        self.assertEqual(fake.model_devices, [0x1000, None])           # llama_model_params.devices, NULL-terminated
        self.assertTrue(fake.model_params.vocab_only)
        self.assertEqual(fake.model_params.n_gpu_layers, 0)

    def test_only_vulkan_and_one_cpu_backend_are_loaded(self):
        fake = self.fake_ctypes()
        d = _llama_dir(self.root)
        (d / lib_name("ggml-cuda")).write_bytes(b"")
        vk._Native.get(str(d))
        loaded = [c.args[0] for c in fake.lib("ggml").ggml_backend_load.call_args_list]
        self.assertEqual([Path(p.decode()).name for p in loaded], [lib_name("ggml-vulkan"), lib_name("ggml-cpu-x64")])
        fake.lib("ggml").ggml_backend_load_all.assert_not_called()
        self.assertFalse(any("cuda" in Path(p).name for p in fake.loaded_paths))


# ---- happy path encode -------------------------------------------------------------------------------------------------------
class EncodeTests(_Base):
    def test_encode_shape_dtype_and_cleanup(self):
        fake = self.fake_ctypes()
        d = _llama_dir(self.root)
        enc = vk.VulkanMtmdVisionEncoder(_mmproj(self.root / "mmproj.gguf"), vk.VkMtmdOptions(str(d), device="auto", threads=3))
        img = np.zeros((64, 96, 3), dtype=np.uint8)
        fake.n_tokens = (64 // 32) * (96 // 32)
        out = enc.encode_rgb_u8(img)

        self.assertEqual(out.shape, (6, vk.OUT_DIM))
        self.assertEqual(out.dtype, np.uint16)                         # BF16 bits
        want = vk.to_bfloat16(np.linspace(-2.0, 2.0, 6 * vk.OUT_DIM, dtype=np.float32).reshape(6, vk.OUT_DIM))
        np.testing.assert_array_equal(out, want)
        self.assertTrue(enc.is_loaded)
        self.assertEqual(enc.device.name, "Vulkan1")                   # auto -> the iGPU
        self.assertEqual(fake.ctx_params.n_threads, 3)

        m = fake.lib("mtmd")
        m.mtmd_bitmap_init.assert_called_once()
        self.assertEqual(m.mtmd_bitmap_init.call_args.args[:2], (96, 64))
        m.mtmd_encode_chunk.assert_called_once_with(_FakeLlama.CTX, _FakeLlama.CHUNK)
        m.mtmd_input_chunks_free.assert_called_once_with(_FakeLlama.CHUNKS)   # per-image cleanup
        m.mtmd_bitmap_free.assert_called_once_with(_FakeLlama.BITMAP)
        m.mtmd_free.assert_not_called()

        vocab = Path(enc._vocab_path)
        self.assertTrue(vocab.is_file())
        enc.unload()
        m.mtmd_free.assert_called_once_with(_FakeLlama.CTX)
        fake.lib("llama").llama_model_free.assert_called_once_with(_FakeLlama.MODEL)
        self.assertFalse(vocab.exists())
        self.assertFalse(enc.is_loaded)

    def test_batched_single_frame_accepted(self):
        fake = self.fake_ctypes()
        enc = vk.VulkanMtmdVisionEncoder(_mmproj(self.root / "mmproj.gguf"), vk.VkMtmdOptions(str(_llama_dir(self.root))))
        self.addCleanup(enc.unload)
        fake.n_tokens = 1
        self.assertEqual(enc.encode_rgb_u8(np.zeros((1, 32, 32, 3), np.uint8)).shape, (1, vk.OUT_DIM))

    def test_encode_failure_still_frees_chunks_and_bitmap(self):
        fake = self.fake_ctypes()
        enc = vk.VulkanMtmdVisionEncoder(_mmproj(self.root / "mmproj.gguf"), vk.VkMtmdOptions(str(_llama_dir(self.root))))
        self.addCleanup(enc.unload)
        fake.n_tokens = 1
        enc.load()
        fake.lib("mtmd").mtmd_encode_chunk.return_value = -1
        with self.assertRaises(vk.VkMtmdError):
            enc.encode_rgb_u8(np.zeros((32, 32, 3), np.uint8))
        fake.lib("mtmd").mtmd_input_chunks_free.assert_called_once_with(_FakeLlama.CHUNKS)
        fake.lib("mtmd").mtmd_bitmap_free.assert_called_once_with(_FakeLlama.BITMAP)

    def test_token_count_mismatch_is_reported(self):
        fake = self.fake_ctypes()
        enc = vk.VulkanMtmdVisionEncoder(_mmproj(self.root / "mmproj.gguf"), vk.VkMtmdOptions(str(_llama_dir(self.root))))
        self.addCleanup(enc.unload)
        fake.n_tokens = 5
        with self.assertRaises(vk.VkMtmdError) as cm:
            enc.encode_rgb_u8(np.zeros((32, 32, 3), np.uint8))
        self.assertIn("expected 1", str(cm.exception))

    def test_bad_input_rejected_before_loading(self):
        fake = self.fake_ctypes()
        enc = vk.VulkanMtmdVisionEncoder(_mmproj(self.root / "mmproj.gguf"), vk.VkMtmdOptions(str(_llama_dir(self.root))))
        with self.assertRaises(ValueError):
            enc.encode_rgb_u8(np.zeros((30, 32, 3), np.uint8))
        with self.assertRaises(ValueError):
            enc.encode_rgb_u8(np.zeros((32, 32, 3), np.float32))
        self.assertEqual(fake.loaded_paths, [])

    def test_failed_projector_load_cleans_up(self):
        fake = self.fake_ctypes()
        fake(str(Path("x") / lib_name("mtmd")))
        fake.lib("mtmd").mtmd_init_from_file.side_effect = None
        fake.lib("mtmd").mtmd_init_from_file.return_value = 0
        enc = vk.VulkanMtmdVisionEncoder(_mmproj(self.root / "mmproj.gguf"), vk.VkMtmdOptions(str(_llama_dir(self.root))))
        with self.assertRaises(vk.VkMtmdError) as cm:
            enc.load()
        self.assertIn("cannot load the projector", str(cm.exception))
        fake.lib("llama").llama_model_free.assert_called_once_with(_FakeLlama.MODEL)
        self.assertIsNone(enc._vocab_path)
        self.assertFalse(enc.is_loaded)


# ---- default backend stays cuda ----------------------------------------------------------------------------------------------
class DefaultBackendTests(_Base):
    def test_default_is_cuda_without_importing_vk(self):
        code = (
            "import argparse, sys\n"
            "from yasakani import qwen4_cli, cli\n"
            "a = cli.build_parser().parse_args(['info'])\n"
            "print('parsed', a.vision_backend, a.vision_vk_device, a.vision_vk_llama_dir)\n"
            "print('opts', qwen4_cli.vision_backend_options(a))\n"
            "print('opts_ns', qwen4_cli.vision_backend_options(argparse.Namespace()))\n"
            "print('plan', qwen4_cli._plan_vision_key({'vision_backend': 'vk-mtmd', 'vision': None}))\n"
            "print('vk_imported', 'yasakani.qwen4_vision_vk' in sys.modules)\n"
            "print('mtmd_imported', 'yasakani._mtmd' in sys.modules)\n"
        )
        env = {k: v for k, v in os.environ.items() if k not in _ENV_KEYS}
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = os.pathsep.join([str(Path(vk.__file__).resolve().parents[1])] +
                                            ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = r.stdout.splitlines()
        self.assertIn("parsed None None None", lines)
        self.assertIn("opts ('cuda', None)", lines)
        self.assertIn("opts_ns ('cuda', None)", lines)
        self.assertIn("plan off", lines)
        self.assertIn("vk_imported False", lines)
        self.assertIn("mtmd_imported False", lines)

    def test_explicit_cuda_returns_no_vk_options(self):
        from yasakani import qwen4_cli
        with mock.patch.object(vk.C, "CDLL") as cdll:
            self.assertEqual(qwen4_cli.vision_backend_options(argparse.Namespace(vision_backend="cuda")), ("cuda", None))
            cdll.assert_not_called()
        self.assertEqual(vk.resolve_backend(None, env={}), "cuda")
        self.assertEqual(vk.resolve_backend(None, env={vk.ENV_BACKEND: "VK-MTMD"}), "vk-mtmd")
        with self.assertRaises(vk.VkMtmdError):
            vk.resolve_backend("rocm", env={})

    def test_env_backend_opts_in(self):
        from yasakani import qwen4_cli
        d = str(_llama_dir(self.root))
        with mock.patch.dict(os.environ, {vk.ENV_BACKEND: "vk-mtmd", vk.ENV_LLAMA_DIR: d, vk.ENV_DEVICE: "Vulkan1"}):
            backend, opts = qwen4_cli.vision_backend_options(argparse.Namespace())
        self.assertEqual((backend, opts.device, opts.llama_dir), ("vk-mtmd", "Vulkan1", os.path.abspath(d)))


# ---- CLI parsing -------------------------------------------------------------------------------------------------------------
class CliParsingTests(unittest.TestCase):
    def setUp(self):
        from yasakani import cli
        self.cli = cli

    def test_vk_mtmd_flags_parse(self):
        a = self.cli.build_parser().parse_args([
            "info", "--vision-backend", "vk-mtmd", "--vision-vk-device", "Vulkan1",
            "--vision-vk-llama-dir", "C:/llama-vk", "--vision-file", "mmproj-Qwen4-35B-A3B-BF16.gguf"])
        self.assertEqual(a.vision_backend, "vk-mtmd")
        self.assertEqual(a.vision_vk_device, "Vulkan1")
        self.assertEqual(a.vision_vk_llama_dir, "C:/llama-vk")
        self.assertEqual(a.vision_file, "mmproj-Qwen4-35B-A3B-BF16.gguf")

    def test_flags_on_engine_subcommands(self):
        p = argparse.ArgumentParser()
        self.cli._add_qwen4_args(p, host_experts=True)
        a = p.parse_args(["--vision-backend", "cuda", "--vision-vk-device", "780M"])
        self.assertEqual((a.vision_backend, a.vision_vk_device, a.vision_vk_llama_dir), ("cuda", "780M", None))

    def test_unknown_backend_rejected(self):
        p = argparse.ArgumentParser()
        self.cli._add_qwen4_args(p)
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            p.parse_args(["--vision-backend", "vulkan"])

    def test_non_qwen4_families_reject_vk_mtmd_flags(self):
        from yasakani import cli_common

        parser = self.cli.build_parser()
        cases = (
            (["--vision-backend", "vk-mtmd"], "--vision-backend"),
            (["--vision-vk-device", "Vulkan1"], "--vision-vk-device"),
            (["--vision-vk-llama-dir", "C:/llama-vk"], "--vision-vk-llama-dir"),
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            for k in (vk.ENV_BACKEND, vk.ENV_DEVICE, vk.ENV_LLAMA_DIR,
                      vk.ENV_BACKEND_CANON, vk.ENV_DEVICE_CANON, vk.ENV_LLAMA_DIR_CANON):
                os.environ.pop(k, None)
            for fam in ("qwen35", "gemma4", "inkling2", "inkling2_hf"):
                for extra, flag in cases:
                    with self.subTest(family=fam, extra=extra):
                        args = parser.parse_args(["serve", *extra])
                        with self.assertRaisesRegex(YasakaniError, flag):
                            cli_common.validate_family_options(fam, "serve", args)
            # Qwen4 accepts all three flags.
            q4_args = parser.parse_args([
                "serve", "--vision-backend", "vk-mtmd",
                "--vision-vk-device", "Vulkan1", "--vision-vk-llama-dir", "C:/llama-vk",
            ])
            cli_common.validate_family_options("qwen4", "serve", q4_args)

        # Canonical YSKN_* env vars take precedence over legacy YASAKANI_*.
        self.assertEqual(
            vk.resolve_backend(None, env={vk.ENV_BACKEND_CANON: "vk-mtmd", vk.ENV_BACKEND: "cuda"}),
            "vk-mtmd",
        )
        opts = vk.resolve_options(
            None, None,
            env={
                vk.ENV_LLAMA_DIR_CANON: "C:/canon-llama",
                vk.ENV_LLAMA_DIR: "C:/legacy-llama",
                vk.ENV_DEVICE_CANON: "780M",
                vk.ENV_DEVICE: "0",
            },
        )
        self.assertEqual(opts.llama_dir, os.path.abspath("C:/canon-llama"))
        self.assertEqual(opts.device, "780M")


if __name__ == "__main__":
    unittest.main()
