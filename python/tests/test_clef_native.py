# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ctypes as C
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests.test_qwen4_loop_pkg import _MockQwen4LoopDll
from yasakani import cli
from yasakani import qwen4_native as qnat


class _HiddenDll(_MockQwen4LoopDll):
    def __init__(self, *, flagged: bool = True):
        self.flagged = flagged
        super().__init__()

    def _bind(self):
        super()._bind()
        # Return stable addresses, not a new bytes object on every ctypes callback.
        self._reg("yskn_q4_build_info", C.c_void_p, [], lambda: C.addressof(self._build_info))
        self._reg("yskn_q4_last_error", C.c_void_p, [], lambda: C.addressof(self._last_err))
        if self.flagged:
            self._build_info = C.create_string_buffer(self._build_info.value + b";prefill_hidden=1")

        def _prefill_hidden(h, ids_ptr, n_ids, out_hidden, capacity, out_next):
            for t in range(n_ids):
                out_hidden[t * qnat.HIDDEN_SIZE] = float(ids_ptr[t])
            out_next[0] = 7
            return qnat.STATUS_OK

        self._reg("yskn_q4_prefill_hidden", C.c_int32,
                  [C.c_void_p, C.POINTER(C.c_int32), C.c_int32, C.POINTER(C.c_float), C.c_int64,
                   C.POINTER(C.c_int32)],
                  _prefill_hidden)


class TestPrefillHidden(unittest.TestCase):
    def test_returns_one_state_per_token_and_advances(self):
        lib = qnat.Qwen4NativeLib(cdll=_HiddenDll())
        with qnat.Qwen4Engine("m.yskn", "p.ple4", max_ctx=16384, lib=lib) as eng:
            self.assertTrue(eng.supports_prefill_hidden)
            hidden = eng.prefill_hidden([5, 6, 9])
            self.assertEqual(hidden.shape, (3, qnat.HIDDEN_SIZE))
            np.testing.assert_array_equal(hidden[:, 0], [5.0, 6.0, 9.0])
            self.assertEqual(eng.fed_ids, (5, 6, 9))

    def test_needs_the_export_and_the_build_flag(self):
        for dll in (_MockQwen4LoopDll(), _HiddenDll(flagged=False)):
            lib = qnat.Qwen4NativeLib(cdll=dll)
            with qnat.Qwen4Engine("m.yskn", "p.ple4", max_ctx=16384, lib=lib) as eng:
                self.assertFalse(eng.supports_prefill_hidden)
                with self.assertRaises(qnat.Qwen4Error):
                    eng.prefill_hidden([1])


class _PointerDll(_HiddenDll):
    def _bind(self) -> None:
        super()._bind()
        if self.flagged:
            self._build_info = C.create_string_buffer(self._build_info.value + b";prefill_pointer=1")

        def capture(handle, ids, count, spans, n_spans, out, capacity):
            if count != 7 or n_spans != 2 or capacity != 160 * 4 * 2:
                return qnat.STATUS_ERR_INVALID_ARG
            if spans[2] < spans[1]:
                return qnat.STATUS_ERR_INVALID_ARG
            for i in range(capacity):
                out[i] = float(ids[spans[0] + i % 2] + i)
            return qnat.STATUS_OK

        self._reg("yskn_qwen4_prefill_pointer", C.c_int32,
                  [C.c_void_p, C.POINTER(C.c_int32), C.c_int32, C.POINTER(C.c_int32),
                   C.c_int32, C.POINTER(C.c_float), C.c_int32], capture)


class TestPrefillPointer(unittest.TestCase):
    def test_stub_does_not_enable_extraction(self) -> None:
        lib = qnat.Qwen4NativeLib(cdll=_PointerDll(flagged=False))
        with qnat.Qwen4Engine("m.yskn", "p.ple4", lib=lib) as engine:
            self.assertFalse(engine.supports_clef_pointer)
            with self.assertRaises(qnat.Qwen4Error):
                engine.clef_pointer_scores([1, 2, 3, 4, 5, 6, 7], [[1, 3], [3, 7]])

    def test_pointer_scores_use_source_span_and_discard_generation_state(self) -> None:
        lib = qnat.Qwen4NativeLib(cdll=_PointerDll())
        with qnat.Qwen4Engine("m.yskn", "p.ple4", lib=lib) as engine:
            engine.prefill([11])
            scores = engine.clef_pointer_scores([0, 8, 9, 2, 3, 4, 5], [[1, 3], [3, 7]])
            self.assertEqual(scores.shape, (160, 1, 4, 2))
            np.testing.assert_array_equal(scores[-1, 0, -1], [1286, 1288])
            self.assertEqual(engine.fed_ids, ())

    def test_failed_pointer_call_allows_new_prefill(self) -> None:
        lib = qnat.Qwen4NativeLib(cdll=_PointerDll())
        with qnat.Qwen4Engine("m.yskn", "p.ple4", lib=lib) as engine:
            engine.prefill([11])
            with self.assertRaisesRegex(qnat.Qwen4Error, "yskn_qwen4_prefill_pointer"):
                engine.clef_pointer_scores([0, 8, 9, 2, 3, 4, 5], [[1, 3], [2, 6]])
            engine.prefill([12])
            self.assertEqual(engine.fed_ids, (12,))


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "safetensors")), "needs torch and safetensors")
class TestClefEngineFeatures(unittest.TestCase):
    def test_option_rows_come_from_the_bf16_output_embedding(self):
        import torch
        from safetensors.torch import save_file
        from yasakani.clef_engine import ClefEngineFeatures

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            table = torch.randn(6, qnat.HIDDEN_SIZE).bfloat16()
            save_file({"lm_head.weight": table}, str(path / "model-00001-of-00001.safetensors"))
            (path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"lm_head.weight": "model-00001-of-00001.safetensors"}}))
            engine = mock.Mock(max_ctx=32768, vocab_size=6)
            engine.prefill_hidden.return_value = np.ones((3, qnat.HIDDEN_SIZE), np.float32)
            features = ClefEngineFeatures(engine, path)
            self.assertEqual((features.max_ctx, features.vocab_size), (16384, 6))
            hidden, rows = features.clef_features([1, 2, 3], [4, 1, 4])
            engine.reset.assert_called_once_with()
            engine.prefill_hidden.assert_called_once_with([1, 2, 3])
            self.assertIs(hidden, engine.prefill_hidden.return_value)
            np.testing.assert_array_equal(rows, table[[4, 1, 4]].float().numpy())
            self.assertEqual(features.clef_features([1], [])[1].shape, (0, qnat.HIDDEN_SIZE))
            features.close()
            engine.close.assert_called_once_with()


class TestServeClefNativeArgs(unittest.TestCase):
    def test_weights_need_ple_before_anything_loads(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "model.safetensors.index.json").write_text("{}")
            args = cli.build_parser().parse_args(["serve-clef", "--checkpoint", folder, "--weights", "w.yq4"])
            with self.assertRaisesRegex(cli.YasakaniError, "--ple"):
                args.func(args)

    def test_invalid_native_context_rejected_before_loading_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "model.safetensors.index.json").write_text("{}")
            for length in ("0", "16385"):
                with self.subTest(length=length):
                    args = cli.build_parser().parse_args([
                        "serve-clef", "--checkpoint", folder, "--weights", "w.yq4",
                        "--ple", "p.ple4", "--max-ctx", length,
                    ])
                    with self.assertRaisesRegex(cli.YasakaniError, "--max-ctx"):
                        args.func(args)
