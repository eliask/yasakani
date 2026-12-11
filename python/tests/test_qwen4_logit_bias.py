# SPDX-License-Identifier: Apache-2.0
"""Tests for the optional Qwen4 sparse logit-bias ctypes binding."""
import ctypes as C
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from yasakani import qwen4_native as qnat

import test_qwen4_pkg as q4pkg


class Qwen4LogitBiasTests(unittest.TestCase):
    def open_engine(self, dll):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        model = root / "m.yq4"
        ple = root / "m.ple8"
        model.write_bytes(b"YQ4_STUB")
        ple.write_bytes(b"PLE8")
        lib = qnat.Qwen4NativeLib(cdll=dll)
        engine = qnat.Qwen4Engine(model, ple, max_ctx=64, lib=lib)
        self.addCleanup(engine.close)
        return engine

    def mock_dll(self):
        policy = {}
        calls = []

        def apply_bias(row):
            for token_id, bias in policy.items():
                row[token_id] = -np.inf if bias == -math.inf else row[token_id] + np.float32(bias)
            return row

        def predict(_st, raw):
            raw[0] = 4
            raw[-1] = 6
            raw[65536] = 5
            return int(np.argmax(apply_bias(raw.copy())))

        dll = q4pkg.MockQwen4CDll(logits_hook=predict)
        old_get_logits = dll.yskn_q4_get_logits

        def set_bias(_handle, ids, biases, n):
            calls.append((bool(ids), bool(biases), [(ids[i], biases[i]) for i in range(n)]))
            if n and ids[0] == 42:
                dll._set_err(b"policy rejected")
                return qnat.STATUS_ERR_INVALID_ARG
            policy.clear()
            policy.update(calls[-1][2])
            return qnat.STATUS_OK

        def get_logits(handle, out, vocab):
            status = old_get_logits(handle, out, vocab)
            if status == qnat.STATUS_OK:
                apply_bias(np.ctypeslib.as_array(out, shape=(vocab,)))
            return status

        dll.yskn_q4_set_logit_bias = C.CFUNCTYPE(
            C.c_int32, C.c_void_p, C.POINTER(C.c_int32), C.POINTER(C.c_float), C.c_int32
        )(set_bias)
        dll.yskn_q4_get_logits = C.CFUNCTYPE(C.c_int32, C.c_void_p, C.POINTER(C.c_float), C.c_int32)(get_logits)
        return dll, calls

    def test_bias_uses_native_predictions_and_current_readout(self):
        dll, calls = self.mock_dll()
        eng = self.open_engine(dll)
        self.assertTrue(eng.supports_logit_bias)
        last = eng.vocab_size - 1
        self.assertEqual(eng.prefill([1]), last)
        cache = mock.Mock()
        eng._conv_cache = cache

        self.assertEqual(eng.set_logit_bias(np.array([last, 0, 65536, 127]), [-np.inf, 3.0, -1.0, -0.0]), 4)
        self.assertEqual(calls[-1], (True, True, [(last, -math.inf), (0, 3.0), (65536, -1.0), (127, -0.0)]))
        self.assertEqual(math.copysign(1, calls[-1][2][-1][1]), -1)
        self.assertIsNone(eng._last_pred)
        cache.invalidate.assert_called_once_with()
        self.assertEqual(dll.stats["reset"], 0)
        row = eng.get_logits()
        self.assertEqual((row[0], row[65536], row[last]), (7, 4, -math.inf))
        reads = dll.stats["get_logits"]
        self.assertEqual(eng.step(1, use_graph=True), 0)
        self.assertEqual(eng.step(1, use_graph=False), 0)
        self.assertEqual(dll.stats["get_logits"], reads)

        self.assertEqual(eng.set_logit_bias([], []), 0)
        self.assertEqual(calls[-1], (False, False, []))
        self.assertEqual(eng.get_logits()[last], 6)
        self.assertEqual(eng.step(1), last)
        self.assertEqual(eng.set_logit_bias(), 0)

    def test_invalid_args_are_rejected_before_native_call(self):
        dll, calls = self.mock_dll()
        eng = self.open_engine(dll)
        cases = [
            ([-1], [1.0], "range"),
            ([eng.vocab_size], [1.0], "range"),
            ([2**32], [1.0], "range"),
            ([1.5], [1.0], "integers"),
            ([5, 1, 5], [1.0, 2.0, -math.inf], "duplicate"),
            ([1], [], "equally sized"),
            ([], [1.0], "equally sized"),
            ([1], [math.nan], "finite FP32"),
            ([1], [math.inf], "finite FP32"),
            ([1], [1 + 2j], "finite FP32"),
            ([1], ["1.0"], "finite FP32"),
            ([1], [1e100], "finite FP32"),
            ([1], [-1e100], "finite FP32"),
        ]
        for ids, biases, error in cases:
            with self.subTest(ids=ids, biases=biases):
                with self.assertRaisesRegex(qnat.Qwen4Error, error):
                    eng.set_logit_bias(ids, biases)
        self.assertEqual(calls, [])

    def test_native_error_keeps_prediction_and_policy(self):
        dll, _ = self.mock_dll()
        eng = self.open_engine(dll)
        eng.set_logit_bias([0], [3.0])
        self.assertEqual(eng.prefill([1]), 0)
        with self.assertRaisesRegex(qnat.Qwen4Error, "policy rejected"):
            eng.set_logit_bias([42], [-math.inf])
        self.assertEqual(eng.read_prompt([1]), (0, 1))
        self.assertEqual(eng.get_logits()[0], 7)

    def test_library_without_the_optional_export(self):
        eng = self.open_engine(q4pkg.MockQwen4CDll())
        self.assertFalse(eng.supports_logit_bias)
        with self.assertRaisesRegex(qnat.Qwen4Error, "yskn_q4_set_logit_bias"):
            eng.set_logit_bias([1], [2.0])

    def test_raw_nll_prediction_is_not_cached_as_biased(self):
        dll, _ = self.mock_dll()

        def verify_nll(_handle, _tokens, _n, _start, nll, argmax, margin, nonfinite):
            nll[0], argmax[0], margin[0], nonfinite[0] = 1.0, qnat.VOCAB_SIZE - 1, 1.0, 0
            return qnat.STATUS_OK

        args, result = qnat.VERIFY_SIGNATURES["yskn_q4_verify_nll"]
        dll.yskn_q4_verify_nll = C.CFUNCTYPE(result, *args)(verify_nll)
        eng = self.open_engine(dll)
        eng.set_logit_bias([0], [3.0])
        self.assertEqual(eng.verify_nll([1, 2])["argmax"].tolist(), [eng.vocab_size - 1])
        self.assertEqual(eng.read_prompt([1]), (0, 0))
