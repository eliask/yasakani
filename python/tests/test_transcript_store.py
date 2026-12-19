# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only tests for the canonical Content-Addressed DAG TranscriptStore."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, List
from unittest import mock

PKG_PYTHON = Path(__file__).resolve().parent.parent
if str(PKG_PYTHON) not in sys.path:
    sys.path.insert(0, str(PKG_PYTHON))

from yasakani import chat, qwen4_runner as qrun, qwen4_tokenizer as qtok  # noqa: E402
from yasakani.transcript_store import TranscriptStore  # noqa: E402


def _helpers() -> Any:
    name = "_ysk_v073_regressions_helpers"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(Path(__file__).resolve().parent / "test_v073_regressions.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


H = _helpers()

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        },
    }
]


def _gen_tool_turn(tok: Any, n: int) -> List[int]:
    return (
        tok.tokenize_segment(f"Step {n} plan.\n", allow_special=False)
        + tok.tokenize_segment("</think>", allow_special=True)
        + tok.tokenize_segment("\nRunning.\n\n", allow_special=False)
        + tok.tokenize_segment("<tool_call>", allow_special=True)
        + tok.tokenize_segment(
            f'\n<function=run>\n<parameter=cmd>\necho {n}\n</parameter>\n</function>\n',
            allow_special=False,
        )
        + tok.tokenize_segment("</tool_call>", allow_special=True)
        + tok.tokenize_segment("<|im_end|>", allow_special=True)
    )


class TranscriptStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="yskn_transcript_")
        self.addCleanup(self._td.cleanup)
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        for k in (
            qtok.COMMITTED_TURNS_MODE_ENV,
            qtok.COMMITTED_TURNS_CANON_ENV,
            qtok.COMMITTED_TURNS_ENV,
        ):
            os.environ.pop(k, None)

    def test_32_turn_agent_chain_reuses_exact_tokens_with_zero_loss(self) -> None:
        os.environ[qtok.COMMITTED_TURNS_MODE_ENV] = "dag"
        turns = 34
        tok = H._build_synthetic_qwen4_tokenizer(Path(self._td.name))
        fmt = qtok.Qwen4ChatFormatter(tok)
        scripts = [_gen_tool_turn(tok, n) for n in range(1, turns + 1)]
        eng = H._ScriptedQwen4Engine(scripts, vocab_size=tok.vocab_size, max_ctx=1 << 20)
        runner = qrun.Qwen4Runner(eng, fmt, draft_policy="off")

        msgs: List[dict] = [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Run 34 steps."},
        ]
        for n in range(1, turns + 1):
            live_before = len(eng._fed_ids)
            p = chat.ChatParams(
                messages=list(msgs),
                tools=TOOLS,
                max_tokens=256,
                temperature=0.0,
                template_kwargs={"enable_thinking": True, "preserve_thinking": True},
            )
            u = runner.run(p, lambda k, v: None)
            self.assertEqual(u.finish, "tool_calls")
            if n > 1:
                # OpenCode-like client stripped <think> and re-serialized JSON compactly:
                # DAG store must still reuse the entire live prefix verbatim.
                self.assertEqual(eng.last_lcp, live_before, f"turn {n} lost prefix tokens")
            msgs.append(
                {
                    "role": "assistant",
                    "content": "Running.",
                    "tool_calls": [
                        {
                            "id": f"call_{n}",
                            "type": "function",
                            "function": {
                                "name": "run",
                                "arguments": json.dumps({"cmd": f"echo {n}"}, separators=(",", ":")),
                            },
                        }
                    ],
                }
            )
            msgs.append({"role": "tool", "tool_call_id": f"call_{n}", "content": f"ok {n}"})

        stats = tok.committed_turn_cache.stats()
        self.assertEqual(stats["nodes"], turns)
        self.assertEqual(stats["max_nodes"], 512)
        self.assertGreater(stats["hits"], 0)
        self.assertEqual(stats["evictions"], 0)
        self.assertEqual(stats["conflicts"], 0)

    def test_branching_tree_preserves_ancestors_and_evicts_stale_leaves(self) -> None:
        store = TranscriptStore(max_nodes=5, max_bytes=1024 * 1024)
        d0 = hashlib.sha256(b"root").digest()
        store.put("R", "root-val", parent_digest=d0, parent_key=None)
        store.put("A1", "a1-val", parent_digest=d0, parent_key="R")
        store.put("A2", "a2-val", parent_digest=d0, parent_key="A1")
        store.put("B1", "b1-val", parent_digest=d0, parent_key="R")
        store.put("B2", "b2-val", parent_digest=d0, parent_key="B1")

        # Touch B2 so R -> B1 -> B2 is the active protected ancestor chain.
        self.assertEqual(store.get("B2"), "b2-val")
        # Adding B3 overflows max_nodes=5: oldest childless leaf outside protected chain is A2.
        store.put("B3", "b3-val", parent_digest=d0, parent_key="B2")
        self.assertIsNone(store.get("A2"))
        self.assertEqual(store.get("R"), "root-val")
        self.assertEqual(store.get("B1"), "b1-val")
        self.assertEqual(store.get("B2"), "b2-val")
        self.assertEqual(store.get("B3"), "b3-val")
        # A1 is now a childless leaf; adding B4 evicts A1 while preserving R -> B1 -> B2 -> B3 -> B4.
        store.put("B4", "b4-val", parent_digest=d0, parent_key="B3")
        self.assertIsNone(store.get("A1"))
        self.assertEqual(len(store), 5)
        for k in ("R", "B1", "B2", "B3", "B4"):
            self.assertIsNotNone(store.get_node(k), f"ancestor/active node {k} was evicted")
        self.assertEqual(store.stats()["evictions"], 2)

    def test_byte_cap_node_cap_tombstone_and_thread_safety(self) -> None:
        digest = hashlib.sha256(b"p").digest()
        # Tight byte cap forces eviction of older sibling leaves even before max_nodes.
        store = TranscriptStore(max_nodes=10, max_bytes=300, size_fn=lambda e, pd: 100 if e is not None else 64)
        store.put("k0", "v0", parent_digest=digest)
        store.put("k1", "v1", parent_digest=digest)
        store.put("k2", "v2", parent_digest=digest)
        self.assertEqual(store.stats()["bytes"], 300)
        store.put("k3", "v3", parent_digest=digest)
        self.assertLessEqual(store.stats()["bytes"], 300)
        self.assertIsNone(store.get("k0"))
        self.assertEqual(store.get("k3"), "v3")

        # Collision tombstone semantics: conflicting record disables reuse until evicted/cleared.
        store.put("k3", "v3-duplicate-ok", parent_digest=digest)
        self.assertIsNone(store.get("k3"))
        self.assertEqual(store.stats()["conflicts"], 1)
        # Subsequent identical write still stays tombstoned until cleared/evicted.
        store.put("k3", "v3", parent_digest=digest)
        self.assertIsNone(store.get("k3"))
        store.clear()
        self.assertEqual(len(store), 0)

        # Basic concurrent record/lookup smoke test.
        conc = TranscriptStore(max_nodes=64, max_bytes=64 * 1024)
        errors: List[BaseException] = []

        def worker(tid: int) -> None:
            try:
                for i in range(40):
                    k = f"t{tid}-k{i}"
                    conc.put(k, f"val-{tid}-{i}", parent_digest=digest)
                    _ = conc.get(k)
            except BaseException as ex:  # noqa: BLE001
                errors.append(ex)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertLessEqual(len(conc), 64)

    def test_committed_turns_env_precedence(self) -> None:
        # Default with no env var set MUST remain False / "off".
        self.assertEqual(qtok.committed_turns_mode(), "off")
        self.assertFalse(qtok.committed_turns_enabled())

        # Legacy YASAKANI_Q4_COMMITTED_TURNS=1 enables DAG mode.
        os.environ[qtok.COMMITTED_TURNS_ENV] = "1"
        self.assertEqual(qtok.committed_turns_mode(), "dag")
        self.assertTrue(qtok.committed_turns_enabled())

        # Canonical YSKN_Q4_COMMITTED_TURNS overrides legacy.
        os.environ[qtok.COMMITTED_TURNS_CANON_ENV] = "0"
        self.assertEqual(qtok.committed_turns_mode(), "off")
        self.assertFalse(qtok.committed_turns_enabled())

        os.environ[qtok.COMMITTED_TURNS_ENV] = "0"
        os.environ[qtok.COMMITTED_TURNS_CANON_ENV] = "1"
        self.assertEqual(qtok.committed_turns_mode(), "dag")
        self.assertTrue(qtok.committed_turns_enabled())

        # YSKN_COMMITTED_TURNS_MODE takes highest precedence.
        os.environ[qtok.COMMITTED_TURNS_MODE_ENV] = "off"
        self.assertEqual(qtok.committed_turns_mode(), "off")
        self.assertFalse(qtok.committed_turns_enabled())

        os.environ[qtok.COMMITTED_TURNS_CANON_ENV] = "0"
        os.environ[qtok.COMMITTED_TURNS_MODE_ENV] = "dag"
        self.assertEqual(qtok.committed_turns_mode(), "dag")
        self.assertTrue(qtok.committed_turns_enabled())

        for v in ("1", "on", "true", "yes", "DAG"):
            os.environ[qtok.COMMITTED_TURNS_MODE_ENV] = v
            self.assertTrue(qtok.committed_turns_enabled(), v)
        for v in ("0", "off", "none", "false", "no"):
            os.environ[qtok.COMMITTED_TURNS_MODE_ENV] = v
            self.assertFalse(qtok.committed_turns_enabled(), v)


if __name__ == "__main__":
    unittest.main()
