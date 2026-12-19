# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only tests for env_config unification, --dump-config, /v1/diagnostics, and ExtensionRegistry."""
from __future__ import annotations

import argparse
import contextlib
import http.client
import io
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

PKG_PYTHON = Path(__file__).resolve().parent.parent
if str(PKG_PYTHON) not in sys.path:
    sys.path.insert(0, str(PKG_PYTHON))

from yasakani import (  # noqa: E402
    cli,
    cli_common,
    env_config,
    loop_adapter,
    opencc_filter,
    qwen4_cli,
    qwen4_native,
    qwen4_tokenizer as qtok,
    qwen4_vision_vk as vk,
    server,
    steer,
    widecheck,
)
from yasakani.extensions import ExtensionContext, ExtensionRegistry, default_extension_registry  # noqa: E402
from yasakani.extensions.opencc_ext import OpenCCExtension  # noqa: E402
from yasakani.extensions.systemone_ext import SystemOneExtension  # noqa: E402


class EnvConfigUnificationTests(unittest.TestCase):
    def test_get_env_priority_and_empty_fallback(self) -> None:
        env = {"YSKN_Q4_KV_MODE": "bf16", "YASAKANI_Q4_KV_MODE": "rotg4"}
        self.assertEqual(env_config.get_env("YSKN_Q4_KV_MODE", env=env), "bf16")
        self.assertEqual(env_config.get_env_with_source("YSKN_Q4_KV_MODE", env=env), ("bf16", "YSKN_Q4_KV_MODE"))

        env_empty = {"YSKN_Q4_KV_MODE": "   ", "YASAKANI_Q4_KV_MODE": "bf16"}
        self.assertEqual(env_config.get_env("YSKN_Q4_KV_MODE", env=env_empty), "bf16")

        self.assertTrue(env_config.get_env_bool("YSKN_VRAM_BUDGET_STRICT", env={"YSKN_VRAM_BUDGET_STRICT": "1"}))
        self.assertFalse(
            env_config.get_env_bool(
                "YSKN_VRAM_BUDGET_STRICT",
                env={"YSKN_VRAM_BUDGET_STRICT": "0", "YASAKANI_VRAM_BUDGET_STRICT": "1"},
            )
        )

    def test_dump_resolved_env_redacts_secrets(self) -> None:
        secret = "dummy-redacted-value-9876"
        env = {
            "YSKN_API_KEY": secret,
            "YASAKANI_API_KEY": "legacy-secret",
            "YSKN_Q4_PLE_MODE": "q4_pinned",
            "YASAKANI_DRAFT": "off",
        }
        dumped = env_config.dump_resolved_env(env)
        self.assertEqual(dumped["YSKN_API_KEY"], "<redacted>")
        self.assertEqual(dumped["YSKN_Q4_PLE_MODE"], "q4_pinned")
        self.assertEqual(dumped["YSKN_DRAFT"], "off")
        self.assertNotIn(secret, json.dumps(dumped))
        self.assertNotIn("legacy-secret", json.dumps(dumped))

    def test_modules_prefer_yskn_over_legacy(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "YSKN_EXT_OPENCC": "s2twp",
                "YSKN_OPENCC": "s2t",
                "YASAKANI_OPENCC": "t2s",
            },
            clear=False,
        ):
            self.assertEqual(opencc_filter.resolve_opencc_config(argparse.Namespace(opencc=None)), "s2twp")

        with mock.patch.dict(
            os.environ,
            {"YSKN_STEER": "new.f32;second.f32", "YASAKANI_STEER": "old.f32"},
            clear=False,
        ):
            self.assertEqual(steer.steer_specs_from_args(argparse.Namespace(steer=None)), ("new.f32", "second.f32"))

        with mock.patch.dict(
            os.environ,
            {"YSKN_THINKING_BUDGET": "256", "YASAKANI_THINKING_BUDGET": "64"},
            clear=False,
        ):
            self.assertEqual(server.ServerConfig().default_thinking_budget, 256)

        with mock.patch.dict(
            os.environ,
            {
                "YSKN_Q4_PLE_MODE": "q4_pinned",
                "YASAKANI_Q4_PLE_MODE": "mmap",
                "YSKN_Q4_KV_MODE": "bf16",
                "YASAKANI_Q4_KV_MODE": "rotg4",
                "YSKN_DRAFT": "off",
                "YASAKANI_DRAFT": "on",
                "YSKN_VRAM_BUDGET_MIB": "12288",
                "YASAKANI_VRAM_BUDGET_MIB": "8192",
                "YSKN_VRAM_BUDGET_GAP_MIB": "256",
                "YASAKANI_VRAM_BUDGET_GAP_MIB": "1024",
            },
            clear=False,
        ):
            ns = argparse.Namespace(ple_mode=None, kv_mode=None, draft=None, no_draft=False, vram_budget_mib=None)
            self.assertEqual(qwen4_cli.ple_mode(ns), "q4_pinned")
            self.assertEqual(qwen4_cli.kv_mode(ns), "bf16")
            self.assertEqual(qwen4_cli.draft_policy(ns), "off")
            self.assertEqual(qwen4_cli.vram_budget_mib(ns), 12288)
            self.assertEqual(qwen4_cli._vram_budget_gap_mib(), 256)

        self.assertEqual(widecheck.mode_of(None, {"YSKN_WIDE": "off", "YASAKANI_WIDE": "on"}), "off")
        self.assertEqual(widecheck.mode_of(None, {"YSKN_WIDE": "0"}), "off")
        self.assertEqual(widecheck.mode_of(None, {"YSKN_WIDE": "1"}), "auto")
        self.assertEqual(widecheck.mode_of(None, {"YSKN_WIDE": "2"}), "force")
        self.assertEqual(
            widecheck.cache_dir({"YSKN_CACHE_DIR": "/canon/cache", "YASAKANI_CACHE_DIR": "/legacy/cache"}),
            Path("/canon/cache"),
        )

        with mock.patch.dict(
            os.environ,
            {
                "YSKN_LOOP": "3",
                "YASAKANI_LOOP": "2",
                "YSKN_LOOP_OMEGA": "0.25",
                "YASAKANI_LOOP_OMEGA": "0.0",
                "YSKN_CACHE_DIR": "/canon/loop_cache",
                "YASAKANI_CACHE_DIR": "/legacy/loop_cache",
            },
            clear=False,
        ):
            self.assertEqual(loop_adapter.parse_loop_passes(None), 3)
            self.assertAlmostEqual(loop_adapter.parse_loop_omega(None, 3), 0.25)
            self.assertEqual(loop_adapter._cache_root(), Path("/canon/loop_cache") / "loop_adapters")

        cands = qwen4_native._candidate_paths(
            None,
            plat="win32",
            environ={
                "YSKN_QWEN4_DLL": "C:/canon/yskn_qwen4.dll",
                "YASAKANI_QWEN4_DLL": "C:/legacy/yskn_qwen4.dll",
            },
        )
        self.assertEqual(str(cands[0]).replace("\\", "/").lower(), "c:/canon/yskn_qwen4.dll")
        self.assertTrue(
            qwen4_native._is_rocm_environment({"YSKN_ROCM_SMI": "/opt/rocm/bin/rocm-smi"}, plat="linux")
        )
        self.assertEqual(
            vk.resolve_backend(None, env={"YSKN_Q4_VISION_BACKEND": "vk-mtmd", "YASAKANI_Q4_VISION_BACKEND": "cuda"}),
            "vk-mtmd",
        )


class DumpConfigTests(unittest.TestCase):
    def test_serve_and_info_dump_config_redacted_and_no_socket_bind(self) -> None:
        parser = cli.build_parser()
        raw_secret = "super-secret-api-key-12345"
        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "diag.json"
            with mock.patch.dict(
                os.environ,
                {"YSKN_DUMP_DIAGNOSTICS_PATH": str(out_file), "YSKN_API_KEY": raw_secret},
                clear=False,
            ), mock.patch("yasakani.server.bind", side_effect=AssertionError("must not bind socket")):
                buf = io.StringIO()
                args_serve = parser.parse_args(["serve", "--dump-config", "--api-key", raw_secret, "--host", "0.0.0.0"])
                with contextlib.redirect_stdout(buf):
                    rc = cli.cmd_serve(args_serve)
                self.assertEqual(rc, 0)
                raw_json = buf.getvalue()
                self.assertNotIn(raw_secret, raw_json)
                data = json.loads(raw_json)
                self.assertTrue(data["api_key_configured"])
                self.assertTrue(data["config"]["api_key_configured"])
                self.assertEqual(data["env"]["YSKN_API_KEY"], "<redacted>")
                self.assertIn("systemone", data["extensions"])
                self.assertIn("opencc", data["extensions"])
                self.assertEqual(data["transcript_store"]["mode"], "off")
                self.assertTrue(out_file.is_file())
                self.assertNotIn(raw_secret, out_file.read_text(encoding="utf-8"))

                # info --dump-config succeeds cleanly with no model folder or GPU.
                buf_info = io.StringIO()
                args_info = parser.parse_args(["info", "--dump-config"])
                with contextlib.redirect_stdout(buf_info):
                    rc_info = cli.cmd_info(args_info)
                self.assertEqual(rc_info, 0)
                info_data = json.loads(buf_info.getvalue())
                self.assertEqual(info_data["command"], "info")
                self.assertNotIn(raw_secret, buf_info.getvalue())

                # Qwen4 serve --dump-config exits 0 without binding or loading GPU weights.
                q4_dir = Path(td) / "qwen4_model"
                q4_dir.mkdir()
                (q4_dir / "yasakani.json").write_text(
                    json.dumps({"architecture": "qwen4_moe", "model_id": "q4-test"}),
                    encoding="utf-8",
                )
                buf_q4 = io.StringIO()
                args_q4 = parser.parse_args(["serve", "--model-dir", str(q4_dir), "--dump-config"])
                args_q4.qwen4_model_dir = q4_dir
                with mock.patch.object(qwen4_cli, "plan", side_effect=RuntimeError("no gpu")), \
                        contextlib.redirect_stdout(buf_q4):
                    rc_q4 = qwen4_cli.cmd_serve(args_q4)
                self.assertEqual(rc_q4, 0)
                q4_data = json.loads(buf_q4.getvalue())
                self.assertEqual(q4_data["family"], "qwen4")
                self.assertEqual(q4_data["model_id"], "q4-test")
                self.assertEqual(q4_data["model_dir"], "qwen4_model")
                self.assertNotIn(raw_secret, buf_q4.getvalue())


class DiagnosticsAndExtensionRegistryTests(unittest.TestCase):
    def test_diagnostics_endpoint_auth_host_and_redaction(self) -> None:
        secret = "diag-secret-token-xyz"
        cfg = server.ServerConfig(host="127.0.0.1", port=0, api_key=secret, model_id="m-diag")
        state = server.ApiState(cfg)
        state.version = "0.7.7-test"
        cache = qtok.Qwen4CommittedTurnCache(maxsize=8)
        cache.record("hi", None, parent_ids=(), ids_with_think=(1,), ids_without_think=(1,))
        fake_conv_cache = types.SimpleNamespace(status=lambda: {"saved": 2, "used_bytes": 1024})
        state.runner = types.SimpleNamespace(
            engine=types.SimpleNamespace(max_ctx=8192, conv_cache=fake_conv_cache),
            tok=types.SimpleNamespace(committed_turn_cache=cache),
        )
        httpd = server.bind(state)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close(), th.join(timeout=3.0)))

        def _get(headers: dict) -> tuple[int, str]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            self.addCleanup(conn.close)
            conn.request("GET", "/v1/diagnostics", headers=headers)
            resp = conn.getresponse()
            return resp.status, resp.read().decode("utf-8")

        # Wrong Host -> 403
        code_host, _ = _get({"Host": "evil.example:9999", "Authorization": f"Bearer {secret}"})
        self.assertEqual(code_host, 403)

        # Missing / wrong API key -> 401
        code_noauth, _ = _get({"Host": f"127.0.0.1:{port}"})
        self.assertEqual(code_noauth, 401)
        code_badauth, _ = _get({"Host": f"127.0.0.1:{port}", "Authorization": "Bearer wrong"})
        self.assertEqual(code_badauth, 401)

        # Valid request -> 200 with redacted diagnostics
        code_ok, raw = _get({"Host": f"127.0.0.1:{port}", "Authorization": f"Bearer {secret}"})
        self.assertEqual(code_ok, 200, raw)
        self.assertNotIn(secret, raw)
        self.assertNotIn("C:\\", raw)
        self.assertNotIn("/Users/", raw)
        body = json.loads(raw)
        self.assertEqual(body["version"], "0.7.7-test")
        self.assertEqual(body["model_id"], "m-diag")
        self.assertEqual(body["max_ctx"], 8192)
        self.assertFalse(body["decisions_only"])
        self.assertEqual(body["extensions"], ["systemone", "opencc"])
        self.assertEqual(body["conv_cache"], {"saved": 2, "used_bytes": 1024})
        self.assertEqual(body["transcript_store"]["nodes"], 1)
        self.assertIn("prefix_cache", body)
        self.assertIn("metrics", body)

    def test_extension_registry_dispatch_and_delegation(self) -> None:
        reg = default_extension_registry()
        self.assertEqual(reg.names(), ["systemone", "opencc"])
        self.assertIsInstance(reg.match("/v1/systemone"), SystemOneExtension)
        self.assertIsInstance(reg.match("/v1/clairic"), SystemOneExtension)
        self.assertIsInstance(reg.match("/v1/extract"), SystemOneExtension)
        self.assertIsNone(reg.match("/v1/chat/completions"))
        self.assertTrue(reg.allows_decisions_only("/v1/systemone", types.SimpleNamespace(runner=None)))
        self.assertFalse(
            reg.allows_decisions_only("/v1/clairic", types.SimpleNamespace(runner=types.SimpleNamespace(pointer=None)))
        )
        self.assertTrue(
            reg.allows_decisions_only("/v1/extract", types.SimpleNamespace(runner=types.SimpleNamespace(pointer=object())))
        )

        # OpenCCExtension delegates verbatim to opencc_filter
        self.assertFalse(OpenCCExtension().matches("/v1/systemone"))
        self.assertFalse(OpenCCExtension.should_convert_answer(types.SimpleNamespace(response_format={"type": "json_object"})))
        self.assertTrue(OpenCCExtension.should_convert_answer(types.SimpleNamespace(response_format=None)))

        # Custom plugin registration and POST dispatch
        seen: list[str] = []

        class _DummyExt:
            name = "dummy"
            routes = ("/v1/dummy",)

            def matches(self, path: str) -> bool:
                return path == "/v1/dummy"

            def handle_post(self, ctx: ExtensionContext) -> bool:
                seen.append(ctx.path)
                return True

        custom = ExtensionRegistry()
        custom.register(_DummyExt())
        ctx = ExtensionContext(handler=None, state=None, runner=None, path="/v1/dummy", raw_body=b"{}", cfg=None)
        self.assertTrue(custom.dispatch_post(ctx))
        self.assertEqual(seen, ["/v1/dummy"])
        self.assertFalse(
            custom.dispatch_post(
                ExtensionContext(handler=None, state=None, runner=None, path="/v1/unknown", raw_body=b"{}", cfg=None)
            )
        )


if __name__ == "__main__":
    unittest.main()
