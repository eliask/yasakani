# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Isolated System One / Clairic HTTP route plugin delegating verbatim to core modules."""
from __future__ import annotations

import json
from typing import Any, Tuple

from .. import clairic, systemone
from ..chat import RequestError, Usage
from . import ExtensionContext

ROUTES: Tuple[str, ...] = ("/v1/systemone", "/v1/clairic", "/v1/extract")


class SystemOneExtension:
    """Handles ``POST /v1/systemone``, ``/v1/clairic``, and ``/v1/extract`` without duplicating logic."""

    name: str = "systemone"
    routes: Tuple[str, ...] = ROUTES

    def matches(self, path: str) -> bool:
        return path in self.routes

    def allows_decisions_only(self, path: str, state: Any) -> bool:
        if path == "/v1/systemone":
            return True
        return path in ("/v1/clairic", "/v1/extract") and getattr(state.runner, "pointer", None) is not None

    def handle_post(self, ctx: ExtensionContext) -> bool:
        handler = ctx.handler
        state = ctx.state
        runner = ctx.runner
        path = ctx.path
        raw_body = ctx.raw_body
        cfg = ctx.cfg

        req_headers = (
            {systemone.REQUEST_ID_HEADER: systemone.make_request_id()}
            if path == "/v1/systemone"
            else None
        )
        state.metrics.on_request_start()
        errored = True
        try:
            if state.sched is not None:
                handler._error(
                    501,
                    "System One / Clairic routes require single-stream serving (omit --parallel)",
                    "not_implemented_error",
                    err_code="parallel_not_supported",
                    headers=req_headers,
                )
                return True
            try:
                body = json.loads(raw_body or b"{}")
            except (json.JSONDecodeError, UnicodeDecodeError):
                handler._json(
                    422,
                    {"detail": [systemone.field_error([], "the request body is not valid JSON", "json_invalid")]},
                    headers=req_headers,
                )
                return True
            if not isinstance(body, dict):
                handler._json(
                    422,
                    {"detail": [systemone.field_error([], "the request body must be a JSON object", "type_error")]},
                    headers=req_headers,
                )
                return True
            try:
                with state.gen_lock:
                    if path == "/v1/systemone":
                        score = systemone.run_clef if cfg.decisions_only else systemone.run_systemone
                        result = score(runner, body, model_id=cfg.model_id)
                    elif cfg.decisions_only:
                        result = clairic.run_pointer(runner, body, model_id=cfg.model_id)
                    else:
                        result = clairic.run_clairic(runner, body, model_id=cfg.model_id)
            except systemone.SystemOneValidationError as ex:
                handler._json(422, {"detail": ex.details}, headers=req_headers)
                return True
            except systemone.SystemOneAPIError as ex:
                handler._error(ex.status, ex.message, ex.error_type, err_code=ex.code, headers=req_headers)
                return True
            except RequestError as ex:
                code = getattr(ex, "status_code", 400)
                kind = "not_found_error" if code == 404 else "invalid_request_error"
                handler._error(code, str(ex), kind, err_code=getattr(ex, "code", None), headers=req_headers)
                return True
            except Exception as ex:                              # noqa: BLE001
                _rst = getattr(getattr(runner, "engine", None), "reset", None)
                if callable(_rst):
                    try:
                        _rst()
                    except Exception:
                        pass
                handler._error(500, str(ex)[:500] or type(ex).__name__, "server_error", headers=req_headers)
                return True
            usage = result.get("usage") or {}
            state.metrics.record_usage(
                Usage(
                    prompt_tokens=int(usage.get("input_tokens") or 0),
                    completion_tokens=int(usage.get("output_tokens") or 0),
                )
            )
            handler._json(200, result, headers=req_headers)
            errored = False
            return True
        finally:
            state.metrics.on_request_end(errored=errored)


__all__ = ["ROUTES", "SystemOneExtension"]
