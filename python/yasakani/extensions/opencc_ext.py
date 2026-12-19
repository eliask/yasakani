# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Isolated OpenCC output-filter plugin delegating verbatim to ``yasakani.opencc_filter``."""
from __future__ import annotations

from typing import Any, Optional, Tuple

from .. import opencc_filter
from . import ExtensionContext


class OpenCCExtension:
    """Output-filter extension wrapper reusing ``yasakani.opencc_filter`` verbatim."""

    name: str = "opencc"
    routes: Tuple[str, ...] = ()

    def matches(self, path: str) -> bool:
        return False

    def handle_post(self, ctx: ExtensionContext) -> bool:
        return False

    @staticmethod
    def resolve_config(args: Any) -> Optional[str]:
        return opencc_filter.resolve_opencc_config(args)

    @staticmethod
    def open_converter(config: str) -> opencc_filter.OpenCCConverter:
        return opencc_filter.open_converter(config)

    @staticmethod
    def should_convert_answer(params: Any) -> bool:
        return opencc_filter.should_convert_answer(params)

    @staticmethod
    def wrap_stream_filter(converter: Any) -> opencc_filter.OpenCCStreamFilter:
        return opencc_filter.OpenCCStreamFilter(converter)

    @staticmethod
    def attach_close_cleanup(eng: Any, conv: Optional[opencc_filter.OpenCCConverter]) -> None:
        opencc_filter.attach_close_cleanup(eng, conv)


__all__ = ["OpenCCExtension"]
