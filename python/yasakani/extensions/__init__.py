# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Optional isolated extension plugins for YASAKANI HTTP routes and output filters."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Protocol, Sequence, Tuple, runtime_checkable


@dataclass(frozen=True)
class ExtensionContext:
    """Request dispatch context passed from ``yasakani.server`` to an extension plugin."""

    handler: Any
    state: Any
    runner: Any
    path: str
    raw_body: bytes
    cfg: Any


@runtime_checkable
class ExtensionPlugin(Protocol):
    """Contract implemented by isolated extension plugins."""

    name: str
    routes: Tuple[str, ...]

    def matches(self, path: str) -> bool: ...

    def handle_post(self, ctx: ExtensionContext) -> bool: ...


class ExtensionRegistry:
    """Ordered registry of extension plugins for route matching and diagnostics."""

    def __init__(self, plugins: Sequence[ExtensionPlugin] = ()) -> None:
        self._plugins: List[ExtensionPlugin] = []
        self._by_name: Dict[str, ExtensionPlugin] = {}
        for plugin in plugins:
            self.register(plugin)

    def register(self, plugin: ExtensionPlugin) -> None:
        if plugin.name in self._by_name:
            self._plugins = [p for p in self._plugins if p.name != plugin.name]
        self._plugins.append(plugin)
        self._by_name[plugin.name] = plugin

    def get(self, name: str) -> Optional[ExtensionPlugin]:
        return self._by_name.get(name)

    def names(self) -> List[str]:
        return [p.name for p in self._plugins]

    def all_routes(self) -> FrozenSet[str]:
        out: set[str] = set()
        for plugin in self._plugins:
            out.update(plugin.routes)
        return frozenset(out)

    def match(self, path: str) -> Optional[ExtensionPlugin]:
        for plugin in self._plugins:
            if plugin.matches(path):
                return plugin
        return None

    def allows_decisions_only(self, path: str, state: Any) -> bool:
        plugin = self.match(path)
        if plugin is None:
            return False
        checker = getattr(plugin, "allows_decisions_only", None)
        return bool(checker(path, state)) if callable(checker) else False

    def dispatch_post(self, ctx: ExtensionContext) -> bool:
        plugin = self.match(ctx.path)
        if plugin is None:
            return False
        return bool(plugin.handle_post(ctx))


def default_extension_registry() -> ExtensionRegistry:
    """Construct the default extension registry (System One/Clairic + OpenCC)."""
    from .opencc_ext import OpenCCExtension
    from .systemone_ext import SystemOneExtension

    return ExtensionRegistry((SystemOneExtension(), OpenCCExtension()))


__all__ = [
    "ExtensionContext",
    "ExtensionPlugin",
    "ExtensionRegistry",
    "default_extension_registry",
]
