# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Thread-safe Content-Addressed DAG transcript store with ancestor-protected eviction.

Stores committed assistant-turn entries keyed by ``(parent_digest, content, tool_calls)``.
When ``max_nodes`` or ``max_bytes`` is exceeded, eviction removes the oldest **childless
leaf** outside the active ancestor chain (from the most recently accessed/recorded leaf
up to the root) and any explicitly pinned keys. Flat sibling entries that share
``parent_key=None`` are all childless leaves, so LRU eviction behaves identically to
a standard LRU table in the unchained case.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Set


DEFAULT_MAX_NODES = 512
DEFAULT_MAX_BYTES = 64 * 1024 * 1024


def estimate_entry_bytes(entry: Any, parent_digest: bytes = b"") -> int:
    """Estimate host-RAM footprint in bytes for one transcript node payload."""
    base = len(parent_digest) + 64
    if entry is None:
        return base
    w = getattr(entry, "ids_with_think", None)
    wo = getattr(entry, "ids_without_think", None)
    if w is not None and wo is not None:
        reasoning = getattr(entry, "raw_reasoning_text", "") or ""
        return base + 64 + 4 * (len(w) + len(wo)) + len(str(reasoning).encode("utf-8"))
    if isinstance(entry, (bytes, bytearray)):
        return base + len(entry)
    if isinstance(entry, str):
        return base + len(entry.encode("utf-8"))
    return base + 64


@dataclass(frozen=True)
class TranscriptNode:
    """Immutable node stored in :class:`TranscriptStore`."""

    key: Any
    parent_key: Optional[Any]
    parent_digest: bytes
    turn_index: int
    entry: Any
    byte_size: int
    access_tick: int


class TranscriptStore:
    """Thread-safe content-addressed DAG with ancestor-protected leaf-first eviction."""

    def __init__(
        self,
        max_nodes: int = DEFAULT_MAX_NODES,
        max_bytes: int = DEFAULT_MAX_BYTES,
        *,
        size_fn: Callable[[Any, bytes], int] = estimate_entry_bytes,
    ) -> None:
        self.max_nodes = max(1, int(max_nodes))
        self.max_bytes = max(1, int(max_bytes))
        self._size_fn = size_fn
        self._lock = threading.RLock()
        self._nodes: Dict[Any, TranscriptNode] = {}
        self._children_count: Dict[Any, int] = {}
        self._pinned: Set[Any] = set()
        self._active_leaf_key: Optional[Any] = None
        self._tick = 0
        self._bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._conflicts = 0

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def __len__(self) -> int:
        with self._lock:
            return len(self._nodes)

    def clear(self) -> None:
        with self._lock:
            self._nodes.clear()
            self._children_count.clear()
            self._pinned.clear()
            self._active_leaf_key = None
            self._bytes = 0

    def pin(self, key: Any) -> bool:
        with self._lock:
            if key not in self._nodes:
                return False
            self._pinned.add(key)
            return True

    def unpin(self, key: Any) -> None:
        with self._lock:
            self._pinned.discard(key)

    def _would_cycle(self, key: Any, parent_key: Any) -> bool:
        cur: Optional[Any] = parent_key
        seen: Set[Any] = set()
        while cur is not None:
            if cur == key or cur in seen:
                return True
            seen.add(cur)
            node = self._nodes.get(cur)
            cur = node.parent_key if node is not None else None
        return False

    def _replace_node(self, node: TranscriptNode) -> None:
        old = self._nodes.get(node.key)
        if old is not None:
            self._bytes -= old.byte_size
        self._nodes[node.key] = node
        self._bytes += node.byte_size
        self._children_count.setdefault(node.key, 0)

    def _dec_child(self, parent_key: Optional[Any]) -> None:
        if parent_key is not None and parent_key in self._children_count:
            cnt = self._children_count[parent_key] - 1
            self._children_count[parent_key] = cnt if cnt > 0 else 0

    def _inc_child(self, parent_key: Optional[Any]) -> None:
        if parent_key is not None and parent_key in self._nodes:
            self._children_count[parent_key] = self._children_count.get(parent_key, 0) + 1

    def link_parent(self, key: Any, parent_key: Optional[Any]) -> bool:
        """Attach ``parent_key`` to an existing node when currently unlinked and cycle-free."""
        if parent_key is None:
            return False
        with self._lock:
            node = self._nodes.get(key)
            parent = self._nodes.get(parent_key)
            if node is None or parent is None or node.parent_key == parent_key:
                return False
            if node.parent_key is not None:
                return False
            if self._would_cycle(key, parent_key):
                return False
            self._inc_child(parent_key)
            updated = TranscriptNode(
                key=node.key,
                parent_key=parent_key,
                parent_digest=node.parent_digest,
                turn_index=max(node.turn_index, parent.turn_index + 1),
                entry=node.entry,
                byte_size=node.byte_size,
                access_tick=node.access_tick,
            )
            self._replace_node(updated)
            return True

    def _ancestor_chain(self, leaf_key: Optional[Any]) -> Set[Any]:
        protected: Set[Any] = set()
        cur = leaf_key
        while cur is not None and cur not in protected:
            node = self._nodes.get(cur)
            if node is None:
                break
            protected.add(cur)
            cur = node.parent_key
        return protected

    def _remove_node(self, victim_key: Any) -> None:
        victim = self._nodes.pop(victim_key)
        self._bytes -= victim.byte_size
        self._dec_child(victim.parent_key)
        child_cnt = self._children_count.pop(victim_key, 0)
        if child_cnt > 0:
            for k, n in list(self._nodes.items()):
                if n.parent_key == victim_key:
                    self._nodes[k] = TranscriptNode(
                        key=n.key,
                        parent_key=None,
                        parent_digest=n.parent_digest,
                        turn_index=n.turn_index,
                        entry=n.entry,
                        byte_size=n.byte_size,
                        access_tick=n.access_tick,
                    )
        self._pinned.discard(victim_key)
        if self._active_leaf_key == victim_key:
            self._active_leaf_key = victim.parent_key if victim.parent_key in self._nodes else None
        self._evictions += 1

    def _evict_if_needed(self, keep_key: Optional[Any] = None) -> None:
        while len(self._nodes) > self.max_nodes or self._bytes > self.max_bytes:
            protected = self._ancestor_chain(self._active_leaf_key) | self._pinned
            if keep_key is not None and keep_key in self._nodes:
                protected.add(keep_key)

            # Pool 1: oldest childless leaf outside protected set.
            leaves = [
                n for k, n in self._nodes.items()
                if k not in protected and self._children_count.get(k, 0) == 0
            ]
            if leaves:
                victim = min(leaves, key=lambda n: n.access_tick)
                self._remove_node(victim.key)
                continue

            # Pool 2: oldest non-protected node (defensive fallback).
            others = [n for k, n in self._nodes.items() if k not in protected]
            if others:
                victim = min(others, key=lambda n: n.access_tick)
                self._remove_node(victim.key)
                continue

            # Pool 3: even the active chain alone exceeds capacity; preserve pinned & newest key.
            hard_keep = set(self._pinned)
            if keep_key is not None:
                hard_keep.add(keep_key)
            fallback_leaves = [
                n for k, n in self._nodes.items()
                if k not in hard_keep and self._children_count.get(k, 0) == 0
            ]
            if fallback_leaves:
                victim = min(fallback_leaves, key=lambda n: n.access_tick)
                self._remove_node(victim.key)
                continue
            fallback_any = [n for k, n in self._nodes.items() if k not in hard_keep]
            if not fallback_any:
                break
            victim = min(fallback_any, key=lambda n: n.access_tick)
            self._remove_node(victim.key)

    def put(
        self,
        key: Any,
        entry: Any,
        *,
        parent_digest: bytes,
        parent_key: Optional[Any] = None,
        turn_index: Optional[int] = None,
    ) -> TranscriptNode:
        """Insert or update ``key`` with collision-tombstone semantics and ancestor protection."""
        with self._lock:
            tick = self._next_tick()
            eff_parent_key = parent_key if (parent_key is not None and parent_key in self._nodes and not self._would_cycle(key, parent_key)) else None
            existing = self._nodes.get(key)
            if existing is not None:
                if existing.entry is None or existing.entry != entry:
                    # Conflicting span for the same key: tombstone until evicted or cleared.
                    tomb_entry = None
                    if existing.entry is not None:
                        self._conflicts += 1
                    new_parent = existing.parent_key if existing.parent_key is not None else eff_parent_key
                    if existing.parent_key is None and new_parent is not None:
                        self._inc_child(new_parent)
                    node = TranscriptNode(
                        key=key,
                        parent_key=new_parent,
                        parent_digest=existing.parent_digest,
                        turn_index=existing.turn_index,
                        entry=tomb_entry,
                        byte_size=self._size_fn(tomb_entry, existing.parent_digest),
                        access_tick=tick,
                    )
                    self._replace_node(node)
                    self._active_leaf_key = key
                    self._evict_if_needed(keep_key=key)
                    return node
                # Identical record: refresh recency and optionally attach parent if unlinked.
                new_parent = existing.parent_key
                new_turn_idx = existing.turn_index
                if new_parent is None and eff_parent_key is not None:
                    self._inc_child(eff_parent_key)
                    new_parent = eff_parent_key
                    new_turn_idx = max(new_turn_idx, self._nodes[eff_parent_key].turn_index + 1)
                elif turn_index is not None:
                    new_turn_idx = int(turn_index)
                node = TranscriptNode(
                    key=key,
                    parent_key=new_parent,
                    parent_digest=existing.parent_digest,
                    turn_index=new_turn_idx,
                    entry=existing.entry,
                    byte_size=existing.byte_size,
                    access_tick=tick,
                )
                self._replace_node(node)
                self._active_leaf_key = key
                self._evict_if_needed(keep_key=key)
                return node

            if eff_parent_key is not None:
                self._inc_child(eff_parent_key)
                calc_turn = self._nodes[eff_parent_key].turn_index + 1 if turn_index is None else int(turn_index)
            else:
                calc_turn = 0 if turn_index is None else int(turn_index)
            node = TranscriptNode(
                key=key,
                parent_key=eff_parent_key,
                parent_digest=bytes(parent_digest),
                turn_index=calc_turn,
                entry=entry,
                byte_size=self._size_fn(entry, parent_digest),
                access_tick=tick,
            )
            self._replace_node(node)
            self._active_leaf_key = key
            self._evict_if_needed(keep_key=key)
            return node

    def get(self, key: Any, *, link_parent_key: Optional[Any] = None) -> Any:
        """Return stored entry for ``key`` (or ``None`` on miss/tombstone), promoting on hit."""
        with self._lock:
            node = self._nodes.get(key)
            if node is None or node.entry is None:
                self._misses += 1
                return None
            self._hits += 1
            tick = self._next_tick()
            new_parent = node.parent_key
            new_turn_idx = node.turn_index
            if (
                new_parent is None
                and link_parent_key is not None
                and link_parent_key in self._nodes
                and not self._would_cycle(key, link_parent_key)
            ):
                self._inc_child(link_parent_key)
                new_parent = link_parent_key
                new_turn_idx = max(new_turn_idx, self._nodes[link_parent_key].turn_index + 1)
            updated = TranscriptNode(
                key=node.key,
                parent_key=new_parent,
                parent_digest=node.parent_digest,
                turn_index=new_turn_idx,
                entry=node.entry,
                byte_size=node.byte_size,
                access_tick=tick,
            )
            self._replace_node(updated)
            self._active_leaf_key = key
            return updated.entry

    def get_node(self, key: Any) -> Optional[TranscriptNode]:
        """Inspect a node snapshot without modifying recency or stats."""
        with self._lock:
            return self._nodes.get(key)

    def touch_chain(self, leaf_key: Optional[Any]) -> None:
        """Mark ``leaf_key`` as the active leaf so its ancestor chain stays protected."""
        with self._lock:
            if leaf_key is not None and leaf_key in self._nodes:
                self._active_leaf_key = leaf_key

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "nodes": len(self._nodes),
                "bytes": self._bytes,
                "max_nodes": self.max_nodes,
                "max_bytes": self.max_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "conflicts": self._conflicts,
            }


__all__ = [
    "DEFAULT_MAX_NODES",
    "DEFAULT_MAX_BYTES",
    "TranscriptNode",
    "TranscriptStore",
    "estimate_entry_bytes",
]
