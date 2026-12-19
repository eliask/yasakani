# SPDX-License-Identifier: Apache-2.0
"""Clef-2 decision features from the native Qwen4 engine: final hidden states from
``yskn_q4_prefill_hidden``, and option rows from the original BF16 output embedding
rather than the quantized copy inside the converted weights."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
from safetensors import safe_open

from .qwen4_native import HIDDEN_SIZE, Qwen4Engine
from .systemone import SystemOneAPIError

CLEF_MAX_CTX = 16384
OUTPUT_TENSOR = "lm_head.weight"


class ClefEngineFeatures:
    def __init__(self, engine: Qwen4Engine, checkpoint: str | Path):
        self.engine = engine
        self.max_ctx = min(int(engine.max_ctx), CLEF_MAX_CTX)
        path = Path(checkpoint)
        index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shard = index["weight_map"][OUTPUT_TENSOR]
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"invalid checkpoint shard for {OUTPUT_TENSOR}: {shard}")
        self._shard = path / shard
        with safe_open(self._shard, framework="pt", device="cpu") as weights:
            shape = tuple(weights.get_slice(OUTPUT_TENSOR).get_shape())
        if shape != (engine.vocab_size, HIDDEN_SIZE):
            raise ValueError(f"unexpected {OUTPUT_TENSOR} shape {shape}")
        self.vocab_size = int(shape[0])

    def clef_features(self, ids: Sequence[int], option_ids: Sequence[int],
                      visual=None) -> Tuple[np.ndarray, np.ndarray]:
        if visual is not None:
            raise SystemOneAPIError(400, "the native Clef-2 backend scores text and JSON only")
        self.engine.reset()
        hidden = self.engine.prefill_hidden(ids)
        return hidden, self._output_rows(option_ids)

    def clef_pointer_scores(self, ids: list[int], spans: list[list[int]]) -> np.ndarray:
        return self.engine.clef_pointer_scores(ids, spans)

    def _output_rows(self, option_ids: Sequence[int]) -> np.ndarray:
        wanted = np.asarray(option_ids, dtype=np.int64)
        if wanted.size == 0:
            return np.zeros((0, HIDDEN_SIZE), dtype=np.float32)
        unique, inverse = np.unique(wanted, return_inverse=True)
        with safe_open(self._shard, framework="pt", device="cpu") as weights:
            rows = weights.get_slice(OUTPUT_TENSOR)
            gathered = np.concatenate(
                [rows[int(row) : int(row) + 1].float().numpy() for row in unique.tolist()]
            )
        return np.ascontiguousarray(gathered[inverse])

    def close(self) -> None:
        self.engine.close()
