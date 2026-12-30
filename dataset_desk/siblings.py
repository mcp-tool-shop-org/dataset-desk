"""One deterministic, vectorized sibling index per review."""

import hashlib
import heapq
import os
from typing import Any


def fallback_hash(asset_path: str) -> str:
    return hashlib.sha256(asset_path.encode("utf-8")).hexdigest()


class SiblingIndex:
    def __init__(self, assets: list[dict], vectors: dict[str, Any] | None = None):
        self.hashes: dict[str, int] = {}
        for item in assets:
            path = item["asset_path"].replace(chr(92), "/")
            if path and path not in self.hashes:
                self.hashes[path] = int(item.get("dhash") or fallback_hash(path), 16)
        self.folders = {p: os.path.dirname(p) for p in self.hashes}
        self.cache: dict[tuple[str, int, int], list[str]] = {}
        normalized = {k.replace(chr(92), "/"): v for k, v in (vectors or {}).items()}
        self.rows = {p: i for i, p in enumerate(normalized)}
        if self.rows:
            import numpy as np

            self.matrix = np.asarray(list(normalized.values()), dtype=np.float64)

    def select(self, target: str, k_min: int = 3, k_max: int = 5) -> list[str]:
        target = (target or "").replace(chr(92), "/")
        key = (target, k_min, k_max)
        if key not in self.cache:
            self.cache[key] = self._nearest(target, k_min, k_max)
        return self.cache[key].copy()

    def _nearest(self, target: str, k_min: int, k_max: int) -> list[str]:
        folder = os.path.dirname(target)
        dhash = self.hashes.get(target, int(fallback_hash(target), 16))
        scores = None
        if target in self.rows:
            scores = (self.matrix @ self.matrix[self.rows[target]]).tolist()

        def rank(path: str) -> tuple[float, int, str]:
            similarity = -round(scores[self.rows[path]], 6) if scores is not None and path in self.rows else 2.0
            return similarity, (dhash ^ self.hashes[path]).bit_count(), path

        same = (p for p, parent in self.folders.items() if p != target and parent == folder)
        chosen = heapq.nsmallest(k_max, same, key=rank)
        if len(chosen) < k_min:
            other = (p for p, parent in self.folders.items() if parent != folder)
            chosen.extend(heapq.nsmallest(k_max - len(chosen), other, key=rank))
        return chosen


def select_siblings(target_asset: str, pool_assets: list[dict], k_min: int = 3, k_max: int = 5,
                    *, image_vecs: dict[str, Any] | None = None) -> list[str]:
    return SiblingIndex(pool_assets, image_vecs).select(target_asset, k_min, k_max)
