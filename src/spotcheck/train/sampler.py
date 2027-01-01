"""P×K identity-balanced sampler (sample with replacement when an identity has <K images)."""

from __future__ import annotations

from typing import Iterator

import numpy as np


class PKSampler:
    def __init__(self, labels: list[str] | np.ndarray, P: int = 8, K: int = 3, seed: int = 42):
        self.labels = np.asarray(labels, dtype=object)
        self.P = int(P)
        self.K = int(K)
        self.rng = np.random.default_rng(seed)
        self.groups: dict[str, np.ndarray] = {}
        for ident in sorted(set(self.labels.tolist())):
            self.groups[ident] = np.where(self.labels == ident)[0]
        self.identities = np.array(sorted(self.groups.keys()), dtype=object)

    def set_params(self, P: int | None = None, K: int | None = None) -> None:
        if P is not None:
            self.P = int(P)
        if K is not None:
            self.K = int(K)

    def __iter__(self) -> Iterator[list[int]]:
        ids = self.identities.copy()
        self.rng.shuffle(ids)
        for i in range(0, len(ids) - self.P + 1, self.P):
            batch_ids = ids[i : i + self.P]
            batch: list[int] = []
            for ident in batch_ids:
                pool = self.groups[ident]
                if len(pool) >= self.K:
                    pick = self.rng.choice(pool, size=self.K, replace=False)
                else:
                    pick = self.rng.choice(pool, size=self.K, replace=True)
                batch.extend(int(x) for x in pick)
            yield batch

    def __len__(self) -> int:
        return max(1, len(self.identities) // self.P)
