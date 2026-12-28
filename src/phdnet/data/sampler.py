"""Class-balanced batch sampler: half real, half (SBI-slot + fake) per batch.

Exact port of ``phdnet.training.dataset.BalancedBatchSamplerV3`` over :class:`FrameRecord`. It keeps a
private ``random.Random(seed)``; SBI slots are emitted as ``real_index + len(records)``, which
:class:`phdnet.data.dataset.FrameDataset` interprets as forced-SBI samples.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence

from torch.utils.data import Sampler

from phdnet.data.schema import FrameRecord

PoolKey = tuple[str, str]


class BalancedBatchSampler(Sampler):
    def __init__(self, records: Sequence[FrameRecord], batch_size: int = 16, sbi_mode: str = "multi_region", seed: int = 42) -> None:
        super().__init__()
        self.records = list(records)
        self.batch_size = int(batch_size)
        if self.batch_size <= 0 or self.batch_size % 2 != 0:
            raise ValueError("batch_size must be a positive even integer")
        self.half_b = self.batch_size // 2
        self.sbi_mode = str(sbi_mode)
        self.seed = int(seed)
        real_indices, fake_pools = self._split_pools()
        self.rng = random.Random(self.seed)
        self.real_pool = list(real_indices)
        self.rng.shuffle(self.real_pool)
        self.sbi_pool = list(real_indices)
        self.rng.shuffle(self.sbi_pool)
        self.fake_pool_keys = sorted(fake_pools.keys())
        self.fake_pools: dict[PoolKey, list[int]] = {}
        for key in self.fake_pool_keys:
            pool = list(fake_pools[key])
            self.rng.shuffle(pool)
            self.fake_pools[key] = pool
        self.real_cursor = 0
        self.sbi_cursor = 0
        self.fake_pool_cursor = 0
        self.fake_pointers: dict[PoolKey, int] = {key: 0 for key in self.fake_pool_keys}
        self.sbi_offset = len(self.records)
        self.last_composition: dict[str, int] = {"real": 0, "sbi": 0, "fake": 0}

    def _split_pools(self) -> tuple[list[int], dict[PoolKey, list[int]]]:
        real_indices: list[int] = []
        fake_pools: dict[PoolKey, list[int]] = {}
        for idx, record in enumerate(self.records):
            if bool(record.extra.get("is_sbi", False)):
                continue
            if record.label == 0:
                real_indices.append(idx)
            else:
                fake_pools.setdefault((record.dataset, record.manipulation), []).append(idx)
        return real_indices, fake_pools

    def _sbi_count(self) -> int:
        if self.sbi_mode == "none":
            return 0
        count = max(1, (self.batch_size * 3) // 16)
        if not self.fake_pool_keys:
            count = self.half_b
        return min(self.half_b, count)

    def _draw(self, pool: list[int], cursor: int) -> tuple[int, int]:
        pos = cursor % len(pool)
        if cursor > 0 and pos == 0:
            self.rng.shuffle(pool)
        return pool[pos], cursor + 1

    def _next_real(self) -> int | None:
        if not self.real_pool:
            return None
        idx, self.real_cursor = self._draw(self.real_pool, self.real_cursor)
        return idx

    def _next_sbi(self) -> int | None:
        if not self.sbi_pool:
            return None
        idx, self.sbi_cursor = self._draw(self.sbi_pool, self.sbi_cursor)
        return idx

    def _next_fake(self) -> int | None:
        if not self.fake_pool_keys:
            return None
        key = self.fake_pool_keys[self.fake_pool_cursor % len(self.fake_pool_keys)]
        self.fake_pool_cursor += 1
        pool = self.fake_pools[key]
        if not pool:
            return None
        idx, self.fake_pointers[key] = self._draw(pool, self.fake_pointers.get(key, 0))
        return idx

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(len(self)):
            real_part: list[int] = []
            for _ in range(self.half_b):
                idx = self._next_real()
                if idx is None:
                    break
                real_part.append(idx)
            sbi_part: list[int] = []
            for _ in range(self._sbi_count()):
                idx = self._next_sbi()
                if idx is None:
                    break
                sbi_part.append(idx + self.sbi_offset)
            fake_part: list[int] = []
            for _ in range(self.half_b - len(sbi_part)):
                idx = self._next_fake()
                if idx is None:
                    break
                fake_part.append(idx)
            batch = real_part + sbi_part + fake_part
            if len(batch) < self.batch_size:
                continue
            self.last_composition = {"real": len(real_part), "sbi": len(sbi_part), "fake": len(fake_part)}
            yield batch

    def __len__(self) -> int:
        if not self.records or not self.real_pool:
            return 0
        return max(1, len(self.real_pool) // self.half_b)
