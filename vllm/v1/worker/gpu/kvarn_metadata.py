# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host views for the KVarN committed-page allocator on the V2 runner."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class KVarNHostBatch:
    seq_lens: np.ndarray
    rows_with_slots: np.ndarray
    block_tables: dict[int, np.ndarray]
    committed: "KVarNCommittedLengths | None" = None

    def accepted(self, req_ids: list[str]) -> np.ndarray:
        lens = self.seq_lens[: len(req_ids)]
        return lens if self.committed is None else self.committed.resolve(req_ids, lens)

    def with_seq_lens(self, lens: np.ndarray) -> "KVarNHostBatch":
        return KVarNHostBatch(
            lens,
            self.rows_with_slots[: len(lens)],
            {i: t[: len(lens)] for i, t in self.block_tables.items()},
        )

    def padded(self, size: int) -> "KVarNHostBatch":
        extra = size - len(self.seq_lens)
        if extra <= 0:
            return self
        return KVarNHostBatch(
            np.pad(self.seq_lens, (0, extra)),
            np.pad(self.rows_with_slots, (0, extra)),
            {i: np.pad(t, ((0, extra), (0, 0))) for i, t in self.block_tables.items()},
        )

    def slice(self, start: int, stop: int, truncated: int) -> "KVarNHostBatch":
        lens = self.seq_lens[start:stop].copy()
        if truncated:
            lens[-1] -= truncated
        return KVarNHostBatch(
            lens,
            self.rows_with_slots[start:stop],
            {i: table[start:stop] for i, table in self.block_tables.items()},
        )


@dataclass
class _PendingSamples:
    counts: np.ndarray
    event: torch.Event | None

    def get(self, row: int) -> int:
        if self.event is not None:
            # AsyncOutput already copies sampled counts alongside token IDs.
            # Only the unconsumed portion of that copy can delay the host.
            if not self.event.query():
                self.event.synchronize()
            self.event = None
        return int(self.counts[row])


class KVarNCommittedLengths:
    """Account for speculative rejection using the previous sampler output.

    The scheduler can already have submitted another optimistic step when
    its predecessor rejects. Request ids survive batch reordering; remove()
    invalidates their previous generation on preemption, abort, or streaming
    admission. The GPU updates its own counter by the identical delta.
    """

    def __init__(self):
        self.starts: dict[str, tuple[int, _PendingSamples | None, int]] = {}

    def remove(self, req_id: str) -> None:
        self.starts.pop(req_id, None)

    def resolve(self, req_ids: list[str], scheduler_starts: np.ndarray) -> np.ndarray:
        starts = scheduler_starts.copy()
        for i, req_id in enumerate(req_ids):
            previous = self.starts.get(req_id)
            if previous is not None:
                base, samples, row = previous
                if samples is not None:
                    base += samples.get(row)
                    self.starts[req_id] = (base, None, 0)
                starts[i] = base
        return starts

    def record(
        self,
        req_ids: list[str],
        seq_lens: np.ndarray,
        prefill_lens: np.ndarray,
        num_logits: np.ndarray,
        sampled: np.ndarray,
        event: torch.Event | None,
    ) -> None:
        pending = _PendingSamples(sampled, event)
        for i, req_id in enumerate(req_ids):
            end = int(seq_lens[i])
            # Non-final chunks and ordinary single-logit decode never reject.
            if end < prefill_lens[i] or num_logits[i] == 1:
                self.starts[req_id] = (end, None, 0)
            else:
                self.starts[req_id] = (end - int(num_logits[i]), pending, i)
