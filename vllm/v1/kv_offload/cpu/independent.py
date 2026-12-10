# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU prefix storage for the single-device KVarN hybrid serving profile."""

import time
from dataclasses import dataclass

import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    DevicePointers,
    LoadStoreSpec,
    OffloadingSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.kv_offload.cpu.byte_pool import (
    BytePoolOffloadingManager,
    HostPages,
)


class IndependentCPUOffloadingSpec(OffloadingSpec):
    def __init__(self, config: OffloadingConfig):
        super().__init__(config)
        if (
            config.parallel.world_size != 1
            or self.blocks_per_chunk != 1
            or config.model.dtype != "kvarn_k4v2_g128_compact"
            or config.enable_kv_cache_events
            or config.canonical_layout
        ):
            raise ValueError(
                "Independent CPU offload requires compact K4V2, one worker, "
                "one block per chunk, and no KV events or canonical layout"
            )
        self.capacity = int(config.extra_config.get("cpu_bytes_to_use", 0))
        if self.capacity <= 0:
            raise ValueError("cpu_bytes_to_use must be positive")
        self._manager = None
        self._worker = None

    def get_manager(self) -> BytePoolOffloadingManager:
        if self._manager is None:
            self._manager = BytePoolOffloadingManager(
                capacity=self.capacity,
                group_bytes={g.group_id: g.page_size_bytes for g in self.config.groups},
                sink_bytes={g.group_id: g.sink_size_bytes for g in self.config.groups},
                tokens_per_block={
                    g.group_id: g.tokens_per_block for g in self.config.groups
                },
            )
        return self._manager

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            self._worker = IndependentCPUOffloadingWorker(
                self.config, kv_caches, self.capacity
            )
        return self._worker


@dataclass
class _PendingTransfer:
    event: torch.Event
    start: float
    size: int


class IndependentCPUOffloadingWorker(OffloadingWorker):
    """Queue page and sink transfers on the producer stream and fence by job ID."""

    def __init__(
        self, config: OffloadingConfig, caches: CanonicalKVCaches, capacity: int
    ):
        self.config = config
        self.host = torch.empty(
            capacity, dtype=torch.uint8, device="cpu", pin_memory=True
        )
        self.pending: dict[int, _PendingTransfer] = {}
        self.group_capacities = []
        for group, refs in zip(config.groups, caches.group_data_refs):
            size = sum(ref.page_size_bytes for ref in refs)
            if size != group.page_size_bytes:
                raise ValueError(
                    f"CPU/GPU cache byte accounting differs in group {group.group_id}: "
                    f"{group.page_size_bytes} vs {size}"
                )
            self.group_capacities.append(
                min(caches.tensors[ref.tensor_idx].tensor.shape[0] for ref in refs)
            )

    def _transfer(
        self, job_id: int, gpu: DevicePointers, host: HostPages, store: bool
    ) -> bool:
        try:
            return self._queue_transfer(job_id, gpu, host, store)
        except Exception:
            # Earlier copies may already hold raw pointers into cache pages.
            # Fence them before the scheduler can release a failed job.
            current_platform.current_stream().synchronize()
            raise

    def _queue_transfer(
        self, job_id: int, gpu: DevicePointers, host: HostPages, store: bool
    ) -> bool:
        from vllm.v1.attention.backends.kvarn_attn import KVarNAttentionImpl

        if job_id in self.pending:
            raise ValueError(f"Duplicate pending transfer {job_id}")
        start = time.perf_counter()
        assert gpu.physical_block_ids is not None
        assert len(gpu.physical_block_ids) == len(host.pages)
        assert len(gpu.group_block_counts) == len(self.config.groups)
        src_ptrs: list[int] = []
        dst_ptrs: list[int] = []
        sizes: list[int] = []
        offset = 0
        reloads: list[tuple[tuple[str, ...], list[int], dict[int, torch.Tensor]]] = []
        sidecar_bytes = 0
        ptr_offset = 0
        for group, count, ref_count, capacity in zip(
            self.config.groups,
            gpu.group_block_counts,
            gpu.group_data_ref_counts,
            self.group_capacities,
            strict=True,
        ):
            ids = gpu.physical_block_ids[offset : offset + count].tolist()
            pages = host.pages[offset : offset + count]
            offset += count
            if not count:
                continue
            assert all(0 < block_id < capacity for block_id in ids)
            assert all(page.group_id == group.group_id for page in pages)
            if store and group.sink_size_bytes:
                buffers = {
                    bid: self.host[
                        page.offset + group.page_size_bytes + 2 : page.offset
                        + group.page_size_bytes
                        + group.sink_size_bytes
                    ]
                    for bid, page in zip(ids, pages)
                    if page.has_sink
                }
                sidecars = KVarNAttentionImpl.prepare_cpu_offload(
                    group.sink_layer_names, ids, sink_buffers=buffers
                )
            else:
                sidecars = {}
            restored_sinks: dict[int, torch.Tensor] = {}
            for j, (block_id, page) in enumerate(zip(ids, pages)):
                cursor = page.offset
                for ref_idx in range(ref_count):
                    # The resolver emits all blocks for each layer in turn.
                    op = ptr_offset + ref_idx * count + j
                    device_ptr = int(gpu.ptrs[op])
                    size = int(gpu.sizes[op])
                    host_ptr = self.host.data_ptr() + cursor
                    src_ptrs.append(device_ptr if store else host_ptr)
                    dst_ptrs.append(host_ptr if store else device_ptr)
                    sizes.append(size)
                    cursor += size
                if page.has_sink:
                    assert group.sink_size_bytes > 0
                    assert cursor + group.sink_size_bytes <= page.offset + page.size
                    payload = self.host[cursor + 2 : cursor + group.sink_size_bytes]
                    if store:
                        sidecar = sidecars.get(block_id)
                        self.host[cursor] = int(sidecar is not None)
                        if sidecar is not None:
                            assert payload.numel() == sidecar.numel()
                            sidecar_bytes += payload.numel()
                    elif self.host[cursor].item():
                        restored_sinks[block_id] = payload
                        sidecar_bytes += payload.numel()
            ptr_offset += count * ref_count
            if not store and group.sink_size_bytes:
                reloads.append((group.sink_layer_names, ids, restored_sinks))
        assert offset == len(host.pages)
        assert ptr_offset == len(gpu.ptrs) == len(gpu.sizes)
        if src_ptrs:
            pointer_dtype = torch.uint64 if current_platform.is_xpu() else torch.int64
            copy = ops.swap_blocks_batch
            if not store and current_platform.is_xpu():
                copy = ops.swap_blocks_batch_immutable_src
            copy(
                torch.tensor(src_ptrs, dtype=pointer_dtype),
                torch.tensor(dst_ptrs, dtype=pointer_dtype),
                torch.tensor(sizes, dtype=pointer_dtype),
            )
        for layer_names, ids, sidecars in reloads:
            KVarNAttentionImpl.prepare_cpu_reload(layer_names, ids, sidecars)
        self.pending[job_id] = _PendingTransfer(
            current_platform.current_stream().record_event(),
            start,
            sum(sizes) + sidecar_bytes,
        )
        return True

    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        assert isinstance(dst_spec, HostPages)
        return self._transfer(job_id, device_ptrs, dst_spec, store=True)

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers,
        expedited: bool = False,
    ) -> bool:
        assert isinstance(src_spec, HostPages)
        return self._transfer(job_id, device_ptrs, src_spec, store=False)

    def get_finished(self) -> list[TransferResult]:
        finished = []
        for job_id, job in list(self.pending.items()):
            try:
                if not job.event.query():
                    continue
                finished.append(
                    TransferResult(
                        job_id=job_id,
                        success=True,
                        transfer_size=job.size,
                        transfer_time=time.perf_counter() - job.start,
                    )
                )
            except RuntimeError:
                finished.append(TransferResult(job_id=job_id, success=False))
            del self.pending[job_id]
        return finished

    def wait(self, job_ids: set[int]) -> None:
        for job_id in job_ids:
            if job := self.pending.get(job_id):
                job.event.synchronize()

    def shutdown(self) -> None:
        self.wait(set(self.pending))
        self.pending.clear()
