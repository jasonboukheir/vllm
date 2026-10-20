# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.utils import KVBlockZeroer

if TYPE_CHECKING:
    from vllm.v1.worker.utils import AttentionGroup


def free_before_shutdown(vllm_config: VllmConfig) -> None:
    from vllm.model_executor.layers.rotary_embedding import _ROPE_DICT
    from vllm.v1.worker.workspace import reset_workspace_manager

    cache_config = vllm_config.cache_config
    cache_config.num_gpu_blocks = None

    compilation_config = vllm_config.compilation_config
    compilation_config.static_forward_context.clear()

    _ROPE_DICT.clear()
    reset_workspace_manager()


class CPUKVBlockZeroer(KVBlockZeroer):
    """Zero newly allocated logical KV blocks through their tensor views."""

    def __init__(
        self,
        device: torch.device,
        attn_groups_iter: Iterable["AttentionGroup"],
        kernel_block_sizes: list[int],
        static_forward_context: dict[str, Any],
        num_blocks: int | Sequence[int],
        runner_only_attn_layers: set[str] | None = None,
        group_pool_ids: Sequence[int] | None = None,
    ) -> None:
        self.device = device
        self._group_pool_ids = group_pool_ids
        self._views_by_pool: defaultdict[int, list[tuple[torch.Tensor, int]]] = (
            defaultdict(list)
        )

        if runner_only_attn_layers is None:
            runner_only_attn_layers = set()
        for group in attn_groups_iter:
            spec = group.kv_cache_spec
            if not isinstance(spec, AttentionSpec):
                continue
            if group.kv_cache_group_id >= len(kernel_block_sizes):
                continue
            group_id = group.kv_cache_group_id
            kernel_block_size = kernel_block_sizes[group_id]
            assert spec.block_size % kernel_block_size == 0
            for layer_name in group.layer_names:
                if layer_name in runner_only_attn_layers:
                    continue
                kv_cache = static_forward_context[layer_name].kv_cache
                if not isinstance(kv_cache, torch.Tensor):
                    continue
                pool_id = 0 if group_pool_ids is None else group_pool_ids[group_id]
                group_blocks = (
                    num_blocks if isinstance(num_blocks, int) else num_blocks[group_id]
                )
                if group.kernel_block_stride:
                    kv_cache = group.map_kv_cache_to_manager_blocks(
                        kv_cache, group_blocks
                    )
                if kv_cache.device.type != self.device.type:
                    continue
                assert kv_cache.shape[0] % group_blocks == 0, (
                    f"{layer_name}: {kv_cache.shape[0]} kernel blocks is not a "
                    f"multiple of {group_blocks} logical blocks"
                )
                self._views_by_pool[pool_id].append(
                    (kv_cache, kv_cache.shape[0] // group_blocks)
                )

    def zero_block_ids(self, block_ids: list[int]) -> None:
        for views in self._views_by_pool.values():
            self._zero_views(views, block_ids)

    def zero_block_ids_by_group(
        self, group_block_ids: Sequence[tuple[int, list[int]]]
    ) -> None:
        ids_by_pool: defaultdict[int, set[int]] = defaultdict(set)
        for group_id, ids in group_block_ids:
            pool_id = (
                0 if self._group_pool_ids is None else self._group_pool_ids[group_id]
            )
            ids_by_pool[pool_id].update(ids)
        for pool_id, ids in ids_by_pool.items():
            self._zero_views(self._views_by_pool[pool_id], list(ids))

    @staticmethod
    def _zero_views(
        views: list[tuple[torch.Tensor, int]], block_ids: list[int]
    ) -> None:
        if not block_ids or not views:
            return

        logical_block_ids = torch.tensor(block_ids, dtype=torch.int64)
        indices_by_ratio = {1: logical_block_ids}
        for kv_cache, blocks_per_logical_block in views:
            kernel_block_ids = indices_by_ratio.get(blocks_per_logical_block)
            if kernel_block_ids is None:
                offsets = torch.arange(blocks_per_logical_block, dtype=torch.int64)
                kernel_block_ids = (
                    logical_block_ids[:, None] * blocks_per_logical_block + offsets
                ).flatten()
                indices_by_ratio[blocks_per_logical_block] = kernel_block_ids
            kv_cache[kernel_block_ids] = 0
