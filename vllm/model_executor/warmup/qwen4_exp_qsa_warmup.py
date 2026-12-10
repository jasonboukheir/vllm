# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Connect loaded Qwen4Exp QSA modules to their kernel-owned warmup."""

import sys
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def qwen4_exp_qsa_triton_warmup(worker: "Worker") -> None:
    """Warm every reachable QSA specialization: indexer decode-query-length
    profiles plus the sparse attention split-K/merge configs."""
    qsa_module = sys.modules.get("vllm.models.qwen4_exp.nvidia.qsa_indexer")
    attn_module = sys.modules.get("vllm.models.qwen4_exp.nvidia.qsa")
    if qsa_module is None or attn_module is None:
        return
    indexer = None
    owner = None
    for layer in worker.get_model().modules():
        if indexer is None and isinstance(layer, qsa_module.QSAIndexer):
            indexer = layer
        elif (
            owner is None
            and isinstance(layer, attn_module.Qwen4ExpQSAAttention)
            and (worker.device.type == "xpu" or not layer.impl.is_nvfp4)
        ):
            owner = layer
    if indexer is None:
        return

    runner = worker.model_runner

    def block_table_for(prefix: str) -> torch.Tensor:
        group_id = next(
            i
            for i, group in enumerate(runner.kv_cache_config.kv_cache_groups)
            if prefix in group.layer_names
        )
        return runner.block_tables.input_block_tables[group_id]

    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
        qsa_prefill_logits_width,
        use_gvr2_topk,
        warmup_gvr2_topk,
        warmup_qsa_mqa_paged_decode,
    )

    k_cache = indexer.compressed_key_cache.kv_cache
    assert k_cache.numel()
    if k_cache.is_xpu:
        from vllm.models.qwen4_exp.nvidia.ops.qsa import (
            qsa_compress_groups_with_ratio,
            qsa_store_cache_rows,
        )
        from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

        # Temperature sampling promotes target logits to FP32. Graph capture
        # exercises the BF16 signature but leaves this first live launch cold.
        token = torch.zeros(1, device=k_cache.device, dtype=torch.int64)
        temperature = torch.ones(1, device=k_cache.device, dtype=torch.float32)
        logits = temperature.new_zeros((1, runner.vocab_size))
        gumbel_sample(
            logits,
            token,
            temperature,
            token,
            token,
            apply_temperature=False,
            is_drafting=False,
            use_fp64=runner.sampler.use_fp64_gumbel,
        )

        state = indexer.raw_key_cache
        cache = state.key_cache
        rope = state.rope_position_cache
        rows = 16
        width = indexer.index_head_dim
        # Use the interleaved Q/K row stride and actual VMM cache views.
        # Invalid slots exercise the launch without modifying the live cache.
        qk = cache.new_zeros((rows, (indexer.index_n_heads + 1) * width))
        keys = qk[:, -width:].unsqueeze(1)
        positions = torch.arange(rows, device=cache.device)
        rope_rows = positions.view(-1, 1, 1).expand(-1, 1, 3)
        if rope is not None:
            rope_rows = torch.zeros(
                (3, rows), device=cache.device, dtype=torch.int64
            ).T.unsqueeze(1)
        slots = torch.full_like(positions, -1)
        requests = torch.zeros_like(positions, dtype=torch.int32)
        starts = torch.tensor([0, rows], device=cache.device, dtype=torch.int32)
        pooled, _ = qsa_compress_groups_with_ratio(
            keys,
            rope_rows,
            cache,
            block_table_for(state.prefix),
            requests,
            starts,
            positions,
            slots,
            indexer.compress_ratio,
            rope,
        )
        qsa_store_cache_rows(k_cache, slots, pooled)
        qsa_store_cache_rows(cache, slots, keys)
        if rope is not None:
            qsa_store_cache_rows(rope, slots, rope_rows)

    profiles = warmup_qsa_mqa_paged_decode(
        k_cache,
        block_table_for(indexer.compressed_key_cache.prefix),
        num_heads=indexer.index_n_heads,
        head_dim=indexer.index_head_dim,
        max_decode_query_len=runner.decode_query_len,
        max_num_reqs=runner.max_num_reqs,
        max_num_batched_tokens=runner.max_num_tokens,
    )
    logger.info("Warmed up Qwen4Exp QSA decode kernels: %s.", profiles)

    # Pre-compile gvr_2 so neither CUDA-graph capture nor serving compiles it.
    block_topk = indexer.block_topk
    decode_width = (
        block_table_for(indexer.compressed_key_cache.prefix).shape[1] * k_cache.shape[1]
    )
    prefill_width = qsa_prefill_logits_width(
        worker.vllm_config.model_config.max_model_len,
        indexer.compress_ratio,
        decode_width,
    )
    # prefill_width is float4-aligned, so this only checks platform and k.
    if use_gvr2_topk(indexer.topk_backend, block_topk, prefill_width):
        warmup_gvr2_topk(
            indexer.topk_backend,
            block_topk,
            decode_width=decode_width,
            max_decode_rows=runner.max_num_reqs * runner.decode_query_len,
            prefill_width=prefill_width,
        )
        logger.info(
            "Warmed up Qwen4Exp QSA gvr_2 top-k (k=%d, decode width %d, "
            "prefill width %d).",
            block_topk,
            decode_width,
            prefill_width,
        )

    if owner is None:
        return

    if k_cache.is_xpu:
        from vllm.models.qwen4_exp.xpu.qsa import warmup_qsa_sparse_paged_attention

        cache_kwargs = {"is_nvfp4": owner.impl.is_nvfp4}
    else:
        from vllm.models.qwen4_exp.nvidia.ops.qsa import (
            warmup_qsa_sparse_paged_attention,
        )

        cache_kwargs = {}

    kv_cache = owner.kv_cache
    assert kv_cache.numel()
    attention_profiles = warmup_qsa_sparse_paged_attention(
        kv_cache,
        block_table_for(owner.layer_name),
        num_query_heads=owner.num_heads,
        block_topk=indexer.block_topk,
        compress_ratio=indexer.compress_ratio,
        **cache_kwargs,
    )
    logger.info(
        "Warmed up Qwen4Exp QSA sparse attention kernels: %s.",
        attention_profiles,
    )
    if owner.index_group is not None:
        hot_profiles = warmup_qsa_sparse_paged_attention(
            owner.impl.kv_view(owner.index_group.physical_kv_cache(0)),
            block_table_for(owner.layer_name),
            num_query_heads=owner.num_heads,
            block_topk=indexer.block_topk,
            compress_ratio=indexer.compress_ratio,
            physical_indices=True,
            **cache_kwargs,
        )
        logger.info("Warmed up Qwen4Exp QSA HiSparse decode kernels: %s.", hot_profiles)
