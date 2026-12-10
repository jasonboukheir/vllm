# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 split-KV attention, gate/sink and log-scaling kernels for XPU."""

import os

import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.platform_utils import num_compute_units

from . import native_xe2_available
from .attention_triton import MODE_GATED, MODE_PARTIAL, rel_attention

_PHASED_DECODE = os.getenv("INK2_KVARN_PHASED_DECODE", "0") == "1"
_PHASED_MIN_LEN = int(os.getenv("INK2_KVARN_PHASED_MIN_LEN", "-1"))
_PHASED_BLOCK_N = int(os.getenv("INK2_KVARN_PHASED_BLOCK_N", "32"))
_PHASED_WARPS = int(os.getenv("INK2_KVARN_PHASED_WARPS", "8"))
_PHASED_SPLITS = int(os.getenv("INK2_KVARN_PHASED_SPLITS", "0"))


@triton.jit
def _sigmoid(x):
    return tl.sigmoid(x)


@triton.jit
def _gate_sink_kernel(
    X,
    Gate,
    LSE,
    Sink,
    Y,
    stride_x,
    stride_gate,
    stride_lse_t,
    stride_lse_h,
    stride_sink,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < H * D
    head = col // D
    x = tl.load(X + row * stride_x + col, mask, other=0)
    gate = tl.load(Gate + row * stride_gate + col, mask, other=0).to(tl.float32)
    lse = tl.load(LSE + row * stride_lse_t + head * stride_lse_h, mask, other=0)
    sink = tl.load(Sink + row * stride_sink + head, mask, other=0).to(tl.float32)
    result = x.to(tl.float32) * _sigmoid(gate)
    result = result * _sigmoid(lse.to(tl.float32) - sink)
    tl.store(Y + row * H * D + col, result, mask)


def gate_sink(
    output: torch.Tensor,
    gate: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor,
    result: torch.Tensor,
) -> None:
    """Write bf16 `output * sigmoid(gate) * sigmoid(lse - sink)` per head to
    `result`.

    `gate` and `result` are `(T, H * D)`, `sinks` and `lse` are
    `(T, H)` and `output` is `(T, H, D)`.
    """
    num_tokens, num_heads = sinks.shape
    assert lse.shape == (num_tokens, num_heads)
    assert output.shape[1] == num_heads and output.is_contiguous()
    assert gate.stride(1) == sinks.stride(1) == 1
    assert result.shape == gate.shape and result.is_contiguous()
    width = gate.shape[1]
    _gate_sink_kernel[(num_tokens, triton.cdiv(width, 512))](
        output,
        gate,
        lse,
        sinks,
        result,
        output.stride(0),
        gate.stride(0),
        lse.stride(0),
        lse.stride(1),
        sinks.stride(0),
        num_heads,
        width // num_heads,
        512,
        enable_fp_fusion=False,
    )


@triton.jit
def _log_scaling_tau_kernel(
    Pos,
    Out,
    n,
    FLOOR: tl.constexpr,
    ALPHA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = tl.load(Pos + i, i < n, other=0)
    ratio = tl.maximum((pos + 1).to(tl.float32) * (1.0 / FLOOR), 1.0)
    tau = 1.0 + ALPHA * tldevice.log(ratio)
    tl.store(Out + i, tau, i < n)


def compute_log_scaling_tau(
    positions: torch.Tensor, n_floor: int, alpha: float
) -> torch.Tensor:
    """Return fp32 `1 + alpha * log(max((positions + 1) / n_floor, 1))`."""
    output = torch.empty(positions.shape, device=positions.device, dtype=torch.float32)
    n = positions.numel()
    _log_scaling_tau_kernel[(triton.cdiv(n, 256),)](
        positions, output, n, n_floor, alpha, 256, enable_fp_fusion=False
    )
    return output


# Block size used by the sheared relative logits (not the XPU dot tile).
_REL_BLOCK_N = 128
_DECODE_BLOCK_M = 64


def plan_decode_attention(
    is_local: bool,
    num_reqs: int,
    max_query_len: int,
    num_heads: int,
    num_kv_heads: int,
    rel_extent: int,
) -> int:
    """Pick a split count independent of the KV lengths for graph replay.

    Returns:
        The number of KV splits, or zero for the prefill path.

    """
    if max_query_len > _DECODE_BLOCK_M // (num_heads // num_kv_heads):
        return 0
    work = num_reqs * num_kv_heads
    units = num_compute_units()
    if is_local:
        if work <= (16 if max_query_len <= 2 else 8):
            return triton.cdiv(rel_extent - 1, _REL_BLOCK_N) + 1
        return 5 if work <= 16 else 3 if work <= 32 else 2 if work <= 64 else 1
    return max(units // work, min(units // 8, 6 * units // work))


@triton.jit
def _rel_decode_combine_kernel(
    OPart,
    LsePart,
    Gate,
    Sink,
    Y,
    num_tokens,
    num_actual_tokens,
    stride_gate,
    stride_sink,
    H: tl.constexpr,
    D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    GATED: tl.constexpr,
):
    """Merge the split partials, then apply the output gate and attention sink
    if `GATED`."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_d = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
    if GATED:
        gate = tl.load(Gate + row * stride_gate + head * D + offs_d).to(tl.float32)
        sink = tl.load(Sink + row * stride_sink + head).to(tl.float32)
    y_ptrs = Y + row * H * D + head * D + offs_d
    if row >= num_actual_tokens:
        tl.store(y_ptrs, tl.zeros([BLOCK_D], tl.float32))
        return
    splits = tl.arange(0, BLOCK_S)
    part = (splits * num_tokens + row) * H + head
    lse_s = tl.load(LsePart + part, mask=splits < NUM_SPLITS, other=float("-inf"))
    lse_max = tl.max(lse_s)
    lse_max = tl.where(lse_max == float("-inf"), 0.0, lse_max)
    w = tl.exp2(lse_s - lse_max)
    w_sum = tl.sum(w)
    o_s = tl.load(
        OPart + part[:, None] * D + offs_d[None, :],
        mask=(w > 0.0)[:, None],
        other=0.0,
    )
    # Requests without keys (padding) come out zero.
    o = tl.sum(o_s * (w / tl.where(w_sum == 0.0, 1.0, w_sum))[:, None], 0)
    if GATED:
        lse = (tl.log2(w_sum) + lse_max) * 0.6931471805599453
        o = o * _sigmoid(gate)
        o = o * _sigmoid(lse - sink)
    tl.store(y_ptrs, o)


def rel_decode_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    is_local: bool,
    num_splits: int,
    packed_cache: torch.Tensor | None = None,
    hadamard: torch.Tensor | None = None,
    req_slots: torch.Tensor | None = None,
    ring_pages: int | None = None,
) -> None:
    """Write the gated bf16 `(T, H * D)` attention output for small batches.

    Each split reads the sheared relative logits. If there is more than one
    split, a second launch merges the FP32 partials and applies the gate and
    sink. Padding after `num_actual_tokens` is zeroed.
    """
    num_tokens, num_heads = q.shape[:2]
    extent_pad = rel_logits.shape[2]
    extent = extent_pad - 2 * _REL_BLOCK_N
    assert rel_logits.shape[0] >= num_tokens and rel_logits.shape[1] == num_heads
    assert rel_logits.stride(1) == extent_pad and rel_logits.stride(2) == 1
    assert extent % _REL_BLOCK_N == 0
    assert gate.stride(1) == sinks.stride(1) == 1
    _decode_attention(
        q,
        key_cache,
        value_cache,
        out,
        (rel_logits, gate, sinks),
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        max_query_len,
        num_actual_tokens,
        softmax_scale,
        extent if is_local else 0,
        num_splits,
        packed_cache,
        hadamard,
        req_slots,
        ring_pages,
    )


def block_decode_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    block: int,
    window: int,
    num_splits: int,
) -> None:
    """Write the bf16 `(T, H * D)` attention of each `block`-token request
    to `out`: every query sees the request's keys up to its last one, or the
    last `window` of them if `window` (the DSpark draft block attention).

    Uses the same split-KV kernel without relative logits, gate or sink.
    """
    _decode_attention(
        q,
        key_cache,
        value_cache,
        out,
        None,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        block,
        q.shape[0],
        q.shape[2] ** -0.5,
        window,
        num_splits,
    )


def _decode_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    rel_gate_sinks: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    window: int,
    num_splits: int,
    packed_cache: torch.Tensor | None = None,
    hadamard: torch.Tensor | None = None,
    req_slots: torch.Tensor | None = None,
    ring_pages: int | None = None,
) -> None:
    num_tokens, num_heads, head_dim = q.shape
    num_kv_heads = key_cache.shape[2]
    group = num_heads // num_kv_heads
    draft = rel_gate_sinks is None
    if rel_gate_sinks is None:
        # Unused placeholders keep the launches typed alike.
        rel_logits = gate = sinks = out
    else:
        rel_logits, gate, sinks = rel_gate_sinks
    assert packed_cache is not None or max_query_len <= _DECODE_BLOCK_M // group
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1
    assert q.stride(1) == head_dim and q.stride(2) == 1
    assert out.is_contiguous()
    phased = (
        _PHASED_DECODE
        and packed_cache is not None
        and (max_query_len <= 8 or num_splits > 1)
    )
    if phased:
        if (
            _PHASED_BLOCK_N not in (32, 64, 128)
            or _PHASED_WARPS not in (4, 8, 16)
            or not 0 <= _PHASED_SPLITS <= 256
        ):
            raise ValueError("Unsupported Inkling KVarN phased decoder tuning")
        if max_query_len <= 8:
            num_splits = _PHASED_SPLITS or num_splits
    if (
        packed_cache is not None
        and native_xe2_available()
        and not draft
        and window == 0
        and 1 <= max_query_len <= 8
        and q.device.type == "xpu"
        and q.dtype == torch.bfloat16
        and packed_cache.stride(3) == 1
        and packed_cache.stride(0) % 64 == 0
        and packed_cache.stride(1) % 64 == 0
        and packed_cache.data_ptr() % 64 == 0
        and req_slots is not None
        and key_cache.dtype == value_cache.dtype == torch.bfloat16
        and key_cache.shape[1:] == (128, 8, 128)
        and key_cache.stride(0) % 32 == 0
        and key_cache.stride(2) % 32 == 0
        and key_cache.stride(1) >= 128
        and key_cache.stride(1) % 8 == 0
        and key_cache.data_ptr() % 64 == value_cache.data_ptr() % 64 == 0
        and num_heads == 24
        and num_kv_heads == 8
        and head_dim == 128
        and rel_logits.dtype == torch.bfloat16
        and rel_logits.shape[2] == 1280
        and 1 <= num_splits <= 128
        and cache_seqlens.shape[0] <= 4
    ):
        from vllm_xpu_kernels import _inkling_nvfp4_xe2 as ext

        # Sealed pages and request-private BF16 tail share one split launch.
        partial = q.new_empty((num_splits, *q.shape), dtype=torch.float32)
        lse = q.new_empty((num_splits, num_tokens, num_heads), dtype=torch.float32)
        ext.kvarn_packed_verify_xe2(
            q,
            packed_cache,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            req_slots,
            rel_logits,
            partial,
            lse,
            max_query_len,
            num_splits,
            softmax_scale,
            key_cache,
            value_cache,
            ring_pages or key_cache.shape[0],
        )
        block_d = 32
        _rel_decode_combine_kernel[(num_tokens, num_heads, head_dim // block_d)](
            partial,
            lse,
            gate,
            sinks,
            out,
            num_tokens,
            num_actual_tokens,
            gate.stride(0),
            sinks.stride(0),
            H=num_heads,
            D=head_dim,
            NUM_SPLITS=num_splits,
            BLOCK_S=triton.next_power_of_2(num_splits),
            BLOCK_D=block_d,
            GATED=True,
            num_warps=4,
        )
        return
    # DSpark's eight-query global graph reads BF16 pages. All predicates and
    # the split count depend only on graph shape, never on live KV lengths.
    num_reqs = cache_seqlens.shape[0]
    bf16_draft = (
        draft
        and window == 0
        and max_query_len == 8
        and 1 <= num_reqs <= 4
        and num_tokens <= 32
        and key_cache.dtype == value_cache.dtype == torch.bfloat16
        and key_cache.stride(1) % 32 == key_cache.stride(2) % 32 == 0
        and key_cache.stride(0) % 32 == 0
        and key_cache.storage_offset() % 32 == value_cache.storage_offset() % 32 == 0
    )
    if (
        q.device.type == "xpu"
        and native_xe2_available()
        and 1 <= max_query_len <= 8
        and q.dtype == torch.bfloat16
        and (bf16_draft or key_cache.dtype == value_cache.dtype == torch.float8_e4m3fn)
        and num_heads == 24
        and num_kv_heads == 8
        and head_dim == 128
        and key_cache.shape[1] == 128
        and 1 <= num_splits <= 128
    ):
        from vllm_xpu_kernels import _inkling_nvfp4_xe2 as ext

        mode = 2 if draft else 0
        if bf16_draft:
            mode = 3
            splits = 32 if num_reqs <= 2 else 16
        elif draft:
            splits = 32 if window > 0 else min(128, max(32, 128 // num_reqs))
        elif window > 0:
            splits = 32 if (max_query_len <= 2 or num_reqs == 1) else 8
        else:
            splits = num_splits
        if splits == 1:
            ext.fp8_attention_xe2(
                q,
                key_cache,
                value_cache,
                block_table,
                cache_seqlens,
                cu_seqlens_q,
                None if draft else rel_logits,
                None if draft else gate,
                None if draft else sinks,
                out,
                None,
                None,
                max_query_len,
                num_actual_tokens,
                1,
                window,
                softmax_scale,
                mode,
            )
            if num_actual_tokens < num_tokens:
                out[num_actual_tokens:].zero_()
            return
        o_part = q.new_empty((splits, *q.shape), dtype=torch.float32)
        lse_part = q.new_empty((splits, num_tokens, num_heads), dtype=torch.float32)
        ext.fp8_attention_xe2(
            q,
            key_cache,
            value_cache,
            block_table,
            cache_seqlens,
            cu_seqlens_q,
            None if draft else rel_logits,
            None,
            None,
            None,
            o_part,
            lse_part,
            max_query_len,
            num_actual_tokens,
            splits,
            window,
            softmax_scale,
            mode,
        )
        block_d = 32
        _rel_decode_combine_kernel[(num_tokens, num_heads, head_dim // block_d)](
            o_part,
            lse_part,
            gate,
            sinks,
            out,
            num_tokens,
            num_actual_tokens,
            gate.stride(0),
            sinks.stride(0),
            H=num_heads,
            D=head_dim,
            NUM_SPLITS=splits,
            BLOCK_S=triton.next_power_of_2(splits),
            BLOCK_D=block_d,
            GATED=not draft,
            num_warps=4,
        )
        return
    # A single split writes the (gated) output itself.
    fuse_gate = num_splits == 1
    o_part = q.new_empty(
        (0 if fuse_gate else num_splits, *q.shape), dtype=torch.float32
    )
    lse_part = q.new_empty(
        (0 if fuse_gate else num_splits, num_tokens, num_heads), dtype=torch.float32
    )
    # FULL graph replay changes sequence lengths without re-running Python.
    # Each launch owns disjoint requests, selected from live device metadata.
    # A FULL graph for a single eight-token DSpark verification can use the
    # original one-launch reader at every length. Before the first page is
    # sealed, this reader already computes ordinary dense-frame attention.
    single_request_verify = (
        phased
        and _PHASED_MIN_LEN == -1
        and not draft
        and window == 0
        and cache_seqlens.shape[0] == 1
        and max_query_len == 8
        and num_tokens == 8
        and num_splits == 32
        and _PHASED_BLOCK_N == 32
        and _PHASED_WARPS == 8
    )
    threshold = (
        _PHASED_MIN_LEN
        if phased and not single_request_verify and max_query_len <= 8
        else 0
    )
    if threshold == -1:
        # At 32 splits, the one-token B70 reader wins through 1024 keys.
        # DSpark verification crosses over between 128 and 256 keys.
        threshold = min(num_splits * 32, 1024 if max_query_len == 1 else 128) + 1
    if threshold < 0:
        raise ValueError(
            "Inkling phased minimum length must be -1 (automatic) or nonnegative"
        )
    one_tile = (
        threshold > 0
        and not draft
        and window == 0
        and num_splits > 1
        and threshold <= num_splits * 32 + 1
    )
    modes = (False, True) if threshold > 0 else (phased,)
    for use_phased in modes:
        rel_attention(
            q,
            key_cache,
            value_cache,
            out if fuse_gate else o_part,
            None if fuse_gate else lse_part,
            None if draft else rel_logits,
            gate,
            sinks,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_query_len=max_query_len,
            softmax_scale=softmax_scale,
            window=window,
            num_splits=num_splits,
            mode=MODE_GATED if fuse_gate else MODE_PARTIAL,
            block_n=_PHASED_BLOCK_N
            if use_phased
            else (32 if one_tile else (16 if packed_cache is not None else 32)),
            num_warps=_PHASED_WARPS
            if use_phased
            else (8 if packed_cache is not None or window else 4),
            packed_cache=packed_cache,
            hadamard=hadamard,
            req_slots=req_slots,
            ring_pages=ring_pages,
            phased_kvarn=use_phased,
            phase_threshold=threshold,
            one_tile=one_tile and not use_phased,
            single_request_verify=single_request_verify,
        )
    if fuse_gate:
        out[num_actual_tokens:].zero_()
        return
    block_d = 32
    _rel_decode_combine_kernel[(num_tokens, num_heads, head_dim // block_d)](
        o_part,
        lse_part,
        gate,
        sinks,
        out,
        num_tokens,
        num_actual_tokens,
        gate.stride(0),
        sinks.stride(0),
        H=num_heads,
        D=head_dim,
        NUM_SPLITS=num_splits,
        BLOCK_S=triton.next_power_of_2(num_splits),
        BLOCK_D=block_d,
        GATED=not draft,
        num_warps=4,
    )
