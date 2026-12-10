# SPDX-License-Identifier: Apache-2.0
# Vendored from SergiioB/intel-arc-pro-b70-inference-cookbook
# (patches/inkling2-mini-vllm-xpu/moe_cutlass.py,
# commit f10f6674499e6fdbee0a75b5624cd0cfe8041ce6); see THIRD_PARTY_NOTICES.md.
# Includes Xe2 routing and activation changes.
"""CUTLASS Xe2 grouped-GEMM MoE path for native NVFP4 and MXFP8 experts on Intel XPU."""

from functools import lru_cache

import torch
from vllm_xpu_kernels import _inkling_nvfp4_xe2 as nvfp4_ext
from vllm_xpu_kernels import fused_moe_interface as fmi

from vllm.triton_utils import tl, triton


@triton.jit
def _gather_sorted(
    X,
    Order,
    Out,
    routes,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row < routes:
        route = tl.load(Order + row).to(tl.int64)
        token = route // TOPK
        cols = tl.arange(0, BLOCK)
        for k0 in tl.static_range(0, K, BLOCK):
            c = k0 + cols
            v = tl.load(X + token * K + c, mask=c < K, other=0)
            tl.store(Out + row * K + c, v, mask=c < K)


@triton.jit
def _scatter_weighted_combine(
    DownSorted,
    InvOrder,
    Weights,
    IsPadding,
    Out,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = True
    if IsPadding is not None:
        live = not tl.load(IsPadding + token)
    acc = tl.zeros((BLOCK,), tl.float32)
    mask = live & (col < H)
    for slot in tl.static_range(TOPK):
        route = token * TOPK + slot
        srow = tl.load(InvOrder + route).to(tl.int64)
        val = tl.load(DownSorted + srow * H + col, mask=mask, other=0).to(tl.float32)
        w = tl.load(Weights + route, mask=live, other=0)
        acc += val * w
    tl.store(Out + token * H + col, acc.to(Out.dtype.element_ty), mask=col < H)


@lru_cache(maxsize=8)
def swiglu_table(device: torch.device, gate_cap: float, up_cap: float) -> torch.Tensor:
    table = torch.empty((2, 65536), dtype=torch.float32, device=device)
    nvfp4_ext.fill_swiglu_table(table, gate_cap, up_cap)
    return table


def cutlass_experts(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    is_padding: torch.Tensor | None,
    w13_w: torch.Tensor,
    w13_s: torch.Tensor,
    w13_esc: torch.Tensor | None,
    w2_w: torch.Tensor,
    w2_s: torch.Tensor,
    w2_esc: torch.Tensor | None,
    nvfp4: bool,
    num_experts: int,
    gate_cap: float,
    up_cap: float,
    presorted: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | None = None,
    table: torch.Tensor | None = None,
) -> torch.Tensor:
    """Graph-capture-safe CUTLASS Xe2 grouped-GEMM forward for NVFP4 and MXFP8."""
    tokens, hidden = x.shape
    if tokens == 0:
        return torch.empty_like(x)
    routes, topk = ids.numel(), ids.shape[1]

    if presorted is not None:
        counts, order, inv_order, work = presorted
    else:
        counts, order, inv_order, work = nvfp4_ext.moe_route_sort(
            ids.to(torch.int32).contiguous(), is_padding, num_experts
        )
    if routes <= 256 and num_experts <= 256:
        atm0 = atm1 = work
    else:
        atm0, atm1 = work[0:1], work[1:2]

    sorted_x = x.new_empty((routes, hidden))
    _gather_sorted[(routes,)](
        x, order, sorted_x, routes, hidden, topk, 256, num_warps=4
    )

    n13 = w13_w.shape[1] if nvfp4 else w13_w.shape[2]
    inter = n13 // 2
    if nvfp4 and routes <= 256 and num_experts <= 256 and n13 % 64 == 0:
        if table is None:
            table = swiglu_table(x.device, gate_cap, up_cap)
        act = nvfp4_ext.nvfp4_direct_swiglu(
            sorted_x, w13_w, w13_s, w13_esc, work, table
        )
    else:
        gate_up = x.new_empty((routes, n13))
        if nvfp4:
            nvfp4_ext.nvfp4_grouped_gemm_xe2(
                sorted_x,
                w13_w,
                w13_s,
                w13_esc,
                gate_up,
                counts,
                n13,
                hidden,
                num_experts,
                atm0,
            )
        else:
            fmi.cutlass_grouped_gemm_xe2(
                sorted_x, w13_w, w13_s, None, gate_up, counts, n13, hidden, num_experts
            )

        if routes >= 1024:
            act = nvfp4_ext.fused_swiglu_interleaved_vec(gate_up, gate_cap, up_cap)
        else:
            act = nvfp4_ext.fused_swiglu_interleaved(gate_up, gate_cap, up_cap)

    down_sorted = x.new_empty((routes, hidden))
    if nvfp4:
        nvfp4_ext.nvfp4_grouped_gemm_xe2(
            act,
            w2_w,
            w2_s,
            w2_esc,
            down_sorted,
            counts,
            hidden,
            inter,
            num_experts,
            atm1,
        )
    else:
        fmi.cutlass_grouped_gemm_xe2(
            act, w2_w, w2_s, None, down_sorted, counts, hidden, inter, num_experts
        )

    out = torch.empty_like(x)
    block_c = 256
    _scatter_weighted_combine[(tokens, triton.cdiv(hidden, block_c))](
        down_sorted,
        inv_order,
        weights,
        is_padding,
        out,
        hidden,
        topk,
        block_c,
        num_warps=4,
    )
    return out
