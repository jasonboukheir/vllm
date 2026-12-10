# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 tiled Triton attention for XPU decode and prefill fallback.

Each program owns a tile of query rows for one request and KV head. A
split reads strided key blocks from the visible range and produces partials
for a separate merge. Relative logits use the layout of `attention_prologue`.
"""

import torch

from vllm.triton_utils import tl, triton

from .kvarn_layout import packed_value_bits

# Query tile size used to shear the relative logits.
_SHEAR_TILE = tl.constexpr(128)

# Output formats: natural-log LSE, gated BF16, or log2 LSE per split.
MODE_OUT_LSE = 0
MODE_GATED = 1
MODE_PARTIAL = 2


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp2(-x * 1.4426950408889634))


@triton.jit
def _kvarn_staging_slots(
    Out,
    Physical,
    Seq,
    CuQ,
    Owners,
    Table,
    Cookies,
    Tags,
    N,
    stride_table,
    stride_table_page,
    RING: tl.constexpr,
):
    req = tl.program_id(1)
    start = tl.load(CuQ + req)
    qlen = tl.load(CuQ + req + 1) - start
    begin = tl.load(Seq + req) - qlen
    slot = tl.load(Owners + req)
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    mask = (row < qlen) & (start + row < N)
    physical = tl.load(Physical + start + row, mask=mask, other=-1)
    idx = slot * RING + ((begin + row) % RING)
    tl.store(
        Out + start + row, tl.where((slot >= 0) & (physical >= 0), idx, -1), mask=mask
    )
    # One program stamps each touched logical page; pages form a shorter
    # interval than the input-token grid. The first program also covers a
    # boundary crossing by a query of less than 32 tokens.
    for half in tl.static_range(2):
        page = begin // 128 + tl.program_id(0) * 2 + half
        if slot >= 0 and qlen > 0 and page * 128 < begin + qlen:
            token = start + tl.maximum(page * 128 - begin, 0)
            if tl.load(Physical + token) >= 0:
                physical_page = tl.load(
                    Table + req * stride_table + page * stride_table_page
                )
                tag = Tags + (slot * (RING // 128) + page % (RING // 128)) * 3
                tl.store(tag, tl.load(Cookies + req))
                tl.store(tag + 1, page)
                tl.store(tag + 2, physical_page)


def kvarn_staging_slots(
    physical, seq, cuq, owners, max_query_len, ring_pages, block_table, cookies, tags
):
    result = torch.full_like(physical, -1)
    _kvarn_staging_slots[(triton.cdiv(max_query_len, 32), seq.shape[0])](
        result,
        physical,
        seq,
        cuq,
        owners,
        block_table,
        cookies,
        tags,
        physical.numel(),
        block_table.stride(0),
        block_table.stride(1),
        RING=ring_pages * 128,
    )
    return result


@triton.jit
def _kvarn_key(record, token, d):
    # K rows are channels and pairs of token nibbles are adjacent.
    b = tl.load(record + d[:, None] * 64 + token[None, :] // 2)
    q = ((b >> ((token[None, :] & 1) * 4)) & 15).to(tl.float32)
    scales = record.to(tl.pointer_type(tl.float16))
    s_col = tl.load(scales + 8192 // 2 + d).to(tl.float32)
    zero = tl.load(scales + 8448 // 2 + d).to(tl.float32)
    s_row = tl.load(scales + 8704 // 2 + token).to(tl.float32)
    return (q * s_col[:, None] + zero[:, None]) * s_row[None, :]


@triton.jit
def _kvarn_value(record, token, d, V_BITS: tl.constexpr = 4):
    # Each V row is a token, with consecutive channels packed low bits first.
    if V_BITS == 2:
        b = tl.load(record + 8960 + token[:, None] * 32 + d[None, :] // 4)
        q = ((b >> ((d[None, :] & 3) * 2)) & 3).to(tl.float32)
    else:
        b = tl.load(record + 8960 + token[:, None] * 64 + d[None, :] // 2)
        q = ((b >> ((d[None, :] & 1) * 4)) & 15).to(tl.float32)
    scales = record.to(tl.pointer_type(tl.float16))
    meta: tl.constexpr = (8960 + 128 * 128 * V_BITS // 8) // 2
    s_col = tl.load(scales + meta + d).to(tl.float32)
    s_row = tl.load(scales + meta + 128 + token).to(tl.float32)
    zero = tl.load(scales + meta + 256 + token).to(tl.float32)
    return (q * s_row[:, None] + zero[:, None]) * s_col[None, :]


@triton.jit
def _rehydrate_partial(
    Staging,
    Packed,
    Table,
    Seq,
    CuQ,
    Owners,
    Cookies,
    Tags,
    H,
    IsPrefill,
    Preserve,
    V_BITS: tl.constexpr,
    KEEP_SEALED: tl.constexpr,
    stride_page,
    stride_head,
    stride_table,
    stride_table_page,
    RING: tl.constexpr,
    N: tl.constexpr,
):
    req = tl.program_id(0)
    owner = tl.load(Owners + req)
    qlen = tl.load(CuQ + req + 1) - tl.load(CuQ + req)
    past = tl.load(Seq + req) - qlen
    if owner < 0 or qlen <= 0 or past % 128 == 0:
        return
    page = past // 128
    physical = tl.load(Table + req * stride_table + page * stride_table_page)
    if physical <= 0:
        return
    ring = owner * RING + page % RING
    tag = Tags + ring * 3
    if (
        tl.load(tag) == tl.load(Cookies + req)
        and tl.load(tag + 1) == page
        and tl.load(tag + 2) == physical
    ):
        return
    # A cold or evicted partial prefix comes from a sealed planner-owned page.
    # GPU/host APC can return one less token to recompute the final logits.
    head = tl.program_id(1) % 8
    # Native whole-page prefix hits can replay the final matched token to
    # produce logits. Keep those canonical sealed bytes across repeated hits.
    # A one-real-token prompt replay can include seven draft placeholders
    # in its query length. They belong to the next page.
    if (  # noqa: SIM102 (Triton specialization)
        KEEP_SEALED
        and tl.program_id(1) == 0
        and tl.program_id(2) == 0
        and past % 128 == 127
    ):
        if tl.load(IsPrefill + req):
            tl.store(Preserve + req, page)
    token = tl.program_id(2) * N + tl.arange(0, N)
    d = tl.arange(0, 128)
    record = Packed + physical.to(tl.int64) * stride_page + head * stride_head
    h = tl.load(H + d[:, None] * 128 + d[None, :])
    is_value = tl.program_id(1) >= 8
    if is_value:
        tile = _kvarn_value(record, token, d, V_BITS=V_BITS)
    else:
        tile = tl.trans(_kvarn_key(record, token, d))
    values = tl.dot(tile.to(h.dtype), h)
    dst = (
        Staging
        + (((ring.to(tl.int64) * 128 + token[:, None]) * 8 + head) * 256)
        + d[None, :]
    )
    mask = token[:, None] < past % 128
    tl.store(dst + tl.where(is_value, 128, 0), values, mask=mask)


def kvarn_rehydrate(
    staging,
    packed,
    table,
    seq,
    cuq,
    owners,
    cookies,
    tags,
    hadamard,
    is_prefilling,
    *,
    may_seal=True,
):
    assert staging.is_contiguous() and tags.is_contiguous()
    preserve = torch.full_like(seq, -1) if may_seal else None
    _rehydrate_partial[(seq.shape[0], 16, 8)](
        staging,
        packed,
        table,
        seq,
        cuq,
        owners,
        cookies,
        tags,
        hadamard,
        is_prefilling,
        preserve if may_seal else seq,
        packed_value_bits(packed),
        may_seal,
        packed.stride(0),
        packed.stride(1),
        table.stride(0),
        table.stride(1),
        RING=staging.shape[1],
        N=16,
        grf_mode="256",
    )
    return preserve


@triton.jit
def _kvarn_scan_phases(
    q,
    K,
    V,
    Packed,
    Hadamard,
    table,
    owner,
    kv_head,
    rel_row,
    row_valid,
    pos,
    pos_lo,
    seqlen,
    past,
    n_lo,
    num_iters,
    split,
    num_splits,
    scale,
    stride_kv_blk,
    stride_kv_slot,
    stride_kv_h,
    stride_pack_page,
    stride_pack_head,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    RING: tl.constexpr,
    SINGLE_REQUEST_VERIFY: tl.constexpr,
    V_BITS: tl.constexpr,
):
    """Process a split's sealed pages, unrotate its output, then extend it."""
    d = tl.arange(0, D)
    tile = tl.arange(0, N)
    start_n = n_lo + split
    sealed_n = past // 128 * (128 // N)
    packed_iters = tl.minimum(
        num_iters, tl.maximum(sealed_n - start_n + num_splits - 1, 0) // num_splits
    )
    acc = tl.zeros((M, D), tl.float32)
    m_i = tl.full((M,), float("-inf"), tl.float32)
    l_i = tl.zeros((M,), tl.float32)
    for phase in tl.static_range(2):
        if phase == 0:
            begin = 0
            end = packed_iters
            query = q
            if packed_iters > 0:
                h = tl.load(Hadamard + d[:, None] * D + d[None, :])
                query = tl.dot(q, h).to(q.dtype)
        else:
            begin = packed_iters
            end = num_iters
            query = q
        for i in range(begin, end):
            n = start_n + i * num_splits
            tokens = n * N + tile
            page = (n * N) // 128
            if phase == 0:
                physical = tl.load(table + page)
                record = (
                    Packed
                    + physical.to(tl.int64) * stride_pack_page
                    + kv_head * stride_pack_head
                )
                k = _kvarn_key(record, tokens % 128, d).to(q.dtype)
            else:
                offset = (owner * RING + page % RING).to(
                    tl.int64
                ) * stride_kv_blk + kv_head * stride_kv_h
                offset += (tokens % 128) * stride_kv_slot
                k = tl.load(
                    K + offset[None, :] + d[:, None],
                    mask=tokens[None, :] < seqlen,
                    other=0.0,
                ).to(q.dtype)
            scores = tl.dot(query, k) * scale
            # Every sealed key precedes every query. Only the last E keys
            # before the earliest query can carry learned relative bias.
            if phase == 1 or n * N + N > pos_lo - E + 1:
                dist = pos[:, None] - tokens[None, :]
                valid = (dist >= 0) & (tokens[None, :] < seqlen)
                bias = tl.load(
                    rel_row[:, None] + tokens[None, :],
                    mask=valid & (dist < E) & row_valid[:, None],
                    other=0.0,
                )
                scores += bias.to(tl.float32) * 1.4426950408889634
                if phase == 1:
                    scores = tl.where(valid, scores, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(scores, 1))
            safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            a = tl.exp2(m_i - safe)
            p = tl.exp2(scores - safe[:, None])
            l_i = l_i * a + tl.sum(p, 1)
            if phase == 0:
                value = _kvarn_value(record, tokens % 128, d, V_BITS).to(q.dtype)
            else:
                value = tl.load(
                    V + offset[:, None] + d[None, :],
                    mask=tokens[:, None] < seqlen,
                    other=0.0,
                ).to(q.dtype)
            acc = acc * a[:, None] + tl.dot(p.to(value.dtype), value)
            m_i = m_new
        if phase == 0 and packed_iters > 0:
            h = tl.load(
                Hadamard + d[:, None] * D + d[None, :],
                volatile=not SINGLE_REQUEST_VERIFY,
            )
            acc = tl.dot(acc.to(q.dtype), h)
    return acc, m_i, l_i


@triton.jit
def _one_tile_partial(
    q,
    K,
    V,
    Packed,
    Hadamard,
    table,
    rel_row,
    row_valid,
    pos,
    past,
    seqlen_k,
    owner,
    kv_head,
    split,
    qk_scale,
    stride_pack_page,
    stride_pack_head,
    stride_kv_blk,
    stride_kv_h,
    stride_kv_slot,
    token,
    head,
    num_tokens,
    Lse,
    Out,
    D: tl.constexpr,
    E: tl.constexpr,
    H: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    RING_PAGES: tl.constexpr,
    DENSE: tl.constexpr,
    V_BITS: tl.constexpr,
):
    # With one contiguous key tile in this split, the unphased recurrence is
    # a single softmax and dot. A context no longer than a page is all dense.
    LOG2E: tl.constexpr = 1.4426950408889634
    offs_d = tl.arange(0, D)
    page = split * BLOCK_N // PAGE
    keys = split * BLOCK_N + tl.arange(0, BLOCK_N)

    packed_tile = not DENSE and page < past // PAGE
    record = Packed
    stage = tl.full((BLOCK_N,), 0, tl.int64)
    if packed_tile:
        physical = tl.load(table + page)
        record = (
            Packed
            + physical.to(tl.int64) * stride_pack_page
            + kv_head * stride_pack_head
        )
        h = tl.load(Hadamard + offs_d[:, None] * D + offs_d[None, :])
        query = tl.dot(q, h).to(q.dtype)
        k = _kvarn_key(record, keys % PAGE, offs_d).to(q.dtype)
    else:
        stage = (owner * RING_PAGES + page % RING_PAGES).to(
            tl.int64
        ) * stride_kv_blk + kv_head * stride_kv_h
        stage += (keys % PAGE) * stride_kv_slot
        query = q
        k = tl.load(
            K + stage[None, :] + offs_d[:, None],
            mask=keys[None, :] < seqlen_k,
            other=0.0,
        ).to(q.dtype)
    score = tl.dot(query, k) * qk_scale
    dist = pos[:, None] - keys[None, :]
    visible = (dist >= 0) & (keys[None, :] < seqlen_k)
    bias = tl.load(
        rel_row[:, None] + keys[None, :],
        mask=row_valid[:, None] & visible & (dist < E),
        other=0.0,
    )
    score = tl.where(visible, score + bias.to(tl.float32) * LOG2E, -float("inf"))
    max_s = tl.max(score, 1)
    weights = tl.exp2(score - tl.where(max_s == -float("inf"), 0.0, max_s)[:, None])
    weight_sum = tl.sum(weights, 1)
    if packed_tile:
        value = _kvarn_value(record, keys % PAGE, offs_d, V_BITS=V_BITS).to(q.dtype)
        acc = tl.dot(weights.to(q.dtype), value)
        h = tl.load(Hadamard + offs_d[:, None] * D + offs_d[None, :], volatile=True)
        acc = tl.dot(acc.to(q.dtype), h)
    else:
        value = tl.load(
            V + stage[:, None] + offs_d[None, :],
            mask=keys[:, None] < seqlen_k,
            other=0.0,
        ).to(q.dtype)
        acc = tl.dot(weights.to(q.dtype), value)
    den = tl.where(weight_sum == 0.0, 1.0, weight_sum)
    lse = tl.where(weight_sum == 0.0, -float("inf"), max_s + tl.log2(den))
    part = (split * num_tokens + token) * H + head
    tl.store(Lse + part, lse, mask=row_valid)
    tl.store(
        Out + part[:, None] * D + offs_d[None, :],
        acc / den[:, None],
        mask=row_valid[:, None],
    )


@triton.jit
def _rel_attention_kernel(
    Q,
    K,
    V,
    Packed,
    Hadamard,
    ReqSlots,
    Rel,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    Out,
    Lse,
    Gate,
    Sink,
    softmax_scale,
    num_tokens,
    num_splits,
    stride_q_t,
    stride_q_h,
    stride_kv_blk,
    stride_kv_slot,
    stride_kv_h,
    stride_pack_page,
    stride_pack_head,
    stride_rel_t,
    stride_bt,
    stride_out_t,
    stride_out_h,
    stride_lse_h,
    stride_lse_t,
    stride_gate,
    stride_sink,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    DRAFT: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PACKED_KV: tl.constexpr,
    RING_PAGES: tl.constexpr,
    HAS_REQ_SLOTS: tl.constexpr,
    PHASED_KVARN: tl.constexpr,
    PHASE_THRESHOLD: tl.constexpr,
    ONE_TILE: tl.constexpr,
    SINGLE_REQUEST_VERIFY: tl.constexpr,
    V_BITS: tl.constexpr,
):
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1) // num_splits
    split = tl.program_id(1) % num_splits
    req = tl.program_id(2)
    if PACKED_KV and HAS_REQ_SLOTS:  # noqa: SIM108 (Triton specialization)
        owner = tl.load(ReqSlots + req)
    else:
        owner = 0
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return
    seqlen_k = tl.load(SeqLens + req)
    if PACKED_KV and HAS_REQ_SLOTS:
        # Full graph capture can have query rows but no admitted request.
        # Emit neutral outputs and LSE for every split of these padded rows.
        seqlen_k = tl.where(owner < 0, 0, seqlen_k)
    if PHASE_THRESHOLD > 0:  # noqa: SIM102 (Triton specialization)
        if (seqlen_k >= PHASE_THRESHOLD) != PHASED_KVARN:
            return
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(tl.int64)
    if DRAFT:
        pos = tl.zeros([BLOCK_M], tl.int32) + seqlen_k - 1
        pos_lo = seqlen_k - 1
        pos_hi = seqlen_k - 1
    else:
        pos = past + tok
        pos_lo = past + first_tok
        pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1
    # Visible key blocks of the tile, split `split` taking every
    # `num_splits`-th of them.
    n_lo = 0
    if WINDOW > 0:
        n_lo = tl.maximum(pos_lo - (WINDOW - 1), 0) // BLOCK_N
    n_hi = tl.minimum(pos_hi + 1, seqlen_k)
    n_hi = (n_hi + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - n_lo - split + num_splits - 1, 0) // num_splits

    if (
        PACKED_KV
        and (SINGLE_REQUEST_VERIFY or not PHASED_KVARN)
        and MODE == 2
        and num_iters == 0
    ):
        # A reused output partial is never read when its LSE is -inf.
        part = (split * num_tokens + token) * H + head
        tl.store(Lse + part, float("-inf"), mask=row_valid)
        return
    offs_d = tl.arange(0, D)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    if PACKED_KV and not PHASED_KVARN:
        rotation = tl.load(Hadamard + offs_d[:, None] * D + offs_d[None, :])
        q_rot = tl.dot(q, rotation).to(q.dtype)
        acc_rot = tl.full([BLOCK_M, D], 0.0, tl.float32)
    if not DRAFT:
        tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
        rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
        rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    if ONE_TILE:
        _one_tile_partial(
            q,
            K,
            V,
            Packed,
            Hadamard,
            BlockTable + req.to(tl.int64) * stride_bt,
            rel_row,
            row_valid,
            pos,
            past,
            seqlen_k,
            owner,
            kv_head,
            split,
            qk_scale,
            stride_pack_page,
            stride_pack_head,
            stride_kv_blk,
            stride_kv_h,
            stride_kv_slot,
            token,
            head,
            num_tokens,
            Lse,
            Out,
            D,
            E,
            H,
            PAGE,
            BLOCK_N,
            RING_PAGES,
            PHASE_THRESHOLD <= PAGE + 1,
            V_BITS,
        )
        return
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt
    kv_off = kv_head * stride_kv_h
    if PHASED_KVARN:
        acc, m_i, l_i = _kvarn_scan_phases(
            q,
            K,
            V,
            Packed,
            Hadamard,
            block_table,
            owner,
            kv_head,
            rel_row,
            row_valid,
            pos,
            pos_lo,
            seqlen_k,
            past,
            n_lo,
            num_iters,
            split,
            num_splits,
            qk_scale,
            stride_kv_blk,
            stride_kv_slot,
            stride_kv_h,
            stride_pack_page,
            stride_pack_head,
            BLOCK_M,
            BLOCK_N,
            D,
            E,
            RING_PAGES,
            SINGLE_REQUEST_VERIFY,
            V_BITS,
        )
    else:
        for i in range(num_iters):
            n = n_lo + split + i * num_splits
            keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
            key_valid = keys < seqlen_k
            if PACKED_KV:
                # BLOCK_N divides PAGE. All keys from a request's first touched
                # (possibly partial) page through its current batch are dense.
                logical_page = n * BLOCK_N // PAGE
                use_packed = logical_page < past // PAGE
                page = (
                    tl.full([BLOCK_N], 0, tl.int32)
                    + owner * RING_PAGES
                    + logical_page % RING_PAGES
                )
                physical = tl.load(block_table + logical_page)
                record = (
                    Packed
                    + physical.to(tl.int64) * stride_pack_page
                    + kv_head * stride_pack_head
                )
            else:
                page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
            kv_ptrs = (
                page.to(tl.int64) * stride_kv_blk
                + (keys % PAGE) * stride_kv_slot
                + kv_off
            )
            if PACKED_KV:
                if use_packed:
                    k = _kvarn_key(record, keys % PAGE, offs_d).to(q.dtype)
                    s = tl.dot(q_rot, k) * qk_scale
                else:
                    k = tl.load(
                        K + kv_ptrs[None, :] + offs_d[:, None],
                        mask=key_valid[None, :],
                        other=0.0,
                    ).to(q.dtype)
                    s = tl.dot(q, k) * qk_scale
            else:
                k = tl.load(
                    K + kv_ptrs[None, :] + offs_d[:, None],
                    mask=key_valid[None, :],
                    other=0.0,
                ).to(q.dtype)
                s = tl.dot(q, k) * qk_scale
            dist = pos[:, None] - keys[None, :]
            visible = (dist >= 0) & key_valid[None, :]
            if WINDOW > 0:
                visible &= dist < WINDOW
            if not DRAFT:
                in_extent = visible & (dist < E) & row_valid[:, None]
                bias = tl.load(
                    rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0
                )
                s += bias.to(tl.float32) * LOG2E
            s = tl.where(visible, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_safe)
            p = tl.exp2(s - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            if PACKED_KV:
                acc = acc * alpha[:, None]
                acc_rot = acc_rot * alpha[:, None]
                if use_packed:
                    v = _kvarn_value(record, keys % PAGE, offs_d, V_BITS=V_BITS).to(
                        q.dtype
                    )
                    acc_rot += tl.dot(p.to(v.dtype), v)
                else:
                    v = tl.load(
                        V + kv_ptrs[:, None] + offs_d[None, :],
                        mask=key_valid[:, None],
                        other=0.0,
                    ).to(q.dtype)
                    acc += tl.dot(p.to(v.dtype), v)
            else:
                v = tl.load(
                    V + kv_ptrs[:, None] + offs_d[None, :],
                    mask=key_valid[:, None],
                    other=0.0,
                ).to(q.dtype)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

    empty = l_i == 0.0
    if PACKED_KV and not PHASED_KVARN:
        # The projection is only needed before and after the scan. Reloading
        # it here prevents IGC from keeping the full 128-by-128 tile live
        # across every loop iteration, including long compact fallback rows.
        tail_h = tl.load(
            Hadamard + offs_d[:, None] * D + offs_d[None, :], volatile=True
        )
        acc += tl.dot(acc_rot.to(q.dtype), tail_h)
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    if MODE == 0:
        tl.store(
            Out
            + token[:, None] * stride_out_t
            + head[:, None] * stride_out_h
            + offs_d[None, :],
            o,
            mask=row_valid[:, None],
        )
        tl.store(
            Lse + head * stride_lse_h + token * stride_lse_t,
            lse2 * 0.6931471805599453,
            mask=row_valid,
        )
    elif MODE == 1:
        cols = head[:, None] * D + offs_d[None, :]
        if not DRAFT:
            gate = tl.load(
                Gate + token[:, None] * stride_gate + cols,
                mask=row_valid[:, None],
                other=0.0,
            )
            sink = tl.load(Sink + token * stride_sink + head, mask=row_valid, other=0.0)
            o = o * _sigmoid(gate.to(tl.float32))
            o = o * _sigmoid(lse2 * 0.6931471805599453 - sink.to(tl.float32))[:, None]
        tl.store(
            Out + token[:, None] * stride_out_t + cols,
            o.to(Out.dtype.element_ty),
            mask=row_valid[:, None],
        )
    else:
        part = (split * num_tokens + token) * H + head
        tl.store(Lse + part, lse2, mask=row_valid)
        tl.store(Out + part[:, None] * D + offs_d[None, :], o, mask=row_valid[:, None])


def _block_m(max_query_len: int, group: int) -> int:
    rows = max_query_len * group
    return 16 if rows <= 16 else 32 if rows <= 32 else 64 if rows <= 64 else 128


def rel_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    rel_logits: torch.Tensor | None,
    gate: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    softmax_scale: float,
    window: int,
    num_splits: int,
    mode: int,
    block_n: int | None = None,
    num_warps: int | None = None,
    packed_cache: torch.Tensor | None = None,
    hadamard: torch.Tensor | None = None,
    req_slots: torch.Tensor | None = None,
    ring_pages: int | None = None,
    phased_kvarn: bool = False,
    phase_threshold: int = 0,
    one_tile: bool = False,
    single_request_verify: bool = False,
) -> None:
    """Launch `_rel_attention_kernel` over the requests of `cu_seqlens_q`.

    `rel_logits` (sheared, `(T + 128, H, extent + 256)`) is None for the
    DSpark draft: plain block attention with all queries of a request at
    its last position. `window` (keys up to a query's position, inclusive) is
    0 for full layers. `mode` selects the output: `MODE_OUT_LSE` writes the
    fp32 `out` `(T, H, D)` and natural-log `lse` `(H, T)`; `MODE_GATED`
    the bf16 `(T, H * D)` `out` (gated by `gate` and `sinks` unless
    drafting; a single split); `MODE_PARTIAL` the fp32 `out`
    `(S, T, H, D)` and log2 `lse` `(S, T, H)` partials.
    """
    num_tokens, num_heads, head_dim = q.shape
    page, num_kv_heads = key_cache.shape[1:3]
    if packed_cache is not None:
        assert hadamard is not None and hadamard.shape == (128, 128)
        assert packed_cache.dtype == torch.uint8 and packed_cache.stride(-1) == 1
        assert page == 128
        assert block_n is not None and 128 % block_n == 0
    group = num_heads // num_kv_heads
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1
    assert q.stride(2) == 1
    assert mode != MODE_GATED or num_splits == 1
    draft = rel_logits is None
    extent = 0
    if rel_logits is not None:
        extent = rel_logits.shape[2] - 256
        assert rel_logits.stride(1) == rel_logits.shape[2]
        assert rel_logits.stride(2) == 1
    if mode == MODE_GATED and not draft:
        assert gate is not None and sinks is not None
        assert gate.stride(1) == sinks.stride(1) == 1
    # Unused pointers keep the launches typed alike.
    rel = q if rel_logits is None else rel_logits
    gate = q if gate is None else gate
    sinks = q if sinks is None else sinks
    if lse is None:
        lse = out
    block_m = _block_m(max_query_len, group)
    if packed_cache is not None and not phased_kvarn:
        block_m = min(block_m, 32 if one_tile else 16)
    elif phased_kvarn:
        block_m = min(block_m, 32)
    tokens_per_tile = block_m // group
    num_reqs = cache_seqlens.shape[0]
    grid = (
        triton.cdiv(max_query_len, tokens_per_tile),
        num_kv_heads * num_splits,
        num_reqs,
    )
    if mode == MODE_OUT_LSE:
        out_strides = (out.stride(0), out.stride(1), lse.stride(0), lse.stride(1))
    elif mode == MODE_GATED:
        assert out.is_contiguous()
        out_strides = (out.stride(0), 0, 0, 0)
    else:
        assert out.is_contiguous() and lse.is_contiguous()
        out_strides = (0, 0, 0, 0)
    _rel_attention_kernel[grid](
        q,
        key_cache,
        value_cache,
        q if packed_cache is None else packed_cache,
        q if hadamard is None else hadamard,
        q if req_slots is None else req_slots,
        rel,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        out,
        lse,
        gate,
        sinks,
        softmax_scale,
        num_tokens,
        num_splits,
        q.stride(0),
        q.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        0 if packed_cache is None else packed_cache.stride(0),
        0 if packed_cache is None else packed_cache.stride(1),
        rel.stride(0),
        block_table.stride(0),
        *out_strides,
        gate.stride(0),
        sinks.stride(0),
        H=num_heads,
        G=group,
        D=head_dim,
        E=extent,
        PAGE=page,
        WINDOW=window,
        DRAFT=draft,
        MODE=mode,
        BLOCK_M=block_m,
        BLOCK_N=block_n if block_n is not None else (128 if block_m <= 32 else 64),
        PACKED_KV=packed_cache is not None,
        V_BITS=packed_value_bits(packed_cache) if packed_cache is not None else 4,
        RING_PAGES=(ring_pages or key_cache.shape[0])
        if packed_cache is not None
        else 1,
        HAS_REQ_SLOTS=req_slots is not None,
        PHASED_KVARN=phased_kvarn,
        PHASE_THRESHOLD=phase_threshold,
        ONE_TILE=one_tile,
        SINGLE_REQUEST_VERIFY=single_request_verify,
        num_warps=num_warps if num_warps is not None else (8 if block_m >= 128 else 4),
        num_stages=2,
        **({"grf_mode": "256"} if packed_cache is not None else {}),
    )
