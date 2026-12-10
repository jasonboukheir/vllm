# SPDX-License-Identifier: Apache-2.0
"""Run the compact reader on each actual prefill in a reordered eager batch."""

from types import SimpleNamespace

from .attention import plan_decode_attention, rel_decode_attention
from .kvarn_prefill import MAX_PACKED_DECODE_TOKENS, packed_flash_prefill


def packed_mixed_attention(
    md,
    stage,
    packed,
    q,
    rel,
    gate,
    sinks,
    output,
    scale,
    extent,
    hadamard,
    max_decode_len,
    splits,
    *,
    eager,
):
    if not eager or not md.num_prefill_reqs:
        return False
    num_decodes = md.num_decode_reqs
    decode_tokens = md.num_decode_tokens
    total = md.num_actual_tokens
    if (
        num_decodes
        and (splits < 1 or not 1 <= max_decode_len <= 8)
        or not num_decodes <= decode_tokens <= 8 * num_decodes
        or total > q.shape[0]
        or total - decode_tokens != md.num_prefill_tokens
    ):
        return False
    rows = getattr(md, "kvarn_prefill_rows", None)
    if rows is None:
        # Single-row metadata constructed by callers predating the row descriptors.
        if (
            md.num_prefill_reqs != 1
            or md.single_prefill_seq_len is None
            or len(md.seq_lens) != num_decodes + 1
        ):
            return False
        rows = [(num_decodes, decode_tokens, total, md.single_prefill_seq_len)]
    expected = decode_tokens
    for row, begin, end, seq in rows:
        if (
            row >= len(md.seq_lens)
            or begin != expected
            or not begin < end <= total
            or seq < end - begin
            or seq > md.block_table.shape[1] * 128
        ):
            return False
        expected = end
    if not rows or expected != total:
        return False

    def decode_rows(first, stop, begin, end, query_len, num_splits):
        k, v = stage.flatten(0, 1).split(128, dim=-1)
        starts = md.query_start_loc[first : stop + 1]
        if begin:
            starts = starts - begin
        rel_decode_attention(
            q[begin:end],
            k,
            v,
            rel[begin:],
            gate[begin:end],
            sinks[begin:end],
            output[begin:end],
            block_table=md.block_table[first:stop],
            cache_seqlens=md.seq_lens[first:stop],
            cu_seqlens_q=starts,
            max_query_len=query_len,
            num_actual_tokens=end - begin,
            softmax_scale=scale,
            is_local=False,
            num_splits=num_splits,
            packed_cache=packed,
            hadamard=hadamard,
            req_slots=md.kvarn_req_slots[first:stop],
            ring_pages=stage.shape[1],
        )

    for row, begin, end, seq in rows:
        nt = end - begin
        if nt <= MAX_PACKED_DECODE_TOKENS:
            row_splits = plan_decode_attention(
                False, 1, nt, q.shape[1], stage.shape[-2], extent
            )
            decode_rows(row, row + 1, begin, end, nt, row_splits)
            continue
        single = SimpleNamespace(
            num_actual_tokens=nt,
            max_query_len=nt,
            single_prefill_seq_len=seq,
            seq_lens=md.seq_lens[row : row + 1],
            block_table=md.block_table,
            kvarn_req_slots=md.kvarn_req_slots,
            kvarn_row=row,
            query_start_loc=md.query_start_loc[row : row + 2] - begin,
        )
        if not packed_flash_prefill(
            single,
            stage,
            packed,
            q[begin:end],
            rel[begin:],
            gate[begin:end],
            sinks[begin:end],
            output[begin:end],
            scale,
            extent,
        ):
            return False

    if num_decodes:
        decode_rows(0, num_decodes, 0, decode_tokens, max_decode_len, splits)
    if output.shape[0] > total:
        output[total:].zero_()
    return True
