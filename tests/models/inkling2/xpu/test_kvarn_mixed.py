# SPDX-License-Identifier: Apache-2.0
"""Check the eager mixed dispatch against original-frame attention per request."""

import os
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import SkipTest
from unittest.mock import patch

import torch


def _scores(q, k, rel, positions, key_positions, past):
    length = len(q)
    scores = (
        torch.einsum("thd,khd->thk", q.float(), k.float().repeat_interleave(3, dim=1))
        * 128**-0.5
    )
    distance = positions[:, None] - key_positions
    tile_ends = ((torch.arange(length) // 128 + 1) * 128).clamp_max(length)
    bases = (tile_ends + past + 127) // 128 * 128 - 1280
    indices = (key_positions[None, :] - bases[:, None]).clamp(0, 1279)
    bias = rel[:length].float().gather(2, indices[:, None, :].expand(-1, 24, -1))
    scores += bias.masked_fill((distance >= 1024)[:, None, :], 0)
    return scores.masked_fill((distance < 0)[:, None, :], -torch.inf)


def _cpu_relative_window(q, key, value, output, lse, rel, **kwargs):
    # Intel's 2-D block descriptor instruction requires the GPU. This CPU
    # replacement reads the actual gathered window, physical table and offsets.
    seq = int(kwargs["cache_seqlens"][0])
    nt = len(q)
    assert kwargs["cu_seqlens_q"].tolist() == [0, nt]
    ix = torch.arange(kwargs["k_lo_tok"], min(seq, kwargs["k_hi_tok"]))
    physical = kwargs["block_table"][0, ix // 128].long()
    scores = _scores(
        q, key[physical, ix % 128], rel, seq - nt + torch.arange(nt), ix, seq - nt
    )
    result = torch.einsum(
        "thk,khd->thd",
        scores.softmax(-1),
        value[physical, ix % 128].float().repeat_interleave(3, dim=1),
    )
    output.copy_(result)
    lse.copy_(scores.logsumexp(-1).T)


def _cpu_flash_window(q, k, v, scale):
    scores = q.float() @ k.float().transpose(-1, -2) * scale
    return (scores.softmax(-1) @ v.float()), scores.logsumexp(-1)


def check_case(lens, past, owners, seed, ndec=None, padding=0, v_bits=4):
    from vllm.models.inkling2.xpu.ops import kvarn_mixed

    interp = os.getenv("TRITON_INTERPRET") == "1"
    if not interp and not torch.xpu.is_available():
        raise SkipTest("Requires XPU or Triton's interpreter")
    dev, dtype = ("cpu", torch.float16) if interp else ("xpu", torch.bfloat16)
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=rng).to(dtype)

    def i32(data):
        return torch.as_tensor(data, dtype=torch.int32, device=dev)

    seq = [p + n for p, n in zip(past, lens)]
    blocks = (max(seq) + 127) // 128
    n_phys = blocks + 4
    table = torch.stack(
        [torch.randperm(n_phys - 1, generator=rng)[:blocks] + 1 for _ in lens]
    )
    h = torch.ones(1, 1)
    for _ in range(7):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    h /= 128**0.5
    kc, vc = (
        torch.randint(0, 16, (n_phys, 8, 128, 128), generator=rng, dtype=torch.uint8)
        for _ in range(2)
    )
    size = 13824 if v_bits == 2 else 17920
    meta = size - 768
    vc %= 1 << v_bits
    rec = torch.zeros(n_phys, 8, 1, size + 32, dtype=torch.uint8)
    for codes, off, bits in ((kc, 0, 4), (vc, 8960, v_bits)):
        lanes = 8 // bits
        payload = sum(codes[..., lane::lanes] << (bits * lane) for lane in range(lanes))
        rec[:, :, 0, off : off + 128 * 128 // lanes] = payload.flatten(2)
    for off, val in (
        (8192, 0.125),
        (8448, -0.875),
        (8704, 1),
        (meta, 1),
        (meta + 256, 0.125),
        (meta + 512, -0.875),
    ):
        rec[..., off : off + 256].view(torch.float16).fill_(val)
    # Row-wise unrotation in PyTorch provides an independent compact-page oracle.
    keys = ((kc.float() * 0.125 - 0.875).transpose(-1, -2) @ h).transpose(1, 2)
    vals = ((vc.float() * 0.125 - 0.875) @ h).transpose(1, 2)
    hist = rand(4, 4, 128, 8, 256)
    nt = sum(lens)
    q = rand(nt + padding, 24, 128)
    gate = rand(nt + padding, 24 * 128)
    sinks = rand(nt + padding, 24) + 5
    rel = rand(nt + padding + 128, 24, 1280) * 0.25
    starts = [0]
    outputs = []
    for row, (n, p, owner) in enumerate(zip(lens, past, owners)):
        off = starts[-1]
        starts.append(off + n)
        pages = p // 128
        count = n + p % 128
        tail = hist[owner, (torch.arange((count + 127) // 128) + pages) % 4].flatten(
            0, 1
        )[:count]
        k = torch.cat((keys[table[row, :pages]].flatten(0, 1), tail[..., :128]))
        v = torch.cat((vals[table[row, :pages]].flatten(0, 1), tail[..., 128:]))
        scores = _scores(
            q[off : off + n], k, rel[off:], p + torch.arange(n), torch.arange(p + n), p
        )
        attn = torch.einsum(
            "thk,khd->thd", scores.softmax(-1), v.repeat_interleave(3, dim=1)
        )
        attn *= (scores.logsumexp(-1) - sinks[off : off + n].float()).sigmoid()[
            ..., None
        ]
        outputs.append(attn.flatten(1) * gate[off : off + n].float().sigmoid())
    expected = torch.cat(outputs)
    packed = rec.to(dev)[..., :size]
    stage = hist.to(dev)
    before = (packed.clone(), stage.clone())
    if ndec is None:
        ndec = len(lens) - 1
    md = SimpleNamespace(
        num_actual_tokens=nt,
        num_prefill_reqs=len(lens) - ndec,
        num_decode_reqs=ndec,
        num_prefill_tokens=nt - starts[ndec],
        num_decode_tokens=starts[ndec],
        max_query_len=max(lens),
        single_prefill_seq_len=seq[-1] if len(lens) - ndec == 1 else None,
        kvarn_prefill_rows=[
            (i, starts[i], starts[i + 1], seq[i]) for i in range(ndec, len(lens))
        ],
        block_table=i32(table),
        seq_lens=i32(seq),
        query_start_loc=i32(starts),
        kvarn_req_slots=i32(owners),
    )
    out = torch.full_like(gate, float("nan"), device=dev)
    args = (
        md,
        stage,
        packed,
        q.to(dev),
        rel.to(dev),
        gate.to(dev),
        sinks.to(dev),
        out,
        128**-0.5,
        1024,
        h.to(dev, dtype),
        max(lens[:ndec], default=0),
        3,
    )
    assert not kvarn_mixed.packed_mixed_attention(*args, eager=False)
    for field, value in (
        ("num_prefill_reqs", 0),
        ("num_decode_tokens", nt + 1),
        ("kvarn_prefill_rows", []),
        ("num_actual_tokens", nt + 8),
    ):
        old = getattr(md, field)
        setattr(md, field, value)
        assert not kvarn_mixed.packed_mixed_attention(*args, eager=True)
        setattr(md, field, old)
    assert out.isnan().all()
    with ExitStack() as stack:
        if interp:
            stack.enter_context(
                patch(
                    "vllm.models.inkling2.xpu.attention._sdpa_flash", _cpu_flash_window
                )
            )
            stack.enter_context(
                patch(
                    "vllm.models.inkling2.xpu.ops.kvarn_prefill.rel_attention",
                    _cpu_relative_window,
                )
            )
        assert kvarn_mixed.packed_mixed_attention(*args, eager=True)
    assert torch.equal(before[0], packed) and torch.equal(before[1], stage)
    assert torch.all(out[nt:] == 0)
    got = out[:nt].float().cpu()
    delta = got - expected
    eps = torch.finfo(torch.bfloat16).eps
    assert delta.norm() / expected.norm() < eps
    torch.testing.assert_close(got, expected, rtol=2 * eps, atol=eps)
    print(
        f"PASS lens={lens} past={past} owners={owners}"
        f" max_abs={delta.abs().max():.6f}, "
        f"rel_l2={delta.norm() / expected.norm():.6f}",
        flush=True,
    )


def test_mixed_pages():
    # Two verified rows and a windowed relative+flash prefill at a partial
    # boundary. Three decodes and an exactly page-aligned fresh chunk.
    check_case(
        [9, 31, 127, 133], [119, 1399, 256, 71], [2, 0, 3, 1], 99, ndec=0, padding=7
    )
    check_case([9, 1, 8, 19], [128, 255, 256, 79], [1, 0, 3, 2], 185, ndec=0, padding=6)
    check_case([8, 19, 157], [255, 0, 540], [3, 1, 0], 100, ndec=1, padding=4)
    check_case([1, 8, 137], [128, 131, 1399], [2, 0, 3], 615)
    check_case([8, 1, 3, 128], [127, 256, 1023, 128], [3, 2, 0, 1], 247)


def test_deep_replay_dispatch():
    from vllm.models.inkling2.xpu.ops.kvarn_prefill import packed_flash_prefill

    for length in (1, 8):
        md = SimpleNamespace(
            single_prefill_seq_len=245760 + length,
            num_actual_tokens=length,
            seq_lens=[245760 + length],
            max_query_len=length,
        )
        # No scratch or block materialization may run for a cached verification.
        assert not packed_flash_prefill(md, *(None,) * 9)


def test_async_prefill_upper_bound():
    from vllm.models.inkling2.xpu.attention import (
        Inkling2AttentionMetadataBuilder,
        Inkling2KVarNMetadataBuilder,
    )

    if not torch.xpu.is_available():
        raise SkipTest("Needs the pinned XPU host allocator")
    builder = object.__new__(Inkling2KVarNMetadataBuilder)
    builder.sync_lengths = False
    builder.req_slots = torch.empty(2, device="xpu", dtype=torch.int32)
    builder.req_cookies = torch.empty(2, device="xpu", dtype=torch.int64)
    builder.is_prefilling = torch.empty(2, device="xpu", dtype=torch.bool)
    common = SimpleNamespace(
        req_idx=[0, 1],
        req_generation=[2, 3],
        is_prefilling=torch.tensor([False, False]),
        seq_lens_cpu_upper_bound=torch.tensor([128, 385]),
        query_start_loc_cpu=torch.tensor([0, 8, 27]),
    )

    def build():
        metadata = SimpleNamespace(
            seq_lens=torch.tensor([125, 379], device="xpu"),
            num_decode_reqs=1,
            num_prefill_reqs=1,
            single_prefill_seq_len=385,
        )
        with patch.object(
            Inkling2AttentionMetadataBuilder, "build", return_value=metadata
        ):
            return builder.build(0, common)

    md = build()
    assert md.single_prefill_seq_len is None and md.kvarn_prefill_rows == []
    assert md.kvarn_may_seal
    common.is_prefilling[1] = True
    md = build()
    assert (
        md.kvarn_prefill_rows == [(1, 8, 27, 385)] and md.single_prefill_seq_len == 385
    )


def test_k4v2_mixed_pages():
    check_case([1, 8, 137], [128, 131, 1399], [2, 0, 3], 615, v_bits=2)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    if os.getenv("TRITON_INTERPRET") == "1":
        import triton
        import triton.language as tl
        import triton.language.extra.libdevice as tldevice

        import vllm.triton_utils as ut

        ut.triton, ut.tl, ut.tldevice = triton, tl, tldevice
    torch.set_num_threads(1)
    test_mixed_pages()
    test_k4v2_mixed_pages()
