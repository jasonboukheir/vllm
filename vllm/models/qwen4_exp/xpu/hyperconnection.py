# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 BMG Hyper-Connections with the checkpoint's BF16 weights."""

from functools import cache

import torch
import torch.nn.functional as F


@cache
def activation_table(device):
    values = torch.arange(65536, dtype=torch.int32, device=device)
    values = values.to(torch.int16).view(torch.bfloat16).float()
    return torch.cat((F.silu(values / 4).bfloat16().float(), values.sigmoid()))


@torch.library.register_fake("_xpu_C::qwen4_hc_mix")
def _hc_mix_fake(x, down, up, table, inject):
    injection = x.new_empty((x.shape[0], 260)).narrow(1, 256, 4 if inject else 0)
    return x.new_empty((x.shape[0], 2048)), injection


def prepare(module):
    # Refresh aliases after a weight reload or device move.
    module._xe_down = module._xe_up = None
    down = (
        module.input_mix_weight_down_block_inject
        if module.use_combine
        else module.input_mix_weight_down
    )
    up = module.input_mix_weight_up
    if (
        not hasattr(up, "weight")
        or not hasattr(down, "weight")
        or up.weight.device.type != "xpu"
        or not torch.ops._xpu_C.is_xe2_arch()
        or not up.weight.is_contiguous()
        or not down.weight.is_contiguous()
        or down.weight.device != up.weight.device
        or down.weight.dtype != torch.bfloat16
        or up.weight.dtype != torch.bfloat16
        or up.weight.shape != (8192, 256)
        or down.weight.shape[1] != 8192
        or down.weight.shape[0] != (272 if module.use_combine else 256)
    ):
        return
    # The Xe2 transposed block read packs each tile in registers. Decode and
    # the prefill Linear modules share the same checkpoint storage.
    module._xe_down = down.weight.detach()
    module._xe_up = up.weight.detach()
    module._xe_table = activation_table(up.weight.device)
