# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt checkpoint loading with the native Xe2 routed-expert backend."""

import torch

from vllm.model_executor.layers.fused_moe.config import nvfp4_w4a16_moe_quant_config
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE
from vllm.models.inkling2.xpu.ops.moe_cutlass import cutlass_experts, swiglu_table


class ModelOptQwen4Xe2Experts(ModelOptNvFp4FusedMoE):
    supports_pre_processed_weights = False
    accepts_quantized_input = False

    def __init__(self, quant_config, moe_config):
        FusedMoEMethodBase.__init__(self, moe_config)
        self.quant_config = quant_config
        self.use_global_sf = False
        self.csf_scales = False
        self.uses_input_scales = False

    def process_weights_after_loading(self, layer):
        scales = layer.w13_weight_scale_2.data
        if not torch.equal(scales[:, 0], scales[:, 1]):
            raise ValueError(
                "Xe2 fused gate/up requires identical global weight scales"
            )
        layer.w13_weight_scale_2.data = scales[:, 0].contiguous()
        for name in ("w13_weight", "w13_weight_scale"):
            param = getattr(layer, name)
            # ModelOpt loads [gate rows, up rows]. The DPAS epilogue takes
            # adjacent (gate, up) rows for each intermediate channel.
            w = param.data
            param.data = (
                w.unflatten(1, (2, -1)).transpose(1, 2).contiguous().flatten(1, 2)
            )
        self.table = swiglu_table(layer.w2_weight.device, 0.0, 0.0)

    def get_fused_moe_quant_config(self, layer):
        return nvfp4_w4a16_moe_quant_config(
            layer.w13_weight_scale_2,
            layer.w2_weight_scale_2,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
        )

    def apply(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ):
        return cutlass_experts(
            x,
            topk_ids,
            topk_weights,
            None,
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w13_weight_scale_2,
            layer.w2_weight,
            layer.w2_weight_scale,
            layer.w2_weight_scale_2,
            True,
            layer.num_experts,
            0.0,
            0.0,
            table=self.table,
        )
