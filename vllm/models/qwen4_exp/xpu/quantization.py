# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-only FP8 targets for the qualified Qwen4/DFlash2 Xe2 pair."""

import os

import torch

from vllm.config import VllmConfig
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    resolve_quant_method,
)
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.online.fp8 import Fp8PtpcOnlineLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.platforms import current_platform


def use_dflash2_w8a16(config: VllmConfig) -> bool:
    if not current_platform.is_xpu() or os.getenv("QWEN4_XE2_W8A16", "0") != "1":
        return False

    spec = config.speculative_config
    if spec is None or spec.method != "dflash" or not torch.ops._xpu_C.is_xe2_arch():
        return False
    target, draft = spec.target_model_config, spec.draft_model_config
    if target is None or draft is None:
        return False
    text = target.hf_text_config
    return (
        target.architecture == "Qwen4MoeForConditionalGeneration"
        and draft.architecture in ("DFlash2DraftModel", "DFlash2Qwen3ForCausalLM")
        and (text.hidden_size, text.num_hidden_layers, text.vocab_size)
        == (2048, 40, 248320)
        and draft.hf_text_config.num_hidden_layers == 5
    )


def _xe2_channel_scale(amax: torch.Tensor) -> torch.Tensor:
    # A scalar divisor preserves the released B70 rounding at FP8 midpoints.
    return amax.float().clamp_min(1e-8) / 448.0


class Qwen4W8A16Config(OnlineQuantizationConfig):
    def __init__(
        self, pattern: str, checkpoint_config: QuantizationConfig | None = None
    ):
        super().__init__(
            QuantizationConfigArgs(
                targets={
                    pattern: {"weight": "fp8_per_channel_static", "activation": None}
                }
            )
        )
        self.checkpoint_config = checkpoint_config

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        if isinstance(layer, ParallelLMHead):
            checkpoint_method = (
                resolve_quant_method(self.checkpoint_config, layer, prefix)
                if self.checkpoint_config is not None
                else None
            )
            if layer.output_size_per_partition != 248320 or (
                checkpoint_method is not None
                and not isinstance(
                    checkpoint_method,
                    (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
                )
            ):
                return checkpoint_method
        method = super().get_quant_method(layer, prefix)
        if isinstance(method, Fp8PtpcOnlineLinearMethod):
            method.channel_scale = _xe2_channel_scale
        return method
