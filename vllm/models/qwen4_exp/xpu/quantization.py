# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-only FP8 targets for the qualified Qwen4/DFlash2 Xe2 pair."""

import os

from vllm.config import VllmConfig
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.platforms import current_platform


def use_dflash2_w8a16(config: VllmConfig) -> bool:
    if not current_platform.is_xpu() or os.getenv("QWEN4_XE2_W8A16", "0") != "1":
        return False
    import torch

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


def w8a16_target(pattern: str) -> OnlineQuantizationConfig:
    return OnlineQuantizationConfig(
        QuantizationConfigArgs(
            targets={pattern: {"weight": "fp8_per_channel_static", "activation": None}}
        )
    )
