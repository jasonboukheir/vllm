# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2: platform-specific implementations live under `nvidia/` and `xpu/`; configs,
processing, quantization metadata and the DSpark speculator are shared."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .nvidia.dspark import Inkling2DSparkModel
    from .nvidia.loop import Inkling2LoopForConditionalGeneration
    from .nvidia.model import Inkling2ForConditionalGeneration

__all__ = [
    "Inkling2DSparkModel",
    "Inkling2ForConditionalGeneration",
    "Inkling2LoopForConditionalGeneration",
]


def __getattr__(name: str):
    from importlib import import_module

    from vllm.platforms import current_platform

    modules = {
        "Inkling2DSparkModel": "dspark",
        "Inkling2LoopForConditionalGeneration": "loop",
        "Inkling2ForConditionalGeneration": "model",
    }
    if name in modules:
        platform = "xpu" if current_platform.is_xpu() else "nvidia"
        return getattr(import_module(f".{platform}.{modules[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
