# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from functools import cache

import torch


@cache
def native_xe2_available() -> bool:
    from importlib.util import find_spec

    return (
        torch.xpu.is_available()
        and hasattr(torch.ops._xpu_C, "is_xe2_arch")
        and torch.ops._xpu_C.is_xe2_arch()
        and find_spec("vllm_xpu_kernels._inkling_nvfp4_xe2") is not None
    )
