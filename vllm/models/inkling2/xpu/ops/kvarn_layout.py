# SPDX-License-Identifier: Apache-2.0
"""Physical Inkling D128/G128 page records. Each head has six FP16 vectors."""


def record_bytes(v_bits):
    if v_bits not in (2, 4):
        raise ValueError(f"Inkling KVarN requires 2 or 4 value bits, got {v_bits}")
    return 8960 + 128 * 128 * v_bits // 8 + 768


def packed_value_bits(packed):
    dims = packed.shape[1:]
    if dims == (8, 1, 13824):
        return 2
    if dims == (8, 1, 17920):
        return 4
    raise ValueError(f"Unexpected Inkling KVarN record geometry: {packed.shape}")
