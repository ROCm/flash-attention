# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import rdna_attn


def test_main_extension_loads():
    """The main extension builds, loads and reports a non-empty kernel table for the build target."""
    m = rdna_attn.ext()
    assert m.target_family() == rdna_attn.target_family(rdna_attn.arch())
    assert len(rdna_attn.configs()) > 0
