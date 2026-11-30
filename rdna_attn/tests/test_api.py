# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Python-side checks of rdna_attn that need no GPU and no build: the input guard of fwd() and the restoration of
PYTORCH_ROCM_ARCH around the JIT build. The GPU probes (device_arch) and the build (torch's cpp_extension.load) are
replaced by fakes, so these tests also run on a machine without a GPU."""
import os

import pytest
import torch

import rdna_attn


@pytest.fixture
def no_gpu_probe(monkeypatch):
    """fwd() must reject the inputs before it asks for the build target or a device's architecture."""
    def probe(*_):
        raise AssertionError("fwd() probed a GPU for an input it should have rejected first")
    monkeypatch.delenv("RDNA_ATTN_ARCH", raising=False)
    monkeypatch.setattr(rdna_attn, "_device_arch", probe)
    monkeypatch.setattr(rdna_attn, "ext", probe)


def _cpu(*shape):
    return torch.zeros(shape, dtype=torch.float16)


@pytest.mark.parametrize("which", ["q", "k", "v"])
@pytest.mark.parametrize("shape", [(1, 16, 2, 64), (16, 2, 64), (1024,), ()], ids=["4d", "3d", "1d", "0d"])
def test_fwd_rejects_cpu_and_non_4d_tensors(no_gpu_probe, which, shape):
    """A CPU tensor or a tensor that is not 4-D gives a ValueError naming the argument, not an IndexError from
    q.shape[1] and not a query of GPU 0 for a CPU tensor. q is checked first, so the k / v cases need GPU tensors for
    the other arguments (CPU-only machines run the q cases)."""
    if which != "q" and not torch.cuda.is_available():
        pytest.skip("the k / v cases need a GPU q")
    dev = "cpu" if which == "q" else "cuda"
    qkv = {n: torch.zeros(1, 16, 2, 64, dtype=torch.float16, device=dev) for n in "qkv"}
    qkv[which] = _cpu(*shape)
    msg = f"{which} must be a 4-D \\(B, S, H, D\\) GPU tensor, got a {len(shape)}-D cpu"
    with pytest.raises(ValueError, match=msg):
        rdna_attn.fwd(qkv["q"], qkv["k"], qkv["v"])


def test_fwd_rejects_non_tensors(no_gpu_probe):
    with pytest.raises(ValueError, match="q must be a 4-D .* GPU tensor, got list"):
        rdna_attn.fwd([[1.0]], _cpu(1, 1, 1, 64), _cpu(1, 1, 1, 64))


LOAD_ARGS = ("api_test", ("x.cpp",), "gfx1100", False, False, None, 0, (3, 0), (1, 0), 1, False)


@pytest.mark.parametrize("fail", [False, True], ids=["ok", "build_error"])
@pytest.mark.parametrize("before", [None, "gfx90a;gfx942"], ids=["unset", "set"])
def test_pytorch_rocm_arch_is_restored(monkeypatch, tmp_path, before, fail):
    """_load_ext sets PYTORCH_ROCM_ARCH to the build target for torch's load() only and restores the caller's value
    afterwards (or removes the variable if it was unset), also when the build raises."""
    seen = []

    def fake_load(**kw):
        seen.append(os.environ.get("PYTORCH_ROCM_ARCH"))
        assert "--offload-arch=gfx1100" in kw["extra_cuda_cflags"]
        if fail:
            raise RuntimeError("fake build error")
        return "module"

    monkeypatch.setattr(rdna_attn._cpp, "load", fake_load)
    monkeypatch.setattr(rdna_attn, "BUILD", tmp_path)
    if before is None:
        monkeypatch.delenv("PYTORCH_ROCM_ARCH", raising=False)
    else:
        monkeypatch.setenv("PYTORCH_ROCM_ARCH", before)
    load = rdna_attn._load_ext.__wrapped__  # the uncached function: nothing is cached across the parametrizations
    if fail:
        with pytest.raises(RuntimeError, match="fake build error"):
            load(*LOAD_ARGS)
    else:
        assert load(*LOAD_ARGS) == "module"
    assert seen == ["gfx1100"]
    assert os.environ.get("PYTORCH_ROCM_ARCH") == before
    assert ("PYTORCH_ROCM_ARCH" in os.environ) == (before is not None)
