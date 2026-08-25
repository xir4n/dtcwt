import numpy as np
import pytest


native = pytest.importorskip("dtcwt._native")


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_native_valid_convolve(dtype):
    rng = np.random.default_rng(4)
    x = rng.standard_normal((23, 5)).astype(dtype)
    h = rng.standard_normal(8).astype(dtype)
    expected = np.stack([
        sum(x[i + k] * h[7 - k] for k in range(8))
        for i in range(16)
    ])
    actual = native.valid_convolve(x, h)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="CUDA unavailable")
def test_cuda_lowlevel_matches_torch_reference():
    import torch
    import dtcwt.torch.lowlevel as lowlevel

    cuda = pytest.importorskip("dtcwt._torch_cuda")
    x = torch.randn(2, 3, 64, 64, device="cuda")
    filt = torch.randn(8, device="cuda")
    native = lowlevel._native_cuda
    actual = lowlevel.colfilter(x, filt)
    lowlevel._native_cuda = None
    try:
        expected = lowlevel.colfilter(x, filt)
    finally:
        lowlevel._native_cuda = native
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    assert cuda is native
