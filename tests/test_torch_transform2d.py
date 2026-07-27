import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dtcwt.numpy import Transform2d as NumPyTransform2d
from dtcwt.torch import Transform2d


@pytest.mark.parametrize("shape", [(32, 48), (33, 47)])
@pytest.mark.parametrize("levels", [1, 2, 3])
def test_matches_numpy_and_reconstructs(shape, levels):
    rng = np.random.default_rng(3)
    x = rng.standard_normal(shape).astype(np.float64)
    expected = NumPyTransform2d().forward(x, nlevels=levels)
    transform = Transform2d()
    actual = transform(torch.from_numpy(x), nlevels=levels)
    np.testing.assert_allclose(actual.lowpass.numpy(), expected.lowpass, rtol=1e-11, atol=1e-11)
    for got, want in zip(actual.highpasses, expected.highpasses):
        np.testing.assert_allclose(got.movedim(0, -1).numpy(), want, rtol=1e-11, atol=1e-11)
    reconstructed = transform.inverse(actual)
    np.testing.assert_allclose(reconstructed.numpy(), x if all(v % 2 == 0 for v in shape) else np.pad(x, ((0, shape[0] % 2), (0, shape[1] % 2)), mode="edge"), rtol=1e-11, atol=1e-11)


def test_batch_channels_dtype_and_gradient():
    x = torch.randn(3, 2, 32, 48, dtype=torch.float32, requires_grad=True)
    transform = Transform2d().to(dtype=torch.float32)
    pyramid = transform(x, nlevels=2)
    assert pyramid.lowpass.shape[:2] == (3, 2)
    assert pyramid.highpasses[0].shape[:3] == (3, 2, 6)
    assert pyramid.highpasses[0].dtype == torch.complex64
    reconstructed = transform.inverse(pyramid)
    torch.testing.assert_close(reconstructed, x, rtol=2e-5, atol=2e-5)
    reconstructed.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda():
    x = torch.randn(4, 3, 256, 256, device="cuda", requires_grad=True)
    transform = Transform2d().cuda().float()
    pyramid = transform(x, nlevels=3)
    reconstructed = transform.inverse(pyramid)
    torch.testing.assert_close(reconstructed, x, rtol=2e-5, atol=2e-5)
    reconstructed.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
