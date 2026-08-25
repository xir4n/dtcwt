import numpy as np
import pytest

torch = pytest.importorskip("torch")
from dtcwt.numpy import Transform1d as NumPyTransform1d
from dtcwt.torch import Transform1d


@pytest.mark.parametrize("levels", [1, 2, 3])
def test_matches_numpy_and_reconstructs(levels):
    x=np.random.default_rng(4).standard_normal(64)
    expected=NumPyTransform1d().forward(x,nlevels=levels); transform=Transform1d(); actual=transform(torch.from_numpy(x),nlevels=levels)
    np.testing.assert_allclose(actual.lowpass.numpy().reshape(-1),expected.lowpass.reshape(-1),rtol=1e-11,atol=1e-11)
    for got,want in zip(actual.highpasses,expected.highpasses): np.testing.assert_allclose(got.numpy().reshape(-1),want.reshape(-1),rtol=1e-11,atol=1e-11)
    np.testing.assert_allclose(transform.inverse(actual).numpy(),x,rtol=1e-11,atol=1e-11)


def test_batch_gradient_and_cuda():
    device="cuda" if torch.cuda.is_available() else "cpu"; x=torch.randn(8,3,128,device=device,requires_grad=True)
    transform=Transform1d().to(device=device,dtype=x.dtype); reconstructed=transform.inverse(transform(x,nlevels=3))
    torch.testing.assert_close(reconstructed,x,rtol=2e-5,atol=2e-5); reconstructed.square().mean().backward(); assert torch.isfinite(x.grad).all()
