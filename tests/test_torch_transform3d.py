import numpy as np
import pytest

torch = pytest.importorskip("torch")
from dtcwt.numpy import Transform3d as NumPyTransform3d
from dtcwt.torch import Transform3d


@pytest.mark.parametrize("levels", [1, 2, 3])
def test_matches_numpy_and_reconstructs(levels):
    x=np.random.default_rng(5).standard_normal((16,16,16))
    expected=NumPyTransform3d().forward(x,nlevels=levels); transform=Transform3d(); actual=transform(torch.from_numpy(x),nlevels=levels)
    np.testing.assert_allclose(actual.lowpass.numpy(),expected.lowpass,rtol=1e-11,atol=1e-11)
    for got,want in zip(actual.highpasses,expected.highpasses): np.testing.assert_allclose(got.movedim(0,-1).numpy(),want,rtol=1e-11,atol=1e-11)
    np.testing.assert_allclose(transform.inverse(actual).numpy(),x,rtol=1e-11,atol=1e-11)


def test_batch_gradient_and_cuda():
    device="cuda" if torch.cuda.is_available() else "cpu"; x=torch.randn(2,2,16,16,16,device=device,requires_grad=True)
    transform=Transform3d().to(device=device,dtype=x.dtype); pyramid=transform(x,nlevels=2)
    assert pyramid.highpasses[0].shape[:3]==(2,2,28)
    reconstructed=transform.inverse(pyramid); torch.testing.assert_close(reconstructed,x,rtol=3e-5,atol=3e-5)
    reconstructed.square().mean().backward(); assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("ext_mode,shape", [(4,(14,10,18)), (8,(12,20,28))])
def test_extensions_and_discard_level_one(ext_mode,shape):
    x=torch.randn(*shape,dtype=torch.float64); transform=Transform3d(ext_mode=ext_mode)
    pyramid=transform(x,nlevels=3,discard_level_1=True); assert pyramid.highpasses[0] is None
    reconstructed=transform.inverse(pyramid); assert reconstructed.shape==x.shape


def test_custom_standard_wavelets():
    x=torch.randn(16,16,16,dtype=torch.float64); transform=Transform3d(biort="legall",qshift="qshift_06")
    torch.testing.assert_close(transform.inverse(transform(x,nlevels=2)),x,rtol=1e-11,atol=1e-11)


def test_custom_even_length_level_one_filters():
    h0=torch.tensor([0.5,0.5],dtype=torch.float64); g0=h0.clone()
    h1=torch.tensor([-0.5,0.5],dtype=torch.float64); g1=torch.tensor([0.5,-0.5],dtype=torch.float64)
    wavelet=tuple(value.numpy() for value in (h0,g0,h1,g1)); x=torch.randn(16,16,16,dtype=torch.float64)
    transform=Transform3d(biort=wavelet); pyramid=transform(x,nlevels=1)
    expected=NumPyTransform3d(biort=wavelet).forward(x.numpy(),nlevels=1)
    np.testing.assert_allclose(pyramid.lowpass.numpy(),expected.lowpass,rtol=1e-11,atol=1e-11)
    np.testing.assert_allclose(pyramid.highpasses[0].movedim(0,-1).numpy(),expected.highpasses[0],rtol=1e-11,atol=1e-11)
    np.testing.assert_allclose(transform.inverse(pyramid).numpy(),NumPyTransform3d(biort=wavelet).inverse(expected),rtol=1e-11,atol=1e-11)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA not available")
def test_custom_even_length_filters_cuda_gradient():
    wavelet=(np.array([0.5,0.5]),np.array([0.5,0.5]),np.array([-0.5,0.5]),np.array([0.5,-0.5]))
    x=torch.randn(2,2,16,16,16,device="cuda",requires_grad=True); transform=Transform3d(biort=wavelet).cuda().float()
    reconstructed=transform.inverse(transform(x,nlevels=1)); reconstructed.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
