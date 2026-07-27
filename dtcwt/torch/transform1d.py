import numpy as np
import torch
from torch import nn

from dtcwt.coeffs import biort as load_biort, qshift as load_qshift
from dtcwt.defaults import DEFAULT_BIORT, DEFAULT_QSHIFT
from .common import Pyramid
from .lowlevel import coldfilt, colfilter, colifilt, filter_axis


def _as_bcn(x):
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    if not (x.dtype.is_floating_point and not x.dtype.is_complex):
        x = x.to(torch.get_default_dtype())
    ndim = x.ndim
    if ndim == 1:
        x = x[None, None]
    elif ndim == 2:
        x = x[None]
    elif ndim != 3:
        raise ValueError("Input must have shape [N], [C,N], or [B,C,N]")
    return x, ndim


def _restore(x, ndim):
    return x[0, 0] if ndim == 1 else x[0] if ndim == 2 else x


def _c2q1d(x):
    out = x.real.new_empty(*x.shape[:-1], x.shape[-1] * 2)
    out[..., 0::2], out[..., 1::2] = x.real, x.imag
    return out


class Transform1d(nn.Module):
    """Batched, differentiable 1-D DT-CWT for CPU and CUDA tensors."""

    def __init__(self, biort=DEFAULT_BIORT, qshift=DEFAULT_QSHIFT):
        super().__init__()
        b = load_biort(biort) if isinstance(biort, str) else biort
        q = load_qshift(qshift) if isinstance(qshift, str) else qshift
        if len(b) != 4 or len(q) != 8:
            raise NotImplementedError("Torch backend currently supports standard 4/8-filter wavelets")
        names = ("h0o", "g0o", "h1o", "g1o", "h0a", "h0b",
                 "g0a", "g0b", "h1a", "h1b", "g1a", "g1b")
        arrays = dict(zip(names, b + q))
        for name, value in arrays.items():
            self.register_buffer(name, torch.as_tensor(np.asarray(value).reshape(-1), dtype=torch.float64))
        self._positive = {name: bool(np.sum(np.asarray(arrays[name + "b"]) * np.asarray(arrays[name + "a"])) > 0) for name in ("h0", "h1", "g0", "g1")}

    def _f(self, name, x):
        return getattr(self, name).to(device=x.device, dtype=x.dtype)

    def forward(self, x, nlevels=3, include_scale=False):
        x, ndim = _as_bcn(x)
        if x.shape[-1] % 2:
            raise ValueError("Size of input X must be a multiple of 2")
        if nlevels == 0:
            return Pyramid(_restore(x, ndim), (), () if include_scale else None)
        hi = filter_axis(x, -1, colfilter, self._f("h1o", x))
        lo = filter_axis(x, -1, colfilter, self._f("h0o", x))
        highs = [torch.complex(hi[..., 0::2], hi[..., 1::2])]
        scales = [lo] if include_scale else None
        for _ in range(1, nlevels):
            if lo.shape[-1] % 4:
                lo = torch.cat((lo[..., :1], lo, lo[..., -1:]), -1)
            hi = filter_axis(lo, -1, coldfilt, self._f("h1b", x), self._f("h1a", x), positive=self._positive["h1"])
            lo = filter_axis(lo, -1, coldfilt, self._f("h0b", x), self._f("h0a", x), positive=self._positive["h0"])
            highs.append(torch.complex(hi[..., 0::2], hi[..., 1::2]))
            if include_scale: scales.append(lo)
        return Pyramid(_restore(lo, ndim), tuple(_restore(v, ndim) for v in highs), tuple(_restore(v, ndim) for v in scales) if include_scale else None)

    def inverse(self, pyramid, gain_mask=None):
        lo, ndim = _as_bcn(pyramid.lowpass)
        highs = []
        for value in pyramid.highpasses:
            value = value[None, None] if ndim == 1 else value[None] if ndim == 2 else value
            highs.append(value)
        gain = torch.ones(len(highs), device=lo.device, dtype=lo.dtype) if gain_mask is None else torch.as_tensor(gain_mask, device=lo.device, dtype=lo.dtype)
        for level in range(len(highs) - 1, 0, -1):
            hi = _c2q1d(highs[level] * gain[level])
            lo = filter_axis(lo, -1, colifilt, self._f("g0b", lo), self._f("g0a", lo), positive=self._positive["g0"]) + filter_axis(hi, -1, colifilt, self._f("g1b", lo), self._f("g1a", lo), positive=self._positive["g1"])
            target = highs[level - 1].shape[-1] * 2
            if lo.shape[-1] != target: lo = lo[..., 1:-1]
        if highs:
            hi = _c2q1d(highs[0] * gain[0])
            lo = filter_axis(lo, -1, colfilter, self._f("g0o", lo)) + filter_axis(hi, -1, colfilter, self._f("g1o", lo))
        return _restore(lo, ndim)
