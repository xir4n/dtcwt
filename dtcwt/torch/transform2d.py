import numpy as np
import torch
from torch import nn

from dtcwt.coeffs import biort as load_biort, qshift as load_qshift
from dtcwt.defaults import DEFAULT_BIORT, DEFAULT_QSHIFT
from .common import Pyramid
from .lowlevel import (coldfilt, coldfilt_pair, colfilter, colfilter_add,
                        colfilter_pair, colifilt, colifilt_add)


def _as_bchw(x):
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    if not (x.dtype.is_floating_point and not x.dtype.is_complex):
        x = x.to(torch.get_default_dtype())
    ndim = x.ndim
    if ndim == 2:
        x = x[None, None]
    elif ndim == 3:
        x = x[None]
    elif ndim != 4:
        raise ValueError("Input must have shape [H,W], [C,H,W], or [B,C,H,W]")
    return x, ndim


def _restore(x, ndim, highpass=False):
    if ndim == 2:
        return x[0, 0]
    if ndim == 3:
        return x[0]
    return x


def _transpose(x):
    return x.transpose(-2, -1)


def q2c(y):
    real_dtype = y.dtype
    complex_dtype = torch.complex64 if real_dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.complex128
    scale = torch.sqrt(y.new_tensor(0.5))
    p = torch.complex(y[..., 0::2, 0::2] * scale, y[..., 0::2, 1::2] * scale)
    q = torch.complex(y[..., 1::2, 1::2] * scale, -y[..., 1::2, 0::2] * scale)
    return torch.stack((p - q, p + q), dim=2).to(complex_dtype)


def c2q(w, gain):
    scale = torch.sqrt(w.real.new_tensor(0.5)) * gain.to(w.real.dtype)
    p = w[:, :, 0] * scale[0] + w[:, :, 1] * scale[1]
    q = w[:, :, 0] * scale[0] - w[:, :, 1] * scale[1]
    out = w.real.new_empty(w.shape[0], w.shape[1], w.shape[-2] * 2, w.shape[-1] * 2)
    out[..., 0::2, 0::2] = p.real
    out[..., 0::2, 1::2] = p.imag
    out[..., 1::2, 0::2] = q.imag
    out[..., 1::2, 1::2] = -q.real
    return out


class Transform2d(nn.Module):
    """Batched, differentiable 2-D DT-CWT for CPU and CUDA tensors."""

    def __init__(self, biort=DEFAULT_BIORT, qshift=DEFAULT_QSHIFT):
        super().__init__()
        b = load_biort(biort) if isinstance(biort, str) else biort
        q = load_qshift(qshift) if isinstance(qshift, str) else qshift
        if len(b) != 4 or len(q) != 8:
            raise NotImplementedError("Torch backend currently supports standard 4/8-filter wavelets")
        names = ("h0o", "g0o", "h1o", "g1o", "h0a", "h0b",
                 "g0a", "g0b", "h1a", "h1b", "g1a", "g1b")
        for name, value in zip(names, b + q):
            self.register_buffer(name, torch.as_tensor(np.asarray(value).reshape(-1), dtype=torch.float64))
        self._positive = {
            name: bool(np.sum(np.asarray(getattr(self, name + "b").cpu()) *
                              np.asarray(getattr(self, name + "a").cpu())) > 0)
            for name in ("h0", "h1", "g0", "g1")
        }

    def _f(self, name, x):
        return getattr(self, name).to(device=x.device, dtype=x.dtype)

    def forward(self, x, nlevels=3, include_scale=False):
        x, ndim = _as_bchw(x)
        if x.shape[-2] % 2:
            x = torch.cat((x, x[..., -1:, :]), dim=-2)
        if x.shape[-1] % 2:
            x = torch.cat((x, x[..., :, -1:]), dim=-1)
        if nlevels == 0:
            return Pyramid(_restore(x, ndim), (), () if include_scale else None)
        h0o, h1o = self._f("h0o", x), self._f("h1o", x)
        lo, hi = colfilter_pair(x, h0o, h1o)
        lo, hi = _transpose(lo), _transpose(hi)
        lolo = _transpose(colfilter(lo, h0o))
        highpasses, scales = [], []
        bands = x.new_empty(0)
        complex_dtype = torch.complex64 if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.complex128
        bands = torch.empty(x.shape[0], x.shape[1], 6, lolo.shape[-2] // 2, lolo.shape[-1] // 2, device=x.device, dtype=complex_dtype)
        bands[:, :, [0, 5]] = q2c(_transpose(colfilter(hi, h0o)))
        bands[:, :, [2, 3]] = q2c(_transpose(colfilter(lo, h1o)))
        bands[:, :, [1, 4]] = q2c(_transpose(colfilter(hi, h1o)))
        highpasses.append(_restore(bands, ndim, True))
        if include_scale:
            scales.append(_restore(lolo, ndim))
        for _ in range(1, nlevels):
            if lolo.shape[-2] % 4:
                lolo = torch.cat((lolo[..., :1, :], lolo, lolo[..., -1:, :]), -2)
            if lolo.shape[-1] % 4:
                lolo = torch.cat((lolo[..., :, :1], lolo, lolo[..., :, -1:]), -1)
            h0a, h0b = self._f("h0a", x), self._f("h0b", x)
            h1a, h1b = self._f("h1a", x), self._f("h1b", x)
            lo, hi = coldfilt_pair(lolo, h0b, h0a, h1b, h1a,
                                   self._positive["h0"], self._positive["h1"])
            lo, hi = _transpose(lo), _transpose(hi)
            lolo = _transpose(coldfilt(lo, h0b, h0a, self._positive["h0"]))
            bands = torch.empty(x.shape[0], x.shape[1], 6, lolo.shape[-2] // 2, lolo.shape[-1] // 2, device=x.device, dtype=complex_dtype)
            bands[:, :, [0, 5]] = q2c(_transpose(coldfilt(hi, h0b, h0a, self._positive["h0"])))
            bands[:, :, [2, 3]] = q2c(_transpose(coldfilt(lo, h1b, h1a, self._positive["h1"])))
            bands[:, :, [1, 4]] = q2c(_transpose(coldfilt(hi, h1b, h1a, self._positive["h1"])))
            highpasses.append(_restore(bands, ndim, True))
            if include_scale:
                scales.append(_restore(lolo, ndim))
        return Pyramid(_restore(lolo, ndim), tuple(highpasses), tuple(scales) if include_scale else None)

    def inverse(self, pyramid, gain_mask=None):
        low, ndim = _as_bchw(pyramid.lowpass)
        highs = []
        for band in pyramid.highpasses:
            if ndim == 2:
                band = band[None, None]
            elif ndim == 3:
                band = band[None]
            highs.append(band)
        levels = len(highs)
        if not levels:
            return _restore(low, ndim)
        gain = torch.ones(6, levels, device=low.device, dtype=low.dtype) if gain_mask is None else torch.as_tensor(gain_mask, device=low.device, dtype=low.dtype)
        z = low
        for level in range(levels - 1, 0, -1):
            band = highs[level]
            lh = c2q(band[:, :, [0, 5]], gain[[0, 5], level])
            hl = c2q(band[:, :, [2, 3]], gain[[2, 3], level])
            hh = c2q(band[:, :, [1, 4]], gain[[1, 4], level])
            g0a, g0b = self._f("g0a", z), self._f("g0b", z)
            g1a, g1b = self._f("g1a", z), self._f("g1b", z)
            y1 = colifilt_add(z, lh, g0b, g0a, g1b, g1a,
                              self._positive["g0"], self._positive["g1"])
            y2 = colifilt_add(hl, hh, g0b, g0a, g1b, g1a,
                              self._positive["g0"], self._positive["g1"])
            z = _transpose(colifilt_add(_transpose(y1), _transpose(y2),
                                        g0b, g0a, g1b, g1a,
                                        self._positive["g0"], self._positive["g1"]))
            target = (highs[level - 1].shape[-2] * 2, highs[level - 1].shape[-1] * 2)
            if z.shape[-2] != target[0]: z = z[..., 1:-1, :]
            if z.shape[-1] != target[1]: z = z[..., :, 1:-1]
        band = highs[0]
        lh = c2q(band[:, :, [0, 5]], gain[[0, 5], 0])
        hl = c2q(band[:, :, [2, 3]], gain[[2, 3], 0])
        hh = c2q(band[:, :, [1, 4]], gain[[1, 4], 0])
        g0o, g1o = self._f("g0o", z), self._f("g1o", z)
        y1 = colfilter_add(z, lh, g0o, g1o)
        y2 = colfilter_add(hl, hh, g0o, g1o)
        z = _transpose(colfilter_add(_transpose(y1), _transpose(y2), g0o, g1o))
        return _restore(z, ndim)
