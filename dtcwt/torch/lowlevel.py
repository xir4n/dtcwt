import torch
import torch.nn.functional as F

try:
    from dtcwt._torch_native import (coldfilt as _native_coldfilt,
                                     colfilter as _native_colfilter,
                                     colifilt as _native_colifilt,
                                     valid_convolve as _native_valid_convolve)
except ImportError:
    _native_coldfilt = None
    _native_colfilter = None
    _native_colifilt = None
    _native_valid_convolve = None

try:
    from dtcwt import _torch_cuda as _native_cuda
except ImportError:
    _native_cuda = None


def reflect_indices(length, start, stop, device):
    x = torch.arange(start, stop, device=device, dtype=torch.int64)
    period = 2 * length
    mod = torch.remainder(2 * x + 1, 2 * period)
    return torch.div(torch.where(mod >= period, 2 * period - mod, mod), 2,
                     rounding_mode="floor")


def _lines(x):
    # Treat every batch/channel/column as an independent 1-D signal.
    return x.permute(0, 1, 3, 2).reshape(-1, 1, x.shape[-2])


def _images(lines, shape, height):
    return lines.reshape(shape[0], shape[1], shape[3], height).permute(0, 1, 3, 2)


def _valid_convolve(lines, filt):
    if (_native_valid_convolve is not None and lines.device.type == "cpu" and
            not lines.requires_grad and lines.dtype in (torch.float32, torch.float64) and
            lines.is_contiguous()):
        return _native_valid_convolve(lines, filt.flatten().contiguous())
    weight = filt.flatten().flip(0).reshape(1, 1, -1).to(
        device=lines.device, dtype=lines.dtype)
    return F.conv1d(lines, weight)


def colfilter(x, filt):
    shape = x.shape
    length = shape[-2]
    m = int(filt.numel())
    m2 = m // 2
    if _native_cuda is not None and x.is_cuda and not x.requires_grad:
        return _images(_native_cuda.colfilter(_lines(x).contiguous(), filt.to(dtype=x.dtype).contiguous()), shape,
                       length + (m % 2 == 0))
    if (_native_colfilter is not None and x.device.type == "cpu" and
            not x.requires_grad and x.dtype in (torch.float32, torch.float64) and
            # For medium lines, oneDNN/ATen convolution is faster; use the
            # fused native loop only once the workload amortizes its dispatch.
            x.numel() >= 16_000_000):
        out = _native_colfilter(_lines(x).contiguous(), filt.to(dtype=x.dtype).contiguous())
        return _images(out, shape, out.shape[-1])
    idx = reflect_indices(length, -m2, length + m2, x.device)
    lines = _lines(x).index_select(-1, idx)
    out = _valid_convolve(lines, filt)
    return _images(out, shape, out.shape[-1])


def colfilter_pair(x, filt0, filt1):
    """Filter the same lines with two filters in one CUDA launch when available."""
    if (_native_cuda is None or not x.is_cuda or x.requires_grad or
            filt0.numel() != filt1.numel()):
        return colfilter(x, filt0), colfilter(x, filt1)
    shape = x.shape
    lines = _lines(x).contiguous()
    filters = (filt0.to(dtype=x.dtype).contiguous(), filt1.to(dtype=x.dtype).contiguous())
    out0, out1 = _native_cuda.colfilter_pair(lines, *filters)
    return _images(out0, shape, out0.shape[-1]), _images(out1, shape, out1.shape[-1])


def colfilter_add(x0, x1, filt0, filt1):
    """Filter two line tensors and add them without materializing either result."""
    if (_native_cuda is None or not x0.is_cuda or x0.requires_grad or x1.requires_grad or
            filt0.numel() != filt1.numel()):
        return colfilter(x0, filt0) + colfilter(x1, filt1)
    shape = x0.shape
    lines0, lines1 = _lines(x0).contiguous(), _lines(x1).contiguous()
    filters = (filt0.to(dtype=x0.dtype).contiguous(), filt1.to(dtype=x0.dtype).contiguous())
    out = _native_cuda.colfilter_add(lines0, lines1, *filters)
    return _images(out, shape, out.shape[-1])


def coldfilt(x, ha, hb, positive=None):
    shape = x.shape
    length = shape[-2]
    m = int(ha.numel())
    if length % 4:
        raise ValueError("No. of rows in X must be a multiple of 4")
    if m != int(hb.numel()) or m % 2:
        raise ValueError("Quarter-shift filters must have equal even length")
    if positive is None:
        positive = bool((ha * hb).sum().item() > 0)
    if _native_cuda is not None and x.is_cuda and not x.requires_grad:
        out = _native_cuda.coldfilt(_lines(x).contiguous(), ha.to(dtype=x.dtype).contiguous(),
                                    hb.to(dtype=x.dtype).contiguous(), positive)
        return _images(out, shape, length // 2)
    if (_native_coldfilt is not None and x.device.type == "cpu" and
            not x.requires_grad and x.dtype in (torch.float32, torch.float64) and
            x.numel() >= 16_000_000):
        out = _native_coldfilt(_lines(x).contiguous(), ha.to(dtype=x.dtype).contiguous(),
                               hb.to(dtype=x.dtype).contiguous(), positive)
        return _images(out, shape, length // 2)
    idx = reflect_indices(length, -m, length + m, x.device)
    lines = _lines(x).index_select(-1, idx)
    t = torch.arange(5, length + 2 * m - 2, 4, device=x.device)
    hao, hae = ha[0:m:2], ha[1:m:2]
    hbo, hbe = hb[0:m:2], hb[1:m:2]
    ya = (_valid_convolve(lines.index_select(-1, t - 1), hao) +
          _valid_convolve(lines.index_select(-1, t - 3), hae))
    yb = (_valid_convolve(lines.index_select(-1, t), hbo) +
          _valid_convolve(lines.index_select(-1, t - 2), hbe))
    out = lines.new_empty(lines.shape[0], 1, length // 2)
    if positive:
        out[..., 0::2], out[..., 1::2] = ya, yb
    else:
        out[..., 1::2], out[..., 0::2] = ya, yb
    return _images(out, shape, length // 2)


def coldfilt_pair(x, ha0, hb0, ha1, hb1, positive0=None, positive1=None):
    """Run two decimating filters sharing one CUDA input traversal."""
    if positive0 is None:
        positive0 = bool((ha0 * hb0).sum().item() > 0)
    if positive1 is None:
        positive1 = bool((ha1 * hb1).sum().item() > 0)
    if _native_cuda is None or not x.is_cuda or x.requires_grad:
        return (coldfilt(x, ha0, hb0, positive0),
                coldfilt(x, ha1, hb1, positive1))
    shape = x.shape
    lines = _lines(x).contiguous()
    filters = tuple(value.to(dtype=x.dtype).contiguous()
                    for value in (ha0, hb0, ha1, hb1))
    out0, out1 = _native_cuda.coldfilt_pair(lines, *filters, positive0, positive1)
    return _images(out0, shape, out0.shape[-1]), _images(out1, shape, out1.shape[-1])


def colifilt_add(x0, x1, ha0, hb0, ha1, hb1, positive0=None, positive1=None):
    """Sum two interpolating filters in one CUDA traversal."""
    if positive0 is None:
        positive0 = bool((ha0 * hb0).sum().item() > 0)
    if positive1 is None:
        positive1 = bool((ha1 * hb1).sum().item() > 0)
    if (_native_cuda is None or not x0.is_cuda or x0.requires_grad or x1.requires_grad or
            ha0.numel() != hb0.numel() or ha1.numel() != hb1.numel()):
        return (colifilt(x0, ha0, hb0, positive0) +
                colifilt(x1, ha1, hb1, positive1))
    shape = x0.shape
    lines0, lines1 = _lines(x0).contiguous(), _lines(x1).contiguous()
    filters = tuple(value.to(dtype=x0.dtype).contiguous()
                    for value in (ha0, hb0, ha1, hb1))
    out = _native_cuda.colifilt_add(lines0, lines1, *filters, positive0, positive1)
    return _images(out, shape, out.shape[-1])


def colifilt(x, ha, hb, positive=None):
    shape = x.shape
    length = shape[-2]
    m = int(ha.numel())
    if length % 2:
        raise ValueError("No. of rows in X must be a multiple of 2")
    if m != int(hb.numel()) or m % 2:
        raise ValueError("Quarter-shift filters must have equal even length")
    if positive is None:
        positive = bool((ha * hb).sum().item() > 0)
    if _native_cuda is not None and x.is_cuda and not x.requires_grad:
        out = _native_cuda.colifilt(_lines(x).contiguous(), ha.to(dtype=x.dtype).contiguous(),
                                    hb.to(dtype=x.dtype).contiguous(), positive)
        return _images(out, shape, length * 2)
    if (_native_colifilt is not None and x.device.type == "cpu" and
            not x.requires_grad and x.dtype in (torch.float32, torch.float64) and
            x.numel() >= 16_000_000):
        out = _native_colifilt(_lines(x).contiguous(), ha.to(dtype=x.dtype).contiguous(),
                               hb.to(dtype=x.dtype).contiguous(), positive)
        return _images(out, shape, length * 2)
    m2 = m // 2
    idx = reflect_indices(length, -m2, length + m2, x.device)
    lines = _lines(x).index_select(-1, idx)
    hao, hae = ha[0:m:2], ha[1:m:2]
    hbo, hbe = hb[0:m:2], hb[1:m:2]
    if m2 % 2 == 0:
        t = torch.arange(3, length + m, 2, device=x.device)
        ta, tb = (t, t - 1) if positive else (t - 1, t)
        vals = (
            _valid_convolve(lines.index_select(-1, tb - 2), hae),
            _valid_convolve(lines.index_select(-1, ta - 2), hbe),
            _valid_convolve(lines.index_select(-1, tb), hao),
            _valid_convolve(lines.index_select(-1, ta), hbo),
        )
    else:
        t = torch.arange(2, length + m - 1, 2, device=x.device)
        ta, tb = (t, t - 1) if positive else (t - 1, t)
        vals = (
            _valid_convolve(lines.index_select(-1, tb), hao),
            _valid_convolve(lines.index_select(-1, ta), hbo),
            _valid_convolve(lines.index_select(-1, tb), hae),
            _valid_convolve(lines.index_select(-1, ta), hbe),
        )
    out = lines.new_zeros(lines.shape[0], 1, length * 2)
    for offset, value in enumerate(vals):
        out[..., offset::4] = value
    return _images(out, shape, length * 2)


def filter_axis(x, axis, operation, *filters, **kwargs):
    """Apply a column-filter operation to every line along an arbitrary axis."""
    axis %= x.ndim
    order = [idx for idx in range(x.ndim) if idx != axis] + [axis]
    inverse = [order.index(idx) for idx in range(x.ndim)]
    moved = x.permute(order)
    prefix = moved.shape[:-1]
    lines = moved.reshape(-1, 1, moved.shape[-1], 1)
    filtered = operation(lines, *filters, **kwargs)
    restored = filtered[..., 0].reshape(*prefix, filtered.shape[-2])
    return restored.permute(inverse)
