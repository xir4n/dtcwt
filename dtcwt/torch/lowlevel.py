import torch
import torch.nn.functional as F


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
    weight = filt.flatten().flip(0).reshape(1, 1, -1).to(
        device=lines.device, dtype=lines.dtype)
    return F.conv1d(lines, weight)


def colfilter(x, filt):
    shape = x.shape
    length = shape[-2]
    m = int(filt.numel())
    m2 = m // 2
    idx = reflect_indices(length, -m2, length + m2, x.device)
    lines = _lines(x).index_select(-1, idx)
    out = _valid_convolve(lines, filt)
    return _images(out, shape, out.shape[-1])


def coldfilt(x, ha, hb, positive=None):
    shape = x.shape
    length = shape[-2]
    m = int(ha.numel())
    if length % 4:
        raise ValueError("No. of rows in X must be a multiple of 4")
    if m != int(hb.numel()) or m % 2:
        raise ValueError("Quarter-shift filters must have equal even length")
    idx = reflect_indices(length, -m, length + m, x.device)
    lines = _lines(x).index_select(-1, idx)
    t = torch.arange(5, length + 2 * m - 2, 4, device=x.device)
    hao, hae = ha[0:m:2], ha[1:m:2]
    hbo, hbe = hb[0:m:2], hb[1:m:2]
    if positive is None:
        positive = bool((ha * hb).sum().item() > 0)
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


def colifilt(x, ha, hb, positive=None):
    shape = x.shape
    length = shape[-2]
    m = int(ha.numel())
    if length % 2:
        raise ValueError("No. of rows in X must be a multiple of 2")
    if m != int(hb.numel()) or m % 2:
        raise ValueError("Quarter-shift filters must have equal even length")
    m2 = m // 2
    idx = reflect_indices(length, -m2, length + m2, x.device)
    lines = _lines(x).index_select(-1, idx)
    if positive is None:
        positive = bool((ha * hb).sum().item() > 0)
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
