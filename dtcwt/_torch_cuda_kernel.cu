#include <torch/extension.h>

namespace {

__device__ __forceinline__ int reflect_index(int x, int length) {
    const int period = 2 * length;
    int mod = (2 * x + 1) % (2 * period);
    if (mod < 0) mod += 2 * period;
    return (mod >= period ? 2 * period - mod : mod) / 2;
}

template <typename scalar_t>
__global__ void colfilter_kernel(const scalar_t* __restrict__ x,
                                 const scalar_t* __restrict__ h,
                                 scalar_t* __restrict__ y,
                                 int lines, int length, int taps) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int out_length = length + (taps % 2 == 0);
    if (index >= lines * out_length) return;
    const int line = index / out_length;
    const int out = index - line * out_length;
    const int start = out - taps / 2;
    scalar_t sum = 0;
    #pragma unroll 19
    for (int k = 0; k < taps; ++k)
        sum += x[line * length + reflect_index(start + k, length)] * h[taps - 1 - k];
    y[index] = sum;
}

template <typename scalar_t>
__global__ void colfilter_pair_kernel(const scalar_t* x, const scalar_t* h0,
                                      const scalar_t* h1, scalar_t* y0,
                                      scalar_t* y1, int lines, int length,
                                      int taps) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int out_length = length + (taps % 2 == 0);
    if (index >= lines * out_length) return;
    const int line = index / out_length, out = index - line * out_length;
    const int start = out - taps / 2;
    scalar_t sum0 = 0, sum1 = 0;
    #pragma unroll 19
    for (int k = 0; k < taps; ++k) {
        const scalar_t value = x[line * length + reflect_index(start + k, length)];
        sum0 += value * h0[taps - 1 - k];
        sum1 += value * h1[taps - 1 - k];
    }
    y0[index] = sum0;
    y1[index] = sum1;
}

template <typename scalar_t>
__global__ void colfilter_add_kernel(const scalar_t* x0, const scalar_t* x1,
                                     const scalar_t* h0, const scalar_t* h1,
                                     scalar_t* y, int lines, int length,
                                     int taps) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int out_length = length + (taps % 2 == 0);
    if (index >= lines * out_length) return;
    const int line = index / out_length, out = index - line * out_length;
    const int start = out - taps / 2;
    scalar_t sum = 0;
    #pragma unroll 19
    for (int k = 0; k < taps; ++k) {
        const int source = reflect_index(start + k, length);
        sum += x0[line * length + source] * h0[taps - 1 - k];
        sum += x1[line * length + source] * h1[taps - 1 - k];
    }
    y[index] = sum;
}

template <typename scalar_t>
__global__ void coldfilt_kernel(const scalar_t* __restrict__ x,
                                const scalar_t* __restrict__ ha,
                                const scalar_t* __restrict__ hb,
                                scalar_t* __restrict__ y,
                                int lines, int length, int taps, bool positive) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int out_length = length / 2;
    if (index >= lines * out_length) return;
    const int line = index / out_length;
    const int out = index - line * out_length;
    const int q = out / 2;
    const int k_taps = taps / 2;
    const int pad_start = -taps;
    scalar_t ya = 0, yb = 0;
    #pragma unroll 7
    for (int k = 0; k < k_taps; ++k) {
        const int p = 4 * (q + k);
        ya += x[line * length + reflect_index(p + 4 + pad_start, length)] * ha[2 * (k_taps - 1 - k)];
        ya += x[line * length + reflect_index(p + 2 + pad_start, length)] * ha[2 * (k_taps - 1 - k) + 1];
        yb += x[line * length + reflect_index(p + 5 + pad_start, length)] * hb[2 * (k_taps - 1 - k)];
        yb += x[line * length + reflect_index(p + 3 + pad_start, length)] * hb[2 * (k_taps - 1 - k) + 1];
    }
    const scalar_t value = (positive == (out % 2 == 0)) ? ya : yb;
    y[index] = value;
}

template <typename scalar_t>
__global__ void coldfilt_pair_kernel(const scalar_t* x, const scalar_t* ha0,
                                     const scalar_t* hb0, const scalar_t* ha1,
                                     const scalar_t* hb1, scalar_t* y0,
                                     scalar_t* y1, int lines, int length,
                                     int taps, bool positive0, bool positive1) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int out_length = length / 2;
    if (index >= lines * out_length) return;
    const int line = index / out_length, out = index - line * out_length;
    const int q = out / 2, half = taps / 2, pad_start = -taps;
    scalar_t ya0 = 0, yb0 = 0, ya1 = 0, yb1 = 0;
    #pragma unroll 7
    for (int k = 0; k < half; ++k) {
        const int reverse = 2 * (half - 1 - k);
        const int p = 4 * (q + k);
        const int ia = line * length + reflect_index(p + 4 + pad_start, length);
        const int ib = line * length + reflect_index(p + 2 + pad_start, length);
        const int ic = line * length + reflect_index(p + 5 + pad_start, length);
        const int id = line * length + reflect_index(p + 3 + pad_start, length);
        const scalar_t va = x[ia], vb = x[ib], vc = x[ic], vd = x[id];
        ya0 += va * ha0[reverse] + vb * ha0[reverse + 1];
        yb0 += vc * hb0[reverse] + vd * hb0[reverse + 1];
        ya1 += va * ha1[reverse] + vb * ha1[reverse + 1];
        yb1 += vc * hb1[reverse] + vd * hb1[reverse + 1];
    }
    y0[index] = positive0 == (out % 2 == 0) ? ya0 : yb0;
    y1[index] = positive1 == (out % 2 == 0) ? ya1 : yb1;
}

} // namespace

// The interpolating kernel is kept separate below to make the four output
// phases explicit and avoid any temporary index tensors.
template <typename scalar_t>
__global__ void colifilt_kernel_impl(const scalar_t* x, const scalar_t* ha,
                                     const scalar_t* hb, scalar_t* y,
                                     int lines, int length, int taps, bool positive) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int out_length = length * 2;
    if (index >= lines * out_length) return;
    const int line = index / out_length, out = index - line * out_length;
    const int q = out / 4, slot = out & 3, half = taps / 2;
    const int m2 = half, pad_start = -m2, t_start = (m2 & 1) ? 2 : 3;
    scalar_t sum = 0;
    int delta = 0, offset = 0;
    const scalar_t* f = nullptr;
    if (!(m2 & 1)) {
        if (slot == 0) { delta = positive ? -1 : 0; offset = -2; f = ha + 1; }
        if (slot == 1) { delta = positive ? 0 : -1; offset = -2; f = hb + 1; }
        if (slot == 2) { delta = positive ? -1 : 0; f = ha; }
        if (slot == 3) { delta = positive ? 0 : -1; f = hb; }
    } else {
        if (slot == 0) { delta = positive ? -1 : 0; f = ha; }
        if (slot == 1) { delta = positive ? 0 : -1; f = hb; }
        if (slot == 2) { delta = positive ? -1 : 0; f = ha + 1; }
        if (slot == 3) { delta = positive ? 0 : -1; f = hb + 1; }
    }
    #pragma unroll 7
    for (int k = 0; k < half; ++k) {
        const int padded = t_start + 2 * (q + k) + delta + offset + pad_start;
        sum += x[line * length + reflect_index(padded, length)] * f[2 * (half - 1 - k)];
    }
    y[index] = sum;
}

template <typename scalar_t>
__global__ void colifilt_add_kernel(const scalar_t* x0, const scalar_t* x1,
                                    const scalar_t* ha0, const scalar_t* hb0,
                                    const scalar_t* ha1, const scalar_t* hb1,
                                    scalar_t* y, int lines, int length,
                                    int taps, bool positive0, bool positive1) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int out_length = length * 2;
    if (index >= lines * out_length) return;
    const int line = index / out_length, out = index - line * out_length;
    const int q = out / 4, slot = out & 3, half = taps / 2;
    const int m2 = half, pad_start = -m2, t_start = (m2 & 1) ? 2 : 3;
    int delta0 = 0, delta1 = 0, offset0 = 0, offset1 = 0;
    const scalar_t* f0 = nullptr;
    const scalar_t* f1 = nullptr;
    if (!(m2 & 1)) {
        if (slot == 0) { delta0 = positive0 ? -1 : 0; offset0 = -2; f0 = ha0 + 1;
                         delta1 = positive1 ? -1 : 0; offset1 = -2; f1 = ha1 + 1; }
        if (slot == 1) { delta0 = positive0 ? 0 : -1; offset0 = -2; f0 = hb0 + 1;
                         delta1 = positive1 ? 0 : -1; offset1 = -2; f1 = hb1 + 1; }
        if (slot == 2) { delta0 = positive0 ? -1 : 0; f0 = ha0;
                         delta1 = positive1 ? -1 : 0; f1 = ha1; }
        if (slot == 3) { delta0 = positive0 ? 0 : -1; f0 = hb0;
                         delta1 = positive1 ? 0 : -1; f1 = hb1; }
    } else {
        if (slot == 0) { delta0 = positive0 ? -1 : 0; f0 = ha0;
                         delta1 = positive1 ? -1 : 0; f1 = ha1; }
        if (slot == 1) { delta0 = positive0 ? 0 : -1; f0 = hb0;
                         delta1 = positive1 ? 0 : -1; f1 = hb1; }
        if (slot == 2) { delta0 = positive0 ? -1 : 0; f0 = ha0 + 1;
                         delta1 = positive1 ? -1 : 0; f1 = ha1 + 1; }
        if (slot == 3) { delta0 = positive0 ? 0 : -1; f0 = hb0 + 1;
                         delta1 = positive1 ? 0 : -1; f1 = hb1 + 1; }
    }
    scalar_t sum = 0;
    #pragma unroll 7
    for (int k = 0; k < half; ++k) {
        const int reverse = 2 * (half - 1 - k);
        const int source0 = t_start + 2 * (q + k) + delta0 + offset0 + pad_start;
        const int source1 = t_start + 2 * (q + k) + delta1 + offset1 + pad_start;
        sum += x0[line * length + reflect_index(source0, length)] * f0[reverse];
        sum += x1[line * length + reflect_index(source1, length)] * f1[reverse];
    }
    y[index] = sum;
}

template <typename scalar_t>
static void launch_colfilter(torch::Tensor input, torch::Tensor filter,
                             torch::Tensor output) {
    const int lines = static_cast<int>(input.size(0));
    const int length = static_cast<int>(input.size(2));
    const int taps = static_cast<int>(filter.numel());
    const int count = lines * (length + (taps % 2 == 0));
    colfilter_kernel<scalar_t><<< (count + 255) / 256, 256 >>>(
        input.data_ptr<scalar_t>(), filter.data_ptr<scalar_t>(),
        output.data_ptr<scalar_t>(), lines, length, taps);
}

template <typename scalar_t>
static void launch_colfilter_pair(torch::Tensor input, torch::Tensor h0,
                                  torch::Tensor h1, torch::Tensor y0,
                                  torch::Tensor y1) {
    const int lines = static_cast<int>(input.size(0));
    const int length = static_cast<int>(input.size(2));
    const int taps = static_cast<int>(h0.numel());
    const int count = lines * (length + (taps % 2 == 0));
    colfilter_pair_kernel<scalar_t><<< (count + 255) / 256, 256 >>>(
        input.data_ptr<scalar_t>(), h0.data_ptr<scalar_t>(), h1.data_ptr<scalar_t>(),
        y0.data_ptr<scalar_t>(), y1.data_ptr<scalar_t>(), lines, length, taps);
}

template <typename scalar_t>
static void launch_colfilter_add(torch::Tensor x0, torch::Tensor x1,
                                 torch::Tensor h0, torch::Tensor h1,
                                 torch::Tensor y) {
    const int lines = static_cast<int>(x0.size(0));
    const int length = static_cast<int>(x0.size(2));
    const int taps = static_cast<int>(h0.numel());
    const int count = lines * (length + (taps % 2 == 0));
    colfilter_add_kernel<scalar_t><<< (count + 255) / 256, 256 >>>(
        x0.data_ptr<scalar_t>(), x1.data_ptr<scalar_t>(), h0.data_ptr<scalar_t>(),
        h1.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), lines, length, taps);
}

template <typename scalar_t>
static void launch_coldfilt(torch::Tensor input, torch::Tensor ha,
                            torch::Tensor hb, torch::Tensor output, bool positive) {
    const int count = static_cast<int>(input.size(0) * input.size(2) / 2);
    coldfilt_kernel<scalar_t><<< (count + 255) / 256, 256 >>>(
        input.data_ptr<scalar_t>(), ha.data_ptr<scalar_t>(), hb.data_ptr<scalar_t>(),
        output.data_ptr<scalar_t>(), input.size(0), input.size(2), ha.numel(), positive);
}

template <typename scalar_t>
static void launch_coldfilt_pair(torch::Tensor input, torch::Tensor ha0,
                                 torch::Tensor hb0, torch::Tensor ha1,
                                 torch::Tensor hb1, torch::Tensor y0,
                                 torch::Tensor y1, bool positive0, bool positive1) {
    const int count = static_cast<int>(input.size(0) * input.size(2) / 2);
    coldfilt_pair_kernel<scalar_t><<< (count + 255) / 256, 256 >>>(
        input.data_ptr<scalar_t>(), ha0.data_ptr<scalar_t>(), hb0.data_ptr<scalar_t>(),
        ha1.data_ptr<scalar_t>(), hb1.data_ptr<scalar_t>(), y0.data_ptr<scalar_t>(),
        y1.data_ptr<scalar_t>(), input.size(0), input.size(2), ha0.numel(), positive0, positive1);
}

template <typename scalar_t>
static void launch_colifilt(torch::Tensor input, torch::Tensor ha,
                            torch::Tensor hb, torch::Tensor output, bool positive) {
    const int count = static_cast<int>(input.size(0) * input.size(2) * 2);
    colifilt_kernel_impl<scalar_t><<< (count + 255) / 256, 256 >>>(
        input.data_ptr<scalar_t>(), ha.data_ptr<scalar_t>(), hb.data_ptr<scalar_t>(),
        output.data_ptr<scalar_t>(), input.size(0), input.size(2), ha.numel(), positive);
}

template <typename scalar_t>
static void launch_colifilt_add(torch::Tensor x0, torch::Tensor x1,
                                torch::Tensor ha0, torch::Tensor hb0,
                                torch::Tensor ha1, torch::Tensor hb1,
                                torch::Tensor y, bool positive0, bool positive1) {
    const int count = static_cast<int>(x0.size(0) * x0.size(2) * 2);
    colifilt_add_kernel<scalar_t><<< (count + 255) / 256, 256 >>>(
        x0.data_ptr<scalar_t>(), x1.data_ptr<scalar_t>(), ha0.data_ptr<scalar_t>(),
        hb0.data_ptr<scalar_t>(), ha1.data_ptr<scalar_t>(), hb1.data_ptr<scalar_t>(),
        y.data_ptr<scalar_t>(), x0.size(0), x0.size(2), ha0.numel(), positive0, positive1);
}

torch::Tensor colfilter_cuda(torch::Tensor input, torch::Tensor filter) {
    TORCH_CHECK(input.is_cuda() && input.dim() == 3 && input.size(1) == 1);
    auto x = input.contiguous(), h = filter.contiguous();
    const auto out_length = x.size(2) + (h.numel() % 2 == 0);
    auto out = torch::empty({x.size(0), 1, out_length}, x.options());
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "dtcwt_colfilter_cuda", [&] { launch_colfilter<scalar_t>(x, h, out); });
    return out;
}

std::vector<torch::Tensor> colfilter_pair_cuda(torch::Tensor input, torch::Tensor h0,
                                               torch::Tensor h1) {
    TORCH_CHECK(input.is_cuda() && input.dim() == 3 && input.size(1) == 1);
    auto x = input.contiguous(), a = h0.contiguous(), b = h1.contiguous();
    const auto out_length = x.size(2) + (a.numel() % 2 == 0);
    auto y0 = torch::empty({x.size(0), 1, out_length}, x.options());
    auto y1 = torch::empty_like(y0);
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "dtcwt_colfilter_pair_cuda", [&] {
        launch_colfilter_pair<scalar_t>(x, a, b, y0, y1);
    });
    return {y0, y1};
}

torch::Tensor colfilter_add_cuda(torch::Tensor x0, torch::Tensor x1,
                                 torch::Tensor h0, torch::Tensor h1) {
    TORCH_CHECK(x0.is_cuda() && x0.dim() == 3 && x0.size(1) == 1);
    auto a = x0.contiguous(), b = x1.contiguous(), f0 = h0.contiguous(), f1 = h1.contiguous();
    TORCH_CHECK(a.sizes() == b.sizes() && f0.numel() == f1.numel());
    const auto out_length = a.size(2) + (f0.numel() % 2 == 0);
    auto out = torch::empty({a.size(0), 1, out_length}, a.options());
    AT_DISPATCH_FLOATING_TYPES(a.scalar_type(), "dtcwt_colfilter_add_cuda", [&] {
        launch_colfilter_add<scalar_t>(a, b, f0, f1, out);
    });
    return out;
}

torch::Tensor coldfilt_cuda(torch::Tensor input, torch::Tensor ha, torch::Tensor hb, bool positive) {
    TORCH_CHECK(input.is_cuda() && input.dim() == 3 && input.size(1) == 1);
    auto x = input.contiguous(), a = ha.contiguous(), b = hb.contiguous();
    auto out = torch::empty({x.size(0), 1, x.size(2) / 2}, x.options());
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "dtcwt_coldfilt_cuda", [&] { launch_coldfilt<scalar_t>(x, a, b, out, positive); });
    return out;
}

std::vector<torch::Tensor> coldfilt_pair_cuda(torch::Tensor input, torch::Tensor ha0,
                                              torch::Tensor hb0, torch::Tensor ha1,
                                              torch::Tensor hb1, bool positive0,
                                              bool positive1) {
    TORCH_CHECK(input.is_cuda() && input.dim() == 3 && input.size(1) == 1);
    auto x = input.contiguous(), a0 = ha0.contiguous(), b0 = hb0.contiguous();
    auto a1 = ha1.contiguous(), b1 = hb1.contiguous();
    auto y0 = torch::empty({x.size(0), 1, x.size(2) / 2}, x.options());
    auto y1 = torch::empty_like(y0);
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "dtcwt_coldfilt_pair_cuda", [&] {
        launch_coldfilt_pair<scalar_t>(x, a0, b0, a1, b1, y0, y1, positive0, positive1);
    });
    return {y0, y1};
}

torch::Tensor colifilt_add_cuda(torch::Tensor x0, torch::Tensor x1,
                                torch::Tensor ha0, torch::Tensor hb0,
                                torch::Tensor ha1, torch::Tensor hb1,
                                bool positive0, bool positive1) {
    TORCH_CHECK(x0.is_cuda() && x0.dim() == 3 && x0.size(1) == 1);
    auto a = x0.contiguous(), b = x1.contiguous(), f0 = ha0.contiguous(), g0 = hb0.contiguous();
    auto f1 = ha1.contiguous(), g1 = hb1.contiguous();
    TORCH_CHECK(a.sizes() == b.sizes() && f0.numel() == g0.numel() && f1.numel() == g1.numel());
    auto out = torch::empty({a.size(0), 1, a.size(2) * 2}, a.options());
    AT_DISPATCH_FLOATING_TYPES(a.scalar_type(), "dtcwt_colifilt_add_cuda", [&] {
        launch_colifilt_add<scalar_t>(a, b, f0, g0, f1, g1, out, positive0, positive1);
    });
    return out;
}

torch::Tensor colifilt_cuda(torch::Tensor input, torch::Tensor ha, torch::Tensor hb, bool positive) {
    TORCH_CHECK(input.is_cuda() && input.dim() == 3 && input.size(1) == 1);
    auto x = input.contiguous(), a = ha.contiguous(), b = hb.contiguous();
    auto out = torch::empty({x.size(0), 1, x.size(2) * 2}, x.options());
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "dtcwt_colifilt_cuda", [&] { launch_colifilt<scalar_t>(x, a, b, out, positive); });
    return out;
}
