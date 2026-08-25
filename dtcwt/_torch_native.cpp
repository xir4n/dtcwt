#include <torch/extension.h>

static inline int reflect_index_cpu(int x, int length) {
    const int period = 2 * length;
    int mod = (2 * x + 1) % (2 * period);
    if (mod < 0) mod += 2 * period;
    return (mod >= period ? 2 * period - mod : mod) / 2;
}

torch::Tensor valid_convolve(torch::Tensor input, torch::Tensor filter)
{
    TORCH_CHECK(input.device().is_cpu(), "input must be on CPU");
    TORCH_CHECK(input.dim() == 3 && input.size(1) == 1,
                "input must have shape [lines, 1, length]");
    TORCH_CHECK(filter.dim() == 1, "filter must be one-dimensional");
    TORCH_CHECK(input.scalar_type() == filter.scalar_type(),
                "input and filter must have the same dtype");
    TORCH_CHECK(input.is_floating_point(), "native convolution supports floating point tensors");

    auto x = input.contiguous();
    auto h = filter.contiguous();
    const auto lines = x.size(0);
    const auto length = x.size(2);
    const auto taps = h.size(0);
    TORCH_CHECK(taps > 0 && length >= taps, "input must be at least as long as filter");
    auto output = torch::empty({lines, 1, length - taps + 1}, x.options());

    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "dtcwt_valid_convolve", [&] {
        const scalar_t* xp = x.data_ptr<scalar_t>();
        const scalar_t* hp = h.data_ptr<scalar_t>();
        scalar_t* yp = output.data_ptr<scalar_t>();
        const auto out_length = length - taps + 1;
        at::parallel_for(0, lines * out_length, 0, [&](int64_t begin, int64_t end) {
            for (int64_t index = begin; index < end; ++index) {
                const auto line = index / out_length;
                const auto position = index - line * out_length;
                scalar_t sum = 0;
                for (int64_t tap = 0; tap < taps; ++tap)
                    sum += xp[line * length + position + tap] * hp[taps - tap - 1];
                yp[index] = sum;
            }
        });
    });
    return output;
}

torch::Tensor colfilter_cpu(torch::Tensor input, torch::Tensor filter) {
    TORCH_CHECK(input.device().is_cpu() && input.dim() == 3 && input.size(1) == 1);
    auto x = input.contiguous(), h = filter.contiguous();
    const auto lines = x.size(0), length = x.size(2), taps = h.numel();
    const auto out_length = length + (taps % 2 == 0);
    auto out = torch::empty({lines, 1, out_length}, x.options());
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "dtcwt_colfilter_cpu", [&] {
        const scalar_t* xp = x.data_ptr<scalar_t>();
        const scalar_t* hp = h.data_ptr<scalar_t>();
        scalar_t* yp = out.data_ptr<scalar_t>();
        at::parallel_for(0, lines * out_length, 0, [&](int64_t begin, int64_t end) {
            for (int64_t index = begin; index < end; ++index) {
                const int64_t line = index / out_length, position = index % out_length;
                scalar_t sum = 0;
                for (int64_t k = 0; k < taps; ++k)
                    sum += xp[line * length + reflect_index_cpu(position - taps / 2 + k, length)] * hp[taps - 1 - k];
                yp[index] = sum;
            }
        });
    });
    return out;
}

torch::Tensor coldfilt_cpu(torch::Tensor input, torch::Tensor ha,
                           torch::Tensor hb, bool positive) {
    TORCH_CHECK(input.device().is_cpu() && input.dim() == 3 && input.size(1) == 1);
    auto x = input.contiguous(), a = ha.contiguous(), b = hb.contiguous();
    const auto lines = x.size(0), length = x.size(2), taps = a.numel(), half = taps / 2;
    auto out = torch::empty({lines, 1, length / 2}, x.options());
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "dtcwt_coldfilt_cpu", [&] {
        const scalar_t* xp = x.data_ptr<scalar_t>();
        const scalar_t* ap = a.data_ptr<scalar_t>();
        const scalar_t* bp = b.data_ptr<scalar_t>();
        scalar_t* yp = out.data_ptr<scalar_t>();
        at::parallel_for(0, lines * length / 2, 0, [&](int64_t begin, int64_t end) {
            for (int64_t index = begin; index < end; ++index) {
                const int64_t line = index / (length / 2), output = index % (length / 2);
                const int64_t q = output / 2;
                scalar_t ya = 0, yb = 0;
                for (int64_t k = 0; k < half; ++k) {
                    const int64_t reverse = 2 * (half - 1 - k), p = 4 * (q + k);
                    ya += xp[line * length + reflect_index_cpu(p + 4 - taps, length)] * ap[reverse];
                    ya += xp[line * length + reflect_index_cpu(p + 2 - taps, length)] * ap[reverse + 1];
                    yb += xp[line * length + reflect_index_cpu(p + 5 - taps, length)] * bp[reverse];
                    yb += xp[line * length + reflect_index_cpu(p + 3 - taps, length)] * bp[reverse + 1];
                }
                yp[index] = positive == (output % 2 == 0) ? ya : yb;
            }
        });
    });
    return out;
}

torch::Tensor colifilt_cpu(torch::Tensor input, torch::Tensor ha,
                           torch::Tensor hb, bool positive) {
    TORCH_CHECK(input.device().is_cpu() && input.dim() == 3 && input.size(1) == 1);
    auto x = input.contiguous(), a = ha.contiguous(), b = hb.contiguous();
    const auto lines = x.size(0), length = x.size(2), taps = a.numel(), half = taps / 2;
    auto out = torch::empty({lines, 1, length * 2}, x.options());
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "dtcwt_colifilt_cpu", [&] {
        const scalar_t* xp = x.data_ptr<scalar_t>();
        const scalar_t* ap = a.data_ptr<scalar_t>();
        const scalar_t* bp = b.data_ptr<scalar_t>();
        scalar_t* yp = out.data_ptr<scalar_t>();
        at::parallel_for(0, lines * length * 2, 0, [&](int64_t begin, int64_t end) {
            for (int64_t index = begin; index < end; ++index) {
                const int64_t line = index / (length * 2), output = index % (length * 2);
                const int64_t q = output / 4, slot = output & 3;
                const int64_t m2 = half, start = (m2 & 1) ? 2 : 3;
                int64_t delta = 0, offset = 0;
                const scalar_t* filter = nullptr;
                if (!(m2 & 1)) {
                    if (slot == 0) { delta = positive ? -1 : 0; offset = -2; filter = ap + 1; }
                    if (slot == 1) { delta = positive ? 0 : -1; offset = -2; filter = bp + 1; }
                    if (slot == 2) { delta = positive ? -1 : 0; filter = ap; }
                    if (slot == 3) { delta = positive ? 0 : -1; filter = bp; }
                } else {
                    if (slot == 0) { delta = positive ? -1 : 0; filter = ap; }
                    if (slot == 1) { delta = positive ? 0 : -1; filter = bp; }
                    if (slot == 2) { delta = positive ? -1 : 0; filter = ap + 1; }
                    if (slot == 3) { delta = positive ? 0 : -1; filter = bp + 1; }
                }
                scalar_t sum = 0;
                for (int64_t k = 0; k < half; ++k) {
                    const int64_t source = start + 2 * (q + k) + delta + offset - m2;
                    sum += xp[line * length + reflect_index_cpu(source, length)] * filter[2 * (half - 1 - k)];
                }
                yp[index] = sum;
            }
        });
    });
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("valid_convolve", &valid_convolve,
          "Valid FIR convolution for dtcwt line tensors");
    m.def("colfilter", &colfilter_cpu, "Fused CPU column filter");
    m.def("coldfilt", &coldfilt_cpu, "Fused CPU decimating filter");
    m.def("colifilt", &colifilt_cpu, "Fused CPU interpolating filter");
}
