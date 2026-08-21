#include <torch/extension.h>
#include <vector>

torch::Tensor colfilter_cuda(torch::Tensor input, torch::Tensor filter);
std::vector<torch::Tensor> colfilter_pair_cuda(torch::Tensor input, torch::Tensor h0,
                                               torch::Tensor h1);
torch::Tensor colfilter_add_cuda(torch::Tensor x0, torch::Tensor x1,
                                 torch::Tensor h0, torch::Tensor h1);
torch::Tensor coldfilt_cuda(torch::Tensor input, torch::Tensor ha,
                            torch::Tensor hb, bool positive);
std::vector<torch::Tensor> coldfilt_pair_cuda(torch::Tensor input, torch::Tensor ha0,
                                              torch::Tensor hb0, torch::Tensor ha1,
                                              torch::Tensor hb1, bool positive0,
                                              bool positive1);
torch::Tensor colifilt_add_cuda(torch::Tensor x0, torch::Tensor x1,
                                torch::Tensor ha0, torch::Tensor hb0,
                                torch::Tensor ha1, torch::Tensor hb1,
                                bool positive0, bool positive1);
torch::Tensor colifilt_cuda(torch::Tensor input, torch::Tensor ha,
                            torch::Tensor hb, bool positive);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("colfilter", &colfilter_cuda, "Fused CUDA column filter");
    m.def("colfilter_pair", &colfilter_pair_cuda, "Fused CUDA pair of column filters");
    m.def("colfilter_add", &colfilter_add_cuda, "Fused CUDA sum of two column filters");
    m.def("coldfilt", &coldfilt_cuda, "Fused CUDA decimating filter");
    m.def("coldfilt_pair", &coldfilt_pair_cuda, "Fused CUDA pair of decimating filters");
    m.def("colifilt_add", &colifilt_add_cuda, "Fused CUDA sum of two interpolating filters");
    m.def("colifilt", &colifilt_cuda, "Fused CUDA interpolating filter");
}
