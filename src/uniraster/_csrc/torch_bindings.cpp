// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//
// Optional PyTorch C++ / pybind11 bindings for custom ahead-of-time builds.
// is set. When omitted, `uniraster.ops.compiler` compiles `splitspace_kernels.cu` via `nvcc`
// automatically on first GPU launch with identical performance and zero ABI lock-in.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "splitspace_kernels.h"

namespace {

int render_lightfield_tensor(
    torch::Tensor v_pos,
    torch::Tensor v_nrm,
    torch::Tensor v_col,
    torch::Tensor v_link,
    torch::Tensor tris,
    torch::Tensor probes_pos_cm,
    torch::Tensor probes_rgb,
    torch::Tensor probes_rad_cm,
    torch::Tensor poses,
    torch::Tensor cam_deg,
    torch::Tensor cam_scratch,
    torch::Tensor pv_scratch,
    torch::Tensor tile_counts,
    torch::Tensor tile_lists,
    torch::Tensor out_frames,
    int P,
    int S,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    double fov_deg,
    double exp_scale,
    int shadow_mode,
    int mode,
    int cams_per_world
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(probes_pos_cm.device().index());
    return uniraster_cuda_render_lightfield_batch(
        v_pos.data_ptr<float>(),
        v_nrm.data_ptr<float>(),
        v_col.data_ptr<float>(),
        v_link.data_ptr<int>(),
        tris.data_ptr<int>(),
        probes_pos_cm.data_ptr<float>(),
        probes_rgb.data_ptr<uint8_t>(),
        probes_rad_cm.data_ptr<float>(),
        poses.data_ptr<float>(),
        cam_deg.data_ptr<float>(),
        reinterpret_cast<UniRasterCam*>(cam_scratch.data_ptr()),
        reinterpret_cast<UniRasterProjVert*>(pv_scratch.data_ptr()),
        tile_counts.data_ptr<int>(),
        tile_lists.data_ptr<int>(),
        out_frames.data_ptr(),
        P, S, N_cams, V, T, L, W, H,
        static_cast<float>(fov_deg),
        static_cast<float>(exp_scale),
        shadow_mode,
        mode,
        cams_per_world,
        reinterpret_cast<void*>(stream)
    );
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "UniRaster pure-CUDA SplitSpace synthesis kernels";
    m.def("kernel_version", &uniraster_cuda_kernel_version, "Return packed UniRaster CUDA kernel version.");
    m.def("render_lightfield_batch", &render_lightfield_tensor, "Fused 4-kernel SplitSpace lightfield + dynamic mesh render.");
}
