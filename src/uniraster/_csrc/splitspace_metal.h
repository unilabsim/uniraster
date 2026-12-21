// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//
// Native Metal compute backend for SplitSpace. All public entry points are C ABI
// so Python can use the renderer without a PyTorch C++/Objective-C++ extension.

#pragma once

#include <stdint.h>

#if defined(__APPLE__)
#define UNIRASTER_METAL_API extern "C" __attribute__((visibility("default")))
#else
#define UNIRASTER_METAL_API extern "C"
#endif

typedef void* UniRasterMetalRenderer;

UNIRASTER_METAL_API int uniraster_metal_kernel_version(void);
UNIRASTER_METAL_API UniRasterMetalRenderer uniraster_metal_create(const char* shader_path);
UNIRASTER_METAL_API void uniraster_metal_destroy(UniRasterMetalRenderer renderer);
UNIRASTER_METAL_API const char* uniraster_metal_last_error(UniRasterMetalRenderer renderer);
UNIRASTER_METAL_API const char* uniraster_metal_device_name(UniRasterMetalRenderer renderer);
UNIRASTER_METAL_API double uniraster_metal_last_gpu_time_ms(UniRasterMetalRenderer renderer);
UNIRASTER_METAL_API uint64_t uniraster_metal_recommended_working_set(UniRasterMetalRenderer renderer);

// Rendering is synchronous. Mutable inputs may be updated in place between calls.
// Page-aligned probe and output pointers must reference allocations padded to a
// whole page; their CPU storage must outlive the native binding (until rebinding
// or renderer destruction). Unaligned inputs and outputs use native copy fallbacks.
UNIRASTER_METAL_API int uniraster_metal_render_lightfield_batch(
    UniRasterMetalRenderer renderer,
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const float* probes_pos_cm,
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    const float* poses,
    const float* cam_deg,
    void* out_frames,
    int P,
    int S,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int shadow_mode,
    int mode,
    int cams_per_world
);

UNIRASTER_METAL_API int uniraster_metal_render_gbuffer_batch(
    UniRasterMetalRenderer renderer,
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const uint8_t* bg_rgb,
    const float* bg_depth_cm,
    const float* poses,
    const float* cam_deg,
    const int* bg_indices,
    void* out_frames,
    int N_cams,
    int B_bg,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int mode,
    int cams_per_world
);


UNIRASTER_METAL_API int uniraster_metal_render_lightfield_dr_batch(
    UniRasterMetalRenderer renderer, const float* v_pos, const float* v_nrm, const float* v_col,
    const int* v_link, const int* tris, const float* probes_pos_cm, const uint8_t* probes_rgb,
    const float* probes_rad_cm, const float* poses, const float* cam_deg, const float* cam_intrinsics,
    const float* link_mat, const float* world_light, const float* world_table, void* out_frames,
    int P, int S, int N_cams, int V, int T, int L, int W, int H, float fov_deg,
    float exp_scale, int shadow_mode, int mode, int cams_per_world
);

UNIRASTER_METAL_API int uniraster_metal_render_gbuffer_dr_batch(
    UniRasterMetalRenderer renderer, const float* v_pos, const float* v_nrm, const float* v_col,
    const int* v_link, const int* tris, const uint8_t* bg_rgb, const float* bg_depth_cm,
    const float* poses, const float* cam_deg, const int* bg_indices, const float* link_mat,
    const float* world_light, const float* world_table, void* out_frames,
    int N_cams, int B_bg, int V, int T, int L, int W, int H, float fov_deg, float exp_scale,
    int mode, int cams_per_world
);

UNIRASTER_METAL_API int uniraster_metal_apply_sensor_dr_batch(
    UniRasterMetalRenderer renderer, const void* clean, void* out, const float* photo,
    const float* depth, const uint64_t* base_seeds, const uint32_t* frame_indices,
    int N_cams, int W, int H, int enable_photo, int enable_depth, int cam_offset,
    uint64_t fallback_seed, uint32_t fallback_frame
);
