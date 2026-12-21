// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//
// Pure-CUDA SplitSpace Operator Header (sm_80 / sm_86 / sm_89 / sm_90+)
// Zero graphics-API, zero Vulkan/OpenGL context, and zero hardware RT-Core dependency.

#pragma once

#include <stdint.h>

#if defined(_WIN32)
  #if defined(UNIRASTER_EXPORTS)
    #define UNIRASTER_API extern "C" __declspec(dllexport)
  #else
    #define UNIRASTER_API extern "C"
  #endif
#else
  #define UNIRASTER_API extern "C" __attribute__((visibility("default")))
#endif

#define UNIRASTER_TILE_SZ 16
#define UNIRASTER_MAX_TILE_TRIS 4096

struct __align__(16) UniRasterCam {
    float eye[3];
    float cx;
    float fwd[3];
    float cy;
    float right[3];
    float pad2;
    float up[3];
    float focal;
    int bg_idx;
    int world_idx;
    int pad3[2];
};

struct __align__(16) UniRasterProjVert {
    float sx;
    float sy;
    float inv_z;
    float z_cm;
    float r;
    float g;
    float b;
    float pad;
};

UNIRASTER_API int uniraster_cuda_create_rgb_texture(
    const void* rgba,
    int width,
    int rows,
    int pitch_bytes,
    unsigned long long* out_texture
);

UNIRASTER_API int uniraster_cuda_destroy_rgb_texture(unsigned long long texture);

// Returns packed semantic kernel version (0x000100 == v0.1.0).
UNIRASTER_API int uniraster_cuda_kernel_version();

// Mode A: Live G-Buffer SplitSpace Compositor
// Composites N_cams views of dynamic articulated links (from N_worlds = N_cams / cams_per_world)
// against pre-rendered background RGB + metric planar depth buffers in GPU HBM.
UNIRASTER_API int uniraster_cuda_render_gbuffer_batch(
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
    UniRasterCam* cam_scratch,
    UniRasterProjVert* pv_scratch,
    int* tile_counts_scratch,
    int* tile_lists_scratch,
    void* out_frames,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int mode,
    int cams_per_world,
    void* stream_ptr
);

// Mode B: Standalone 360-Degree Spherical Light-Field + Dynamic Articulated Mesh SplitSpace Operator
// RGB uses an optional hardware-filtered RGBA8 texture; zero falls back to global-memory sampling.
// Evaluates up to 5 fixed-point spherical depth-field intersections across top-3 visible scene
// capsule probes, fused in on-chip shared memory with 1/z perspective-exact dynamic triangle Z-buffering
// and N_worlds x K (cams_per_world) multi-agent 3D mutual occlusion.
UNIRASTER_API int uniraster_cuda_render_lightfield_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const float* probes_pos_cm,
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    unsigned long long rgb_texture,
    const float* poses,
    const float* cam_deg,
    UniRasterCam* cam_scratch,
    UniRasterProjVert* pv_scratch,
    int* tile_counts_scratch,
    int* tile_lists_scratch,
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
    int cams_per_world,
    void* stream_ptr
);

UNIRASTER_API int uniraster_cuda_render_gbuffer_dr_batch(
    const float* v_pos, const float* v_nrm, const float* v_col, const int* v_link, const int* tris,
    const uint8_t* bg_rgb, const float* bg_depth_cm, const float* poses, const float* cam_deg,
    const int* bg_indices, const float* link_mat_dr, const float* world_light_dr,
    const float* world_table_dr, UniRasterCam* cam_scratch, UniRasterProjVert* pv_scratch,
    int* tile_counts_scratch, int* tile_lists_scratch, void* out_frames,
    int N_cams, int V, int T, int L, int W, int H, float fov_deg, float exp_scale,
    int mode, int cams_per_world, void* stream_ptr
);

UNIRASTER_API int uniraster_cuda_render_lightfield_dr_batch(
    const float* v_pos, const float* v_nrm, const float* v_col, const int* v_link, const int* tris,
    const float* probes_pos_cm, const uint8_t* probes_rgb, const float* probes_rad_cm,
    unsigned long long rgb_texture, const float* poses, const float* cam_deg,
    const float* cam_intrinsics_dr, const float* link_mat_dr, const float* world_light_dr,
    const float* world_table_dr, UniRasterCam* cam_scratch, UniRasterProjVert* pv_scratch,
    int* tile_counts_scratch, int* tile_lists_scratch, void* out_frames,
    int P, int S, int N_cams, int V, int T, int L, int W, int H, float fov_deg,
    float exp_scale, int shadow_mode, int mode, int cams_per_world, void* stream_ptr
);

UNIRASTER_API int uniraster_cuda_apply_sensor_dr_batch(
    const void* clean_rgbd_f16, void* out_obs_rgbd_f16, const float* photo_params,
    const float* depth_params, const uint64_t* cam_base_seeds, const uint32_t* cam_frame_indices,
    int N_cams, int W, int H, int enable_photo, int enable_depth, int need_halo,
    int cam_offset, uint64_t rng_seed, uint32_t frame_idx, void* stream_ptr
);

// Hardware 3D Layered Cubemap Texture Bundle (2D block-linear RGBA8 RGB + FP16 radial meters).
UNIRASTER_API int uniraster_cuda_create_probe_cubemaps(
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    int P,
    int S,
    void** out_handle
);

UNIRASTER_API int uniraster_cuda_destroy_probe_cubemaps(void* handle);

// Mode B v4: Hardware Cubemap TMU + Zero-Parallax 1-Tap Fast Path + Adaptive Multi-Probe Early-Exit
// + Pre-Normalized SharedTriV4 + 1D Flattened Launch (>65,535 cams) + Dynamic uint16 tile_lists
// + 64-bit Vectorized FP16 RGB-D Store.
UNIRASTER_API int uniraster_cuda_render_lightfield_v4_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const float* probes_pos_cm,
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    unsigned long long rgb_texture,
    const void* cubemap_handle,
    const float* poses,
    const float* cam_deg,
    const float* cam_intrinsics_dr,
    const float* link_mat_dr,
    const float* world_light_dr,
    const float* world_table_dr,
    UniRasterCam* cam_scratch,
    UniRasterProjVert* pv_scratch,
    int* tile_counts_scratch,
    void* tile_lists_scratch,
    void* out_frames,
    int P,
    int S,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    int max_tile_tris,
    int tile_idx_u16,
    int has_tabletop,
    float fov_deg,
    float exp_scale,
    float max_depth_m,
    int shadow_mode,
    int mode,
    int cams_per_world,
    void* stream_ptr
);

// Fused UniSim Batch-Renderer Entrypoint: converts RH body poses + fixed/mounted OpenGL cameras
// directly into UniRasterCam + LH poses on GPU (eliminating ~25 PyTorch eager launches + far clamp pass),
// then executes the v4 Light-Field + Dynamic Mesh rasterizer in a single stream sequence.
// When fixed_bg_rgbd_f16 != nullptr and all_cameras_fixed != 0, fixed cameras read their exact
// pre-synthesized L2-resident FP16 RGB-D tile cache directly with zero per-frame cubemap math.
UNIRASTER_API int uniraster_cuda_render_batch_fused(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const float* probes_pos_cm,
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    unsigned long long rgb_texture,
    const void* cubemap_handle,
    const void* fixed_bg_rgbd_f16,
    const float* body_pos_w,
    const float* body_quat_w,
    const float* env_origins,
    const int* cam_body_ids,
    const float* cam_off_pos,
    const float* cam_off_quat,
    const float* cam_far_m,
    UniRasterCam* cam_scratch,
    float* packed_poses_scratch,
    UniRasterProjVert* pv_scratch,
    int* tile_counts_scratch,
    void* tile_lists_scratch,
    void* out_frames,
    int P,
    int S,
    int env_start,
    int env_count,
    int total_envs,
    int num_bodies,
    int num_cameras,
    int all_cameras_fixed,
    int V,
    int T,
    int L,
    int W,
    int H,
    int max_tile_tris,
    int tile_idx_u16,
    int has_tabletop,
    float fov_deg,
    float exp_scale,
    int shadow_mode,
    int mode,
    void* stream_ptr
);
