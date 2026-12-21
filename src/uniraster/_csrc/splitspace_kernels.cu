// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//
// UniRaster Pure-CUDA 4-Kernel SplitSpace Synthesis Operator
// ----------------------------------------------------------------------------
// Kernels:
//   1. k_build_cameras            : Builds pinhole camera basis & world_idx = cam_idx / K
//   2. k_project_and_shade_verts  : Batched SE(3) link FK + ACES PBR vertex shading
//   3. k_bin_triangles            : Lock-free atomic 16x16 screen-space tile binning
//   4. k_raster_lightfield_tiles  : Per-group Top-3 LOS probe selection + up-to-5-step fixed-point
//                                   spherical depth intersection + exact stationary-point early exit;
//                                   static/dynamic specializations with 1/z dynamic Z-buffer
//   k_project_shade_and_bin_triangles replaces stages 2+3 for triangle-soup meshes.
//   (plus k_raster_tiles for live G-Buffer SplitSpace background composition)
//
// Runs natively on non-RTX datacenter GPUs (A100/A800 sm_80, H100/H800/H20 sm_90, L40S sm_89)
// and workstation GPUs (RTX 3090 sm_86, RTX 4090 sm_89) with ZERO graphics context.

#define UNIRASTER_EXPORTS 1
#include "splitspace_kernels.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <texture_indirect_functions.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float3 f3_make(float x, float y, float z) {
    return make_float3(x, y, z);
}
__device__ __forceinline__ float3 f3_add(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__device__ __forceinline__ float3 f3_sub(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ __forceinline__ float3 f3_mul(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}
__device__ __forceinline__ float f3_dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ __forceinline__ float3 f3_cross(float3 a, float3 b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}
__device__ __forceinline__ float3 f3_norm(float3 v) {
    float inv = rsqrtf(fmaxf(f3_dot(v, v), 1e-12f));
    return f3_mul(v, inv);
}

// Left-handed cm quaternion rotation matching UE 5.8.2 TQuat::RotateVector(V):
// TT = 2*(Q x V); V' = V + W*TT + Q x TT
__device__ __forceinline__ float3 uniraster_quat_rotate(float4 q, float3 v) {
    float3 qv = make_float3(q.x, q.y, q.z);
    float3 tt = f3_mul(f3_cross(qv, v), 2.0f);
    return f3_add(v, f3_add(f3_mul(tt, q.w), f3_cross(qv, tt)));
}

__device__ __forceinline__ float aces_tonemap_linear(float x, float exp_scale) {
    x = fmaxf(x * exp_scale, 0.0f);
    float num = x * (2.51f * x + 0.03f);
    float den = x * (2.43f * x + 0.59f) + 0.14f;
    return fminf(fmaxf(num / den, 0.0f), 1.0f);
}

__device__ __forceinline__ float aces_tonemap_srgb(float x, float exp_scale) {
    return powf(aces_tonemap_linear(x, exp_scale), 1.0f / 2.2f);
}

__global__ void k_build_cameras(
    const float* __restrict__ cam_deg,      // [N_cams, 6]: cx, cy, cz (cm), pitch, yaw, roll (deg)
    const int* __restrict__ bg_indices,     // [N_cams] optional background index
    UniRasterCam* __restrict__ out_cams,    // [N_cams]
    int N_cams,
    int W,
    float fov_deg,
    int cams_per_world,
    int H,
    const float* __restrict__ cam_intrinsics_dr
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_cams) return;
    const float* c = cam_deg + i * 6;
    const float deg2rad = 3.14159265358979323846f / 180.0f;
    float sp, cp, sy, cy, sr, cr;
    sincosf(c[3] * deg2rad, &sp, &cp);
    sincosf(c[4] * deg2rad, &sy, &cy);
    sincosf(c[5] * deg2rad, &sr, &cr);

    UniRasterCam oc;
    oc.eye[0] = c[0];
    oc.eye[1] = c[1];
    oc.eye[2] = c[2];
    oc.cx = 0.5f * float(W);

    oc.fwd[0] = cp * cy;
    oc.fwd[1] = cp * sy;
    oc.fwd[2] = sp;
    oc.cy = 0.5f * float(H);

    oc.right[0] = sr * sp * cy - cr * sy;
    oc.right[1] = sr * sp * sy + cr * cy;
    oc.right[2] = -sr * cp;
    oc.pad2 = 0.0f;

    oc.up[0] = -(cr * sp * cy + sr * sy);
    oc.up[1] = cy * sr - cr * sp * sy;
    oc.up[2] = cr * cp;

    oc.focal = 0.5f * float(W) / tanf(0.5f * fov_deg * deg2rad);
    if (cam_intrinsics_dr != nullptr) {
        oc.focal = cam_intrinsics_dr[i * 3];
        oc.cx = cam_intrinsics_dr[i * 3 + 1];
        oc.cy = cam_intrinsics_dr[i * 3 + 2];
    }
    oc.bg_idx = bg_indices ? bg_indices[i] : 0;
    oc.world_idx = (cams_per_world > 1) ? (i / cams_per_world) : i;
    oc.pad3[0] = 0;
    oc.pad3[1] = 0;
    out_cams[i] = oc;
}

template <bool UNISIM_SHADING = false>
__device__ __forceinline__ UniRasterProjVert project_and_shade_vertex(
    const float* __restrict__ v_pos,
    const float* __restrict__ v_nrm,
    const float* __restrict__ v_col,
    const int* __restrict__ v_link,
    const float* __restrict__ poses,
    const UniRasterCam& cam,
    int vid,
    int L,
    int W,
    int H,
    float exp_scale,
    const float* __restrict__ link_mat_dr = nullptr,
    const float* __restrict__ world_light_dr = nullptr
) {
    int world_i = cam.world_idx;
    int lid = v_link[vid];
    const float* tf = poses + (size_t(world_i) * L + lid) * 7;
    float3 p_link = make_float3(tf[0], tf[1], tf[2]);
    float4 q_link = make_float4(tf[3], tf[4], tf[5], tf[6]);

    float3 lp = make_float3(v_pos[vid * 3 + 0], v_pos[vid * 3 + 1], v_pos[vid * 3 + 2]);
    float3 ln = make_float3(v_nrm[vid * 3 + 0], v_nrm[vid * 3 + 1], v_nrm[vid * 3 + 2]);

    float3 wp = f3_add(p_link, uniraster_quat_rotate(q_link, lp));
    float3 wn = f3_norm(uniraster_quat_rotate(q_link, ln));

    float3 eye = make_float3(cam.eye[0], cam.eye[1], cam.eye[2]);
    float3 fwd = make_float3(cam.fwd[0], cam.fwd[1], cam.fwd[2]);
    float3 right = make_float3(cam.right[0], cam.right[1], cam.right[2]);
    float3 up = make_float3(cam.up[0], cam.up[1], cam.up[2]);

    float3 rel = f3_sub(wp, eye);
    float z_cm = f3_dot(rel, fwd);

    UniRasterProjVert pv;
    pv.z_cm = z_cm;
    if (z_cm > 1.2f) {
        float inv_z = 1.0f / z_cm;
        pv.inv_z = inv_z;
        pv.sx = cam.cx + cam.focal * f3_dot(rel, right) * inv_z;
        pv.sy = cam.cy - cam.focal * f3_dot(rel, up) * inv_z;
    } else {
        pv.inv_z = 0.0f;
        pv.sx = -1e5f;
        pv.sy = -1e5f;
    }

    // View-consistent double-sided normal + Lumen-calibrated hemisphere/key/fill PBR shading
    float3 v_dir = f3_norm(f3_mul(rel, -1.0f));
    if (f3_dot(wn, v_dir) < 0.0f) {
        wn = f3_mul(wn, -1.0f);
    }

    float3 base_c = make_float3(v_col[vid * 4 + 0], v_col[vid * 4 + 1], v_col[vid * 4 + 2]);
    float rough = v_col[vid * 4 + 3];

    if (rough < -1.5f) {
        // Procedural infinite-DPI natural oak tabletop material tag (evaluated per pixel)
        pv.r = base_c.x;
        pv.g = base_c.y;
        pv.b = base_c.z;
        pv.pad = -2.0f;
        return pv;
    }
    if (link_mat_dr != nullptr) {
        const float* lm = link_mat_dr + (size_t(world_i) * L + lid) * 4;
        float mw = lm[3];
        if (mw >= 0.0f) {
            base_c = make_float3(fminf(fmaxf(lm[0], 0.0f), 1.0f), fminf(fmaxf(lm[1], 0.0f), 1.0f), fminf(fmaxf(lm[2], 0.0f), 1.0f));
            if (rough >= 0.0f) rough = fminf(fmaxf(mw, 0.03f), 0.98f);
        } else {
            base_c = make_float3(fminf(fmaxf(base_c.x * lm[0], 0.0f), 1.0f), fminf(fmaxf(base_c.y * lm[1], 0.0f), 1.0f), fminf(fmaxf(base_c.z * lm[2], 0.0f), 1.0f));
            if (rough >= 0.0f) rough = fminf(fmaxf(rough + (-mw - 1.0f), 0.03f), 0.98f);
        }
    }

    if (rough < 0.0f) {
        // Pre-baked unlit sRGB vertex color path
        pv.r = fminf(fmaxf(base_c.x, 0.0f), 1.0f);
        pv.g = fminf(fmaxf(base_c.y, 0.0f), 1.0f);
        pv.b = fminf(fmaxf(base_c.z, 0.0f), 1.0f);
        pv.pad = 0.0f;
        return pv;
    }

    float3 l_sun = UNISIM_SHADING
        ? f3_norm(make_float3(-0.48f, 0.36f, 0.80f))
        : f3_norm(make_float3(-0.48f, -0.36f, 0.80f));
    float exp_eff = exp_scale;
    if (world_light_dr != nullptr) {
        const float* wl = world_light_dr + size_t(world_i) * 4;
        l_sun = f3_norm(make_float3(wl[0], wl[1], wl[2]));
        exp_eff *= wl[3];
    }
    float3 l_fill = UNISIM_SHADING
        ? f3_norm(make_float3(0.42f, -0.55f, 0.72f))
        : f3_norm(make_float3(0.42f, 0.55f, 0.72f));

    float ndl1 = fmaxf(f3_dot(wn, l_sun), 0.0f);
    float ndl2 = fmaxf(f3_dot(wn, l_fill), 0.0f);
    float hemi = 0.5f * wn.z + 0.5f;

    float3 amb = make_float3(
        0.30f + 0.16f * hemi + 0.08f * (1.0f - hemi),
        0.31f + 0.16f * hemi + 0.06f * (1.0f - hemi),
        0.33f + 0.17f * hemi + 0.03f * (1.0f - hemi)
    );
    float diff1 = 0.68f * ndl1;
    float diff2 = 0.28f * ndl2;

    float3 h1 = f3_norm(f3_add(l_sun, v_dir));
    float spec;
    if (UNISIM_SHADING) {
        spec = 0.12f * powf(fmaxf(f3_dot(wn, h1), 0.0f), 48.0f);
    } else {
        float spec_pow = fmaxf(8.0f, 96.0f * (1.0f - rough));
        spec = (0.06f + 0.12f * (1.0f - rough)) * powf(fmaxf(f3_dot(wn, h1), 0.0f), spec_pow);
    }

    float lin_r = base_c.x * (amb.x + diff1 * 1.04f + diff2 * 0.94f) + spec;
    float lin_g = base_c.y * (amb.y + diff1 * 1.00f + diff2 * 0.97f) + spec;
    float lin_b = base_c.z * (amb.z + diff1 * 0.94f + diff2 * 1.04f) + spec;

    if (UNISIM_SHADING) {
        pv.r = aces_tonemap_linear(lin_r, exp_eff);
        pv.g = aces_tonemap_linear(lin_g, exp_eff);
        pv.b = aces_tonemap_linear(lin_b, exp_eff);
    } else {
        pv.r = aces_tonemap_srgb(lin_r, exp_eff);
        pv.g = aces_tonemap_srgb(lin_g, exp_eff);
        pv.b = aces_tonemap_srgb(lin_b, exp_eff);
    }
    pv.pad = 0.0f;
    return pv;
}

__global__ void k_project_and_shade_verts(
    const float* __restrict__ v_pos,           // [V, 3] link-local cm
    const float* __restrict__ v_nrm,           // [V, 3] link-local unit normal
    const float* __restrict__ v_col,           // [V, 4] linear r, g, b, roughness
    const int* __restrict__ v_link,            // [V] link index 0..L-1
    const float* __restrict__ poses,           // [N_worlds, L, 7] world cm + qx,qy,qz,qw
    const UniRasterCam* __restrict__ cams,     // [N_cams]
    UniRasterProjVert* __restrict__ out_pv,    // [N_cams, V]
    int N_cams,
    int V,
    int L,
    int W,
    int H,
    float exp_scale,
    const float* __restrict__ link_mat_dr = nullptr,
    const float* __restrict__ world_light_dr = nullptr
) {
    int vid = blockIdx.x * blockDim.x + threadIdx.x;
    int cam_i = blockIdx.y;
    if (vid >= V || cam_i >= N_cams) return;
    const UniRasterCam cam = cams[cam_i];
    out_pv[size_t(cam_i) * V + vid] = project_and_shade_vertex(
        v_pos, v_nrm, v_col, v_link, poses, cam, vid, L, W, H, exp_scale, link_mat_dr, world_light_dr
    );
}

__global__ void k_project_shade_and_bin_triangles(
    const float* __restrict__ v_pos,
    const float* __restrict__ v_nrm,
    const float* __restrict__ v_col,
    const int* __restrict__ v_link,
    const int* __restrict__ tris,
    const float* __restrict__ poses,
    const UniRasterCam* __restrict__ cams,
    UniRasterProjVert* __restrict__ out_pv,
    int* __restrict__ tile_counts,
    int* __restrict__ tile_lists,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    float exp_scale,
    int tiles_x,
    int tiles_y,
    const float* __restrict__ link_mat_dr = nullptr,
    const float* __restrict__ world_light_dr = nullptr
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int cam_i = blockIdx.y;
    if (tid >= T || cam_i >= N_cams) return;

    const UniRasterCam cam = cams[cam_i];
    int i0 = tris[tid * 3 + 0];
    int i1 = tris[tid * 3 + 1];
    int i2 = tris[tid * 3 + 2];
    UniRasterProjVert v0 = project_and_shade_vertex(
        v_pos, v_nrm, v_col, v_link, poses, cam, i0, L, W, H, exp_scale, link_mat_dr, world_light_dr
    );
    UniRasterProjVert v1 = project_and_shade_vertex(
        v_pos, v_nrm, v_col, v_link, poses, cam, i1, L, W, H, exp_scale, link_mat_dr, world_light_dr
    );
    UniRasterProjVert v2 = project_and_shade_vertex(
        v_pos, v_nrm, v_col, v_link, poses, cam, i2, L, W, H, exp_scale, link_mat_dr, world_light_dr
    );

    if (v0.z_cm <= 1.2f || v1.z_cm <= 1.2f || v2.z_cm <= 1.2f) return;

    float area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v1.sy - v0.sy) * (v2.sx - v0.sx);
    if (fabsf(area) < 1e-4f) return;

    float min_x = fminf(v0.sx, fminf(v1.sx, v2.sx));
    float max_x = fmaxf(v0.sx, fmaxf(v1.sx, v2.sx));
    float min_y = fminf(v0.sy, fminf(v1.sy, v2.sy));
    float max_y = fmaxf(v0.sy, fmaxf(v1.sy, v2.sy));

    if (max_x < 0.0f || min_x >= float(W) || max_y < 0.0f || min_y >= float(H)) return;

    UniRasterProjVert* pv = out_pv + size_t(cam_i) * V;
    pv[i0] = v0;
    pv[i1] = v1;
    pv[i2] = v2;

    int tx0 = max(0, int(floorf(min_x)) / UNIRASTER_TILE_SZ);
    int tx1 = min(tiles_x - 1, int(floorf(max_x)) / UNIRASTER_TILE_SZ);
    int ty0 = max(0, int(floorf(min_y)) / UNIRASTER_TILE_SZ);
    int ty1 = min(tiles_y - 1, int(floorf(max_y)) / UNIRASTER_TILE_SZ);

    int num_tiles = tiles_x * tiles_y;
    size_t env_tile_base = size_t(cam_i) * num_tiles;

    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            size_t flat_tile = env_tile_base + ty * tiles_x + tx;
            int slot = atomicAdd(&tile_counts[flat_tile], 1);
            if (slot < UNIRASTER_MAX_TILE_TRIS) {
                tile_lists[flat_tile * UNIRASTER_MAX_TILE_TRIS + slot] = tid;
            }
        }
    }
}

__global__ void k_bin_triangles(
    const int* __restrict__ tris,                  // [T, 3]
    const UniRasterProjVert* __restrict__ pv_all,  // [N_cams, V]
    int* __restrict__ tile_counts,                 // [N_cams * num_tiles]
    int* __restrict__ tile_lists,                  // [N_cams * num_tiles * UNIRASTER_MAX_TILE_TRIS]
    int N_cams,
    int V,
    int T,
    int W,
    int H,
    int tiles_x,
    int tiles_y
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int cam_i = blockIdx.y;
    if (tid >= T || cam_i >= N_cams) return;

    const UniRasterProjVert* pv = pv_all + size_t(cam_i) * V;
    int i0 = tris[tid * 3 + 0];
    int i1 = tris[tid * 3 + 1];
    int i2 = tris[tid * 3 + 2];

    UniRasterProjVert v0 = pv[i0];
    UniRasterProjVert v1 = pv[i1];
    UniRasterProjVert v2 = pv[i2];

    if (v0.z_cm <= 1.2f || v1.z_cm <= 1.2f || v2.z_cm <= 1.2f) return;

    float area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v1.sy - v0.sy) * (v2.sx - v0.sx);
    if (fabsf(area) < 1e-4f) return;

    float min_x = fminf(v0.sx, fminf(v1.sx, v2.sx));
    float max_x = fmaxf(v0.sx, fmaxf(v1.sx, v2.sx));
    float min_y = fminf(v0.sy, fminf(v1.sy, v2.sy));
    float max_y = fmaxf(v0.sy, fmaxf(v1.sy, v2.sy));

    if (max_x < 0.0f || min_x >= float(W) || max_y < 0.0f || min_y >= float(H)) return;

    int tx0 = max(0, int(floorf(min_x)) / UNIRASTER_TILE_SZ);
    int tx1 = min(tiles_x - 1, int(floorf(max_x)) / UNIRASTER_TILE_SZ);
    int ty0 = max(0, int(floorf(min_y)) / UNIRASTER_TILE_SZ);
    int ty1 = min(tiles_y - 1, int(floorf(max_y)) / UNIRASTER_TILE_SZ);

    int num_tiles = tiles_x * tiles_y;
    size_t env_tile_base = size_t(cam_i) * num_tiles;

    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            size_t flat_tile = env_tile_base + ty * tiles_x + tx;
            int slot = atomicAdd(&tile_counts[flat_tile], 1);
            if (slot < UNIRASTER_MAX_TILE_TRIS) {
                tile_lists[flat_tile * UNIRASTER_MAX_TILE_TRIS + slot] = tid;
            }
        }
    }
}

struct SharedTri {
    float x0, y0, z0, r0, g0, b0;
    float x1, y1, z1, r1, g1, b1;
    float x2, y2, z2, r2, g2, b2;
    float inv_area;
    float mat;
};

__device__ __forceinline__ float hash2d_oak(float x, float y) {
    float h = sinf(x * 127.1f + y * 311.7f) * 43758.5453f;
    return h - floorf(h);
}

__device__ __forceinline__ float vnoise2d_oak(float x, float y) {
    float ix = floorf(x), iy = floorf(y);
    float fx = x - ix, fy = y - iy;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float a = hash2d_oak(ix, iy);
    float b = hash2d_oak(ix + 1.0f, iy);
    float c = hash2d_oak(ix, iy + 1.0f);
    float d = hash2d_oak(ix + 1.0f, iy + 1.0f);
    return (a * (1.0f - ux) + b * ux) * (1.0f - uy) + (c * (1.0f - ux) + d * ux) * uy;
}

__device__ __forceinline__ float3 eval_natural_oak_wood_srgb(float wx_cm, float wy_cm, float shade_mul) {
    float u = wx_cm + 30.0f;
    float v = wy_cm + 140.0f;
    float plank_w = 24.0f;
    float pid = floorf(v / plank_w);
    float v_loc = v - pid * plank_w - 0.5f * plank_w;

    float p_seed = hash2d_oak(pid * 3.7f, 1.9f);
    float u_off = u + p_seed * 95.0f;
    float n1 = vnoise2d_oak(u_off * 0.048f, v * 0.20f);
    float n2 = vnoise2d_oak(u_off * 0.16f, v * 0.65f);
    float n3 = vnoise2d_oak(u_off * 0.72f, v * 5.20f);
    float n4 = vnoise2d_oak(u_off * 2.10f, v * 16.5f);
    float warp = (n1 - 0.5f) * 2.5f + (n2 - 0.5f) * 0.80f;

    float cx_arch = (p_seed - 0.5f) * 9.5f;
    float rad = sqrtf((v_loc - cx_arch) * (v_loc - cx_arch) * 1.85f + (u_off * 0.078f) * (u_off * 0.078f) + 6.0f) + warp;
    float ring_wave = 0.5f + 0.5f * sinf(rad * 3.45f);
    float ring = powf(fminf(fmaxf(ring_wave, 0.0f), 1.0f), 0.60f);
    float fine_fibers = 0.5f + 0.5f * sinf(v * 10.5f + warp * 3.4f + n3 * 2.1f);
    float micro_pores = (n4 < 0.24f) ? (0.72f + 1.15f * n4) : 1.0f;
    float grain_t = fminf(fmaxf(0.68f * ring + 0.20f * fine_fibers + 0.12f * n2, 0.0f), 1.0f);

    float plank_tint = (0.985f + 0.03f * p_seed) * (0.94f + 0.06f * micro_pores);
    float3 c_dark = make_float3(0.66f, 0.49f, 0.30f);
    float3 c_lite = make_float3(0.86f, 0.72f, 0.52f);
    float r = (c_dark.x + (c_lite.x - c_dark.x) * grain_t) * plank_tint * shade_mul;
    float g = (c_dark.y + (c_lite.y - c_dark.y) * grain_t) * plank_tint * shade_mul;
    float b = (c_dark.z + (c_lite.z - c_dark.z) * grain_t) * plank_tint * shade_mul;
    return make_float3(fminf(fmaxf(r, 0.0f), 1.0f), fminf(fmaxf(g, 0.0f), 1.0f), fminf(fmaxf(b, 0.0f), 1.0f));
}

// Per-world 3D world-space procedural tabletop surface DR (4 material families, 0 texture VRAM):
// tbl_dr[0]: style (0=wood planks, 1=matte ESD lab pad, 2=2-tone checkerboard, 3=terrazzo/granite stone)
// tbl_dr[1..2]: spatial seed offset (off_u, off_v) + derived 2D orientation
// tbl_dr[3]: frequency scale multiplier
// tbl_dr[4..6]: base sRGB color (r, g, b)
// tbl_dr[7]: pattern contrast [0.05 .. 1.6]
__device__ __forceinline__ float3 eval_dr_tabletop_srgb(
    float wx_cm, float wy_cm, float shade_mul, const float* __restrict__ tbl_dr
) {
    int style = int(tbl_dr[0] + 0.5f);
    float off_u = tbl_dr[1];
    float off_v = tbl_dr[2];
    float sc = fmaxf(tbl_dr[3], 0.20f);
    float3 c_base = make_float3(tbl_dr[4], tbl_dr[5], tbl_dr[6]);
    float contrast = fminf(fmaxf(tbl_dr[7], 0.05f), 1.6f);

    float theta = (hash2d_oak(off_u * 0.037f, off_v * 0.053f) - 0.5f) * 3.14159265f;
    float st, ct;
    sincosf(theta, &st, &ct);
    float ru = (wx_cm * ct - wy_cm * st) * sc + off_u;
    float rv = (wx_cm * st + wy_cm * ct) * sc + off_v;

    float3 rgb = c_base;
    if (style == 0) {
        float plank_w = 22.0f;
        float pid = floorf(rv / plank_w);
        float v_loc = rv - pid * plank_w - 0.5f * plank_w;
        float p_seed = hash2d_oak(pid * 3.7f + off_u * 0.01f, 1.9f);
        float u_off = ru + p_seed * 95.0f;
        float n1 = vnoise2d_oak(u_off * 0.048f, rv * 0.20f);
        float n2 = vnoise2d_oak(u_off * 0.16f, rv * 0.65f);
        float n3 = vnoise2d_oak(u_off * 0.72f, rv * 5.20f);
        float warp = (n1 - 0.5f) * 2.5f + (n2 - 0.5f) * 0.80f;
        float cx_arch = (p_seed - 0.5f) * 9.5f;
        float rad = sqrtf((v_loc - cx_arch) * (v_loc - cx_arch) * 1.85f + (u_off * 0.078f) * (u_off * 0.078f) + 6.0f) + warp;
        float ring = powf(fminf(fmaxf(0.5f + 0.5f * sinf(rad * 3.45f), 0.0f), 1.0f), 0.60f);
        float fibers = 0.5f + 0.5f * sinf(rv * 10.5f + warp * 3.4f + n3 * 2.1f);
        float grain_t = fminf(fmaxf(0.68f * ring + 0.20f * fibers + 0.12f * n2, 0.0f), 1.0f);
        float plank_tint = 0.96f + 0.07f * p_seed;
        float lo = fmaxf(0.15f, 1.0f - 0.26f * contrast);
        float hi = 1.0f + 0.22f * contrast;
        float m = (lo + (hi - lo) * grain_t) * plank_tint;
        rgb = f3_mul(c_base, m);
    } else if (style == 1) {
        float micro = vnoise2d_oak(ru * 1.65f, rv * 1.65f);
        float macro = vnoise2d_oak(ru * 0.055f, rv * 0.055f);
        float m = 1.0f + contrast * (0.09f * (micro - 0.5f) + 0.14f * (macro - 0.5f));
        rgb = f3_mul(c_base, m);
    } else if (style == 2) {
        float cell_cm = 11.0f;
        float gx = ru / cell_cm;
        float gy = rv / cell_cm;
        float fx = gx - floorf(gx);
        float fy = gy - floorf(gy);
        float ax = fminf(fx, 1.0f - fx);
        float ay = fminf(fy, 1.0f - fy);
        float edge = fminf(fmaxf(fminf(ax, ay) * 18.0f, 0.0f), 1.0f);
        float parity = fmodf(fabsf(floorf(gx) + floorf(gy)), 2.0f);
        float pat = 0.5f + (parity - 0.5f) * edge;
        float grain = 0.97f + 0.06f * vnoise2d_oak(ru * 1.1f, rv * 1.1f);
        float lo = fmaxf(0.10f, 1.0f - 0.45f * contrast);
        float hi = 1.0f + 0.30f * contrast;
        float m = (lo + (hi - lo) * pat) * grain;
        rgb = f3_mul(c_base, m);
    } else {
        float n1 = vnoise2d_oak(ru * 0.22f, rv * 0.22f);
        float n2 = vnoise2d_oak(ru * 0.85f, rv * 0.85f);
        float n3 = vnoise2d_oak(ru * 2.90f, rv * 2.90f);
        float fbm = 0.50f * n1 + 0.32f * n2 + 0.18f * n3;
        float chip_hi = (n3 > 0.78f) ? 0.22f : 0.0f;
        float chip_lo = (n2 < 0.20f && n3 < 0.35f) ? -0.20f : 0.0f;
        float m = 1.0f + contrast * ((fbm - 0.5f) * 0.45f + chip_hi + chip_lo);
        rgb = f3_mul(c_base, m);
    }

    return make_float3(
        fminf(fmaxf(rgb.x * shade_mul, 0.0f), 1.0f),
        fminf(fmaxf(rgb.y * shade_mul, 0.0f), 1.0f),
        fminf(fmaxf(rgb.z * shade_mul, 0.0f), 1.0f)
    );
}

__global__ void k_raster_tiles(
    const uint8_t* __restrict__ bg_rgb,            // [B_bg, H, W, 3] sRGB uint8
    const float* __restrict__ bg_depth_cm,         // [B_bg, H, W] planar depth cm
    const UniRasterCam* __restrict__ cams,         // [N_cams]
    const float* __restrict__ poses,               // [N_worlds, L, 7]
    const int* __restrict__ tris,                  // [T, 3]
    const UniRasterProjVert* __restrict__ pv_all,  // [N_cams, V]
    const int* __restrict__ tile_counts,           // [N_cams * num_tiles]
    const int* __restrict__ tile_lists,            // [N_cams * num_tiles * UNIRASTER_MAX_TILE_TRIS]
    uint8_t* __restrict__ out_rgb_u8,              // [N_cams, H, W, 3] if mode == 0
    __half* __restrict__ out_rgbd_f16,             // [N_cams, H, W, 4] if mode == 1
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    int tiles_x,
    int tiles_y,
    int mode,
    const float* __restrict__ world_table_dr = nullptr
) {
    __shared__ SharedTri s_tris[32];

    int tile_idx = blockIdx.x;
    int cam_i = blockIdx.y;
    int tx = tile_idx % tiles_x;
    int ty = tile_idx / tiles_x;

    int px = tx * UNIRASTER_TILE_SZ + threadIdx.x;
    int py = ty * UNIRASTER_TILE_SZ + threadIdx.y;
    int lin_tid = threadIdx.y * UNIRASTER_TILE_SZ + threadIdx.x;
    bool valid_px = (px < W && py < H);

    UniRasterCam cam = cams[cam_i];
    int world_i = cam.world_idx;
    int bg_i = cam.bg_idx;
    size_t bg_px_off = (size_t(bg_i) * H + min(py, H - 1)) * W + min(px, W - 1);

    float best_r = 0.0f, best_g = 0.0f, best_b = 0.0f;
    float best_z = 1e9f;
    float best_mat = 0.0f;

    if (valid_px) {
        best_r = float(bg_rgb[bg_px_off * 3 + 0]) * (1.0f / 255.0f);
        best_g = float(bg_rgb[bg_px_off * 3 + 1]) * (1.0f / 255.0f);
        best_b = float(bg_rgb[bg_px_off * 3 + 2]) * (1.0f / 255.0f);
        float dz = bg_depth_cm[bg_px_off];
        best_z = (dz > 1.0f) ? dz : 1e9f;

        if (best_z < 380.0f && L >= 12) {
            float rx = (float(px) + 0.5f - cam.cx) / cam.focal;
            float ry = (cam.cy - (float(py) + 0.5f)) / cam.focal;
            float3 w_pt = make_float3(
                cam.eye[0] + best_z * (cam.fwd[0] + rx * cam.right[0] + ry * cam.up[0]),
                cam.eye[1] + best_z * (cam.fwd[1] + rx * cam.right[1] + ry * cam.up[1]),
                cam.eye[2] + best_z * (cam.fwd[2] + rx * cam.right[2] + ry * cam.up[2])
            );
            const float* env_tf = poses + size_t(world_i) * L * 7;
            float sh_atten = 1.0f;
            const int caster_ids[4] = {0, 6, 8, 11};
            const float caster_rad[4] = {9.5f, 7.5f, 6.8f, 5.2f};
            for (int ci = 0; ci < 4; ++ci) {
                const float* ctf = env_tf + caster_ids[ci] * 7;
                float dz_c = ctf[2] - w_pt.z;
                if (dz_c > -1.5f && dz_c < 55.0f) {
                    float sx_proj = ctf[0] + 0.22f * fmaxf(dz_c, 0.0f);
                    float sy_proj = ctf[1] + 0.16f * fmaxf(dz_c, 0.0f);
                    float dx = w_pt.x - sx_proj;
                    float dy = w_pt.y - sy_proj;
                    float r_eff = caster_rad[ci] + 0.14f * fmaxf(dz_c, 0.0f);
                    float d2 = (dx * dx + dy * dy) / (r_eff * r_eff);
                    if (d2 < 1.8f) {
                        float strength = (ci == 3 ? 0.34f : 0.22f) * expf(-1.6f * d2) / (1.0f + 0.03f * fmaxf(dz_c, 0.0f));
                        sh_atten *= (1.0f - strength);
                    }
                }
            }
            best_r *= sh_atten;
            best_g *= sh_atten;
            best_b *= (sh_atten * 0.98f + 0.02f);
        }
    }

    int num_tiles = tiles_x * tiles_y;
    size_t flat_tile = size_t(cam_i) * num_tiles + tile_idx;
    // Truncated tile lists are not depth-safe; overflow tiles scan the full triangle set.
    bool tile_overflow = tile_counts[flat_tile] > UNIRASTER_MAX_TILE_TRIS;
    int count = tile_overflow ? T : min(tile_counts[flat_tile], UNIRASTER_MAX_TILE_TRIS);
    const UniRasterProjVert* pv = pv_all + size_t(cam_i) * V;

    float sample_x = float(px) + 0.5f;
    float sample_y = float(py) + 0.5f;

    for (int base = 0; base < count; base += 32) {
        int chunk = min(32, count - base);
        if (lin_tid < chunk) {
            int tri_id = tile_overflow ? base + lin_tid : tile_lists[flat_tile * UNIRASTER_MAX_TILE_TRIS + base + lin_tid];
            UniRasterProjVert a = pv[tris[tri_id * 3 + 0]];
            UniRasterProjVert b = pv[tris[tri_id * 3 + 1]];
            UniRasterProjVert c = pv[tris[tri_id * 3 + 2]];
            float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
            SharedTri st;
            if (area < 0.0f) {
                UniRasterProjVert tmp = b; b = c; c = tmp;
                area = -area;
            }
            st.x0 = a.sx; st.y0 = a.sy; st.z0 = a.inv_z; st.r0 = a.r; st.g0 = a.g; st.b0 = a.b;
            st.x1 = b.sx; st.y1 = b.sy; st.z1 = b.inv_z; st.r1 = b.r; st.g1 = b.g; st.b1 = b.b;
            st.x2 = c.sx; st.y2 = c.sy; st.z2 = c.inv_z; st.r2 = c.r; st.g2 = c.g; st.b2 = c.b;
            st.inv_area = (area > 1e-6f) ? (1.0f / area) : 0.0f;
            st.mat = (a.pad < -1.5f && b.pad < -1.5f && c.pad < -1.5f) ? -2.0f : 0.0f;
            s_tris[lin_tid] = st;
        }
        __syncthreads();

        if (valid_px) {
            #pragma unroll 4
            for (int k = 0; k < chunk; ++k) {
                const SharedTri& t = s_tris[k];
                if (t.inv_area == 0.0f) continue;
                float w0 = (t.x2 - t.x1) * (sample_y - t.y1) - (t.y2 - t.y1) * (sample_x - t.x1);
                float w1 = (t.x0 - t.x2) * (sample_y - t.y2) - (t.y0 - t.y2) * (sample_x - t.x2);
                float w2 = (t.x1 - t.x0) * (sample_y - t.y0) - (t.y1 - t.y0) * (sample_x - t.x0);
                float edge_tolerance = 1e-6f / t.inv_area;
                if (w0 >= -edge_tolerance && w1 >= -edge_tolerance && w2 >= -edge_tolerance) {
                    w0 *= t.inv_area;
                    w1 *= t.inv_area;
                    w2 *= t.inv_area;
                    float iz = w0 * t.z0 + w1 * t.z1 + w2 * t.z2;
                    if (iz > 1e-6f) {
                        float z_cm = 1.0f / iz;
                        if (z_cm < best_z) {
                            best_z = z_cm;
                            best_r = w0 * t.r0 + w1 * t.r1 + w2 * t.r2;
                            best_g = w0 * t.g0 + w1 * t.g1 + w2 * t.g2;
                            best_b = w0 * t.b0 + w1 * t.b1 + w2 * t.b2;
                            best_mat = t.mat;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!valid_px) return;
    if (best_mat < -1.5f && best_z < 1e7f) {
        float rx_o = (float(px) + 0.5f - cam.cx) / cam.focal;
        float ry_o = (cam.cy - (float(py) + 0.5f)) / cam.focal;
        float3 hit_w = make_float3(
            cam.eye[0] + best_z * (cam.fwd[0] + rx_o * cam.right[0] + ry_o * cam.up[0]),
            cam.eye[1] + best_z * (cam.fwd[1] + rx_o * cam.right[1] + ry_o * cam.up[1]),
            cam.eye[2] + best_z * (cam.fwd[2] + rx_o * cam.right[2] + ry_o * cam.up[2])
        );
        float ao = 1.0f;
        if (L >= 2) {
            const float* env_tf = poses + size_t(world_i) * L * 7;
            int l_max = (L > 2) ? (L - 1) : L;
            for (int lid = 1; lid < l_max; ++lid) {
                const float* ctf = env_tf + lid * 7;
                float dz_above = ctf[2] - hit_w.z;
                if (dz_above > 0.35f && dz_above < 16.0f) {
                    float dx_o = hit_w.x - (ctf[0] + 0.18f * dz_above);
                    float dy_o = hit_w.y - (ctf[1] + 0.12f * dz_above);
                    float d2_o = (dx_o * dx_o + dy_o * dy_o) * (1.0f / 30.0f);
                    if (d2_o < 3.0f) {
                        float h_w = expf(-dz_above * 0.13f);
                        ao *= (1.0f - 0.17f * h_w * expf(-d2_o));
                    }
                }
            }
            ao = fmaxf(ao, 0.68f);
        }
        float vign = 1.03f - 0.0005f * sqrtf((hit_w.x - 50.0f) * (hit_w.x - 50.0f) + hit_w.y * hit_w.y);
        vign = fminf(fmaxf(vign, 0.88f), 1.04f);
        float3 oak_c = world_table_dr != nullptr ? eval_dr_tabletop_srgb(hit_w.x, hit_w.y, ao * vign, world_table_dr + size_t(world_i) * 8) : eval_natural_oak_wood_srgb(hit_w.x, hit_w.y, ao * vign);
        best_r = oak_c.x;
        best_g = oak_c.y;
        best_b = oak_c.z;
    }
    size_t out_px = (size_t(cam_i) * H + py) * W + px;
    if (mode == 0) {
        out_rgb_u8[out_px * 3 + 0] = uint8_t(fminf(fmaxf(best_r * 255.0f + 0.5f, 0.0f), 255.0f));
        out_rgb_u8[out_px * 3 + 1] = uint8_t(fminf(fmaxf(best_g * 255.0f + 0.5f, 0.0f), 255.0f));
        out_rgb_u8[out_px * 3 + 2] = uint8_t(fminf(fmaxf(best_b * 255.0f + 0.5f, 0.0f), 255.0f));
    } else {
        out_rgbd_f16[out_px * 4 + 0] = __float2half(best_r);
        out_rgbd_f16[out_px * 4 + 1] = __float2half(best_g);
        out_rgbd_f16[out_px * 4 + 2] = __float2half(best_b);
        float d_m = (best_z < 1e8f) ? (best_z * 0.01f) : 0.0f;
        out_rgbd_f16[out_px * 4 + 3] = __float2half(d_m);
    }
}

// ============================================================================
// Multi-Probe 360-Degree Spherical Light-Field + Dynamic Mesh Fusion Kernel
// ============================================================================

__device__ __forceinline__ void dir_to_cubemap_uv(float3 d, int S, int& face, float& fx, float& fy) {
    float ax = fabsf(d.x), ay = fabsf(d.y), az = fabsf(d.z);
    float rx, ry;
    if (ax >= ay && ax >= az) {
        float inv = 1.0f / fmaxf(ax, 1e-6f);
        if (d.x >= 0.0f) { face = 0; rx =  d.y * inv; ry = d.z * inv; }
        else             { face = 1; rx = -d.y * inv; ry = d.z * inv; }
    } else if (ay >= ax && ay >= az) {
        float inv = 1.0f / fmaxf(ay, 1e-6f);
        if (d.y >= 0.0f) { face = 2; rx = -d.x * inv; ry = d.z * inv; }
        else             { face = 3; rx =  d.x * inv; ry = d.z * inv; }
    } else {
        float inv = 1.0f / fmaxf(az, 1e-6f);
        if (d.z >= 0.0f) { face = 4; rx =  d.y * inv; ry = -d.x * inv; }
        else             { face = 5; rx =  d.y * inv; ry =  d.x * inv; }
    }
    float hs = 0.5f * float(S);
    fx = fminf(fmaxf(hs * (1.0f + rx) - 0.5f, 0.0f), float(S - 1) - 1e-4f);
    fy = fminf(fmaxf(hs * (1.0f - ry) - 0.5f, 0.0f), float(S - 1) - 1e-4f);
}

__device__ __forceinline__ float sample_probe_depth_nn(
    const float* __restrict__ probes_rad_cm, int p_idx, int S, float3 dir
) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    int ix = min(max(int(fx + 0.5f), 0), S - 1);
    int iy = min(max(int(fy + 0.5f), 0), S - 1);
    size_t idx = ((size_t(p_idx) * 6 + face) * S + iy) * S + ix;
    return probes_rad_cm[idx];
}

__device__ __forceinline__ float sample_probe_depth_bilin(
    const float* __restrict__ probe_rad_cm, int S, float3 dir
) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    int x0 = int(fx), y0 = int(fy);
    int x1 = min(x0 + 1, S - 1), y1 = min(y0 + 1, S - 1);
    float wx = fx - float(x0), wy = fy - float(y0);
    size_t base = size_t(face) * S * S;
    float d00 = probe_rad_cm[base + y0 * S + x0];
    float d10 = probe_rad_cm[base + y0 * S + x1];
    float d01 = probe_rad_cm[base + y1 * S + x0];
    float d11 = probe_rad_cm[base + y1 * S + x1];
    // Edge-preserving depth interpolation across occlusion discontinuities
    float d_min = fminf(fminf(d00, d10), fminf(d01, d11));
    float d_max = fmaxf(fmaxf(d00, d10), fmaxf(d01, d11));
    if (d_max - d_min > 85.0f) {
        int ix = min(max(int(fx + 0.5f), 0), S - 1);
        int iy = min(max(int(fy + 0.5f), 0), S - 1);
        return probe_rad_cm[base + iy * S + ix];
    }
    return (1.0f - wx) * (1.0f - wy) * d00 + wx * (1.0f - wy) * d10 + (1.0f - wx) * wy * d01 + wx * wy * d11;
}

__device__ __forceinline__ void sample_probe_rgbd_bilin(
    const uint8_t* __restrict__ probe_rgb,
    const float* __restrict__ probe_rad_cm,
    cudaTextureObject_t rgb_texture,
    int p_idx,
    int texture_rows,
    int S,
    float3 dir,
    float3& out_rgb,
    float& out_depth
) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    int x0 = int(fx), y0 = int(fy);
    int x1 = min(x0 + 1, S - 1), y1 = min(y0 + 1, S - 1);
    float wx = fx - float(x0), wy = fy - float(y0);
    size_t base = size_t(face) * S * S;
    size_t i00 = base + y0 * S + x0;
    size_t i10 = base + y0 * S + x1;
    size_t i01 = base + y1 * S + x0;
    size_t i11 = base + y1 * S + x1;
    float d00 = probe_rad_cm[i00];
    float d10 = probe_rad_cm[i10];
    float d01 = probe_rad_cm[i01];
    float d11 = probe_rad_cm[i11];
    float d_min = fminf(fminf(d00, d10), fminf(d01, d11));
    float d_max = fmaxf(fmaxf(d00, d10), fmaxf(d01, d11));
    if (d_max - d_min > 85.0f) {
        int ix = min(max(int(fx + 0.5f), 0), S - 1);
        int iy = min(max(int(fy + 0.5f), 0), S - 1);
        out_depth = probe_rad_cm[base + iy * S + ix];
    } else {
        out_depth = (1.0f - wx) * (1.0f - wy) * d00 + wx * (1.0f - wy) * d10 + (1.0f - wx) * wy * d01 + wx * wy * d11;
    }
    if (rgb_texture != 0) {
        float u = (fx + 0.5f) / float(S);
        float row = float((p_idx * 6 + face) * S) + fy;
        float v = (row + 0.5f) / float(texture_rows);
        float4 c = tex2D<float4>(rgb_texture, u, v);
        out_rgb = make_float3(c.x, c.y, c.z);
    } else {
        const uint8_t* p00 = probe_rgb + i00 * 3;
        const uint8_t* p10 = probe_rgb + i10 * 3;
        const uint8_t* p01 = probe_rgb + i01 * 3;
        const uint8_t* p11 = probe_rgb + i11 * 3;
        float w00 = (1.0f - wx) * (1.0f - wy);
        float w10 = wx * (1.0f - wy);
        float w01 = (1.0f - wx) * wy;
        float w11 = wx * wy;
        const float inv255 = 1.0f / 255.0f;
        out_rgb = make_float3(
            (w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0]) * inv255,
            (w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1]) * inv255,
            (w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2]) * inv255
        );
    }
}

__device__ __forceinline__ void trace_single_probe(
    const uint8_t* __restrict__ probe_rgb,
    const float* __restrict__ probe_rad_cm,
    cudaTextureObject_t rgb_texture,
    int p_idx,
    int texture_rows,
    float3 P_k,
    int S,
    float3 eye,
    float3 d,
    float t_seed,
    float3& out_rgb,
    float& out_t,
    float& out_rel_err
) {
    float t = fmaxf(1.5f, t_seed);
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        float3 X = f3_add(eye, f3_mul(d, t));
        float3 u = f3_sub(X, P_k);
        float r_s = sample_probe_depth_bilin(probe_rad_cm, S, u);
        float u2 = f3_dot(u, u);
        float inv_u = rsqrtf(fmaxf(u2, 1e-12f));
        float3 S_pt = f3_add(P_k, f3_mul(f3_mul(u, inv_u), r_s));
        float t_next = fmaxf(1.5f, f3_dot(f3_sub(S_pt, eye), d));
        if ((it == 1 || it == 3) && __all_sync(__activemask(), t_next == t)) {
            t = t_next;
            break;
        }
        t = t_next;
    }
    float3 X_fin = f3_add(eye, f3_mul(d, t));
    float3 u_fin = f3_sub(X_fin, P_k);
    float r_act = sqrtf(fmaxf(f3_dot(u_fin, u_fin), 1.0f));
    float r_prb;
    sample_probe_rgbd_bilin(probe_rgb, probe_rad_cm, rgb_texture, p_idx, texture_rows, S, u_fin, out_rgb, r_prb);
    out_rel_err = fabsf(r_act - r_prb) / fmaxf(fminf(r_act, r_prb), 40.0f);
    out_t = t;
}

template <bool HAS_DYNAMIC>
__global__ void k_raster_lightfield_tiles(
    const float* __restrict__ probes_pos_cm,       // [P, 3] world cm
    const uint8_t* __restrict__ probes_rgb,        // [P, 6, S, S, 3] sRGB uint8
    const float* __restrict__ probes_rad_cm,       // [P, 6, S, S] radial distance cm
    cudaTextureObject_t rgb_texture,
    const UniRasterCam* __restrict__ cams,         // [N_cams]
    const float* __restrict__ poses,               // [N_worlds, L, 7]
    const int* __restrict__ tris,                  // [T, 3]
    const UniRasterProjVert* __restrict__ pv_all,  // [N_cams, V]
    const int* __restrict__ tile_counts,           // [N_cams * num_tiles]
    const int* __restrict__ tile_lists,            // [N_cams * num_tiles * UNIRASTER_MAX_TILE_TRIS]
    uint8_t* __restrict__ out_rgb_u8,              // [N_cams, H, W, 3] if mode == 0
    __half* __restrict__ out_rgbd_f16,             // [N_cams, H, W, 4] if mode == 1
    int P,
    int S,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    int tiles_x,
    int tiles_y,
    int shadow_mode,
    int mode,
    int tiles_per_group,
    const float* __restrict__ world_table_dr = nullptr
) {
    __shared__ SharedTri s_tris[HAS_DYNAMIC ? 32 : 1];
    __shared__ int s_pidx[3];
    __shared__ float s_pw[3];
    __shared__ float3 s_ppos[3];
    __shared__ const float* s_prad[3];
    __shared__ const uint8_t* s_prgb[3];
    __shared__ int s_kcount;

    int cam_i = blockIdx.y;
    int lin_tid = threadIdx.y * UNIRASTER_TILE_SZ + threadIdx.x;

    UniRasterCam cam = cams[cam_i];
    int world_i = cam.world_idx;
    float3 eye = make_float3(cam.eye[0], cam.eye[1], cam.eye[2]);
    float3 fwd = make_float3(cam.fwd[0], cam.fwd[1], cam.fwd[2]);
    float3 right = make_float3(cam.right[0], cam.right[1], cam.right[2]);
    float3 up = make_float3(cam.up[0], cam.up[1], cam.up[2]);

    // Thread 0 selects top-3 line-of-sight probes once for this camera's tile group.
    if (lin_tid == 0) {
        int k_use = min(P, 3);
        s_kcount = k_use;
        float best_score[3] = {1e30f, 1e30f, 1e30f};
        float best_d2[3] = {1e30f, 1e30f, 1e30f};
        int best_i[3] = {0, 0, 0};
        for (int pi = 0; pi < P; ++pi) {
            float dx = eye.x - probes_pos_cm[pi * 3 + 0];
            if (fabsf(dx) > 4500.0f) continue;
            float dy = eye.y - probes_pos_cm[pi * 3 + 1];
            if (fabsf(dy) > 4500.0f) continue;
            float dz = eye.z - probes_pos_cm[pi * 3 + 2];
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= best_score[2]) continue;
            float dist_cm = sqrtf(d2);
            float score = d2;
            if (dist_cm > 8.0f) {
                float wall_r = sample_probe_depth_nn(probes_rad_cm, pi, S, make_float3(dx, dy, dz));
                if (dist_cm > wall_r + 12.0f) {
                    score = d2 + 1.0e9f;
                }
            }
            if (score < best_score[0]) {
                best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                best_score[1] = best_score[0]; best_d2[1] = best_d2[0]; best_i[1] = best_i[0];
                best_score[0] = score;         best_d2[0] = d2;         best_i[0] = pi;
            } else if (score < best_score[1]) {
                best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                best_score[1] = score;         best_d2[1] = d2;         best_i[1] = pi;
            } else if (score < best_score[2]) {
                best_score[2] = score;         best_d2[2] = d2;         best_i[2] = pi;
            }
        }
        float wsum = 0.0f;
        for (int k = 0; k < k_use; ++k) {
            int pid = best_i[k];
            s_pidx[k] = pid;
            s_ppos[k] = make_float3(probes_pos_cm[pid * 3 + 0], probes_pos_cm[pid * 3 + 1], probes_pos_cm[pid * 3 + 2]);
            s_prad[k] = probes_rad_cm + size_t(pid) * 6 * S * S;
            s_prgb[k] = probes_rgb + size_t(pid) * 6 * S * S * 3;
            float dist_cm = sqrtf(best_d2[k]);
            float wk = 1.0f / (6.0f + dist_cm * 0.035f * dist_cm);
            if (best_score[k] >= 1.0e9f && k > 0) wk *= 1e-4f;
            if (k == 2) wk *= 0.25f;
            s_pw[k] = wk;
            wsum += wk;
        }
        float inv_w = 1.0f / fmaxf(wsum, 1e-8f);
        for (int k = 0; k < k_use; ++k) s_pw[k] *= inv_w;
    }
    __syncthreads();

    int group_end = min((int(blockIdx.x) + 1) * tiles_per_group, tiles_x * tiles_y);
    for (int tile_idx = int(blockIdx.x) * tiles_per_group; tile_idx < group_end; ++tile_idx) {
        int tx = tile_idx % tiles_x;
        int ty = tile_idx / tiles_x;
        int px = tx * UNIRASTER_TILE_SZ + threadIdx.x;
        int py = ty * UNIRASTER_TILE_SZ + threadIdx.y;
        bool valid_px = (px < W && py < H);

        float best_r = 0.0f, best_g = 0.0f, best_b = 0.0f;
        float best_z = 1e9f;
        float best_mat = 0.0f;

        if (valid_px) {
            float rx = (float(px) + 0.5f - cam.cx) / cam.focal;
            float ry = (cam.cy - (float(py) + 0.5f)) / cam.focal;
            float3 raw_ray = make_float3(
                fwd.x + rx * right.x + ry * up.x,
                fwd.y + rx * right.y + ry * up.y,
                fwd.z + rx * right.z + ry * up.z
            );
            float inv_rlen = rsqrtf(fmaxf(f3_dot(raw_ray, raw_ray), 1e-12f));
            float3 d = f3_mul(raw_ray, inv_rlen);
            float cos_fwd = f3_dot(d, fwd);

            float d_init0 = sample_probe_depth_nn(probes_rad_cm, s_pidx[0], S, d);
            float d_init1 = (s_kcount > 1) ? sample_probe_depth_nn(probes_rad_cm, s_pidx[1], S, d) : d_init0;
            float t_min_seed = fminf(d_init0, d_init1);

            float acc_w = 0.0f;
            float3 acc_rgb = make_float3(0.0f, 0.0f, 0.0f);
            float best_err = 1e9f;
            float best_t_ray = d_init0;

            for (int k = 0; k < s_kcount; ++k) {
                float3 prgb;
                float pt, perr;
                float seed_k = (k == 0) ? t_min_seed
                    : (k == 1) ? d_init1
                    : sample_probe_depth_nn(probes_rad_cm, s_pidx[k], S, d);
                trace_single_probe(s_prgb[k], s_prad[k], rgb_texture, s_pidx[k], P * 6 * S, s_ppos[k], S, eye, d, seed_k, prgb, pt, perr);
                float vis_w = s_pw[k] / (1.0f + 42.0f * perr * perr);
                acc_rgb.x += vis_w * prgb.x;
                acc_rgb.y += vis_w * prgb.y;
                acc_rgb.z += vis_w * prgb.z;
                acc_w += vis_w;
                if (perr < best_err) {
                    best_err = perr;
                    best_t_ray = pt;
                }
            }
            float inv_aw = 1.0f / fmaxf(acc_w, 1e-8f);
            best_r = acc_rgb.x * inv_aw;
            best_g = acc_rgb.y * inv_aw;
            best_b = acc_rgb.z * inv_aw;
            best_z = best_t_ray * cos_fwd;

            if (shadow_mode == 1 && best_z < 2200.0f && L >= 2) {
                float3 w_pt = f3_add(eye, f3_mul(d, best_t_ray));
                const float* env_tf = poses + size_t(world_i) * L * 7;
                float sh_atten = 1.0f;
                for (int lid = 1; lid < L; ++lid) {
                    const float* ctf = env_tf + lid * 7;
                    float dz_g = w_pt.z - ctf[2];
                    if (dz_g > -18.0f && dz_g < 18.0f) {
                        float3 rel_b = make_float3(w_pt.x - ctf[0], w_pt.y - ctf[1], 0.0f);
                        float4 q_inv = make_float4(-ctf[3], -ctf[4], -ctf[5], ctf[6]);
                        float3 loc_b = uniraster_quat_rotate(q_inv, rel_b);
                        float dx_b = fmaxf(fabsf(loc_b.x - 6.0f) - 19.0f, 0.0f) * (1.0f / 20.0f);
                        float dy_b = fmaxf(fabsf(loc_b.y - 5.0f) - 91.0f, 0.0f) * (1.0f / 20.0f);
                        float d2 = dx_b * dx_b + dy_b * dy_b;
                        if (d2 < 2.2f) {
                            sh_atten *= (1.0f - 0.36f * expf(-1.7f * d2));
                        }
                    }
                }
                best_r *= sh_atten;
                best_g *= sh_atten;
                best_b *= (sh_atten * 0.97f + 0.03f);
            }
        }

        if (HAS_DYNAMIC) {
            int num_tiles = tiles_x * tiles_y;
            size_t flat_tile = size_t(cam_i) * num_tiles + tile_idx;
            // Truncated tile lists are not depth-safe; overflow tiles scan the full triangle set.
            bool tile_overflow = tile_counts[flat_tile] > UNIRASTER_MAX_TILE_TRIS;
            int count = tile_overflow ? T : min(tile_counts[flat_tile], UNIRASTER_MAX_TILE_TRIS);
            const UniRasterProjVert* pv = pv_all + size_t(cam_i) * V;

            float sample_x = float(px) + 0.5f;
            float sample_y = float(py) + 0.5f;

            for (int base = 0; base < count; base += 32) {
                int chunk = min(32, count - base);
                if (lin_tid < chunk) {
                    int tri_id = tile_overflow ? base + lin_tid : tile_lists[flat_tile * UNIRASTER_MAX_TILE_TRIS + base + lin_tid];
                    UniRasterProjVert a = pv[tris[tri_id * 3 + 0]];
                    UniRasterProjVert b = pv[tris[tri_id * 3 + 1]];
                    UniRasterProjVert c = pv[tris[tri_id * 3 + 2]];
                    float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
                    SharedTri st;
                    if (area < 0.0f) {
                        UniRasterProjVert tmp = b; b = c; c = tmp;
                        area = -area;
                    }
                    st.x0 = a.sx; st.y0 = a.sy; st.z0 = a.inv_z; st.r0 = a.r; st.g0 = a.g; st.b0 = a.b;
                    st.x1 = b.sx; st.y1 = b.sy; st.z1 = b.inv_z; st.r1 = b.r; st.g1 = b.g; st.b1 = b.b;
                    st.x2 = c.sx; st.y2 = c.sy; st.z2 = c.inv_z; st.r2 = c.r; st.g2 = c.g; st.b2 = c.b;
                    st.inv_area = (area > 1e-6f) ? (1.0f / area) : 0.0f;
                    st.mat = (a.pad < -1.5f && b.pad < -1.5f && c.pad < -1.5f) ? -2.0f : 0.0f;
                    s_tris[lin_tid] = st;
                }
                __syncthreads();

                if (valid_px) {
                    #pragma unroll 4
                    for (int k = 0; k < chunk; ++k) {
                        const SharedTri& t = s_tris[k];
                        if (t.inv_area == 0.0f) continue;
                        float w0 = (t.x2 - t.x1) * (sample_y - t.y1) - (t.y2 - t.y1) * (sample_x - t.x1);
                        float w1 = (t.x0 - t.x2) * (sample_y - t.y2) - (t.y0 - t.y2) * (sample_x - t.x2);
                        float w2 = (t.x1 - t.x0) * (sample_y - t.y0) - (t.y1 - t.y0) * (sample_x - t.x0);
                        float edge_tolerance = 1e-6f / t.inv_area;
                        if (w0 >= -edge_tolerance && w1 >= -edge_tolerance && w2 >= -edge_tolerance) {
                            w0 *= t.inv_area;
                            w1 *= t.inv_area;
                            w2 *= t.inv_area;
                            float iz = w0 * t.z0 + w1 * t.z1 + w2 * t.z2;
                            if (iz > 1e-6f) {
                                float z_cm = 1.0f / iz;
                                if (z_cm < best_z) {
                                    best_z = z_cm;
                                    best_r = w0 * t.r0 + w1 * t.r1 + w2 * t.r2;
                                    best_g = w0 * t.g0 + w1 * t.g1 + w2 * t.g2;
                                    best_b = w0 * t.b0 + w1 * t.b1 + w2 * t.b2;
                                    best_mat = t.mat;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }

            if (best_mat < -1.5f && best_z < 1e7f) {
                float rx_o = (float(px) + 0.5f - cam.cx) / cam.focal;
                float ry_o = (cam.cy - (float(py) + 0.5f)) / cam.focal;
                float3 hit_w = make_float3(
                    cam.eye[0] + best_z * (cam.fwd[0] + rx_o * cam.right[0] + ry_o * cam.up[0]),
                    cam.eye[1] + best_z * (cam.fwd[1] + rx_o * cam.right[1] + ry_o * cam.up[1]),
                    cam.eye[2] + best_z * (cam.fwd[2] + rx_o * cam.right[2] + ry_o * cam.up[2])
                );
                float ao = 1.0f;
                if (L >= 2) {
                    const float* env_tf = poses + size_t(world_i) * L * 7;
                    int l_max = (L > 2) ? (L - 1) : L;
                    for (int lid = 1; lid < l_max; ++lid) {
                        const float* ctf = env_tf + lid * 7;
                        float dz_above = ctf[2] - hit_w.z;
                        if (dz_above > 0.35f && dz_above < 16.0f) {
                            float dx_o = hit_w.x - (ctf[0] + 0.18f * dz_above);
                            float dy_o = hit_w.y - (ctf[1] + 0.12f * dz_above);
                            float d2_o = (dx_o * dx_o + dy_o * dy_o) * (1.0f / 30.0f);
                            if (d2_o < 3.0f) {
                                float h_w = expf(-dz_above * 0.13f);
                                ao *= (1.0f - 0.17f * h_w * expf(-d2_o));
                            }
                        }
                    }
                    ao = fmaxf(ao, 0.68f);
                }
                float vign = 1.03f - 0.0005f * sqrtf((hit_w.x - 50.0f) * (hit_w.x - 50.0f) + hit_w.y * hit_w.y);
                vign = fminf(fmaxf(vign, 0.88f), 1.04f);
                float3 oak_c = world_table_dr != nullptr ? eval_dr_tabletop_srgb(hit_w.x, hit_w.y, ao * vign, world_table_dr + size_t(world_i) * 8) : eval_natural_oak_wood_srgb(hit_w.x, hit_w.y, ao * vign);
                best_r = oak_c.x;
                best_g = oak_c.y;
                best_b = oak_c.z;
            }
        }

        if (valid_px) {
            size_t out_px = (size_t(cam_i) * H + py) * W + px;
            if (mode == 0) {
                out_rgb_u8[out_px * 3 + 0] = uint8_t(fminf(fmaxf(best_r * 255.0f + 0.5f, 0.0f), 255.0f));
                out_rgb_u8[out_px * 3 + 1] = uint8_t(fminf(fmaxf(best_g * 255.0f + 0.5f, 0.0f), 255.0f));
                out_rgb_u8[out_px * 3 + 2] = uint8_t(fminf(fmaxf(best_b * 255.0f + 0.5f, 0.0f), 255.0f));
            } else {
                out_rgbd_f16[out_px * 4 + 0] = __float2half(best_r);
                out_rgbd_f16[out_px * 4 + 1] = __float2half(best_g);
                out_rgbd_f16[out_px * 4 + 2] = __float2half(best_b);
                float d_m = (best_z < 1e8f) ? (best_z * 0.01f) : 0.0f;
                out_rgbd_f16[out_px * 4 + 3] = __float2half(d_m);
            }
        }
    }
}

// ============================================================================
// Decoupled Single-Pass Fused Sensor Observation DR Kernel
// (Photometric DR + Parameterized Stereo/Structured-Light Depth Noise & Dropout)
// ============================================================================

__device__ __forceinline__ uint32_t uniraster_splitmix32(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return uint32_t(z);
}

__device__ __forceinline__ float uniraster_rand_u01(
    uint64_t seed, uint32_t cam_i, uint32_t x, uint32_t y, uint32_t chan
) {
    uint64_t h = seed
        ^ (uint64_t(cam_i) * 0x9e3779b97f4a7c15ULL)
        ^ (uint64_t(y) * 0x517cc1b727220a95ULL)
        ^ (uint64_t(x) * 0x94d049bb133111ebULL)
        ^ (uint64_t(chan) * 0xd6e8feb86659fd93ULL);
    return float(uniraster_splitmix32(h) >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float2 uniraster_randn2(
    uint64_t seed, uint32_t cam_i, uint32_t x, uint32_t y, uint32_t tag
) {
    float u1 = fmaxf(uniraster_rand_u01(seed, cam_i, x, y, tag * 2u), 1e-7f);
    float u2 = uniraster_rand_u01(seed, cam_i, x, y, tag * 2u + 1u);
    float r = sqrtf(-2.0f * logf(u1));
    float s, c;
    sincosf(6.2831853071795864769f * u2, &s, &c);
    return make_float2(r * c, r * s);
}

// Standardized bilinear Gaussian random field on 7x7 pixel cells -> exact N(0, 1) marginal everywhere
__device__ __forceinline__ float uniraster_patch_randn(
    uint64_t seed, uint32_t cam_i, int px, int py
) {
    const float inv_cell = 1.0f / 7.0f;
    float gx = float(px) * inv_cell;
    float gy = float(py) * inv_cell;
    int ix = int(floorf(gx));
    int iy = int(floorf(gy));
    float fx = gx - float(ix);
    float fy = gy - float(iy);

    float g00 = uniraster_randn2(seed, cam_i, uint32_t(ix),     uint32_t(iy),     41u).x;
    float g10 = uniraster_randn2(seed, cam_i, uint32_t(ix + 1), uint32_t(iy),     41u).x;
    float g01 = uniraster_randn2(seed, cam_i, uint32_t(ix),     uint32_t(iy + 1), 41u).x;
    float g11 = uniraster_randn2(seed, cam_i, uint32_t(ix + 1), uint32_t(iy + 1), 41u).x;

    float wx0 = 1.0f - fx, wx1 = fx;
    float wy0 = 1.0f - fy, wy1 = fy;
    float interp = (wx0 * g00 + wx1 * g10) * wy0 + (wx0 * g01 + wx1 * g11) * wy1;
    float var_x = wx0 * wx0 + wx1 * wx1;
    float var_y = wy0 * wy0 + wy1 * wy1;
    return interp * rsqrtf(fmaxf(var_x * var_y, 1e-6f));
}

__device__ __forceinline__ void eval_sensor_pixel_dr(
    float3& rgb,
    float& d_m,
    float max_nbr_jump_m,
    const float* __restrict__ pp,
    const float* __restrict__ dp,
    int enable_photo,
    int enable_depth,
    int cam_i,
    int px,
    int py,
    int W,
    int H,
    uint64_t frame_seed
) {
    if (enable_photo && pp != nullptr) {
        // 1. Exposure * White-Balance + Brightness bias
        float r = rgb.x * pp[0] + pp[3];
        float g = rgb.y * pp[1] + pp[3];
        float b = rgb.z * pp[2] + pp[3];

        // 2. Contrast around 0.5
        float ctr = pp[4];
        r = (r - 0.5f) * ctr + 0.5f;
        g = (g - 0.5f) * ctr + 0.5f;
        b = (b - 0.5f) * ctr + 0.5f;

        // 3. Exact neutral-preserving Rodrigues Hue rotation & Saturation scale around (1,1,1)/sqrt(3)
        float sat = pp[6];
        float hue = pp[7];
        if (sat != 1.0f || hue != 0.0f) {
            float m = (r + g + b) * (1.0f / 3.0f);
            float cr = r - m, cg = g - m, cb = b - m;
            float sh, ch;
            sincosf(hue, &sh, &ch);
            const float inv_s3 = 0.5773502691896258f;
            float kr = inv_s3 * (cb - cg);
            float kg = inv_s3 * (cr - cb);
            float kb = inv_s3 * (cg - cr);
            r = m + sat * (cr * ch + kr * sh);
            g = m + sat * (cg * ch + kg * sh);
            b = m + sat * (cb * ch + kb * sh);
        }

        // 4. Radial optical vignetting
        float vig = pp[9];
        if (vig > 0.0f) {
            float nx = (float(px) + 0.5f - 0.5f * float(W)) / (0.5f * float(max(W, 1)));
            float ny = (float(py) + 0.5f - 0.5f * float(H)) / (0.5f * float(max(H, 1)));
            float att = fmaxf(1.0f - vig * 0.5f * (nx * nx + ny * ny), 0.15f);
            r *= att; g *= att; b *= att;
        }

        // 5. Gamma curve
        float gam = pp[5];
        r = fminf(fmaxf(r, 0.0f), 1.0f);
        g = fminf(fmaxf(g, 0.0f), 1.0f);
        b = fminf(fmaxf(b, 0.0f), 1.0f);
        if (gam != 1.0f) {
            r = powf(r, gam);
            g = powf(g, gam);
            b = powf(b, gam);
        }

        // 6. Photon shot + Gaussian readout sensor noise
        float shot_s = pp[10];
        float read_s = pp[11];
        if (shot_s > 0.0f || read_s > 0.0f) {
            float luma = fmaxf(0.2126f * r + 0.7152f * g + 0.0722f * b, 0.0f);
            float std_px = sqrtf(shot_s * shot_s * luma + read_s * read_s);
            float2 n01 = uniraster_randn2(frame_seed, uint32_t(cam_i), uint32_t(px), uint32_t(py), 1u);
            float n2 = uniraster_randn2(frame_seed, uint32_t(cam_i), uint32_t(px), uint32_t(py), 2u).x;
            r = fminf(fmaxf(r + std_px * n01.x, 0.0f), 1.0f);
            g = fminf(fmaxf(g + std_px * n01.y, 0.0f), 1.0f);
            b = fminf(fmaxf(b + std_px * n2,    0.0f), 1.0f);
        }
        rgb = make_float3(r, g, b);
    }

    if (enable_depth && dp != nullptr) {
        float min_z = dp[0];
        float max_z = dp[1];
        if (d_m < min_z || d_m > max_z) {
            d_m = 0.0f;
            return;
        }

        // 1. Silhouette depth discontinuity dropout (stereo occlusion shadow approximation)
        float edge_thr = dp[4];
        float edge_prob = dp[5];
        if (edge_prob > 0.0f && max_nbr_jump_m > edge_thr * fmaxf(d_m, 0.15f)) {
            if (uniraster_rand_u01(frame_seed, uint32_t(cam_i), uint32_t(px), uint32_t(py), 17u) < edge_prob) {
                d_m = 0.0f;
                return;
            }
        }

        // 2. Coarse contiguous 7x7 speckle/low-texture patch dropout (dp[6] = normal quantile z_thresh)
        float patch_z_thr = dp[6];
        if (patch_z_thr > -50.0f) {
            if (uniraster_patch_randn(frame_seed, uint32_t(cam_i), px, py) < patch_z_thr) {
                d_m = 0.0f;
                return;
            }
        }

        // 3. Stereo quadratic depth error: sigma(z) = sigma_0 + sigma_2 * z^2
        float sig0 = dp[2];
        float sig2 = dp[3];
        if (sig0 > 0.0f || sig2 > 0.0f) {
            float sig = sig0 + sig2 * d_m * d_m;
            float nz = uniraster_randn2(frame_seed, uint32_t(cam_i), uint32_t(px), uint32_t(py), 9u).x;
            d_m = fmaxf(0.0f, d_m + sig * nz);
            if (d_m < min_z || d_m > max_z) {
                d_m = 0.0f;
                return;
            }
        }

        // 4. Discrete depth quantization step (e.g. 1 mm)
        float q_step = dp[7];
        if (q_step > 0.0f) {
            d_m = floorf(d_m / q_step + 0.5f) * q_step;
        }
    }
}

template <bool UseHalo>
__global__ void k_apply_sensor_dr(
    const ushort4* __restrict__ clean_rgbd,       // [N_cams * H * W] packed 4 x FP16
    ushort4* __restrict__ out_obs_rgbd,           // [N_cams * H * W] packed 4 x FP16
    const float* __restrict__ photo_params,       // [N_cams, 12]
    const float* __restrict__ depth_params,       // [N_cams, 8]
    const uint64_t* __restrict__ cam_base_seeds,  // [N_cams] optional per-camera episode noise seed
    const uint32_t* __restrict__ cam_frame_idxs,  // [N_cams] optional per-camera episode frame counter
    int N_cams,
    int W,
    int H,
    int enable_photo,
    int enable_depth,
    int cam_offset,
    uint64_t fallback_rng_seed,
    uint32_t fallback_frame_idx
) {
    __shared__ float s_r[UseHalo ? 18 : 1][UseHalo ? 18 : 1];
    __shared__ float s_g[UseHalo ? 18 : 1][UseHalo ? 18 : 1];
    __shared__ float s_b[UseHalo ? 18 : 1][UseHalo ? 18 : 1];
    __shared__ float s_d[UseHalo ? 18 : 1][UseHalo ? 18 : 1];

    int tiles_x = (W + UNIRASTER_TILE_SZ - 1) / UNIRASTER_TILE_SZ;
    int tile_idx = blockIdx.x;
    int cam_i = blockIdx.y;
    int global_cam_i = cam_offset + cam_i;
    uint64_t base_s = (cam_base_seeds != nullptr) ? cam_base_seeds[cam_i] : fallback_rng_seed;
    uint32_t f_idx = (cam_frame_idxs != nullptr) ? cam_frame_idxs[cam_i] : fallback_frame_idx;
    uint64_t frame_seed = base_s ^ (uint64_t(f_idx) * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL);
    int tx = tile_idx % tiles_x;
    int ty = tile_idx / tiles_x;

    int px = tx * UNIRASTER_TILE_SZ + threadIdx.x;
    int py = ty * UNIRASTER_TILE_SZ + threadIdx.y;
    int lin_tid = threadIdx.y * UNIRASTER_TILE_SZ + threadIdx.x;

    const float* pp = (enable_photo && photo_params != nullptr) ? (photo_params + size_t(cam_i) * 12) : nullptr;
    const float* dp = (enable_depth && depth_params != nullptr) ? (depth_params + size_t(cam_i) * 8) : nullptr;

    float3 rgb = make_float3(0.0f, 0.0f, 0.0f);
    float d_m = 0.0f;
    float max_jump = 0.0f;

    if (UseHalo) {
        size_t cam_base = size_t(cam_i) * H * W;
        for (int idx = lin_tid; idx < 324; idx += 256) {
            int sy = idx / 18;
            int sx = idx % 18;
            int gx = min(max(tx * UNIRASTER_TILE_SZ + sx - 1, 0), W - 1);
            int gy = min(max(ty * UNIRASTER_TILE_SZ + sy - 1, 0), H - 1);
            ushort4 raw = clean_rgbd[cam_base + size_t(gy) * W + gx];
            s_r[sy][sx] = __half2float(*reinterpret_cast<const __half*>(&raw.x));
            s_g[sy][sx] = __half2float(*reinterpret_cast<const __half*>(&raw.y));
            s_b[sy][sx] = __half2float(*reinterpret_cast<const __half*>(&raw.z));
            s_d[sy][sx] = __half2float(*reinterpret_cast<const __half*>(&raw.w));
        }
        __syncthreads();

        if (px >= W || py >= H) return;
        int sx = threadIdx.x + 1;
        int sy = threadIdx.y + 1;
        rgb = make_float3(s_r[sy][sx], s_g[sy][sx], s_b[sy][sx]);
        d_m = s_d[sy][sx];

        if (enable_photo && pp != nullptr && pp[8] > 0.0f) {
            float ba = fminf(fmaxf(pp[8], 0.0f), 1.0f);
            float br = (
                4.0f * s_r[sy][sx]
                + 2.0f * (s_r[sy][sx - 1] + s_r[sy][sx + 1] + s_r[sy - 1][sx] + s_r[sy + 1][sx])
                + (s_r[sy - 1][sx - 1] + s_r[sy - 1][sx + 1] + s_r[sy + 1][sx - 1] + s_r[sy + 1][sx + 1])
            ) * (1.0f / 16.0f);
            float bg = (
                4.0f * s_g[sy][sx]
                + 2.0f * (s_g[sy][sx - 1] + s_g[sy][sx + 1] + s_g[sy - 1][sx] + s_g[sy + 1][sx])
                + (s_g[sy - 1][sx - 1] + s_g[sy - 1][sx + 1] + s_g[sy + 1][sx - 1] + s_g[sy + 1][sx + 1])
            ) * (1.0f / 16.0f);
            float bb = (
                4.0f * s_b[sy][sx]
                + 2.0f * (s_b[sy][sx - 1] + s_b[sy][sx + 1] + s_b[sy - 1][sx] + s_b[sy + 1][sx])
                + (s_b[sy - 1][sx - 1] + s_b[sy - 1][sx + 1] + s_b[sy + 1][sx - 1] + s_b[sy + 1][sx + 1])
            ) * (1.0f / 16.0f);
            rgb.x = rgb.x + ba * (br - rgb.x);
            rgb.y = rgb.y + ba * (bg - rgb.y);
            rgb.z = rgb.z + ba * (bb - rgb.z);
        }

        if (enable_depth && dp != nullptr && dp[5] > 0.0f) {
            float jx = fmaxf(fabsf(d_m - s_d[sy][sx - 1]), fabsf(d_m - s_d[sy][sx + 1]));
            float jy = fmaxf(fabsf(d_m - s_d[sy - 1][sx]), fabsf(d_m - s_d[sy + 1][sx]));
            max_jump = fmaxf(jx, jy);
        }
    } else {
        if (px >= W || py >= H) return;
        size_t flat = (size_t(cam_i) * H + py) * W + px;
        ushort4 raw = clean_rgbd[flat];
        rgb.x = __half2float(*reinterpret_cast<const __half*>(&raw.x));
        rgb.y = __half2float(*reinterpret_cast<const __half*>(&raw.y));
        rgb.z = __half2float(*reinterpret_cast<const __half*>(&raw.z));
        d_m   = __half2float(*reinterpret_cast<const __half*>(&raw.w));
    }

    eval_sensor_pixel_dr(rgb, d_m, max_jump, pp, dp, enable_photo, enable_depth, global_cam_i, px, py, W, H, frame_seed);

    __half hr = __float2half(rgb.x);
    __half hg = __float2half(rgb.y);
    __half hb = __float2half(rgb.z);
    __half hd = __float2half(d_m);
    ushort4 out_u;
    out_u.x = *reinterpret_cast<const unsigned short*>(&hr);
    out_u.y = *reinterpret_cast<const unsigned short*>(&hg);
    out_u.z = *reinterpret_cast<const unsigned short*>(&hb);
    out_u.w = *reinterpret_cast<const unsigned short*>(&hd);
    out_obs_rgbd[(size_t(cam_i) * H + py) * W + px] = out_u;
}

UNIRASTER_API int uniraster_cuda_create_rgb_texture(
    const void* rgba,
    int width,
    int rows,
    int pitch_bytes,
    unsigned long long* out_texture
) {
    *out_texture = 0;
    cudaResourceDesc resource = {};
    resource.resType = cudaResourceTypePitch2D;
    resource.res.pitch2D.devPtr = const_cast<void*>(rgba);
    resource.res.pitch2D.width = width;
    resource.res.pitch2D.height = rows;
    resource.res.pitch2D.pitchInBytes = pitch_bytes;
    resource.res.pitch2D.desc = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);

    cudaTextureDesc description = {};
    description.addressMode[0] = cudaAddressModeClamp;
    description.addressMode[1] = cudaAddressModeClamp;
    description.filterMode = cudaFilterModeLinear;
    description.readMode = cudaReadModeNormalizedFloat;
    description.normalizedCoords = 1;

    cudaTextureObject_t texture = 0;
    cudaError_t error = cudaCreateTextureObject(&texture, &resource, &description, nullptr);
    if (error == cudaSuccess) {
        *out_texture = static_cast<unsigned long long>(texture);
    } else {
        (void)cudaGetLastError();
    }
    return int(error);
}

UNIRASTER_API int uniraster_cuda_destroy_rgb_texture(unsigned long long texture) {
    return int(cudaDestroyTextureObject(cudaTextureObject_t(texture)));
}

UNIRASTER_API int uniraster_cuda_kernel_version() {
    return 0x000100;
}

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
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int tiles_x = (W + UNIRASTER_TILE_SZ - 1) / UNIRASTER_TILE_SZ;
    int tiles_y = (H + UNIRASTER_TILE_SZ - 1) / UNIRASTER_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    int k_cams = (cams_per_world > 1) ? cams_per_world : 1;

    cudaMemsetAsync(tile_counts_scratch, 0, size_t(N_cams) * num_tiles * sizeof(int), stream);

    k_build_cameras<<<(N_cams + 127) / 128, 128, 0, stream>>>(
        cam_deg, bg_indices, cam_scratch, N_cams, W, fov_deg, k_cams, H, nullptr
    );

    if (V > 0 && T > 0) {
        dim3 blk_v(128, 1, 1);
        dim3 grd_v((V + 127) / 128, N_cams, 1);
        dim3 blk_t(128, 1, 1);
        dim3 grd_t((T + 127) / 128, N_cams, 1);
        if (V >= 2 * T) {
            k_project_shade_and_bin_triangles<<<grd_t, blk_t, 0, stream>>>(
                v_pos, v_nrm, v_col, v_link, tris, poses, cam_scratch, pv_scratch,
                tile_counts_scratch, tile_lists_scratch, N_cams, V, T, L, W, H,
                exp_scale, tiles_x, tiles_y
            );
        } else {
            k_project_and_shade_verts<<<grd_v, blk_v, 0, stream>>>(
                v_pos, v_nrm, v_col, v_link, poses, cam_scratch, pv_scratch,
                N_cams, V, L, W, H, exp_scale
            );
            k_bin_triangles<<<grd_t, blk_t, 0, stream>>>(
                tris, pv_scratch, tile_counts_scratch, tile_lists_scratch,
                N_cams, V, T, W, H, tiles_x, tiles_y
            );
        }
    }

    dim3 blk_r(UNIRASTER_TILE_SZ, UNIRASTER_TILE_SZ, 1);
    dim3 grd_r(num_tiles, N_cams, 1);
    k_raster_tiles<<<grd_r, blk_r, 0, stream>>>(
        bg_rgb, bg_depth_cm, cam_scratch, poses, tris, pv_scratch,
        tile_counts_scratch, tile_lists_scratch,
        mode == 0 ? reinterpret_cast<uint8_t*>(out_frames) : nullptr,
        mode == 1 ? reinterpret_cast<__half*>(out_frames) : nullptr,
        N_cams, V, T, L, W, H, tiles_x, tiles_y, mode
    );

    return int(cudaGetLastError());
}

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
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int tiles_x = (W + UNIRASTER_TILE_SZ - 1) / UNIRASTER_TILE_SZ;
    int tiles_y = (H + UNIRASTER_TILE_SZ - 1) / UNIRASTER_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    int k_cams = (cams_per_world > 1) ? cams_per_world : 1;
    bool has_dynamic = V > 0 && T > 0;

    if (has_dynamic) {
        cudaMemsetAsync(tile_counts_scratch, 0, size_t(N_cams) * num_tiles * sizeof(int), stream);
    }

    k_build_cameras<<<(N_cams + 127) / 128, 128, 0, stream>>>(
        cam_deg, nullptr, cam_scratch, N_cams, W, fov_deg, k_cams, H, nullptr
    );

    if (has_dynamic) {
        dim3 blk_v(128, 1, 1);
        dim3 grd_v((V + 127) / 128, N_cams, 1);
        dim3 blk_t(128, 1, 1);
        dim3 grd_t((T + 127) / 128, N_cams, 1);
        if (V >= 2 * T) {
            k_project_shade_and_bin_triangles<<<grd_t, blk_t, 0, stream>>>(
                v_pos, v_nrm, v_col, v_link, tris, poses, cam_scratch, pv_scratch,
                tile_counts_scratch, tile_lists_scratch, N_cams, V, T, L, W, H,
                exp_scale, tiles_x, tiles_y
            );
        } else {
            k_project_and_shade_verts<<<grd_v, blk_v, 0, stream>>>(
                v_pos, v_nrm, v_col, v_link, poses, cam_scratch, pv_scratch,
                N_cams, V, L, W, H, exp_scale
            );
            k_bin_triangles<<<grd_t, blk_t, 0, stream>>>(
                tris, pv_scratch, tile_counts_scratch, tile_lists_scratch,
                N_cams, V, T, W, H, tiles_x, tiles_y
            );
        }
    }

    const int target_blocks = 2048;
    int groups_per_camera = min(num_tiles, max(1, (target_blocks + N_cams - 1) / N_cams));
    int tiles_per_group = (num_tiles + groups_per_camera - 1) / groups_per_camera;
    int num_groups = (num_tiles + tiles_per_group - 1) / tiles_per_group;
    dim3 blk_r(UNIRASTER_TILE_SZ, UNIRASTER_TILE_SZ, 1);
    dim3 grd_r(num_groups, N_cams, 1);
    if (has_dynamic) {
        k_raster_lightfield_tiles<true><<<grd_r, blk_r, 0, stream>>>(
            probes_pos_cm, probes_rgb, probes_rad_cm, cudaTextureObject_t(rgb_texture), cam_scratch, poses, tris, pv_scratch,
            tile_counts_scratch, tile_lists_scratch,
            mode == 0 ? reinterpret_cast<uint8_t*>(out_frames) : nullptr,
            mode == 1 ? reinterpret_cast<__half*>(out_frames) : nullptr,
            P, S, N_cams, V, T, L, W, H, tiles_x, tiles_y, shadow_mode, mode, tiles_per_group
        );
    } else {
        k_raster_lightfield_tiles<false><<<grd_r, blk_r, 0, stream>>>(
            probes_pos_cm, probes_rgb, probes_rad_cm, cudaTextureObject_t(rgb_texture), cam_scratch, poses, tris, pv_scratch,
            tile_counts_scratch, tile_lists_scratch,
            mode == 0 ? reinterpret_cast<uint8_t*>(out_frames) : nullptr,
            mode == 1 ? reinterpret_cast<__half*>(out_frames) : nullptr,
            P, S, N_cams, V, T, L, W, H, tiles_x, tiles_y, shadow_mode, mode, tiles_per_group
        );
    }

    return int(cudaGetLastError());
}


UNIRASTER_API int uniraster_cuda_render_gbuffer_dr_batch(
    const float* v_pos, const float* v_nrm, const float* v_col, const int* v_link, const int* tris,
    const uint8_t* bg_rgb, const float* bg_depth_cm, const float* poses, const float* cam_deg,
    const int* bg_indices, const float* link_mat_dr, const float* world_light_dr,
    const float* world_table_dr, UniRasterCam* cam_scratch, UniRasterProjVert* pv_scratch,
    int* tile_counts_scratch, int* tile_lists_scratch, void* out_frames,
    int N_cams, int V, int T, int L, int W, int H, float fov_deg, float exp_scale,
    int mode, int cams_per_world, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int tiles_x = (W + UNIRASTER_TILE_SZ - 1) / UNIRASTER_TILE_SZ;
    int tiles_y = (H + UNIRASTER_TILE_SZ - 1) / UNIRASTER_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    int k_cams = (cams_per_world > 1) ? cams_per_world : 1;
    cudaMemsetAsync(tile_counts_scratch, 0, size_t(N_cams) * num_tiles * sizeof(int), stream);
    k_build_cameras<<<(N_cams + 127) / 128, 128, 0, stream>>>(
        cam_deg, bg_indices, cam_scratch, N_cams, W, fov_deg, k_cams, H, nullptr
    );
    if (V > 0 && T > 0) {
        dim3 blk(128, 1, 1);
        if (V >= 2 * T) {
            dim3 grid((T + 127) / 128, N_cams, 1);
            k_project_shade_and_bin_triangles<<<grid, blk, 0, stream>>>(
                v_pos, v_nrm, v_col, v_link, tris, poses, cam_scratch, pv_scratch,
                tile_counts_scratch, tile_lists_scratch, N_cams, V, T, L, W, H,
                exp_scale, tiles_x, tiles_y, link_mat_dr, world_light_dr
            );
        } else {
            dim3 grid_v((V + 127) / 128, N_cams, 1);
            k_project_and_shade_verts<<<grid_v, blk, 0, stream>>>(
                v_pos, v_nrm, v_col, v_link, poses, cam_scratch, pv_scratch,
                N_cams, V, L, W, H, exp_scale, link_mat_dr, world_light_dr
            );
            dim3 grid_t((T + 127) / 128, N_cams, 1);
            k_bin_triangles<<<grid_t, blk, 0, stream>>>(
                tris, pv_scratch, tile_counts_scratch, tile_lists_scratch,
                N_cams, V, T, W, H, tiles_x, tiles_y
            );
        }
    }
    dim3 blk_r(UNIRASTER_TILE_SZ, UNIRASTER_TILE_SZ, 1);
    dim3 grd_r(num_tiles, N_cams, 1);
    k_raster_tiles<<<grd_r, blk_r, 0, stream>>>(
        bg_rgb, bg_depth_cm, cam_scratch, poses, tris, pv_scratch,
        tile_counts_scratch, tile_lists_scratch,
        mode == 0 ? reinterpret_cast<uint8_t*>(out_frames) : nullptr,
        mode == 1 ? reinterpret_cast<__half*>(out_frames) : nullptr,
        N_cams, V, T, L, W, H, tiles_x, tiles_y, mode, world_table_dr
    );
    return int(cudaGetLastError());
}

UNIRASTER_API int uniraster_cuda_render_lightfield_dr_batch(
    const float* v_pos, const float* v_nrm, const float* v_col, const int* v_link, const int* tris,
    const float* probes_pos_cm, const uint8_t* probes_rgb, const float* probes_rad_cm,
    unsigned long long rgb_texture, const float* poses, const float* cam_deg,
    const float* cam_intrinsics_dr, const float* link_mat_dr, const float* world_light_dr,
    const float* world_table_dr, UniRasterCam* cam_scratch, UniRasterProjVert* pv_scratch,
    int* tile_counts_scratch, int* tile_lists_scratch, void* out_frames,
    int P, int S, int N_cams, int V, int T, int L, int W, int H, float fov_deg,
    float exp_scale, int shadow_mode, int mode, int cams_per_world, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int tiles_x = (W + UNIRASTER_TILE_SZ - 1) / UNIRASTER_TILE_SZ;
    int tiles_y = (H + UNIRASTER_TILE_SZ - 1) / UNIRASTER_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    int k_cams = (cams_per_world > 1) ? cams_per_world : 1;
    bool has_dynamic = V > 0 && T > 0;
    if (has_dynamic) {
        cudaMemsetAsync(tile_counts_scratch, 0, size_t(N_cams) * num_tiles * sizeof(int), stream);
    }
    k_build_cameras<<<(N_cams + 127) / 128, 128, 0, stream>>>(
        cam_deg, nullptr, cam_scratch, N_cams, W, fov_deg, k_cams, H, cam_intrinsics_dr
    );
    if (has_dynamic) {
        dim3 blk(128, 1, 1);
        if (V >= 2 * T) {
            dim3 grid((T + 127) / 128, N_cams, 1);
            k_project_shade_and_bin_triangles<<<grid, blk, 0, stream>>>(
                v_pos, v_nrm, v_col, v_link, tris, poses, cam_scratch, pv_scratch,
                tile_counts_scratch, tile_lists_scratch, N_cams, V, T, L, W, H,
                exp_scale, tiles_x, tiles_y, link_mat_dr, world_light_dr
            );
        } else {
            dim3 grid_v((V + 127) / 128, N_cams, 1);
            k_project_and_shade_verts<<<grid_v, blk, 0, stream>>>(
                v_pos, v_nrm, v_col, v_link, poses, cam_scratch, pv_scratch,
                N_cams, V, L, W, H, exp_scale, link_mat_dr, world_light_dr
            );
            dim3 grid_t((T + 127) / 128, N_cams, 1);
            k_bin_triangles<<<grid_t, blk, 0, stream>>>(
                tris, pv_scratch, tile_counts_scratch, tile_lists_scratch,
                N_cams, V, T, W, H, tiles_x, tiles_y
            );
        }
    }
    const int target_blocks = 2048;
    int groups_per_camera = min(num_tiles, max(1, (target_blocks + N_cams - 1) / N_cams));
    int tiles_per_group = (num_tiles + groups_per_camera - 1) / groups_per_camera;
    int num_groups = (num_tiles + tiles_per_group - 1) / tiles_per_group;
    dim3 blk_r(UNIRASTER_TILE_SZ, UNIRASTER_TILE_SZ, 1);
    dim3 grd_r(num_groups, N_cams, 1);
    if (has_dynamic) {
        k_raster_lightfield_tiles<true><<<grd_r, blk_r, 0, stream>>>(
            probes_pos_cm, probes_rgb, probes_rad_cm, cudaTextureObject_t(rgb_texture), cam_scratch,
            poses, tris, pv_scratch, tile_counts_scratch, tile_lists_scratch,
            mode == 0 ? reinterpret_cast<uint8_t*>(out_frames) : nullptr,
            mode == 1 ? reinterpret_cast<__half*>(out_frames) : nullptr,
            P, S, N_cams, V, T, L, W, H, tiles_x, tiles_y, shadow_mode, mode, tiles_per_group, world_table_dr
        );
    } else {
        k_raster_lightfield_tiles<false><<<grd_r, blk_r, 0, stream>>>(
            probes_pos_cm, probes_rgb, probes_rad_cm, cudaTextureObject_t(rgb_texture), cam_scratch,
            poses, tris, pv_scratch, tile_counts_scratch, tile_lists_scratch,
            mode == 0 ? reinterpret_cast<uint8_t*>(out_frames) : nullptr,
            mode == 1 ? reinterpret_cast<__half*>(out_frames) : nullptr,
            P, S, N_cams, V, T, L, W, H, tiles_x, tiles_y, shadow_mode, mode, tiles_per_group, world_table_dr
        );
    }
    return int(cudaGetLastError());
}

UNIRASTER_API int uniraster_cuda_apply_sensor_dr_batch(
    const void* clean_rgbd_f16, void* out_obs_rgbd_f16, const float* photo_params,
    const float* depth_params, const uint64_t* cam_base_seeds, const uint32_t* cam_frame_indices,
    int N_cams, int W, int H, int enable_photo, int enable_depth, int need_halo,
    int cam_offset, uint64_t rng_seed, uint32_t frame_idx, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int tiles_x = (W + UNIRASTER_TILE_SZ - 1) / UNIRASTER_TILE_SZ;
    int tiles_y = (H + UNIRASTER_TILE_SZ - 1) / UNIRASTER_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    dim3 blk(UNIRASTER_TILE_SZ, UNIRASTER_TILE_SZ, 1);
    dim3 grd(num_tiles, N_cams, 1);
    if (need_halo) {
        k_apply_sensor_dr<true><<<grd, blk, 0, stream>>>(
            reinterpret_cast<const ushort4*>(clean_rgbd_f16), reinterpret_cast<ushort4*>(out_obs_rgbd_f16),
            photo_params, depth_params, cam_base_seeds, cam_frame_indices,
            N_cams, W, H, enable_photo, enable_depth, cam_offset, rng_seed, frame_idx
        );
    } else {
        k_apply_sensor_dr<false><<<grd, blk, 0, stream>>>(
            reinterpret_cast<const ushort4*>(clean_rgbd_f16), reinterpret_cast<ushort4*>(out_obs_rgbd_f16),
            photo_params, depth_params, cam_base_seeds, cam_frame_indices,
            N_cams, W, H, enable_photo, enable_depth, cam_offset, rng_seed, frame_idx
        );
    }
    return int(cudaGetLastError());
}

// ============================================================================
// SplitSpace CUDA v4 High-Throughput Engine
//   - Unified RGBA16F 3D Layered Hardware Cubemap (1 TMU fetch = RGB + Depth)
//   - Fixed-Camera L2-Resident Pre-Synthesized Background Tile Fast Path
//   - Zero-Parallax 1-Tap TMU + Foreground-First Early-Z + Adaptive Multi-Probe
//   - Pre-Normalized SharedTriV4 (Zero Per-Pixel Divisions + Early 1/z)
//   - Compile-Time <HAS_TABLETOP> Specialization + Flat 1D Vertex/Bin Grids
//   - Dynamic uint16/int32 tile_lists + 1D Flattened Launch (>65,535 Cams)
//   - Fused Single-Kernel RH Camera & Body Pose Preparation + 64-bit uint2 Store
// ============================================================================

struct UniRasterProbeCubemaps {
    cudaArray_t rgbd_arr;
    cudaTextureObject_t rgbd_lin_tex;
    cudaTextureObject_t rgbd_nn_tex;
    int P;
    int S;
};

__global__ void k_pack_probe_cubemap_faces(
    const uint8_t* __restrict__ probes_rgb,     // [P, 6, S, S, 3]
    const float* __restrict__ probes_rad_cm,    // [P, 6, S, S]
    ushort4* __restrict__ out_rgbd_f16,         // [P*6, S, S] packed RGBA16F (r, g, b, rad_m)
    int P,
    int S
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(P) * 6 * S * S;
    if (idx >= total) return;

    size_t face_px = size_t(S) * S;
    int slice = int(idx / face_px);
    size_t rem = idx - size_t(slice) * face_px;
    int p_idx = slice / 6;
    int gl_face = slice - p_idx * 6;
    // Exact axis mapping: OpenGL/CUDA cubemap lookup with (d.y, d.z, d.x) maps
    // gl_face [0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z] -> SpatialRT face [2, 3, 4, 5, 0, 1].
    const int gl_to_srt[6] = {2, 3, 4, 5, 0, 1};
    int srt_face = gl_to_srt[gl_face];

    size_t src_px = (size_t(p_idx) * 6 + srt_face) * face_px + rem;
    const float inv255 = 1.0f / 255.0f;
    __half hr = __float2half(float(probes_rgb[src_px * 3 + 0]) * inv255);
    __half hg = __float2half(float(probes_rgb[src_px * 3 + 1]) * inv255);
    __half hb = __float2half(float(probes_rgb[src_px * 3 + 2]) * inv255);
    __half hd = __float2half(fminf(fmaxf(probes_rad_cm[src_px] * 0.01f, 0.0f), 65000.0f));
    out_rgbd_f16[idx] = make_ushort4(
        __half_as_ushort(hr),
        __half_as_ushort(hg),
        __half_as_ushort(hb),
        __half_as_ushort(hd)
    );
}

UNIRASTER_API int uniraster_cuda_create_probe_cubemaps(
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    int P,
    int S,
    void** out_handle
) {
    if (!out_handle) return int(cudaErrorInvalidValue);
    *out_handle = nullptr;
    if (P <= 0 || S <= 0 || P * 6 > 2048 || S > 16384) {
        return int(cudaSuccess);
    }

    size_t total_px = size_t(P) * 6 * S * S;
    ushort4* stage_rgbd = nullptr;
    cudaError_t err = cudaMalloc(&stage_rgbd, total_px * sizeof(ushort4));
    if (err != cudaSuccess) return int(err);

    int blocks = int((total_px + 255) / 256);
    k_pack_probe_cubemap_faces<<<blocks, 256>>>(probes_rgb, probes_rad_cm, stage_rgbd, P, S);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(stage_rgbd);
        return int(err);
    }

    cudaExtent ext = make_cudaExtent(size_t(S), size_t(S), size_t(P) * 6);
    cudaChannelFormatDesc rgbd_desc = cudaCreateChannelDesc(16, 16, 16, 16, cudaChannelFormatKindFloat);

    cudaArray_t rgbd_arr = nullptr;
    err = cudaMalloc3DArray(&rgbd_arr, &rgbd_desc, ext, cudaArrayCubemap | cudaArrayLayered);
    if (err != cudaSuccess) {
        cudaFree(stage_rgbd);
        return int(err);
    }

    cudaMemcpy3DParms cp = {};
    cp.srcPtr = make_cudaPitchedPtr(stage_rgbd, size_t(S) * sizeof(ushort4), size_t(S), size_t(S));
    cp.dstArray = rgbd_arr;
    cp.extent = ext;
    cp.kind = cudaMemcpyDeviceToDevice;
    err = cudaMemcpy3D(&cp);
    cudaFree(stage_rgbd);
    if (err != cudaSuccess) {
        cudaFreeArray(rgbd_arr);
        return int(err);
    }

    cudaResourceDesc res = {};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = rgbd_arr;

    cudaTextureDesc td_lin = {};
    td_lin.addressMode[0] = cudaAddressModeClamp;
    td_lin.addressMode[1] = cudaAddressModeClamp;
    td_lin.addressMode[2] = cudaAddressModeClamp;
    td_lin.filterMode = cudaFilterModeLinear;
    td_lin.readMode = cudaReadModeElementType;
    td_lin.normalizedCoords = 1;
    td_lin.seamlessCubemap = 1;

    cudaTextureObject_t rgbd_lin_tex = 0;
    err = cudaCreateTextureObject(&rgbd_lin_tex, &res, &td_lin, nullptr);
    if (err != cudaSuccess) {
        cudaFreeArray(rgbd_arr);
        return int(err);
    }

    cudaTextureDesc td_nn = td_lin;
    td_nn.filterMode = cudaFilterModePoint;
    td_nn.seamlessCubemap = 0;

    cudaTextureObject_t rgbd_nn_tex = 0;
    err = cudaCreateTextureObject(&rgbd_nn_tex, &res, &td_nn, nullptr);
    if (err != cudaSuccess) {
        cudaDestroyTextureObject(rgbd_lin_tex);
        cudaFreeArray(rgbd_arr);
        return int(err);
    }

    UniRasterProbeCubemaps* h = new UniRasterProbeCubemaps();
    h->rgbd_arr = rgbd_arr;
    h->rgbd_lin_tex = rgbd_lin_tex;
    h->rgbd_nn_tex = rgbd_nn_tex;
    h->P = P;
    h->S = S;
    *out_handle = h;
    return int(cudaSuccess);
}

UNIRASTER_API int uniraster_cuda_destroy_probe_cubemaps(void* handle) {
    if (!handle) return int(cudaSuccess);
    UniRasterProbeCubemaps* h = reinterpret_cast<UniRasterProbeCubemaps*>(handle);
    if (h->rgbd_nn_tex) cudaDestroyTextureObject(h->rgbd_nn_tex);
    if (h->rgbd_lin_tex) cudaDestroyTextureObject(h->rgbd_lin_tex);
    if (h->rgbd_arr) cudaFreeArray(h->rgbd_arr);
    delete h;
    (void)cudaGetLastError();
    return int(cudaSuccess);
}

__device__ __forceinline__ float4 ur_quat_norm_wxyz(float4 q) {
    float inv = rsqrtf(fmaxf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w, 1e-16f));
    return make_float4(q.x * inv, q.y * inv, q.z * inv, q.w * inv);
}

__device__ __forceinline__ float4 ur_quat_mul_wxyz(float4 a, float4 b) {
    return make_float4(
        a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
        a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
        a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
        a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x
    );
}

__device__ __forceinline__ float3 ur_quat_rot_wxyz(float4 q, float3 v) {
    float3 qv = make_float3(q.y, q.z, q.w);
    float3 tt = f3_mul(f3_cross(qv, v), 2.0f);
    return f3_add(v, f3_add(f3_mul(tt, q.x), f3_cross(qv, tt)));
}

__global__ void k_prepare_batch_state(
    const float* __restrict__ body_pos_w,      // [total_envs, B, 3] RH meters
    const float* __restrict__ body_quat_w,     // [total_envs, B, 4] wxyz
    const float* __restrict__ env_origins,     // [total_envs, 3] RH meters or nullptr
    const int* __restrict__ cam_body_ids,      // [C]
    const float* __restrict__ cam_off_pos,     // [C, 3]
    const float* __restrict__ cam_off_quat,    // [C, 4] wxyz
    const float* __restrict__ cam_far_m,       // [C]
    UniRasterCam* __restrict__ out_cams,       // [env_count * C]
    float* __restrict__ out_packed_poses,      // [env_count, B, 7] or nullptr
    int env_start,
    int env_count,
    int B,
    int C,
    int W,
    int H,
    float focal
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_cams = env_count * C;
    int n_poses = (out_packed_poses != nullptr && body_pos_w != nullptr && body_quat_w != nullptr) ? (env_count * B) : 0;

    if (idx < n_cams) {
        int e_loc = idx / C;
        int c_idx = idx - e_loc * C;
        int e_glb = env_start + e_loc;

        float3 off_p = make_float3(
            cam_off_pos[c_idx * 3 + 0],
            cam_off_pos[c_idx * 3 + 1],
            cam_off_pos[c_idx * 3 + 2]
        );
        float4 off_q = ur_quat_norm_wxyz(make_float4(
            cam_off_quat[c_idx * 4 + 0],
            cam_off_quat[c_idx * 4 + 1],
            cam_off_quat[c_idx * 4 + 2],
            cam_off_quat[c_idx * 4 + 3]
        ));

        int bid = cam_body_ids[c_idx];
        float3 pos_loc;
        float4 cam_q;
        if (bid < 0) {
            pos_loc = off_p;
            cam_q = off_q;
        } else {
            size_t b_off = size_t(e_glb) * B + bid;
            float ox = env_origins ? env_origins[size_t(e_glb) * 3 + 0] : 0.0f;
            float oy = env_origins ? env_origins[size_t(e_glb) * 3 + 1] : 0.0f;
            float oz = env_origins ? env_origins[size_t(e_glb) * 3 + 2] : 0.0f;
            float3 mpos = make_float3(
                body_pos_w[b_off * 3 + 0] - ox,
                body_pos_w[b_off * 3 + 1] - oy,
                body_pos_w[b_off * 3 + 2] - oz
            );
            float4 mq = ur_quat_norm_wxyz(make_float4(
                body_quat_w[b_off * 4 + 0],
                body_quat_w[b_off * 4 + 1],
                body_quat_w[b_off * 4 + 2],
                body_quat_w[b_off * 4 + 3]
            ));
            pos_loc = f3_add(mpos, ur_quat_rot_wxyz(mq, off_p));
            cam_q = ur_quat_norm_wxyz(ur_quat_mul_wxyz(mq, off_q));
        }

        // OpenGL camera basis (-Z fwd, +X right, +Y up) converted straight to LH cm frame (y -> -y)
        float3 f_rh = ur_quat_rot_wxyz(cam_q, make_float3(0.0f, 0.0f, -1.0f));
        float3 r_rh = ur_quat_rot_wxyz(cam_q, make_float3(1.0f, 0.0f, 0.0f));
        float3 u_rh = ur_quat_rot_wxyz(cam_q, make_float3(0.0f, 1.0f, 0.0f));

        UniRasterCam oc;
        oc.eye[0] = pos_loc.x * 100.0f;
        oc.eye[1] = -pos_loc.y * 100.0f;
        oc.eye[2] = pos_loc.z * 100.0f;
        oc.cx = 0.5f * float(W);

        oc.fwd[0] = f_rh.x;
        oc.fwd[1] = -f_rh.y;
        oc.fwd[2] = f_rh.z;
        oc.cy = 0.5f * float(H);

        oc.right[0] = r_rh.x;
        oc.right[1] = -r_rh.y;
        oc.right[2] = r_rh.z;
        oc.pad2 = cam_far_m ? cam_far_m[c_idx] : 0.0f;

        oc.up[0] = u_rh.x;
        oc.up[1] = -u_rh.y;
        oc.up[2] = u_rh.z;
        oc.focal = focal;

        oc.bg_idx = 0;
        oc.world_idx = e_loc;
        oc.pad3[0] = 0;
        oc.pad3[1] = 0;
        out_cams[idx] = oc;
    }

    if (idx < n_poses) {
        int e_loc = idx / B;
        int b_idx = idx - e_loc * B;
        int e_glb = env_start + e_loc;
        size_t src = size_t(e_glb) * B + b_idx;
        float ox = env_origins ? env_origins[size_t(e_glb) * 3 + 0] : 0.0f;
        float oy = env_origins ? env_origins[size_t(e_glb) * 3 + 1] : 0.0f;
        float oz = env_origins ? env_origins[size_t(e_glb) * 3 + 2] : 0.0f;

        float4 q = ur_quat_norm_wxyz(make_float4(
            body_quat_w[src * 4 + 0],
            body_quat_w[src * 4 + 1],
            body_quat_w[src * 4 + 2],
            body_quat_w[src * 4 + 3]
        ));
        float* dst = out_packed_poses + size_t(idx) * 7;
        dst[0] = (body_pos_w[src * 3 + 0] - ox) * 100.0f;
        dst[1] = -(body_pos_w[src * 3 + 1] - oy) * 100.0f;
        dst[2] = (body_pos_w[src * 3 + 2] - oz) * 100.0f;
        dst[3] = -q.y;
        dst[4] = q.z;
        dst[5] = -q.w;
        dst[6] = q.x;
    }
}

template <bool UNISIM_SHADING = false>
__global__ void k_project_and_shade_verts_v4(
    const float* __restrict__ v_pos,
    const float* __restrict__ v_nrm,
    const float* __restrict__ v_col,
    const int* __restrict__ v_link,
    const float* __restrict__ poses,
    const UniRasterCam* __restrict__ cams,
    UniRasterProjVert* __restrict__ out_pv,
    int N_cams,
    int V,
    int L,
    int W,
    int H,
    float exp_scale,
    const float* __restrict__ link_mat_dr = nullptr,
    const float* __restrict__ world_light_dr = nullptr
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(N_cams) * V;
    if (idx >= total) return;
    int cam_i = int(idx / size_t(V));
    int vid = int(idx - size_t(cam_i) * V);
    const UniRasterCam cam = cams[cam_i];
    out_pv[idx] = project_and_shade_vertex<UNISIM_SHADING>(
        v_pos, v_nrm, v_col, v_link, poses, cam, vid, L, W, H, exp_scale, link_mat_dr, world_light_dr
    );
}

template <typename TileIdxT>
__global__ void k_bin_triangles_v4(
    const int* __restrict__ tris,
    const UniRasterProjVert* __restrict__ pv_all,
    int* __restrict__ tile_counts,
    TileIdxT* __restrict__ tile_lists,
    int N_cams,
    int V,
    int T,
    int W,
    int H,
    int tiles_x,
    int tiles_y,
    int max_tile_tris
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(N_cams) * T;
    if (idx >= total) return;
    int cam_i = int(idx / size_t(T));
    int tid = int(idx - size_t(cam_i) * T);

    const UniRasterProjVert* pv = pv_all + size_t(cam_i) * V;
    UniRasterProjVert v0 = pv[tris[tid * 3 + 0]];
    UniRasterProjVert v1 = pv[tris[tid * 3 + 1]];
    UniRasterProjVert v2 = pv[tris[tid * 3 + 2]];

    if (v0.z_cm <= 1.2f || v1.z_cm <= 1.2f || v2.z_cm <= 1.2f) return;

    float area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v1.sy - v0.sy) * (v2.sx - v0.sx);
    if (fabsf(area) < 1e-4f) return;

    float min_x = fminf(v0.sx, fminf(v1.sx, v2.sx));
    float max_x = fmaxf(v0.sx, fmaxf(v1.sx, v2.sx));
    float min_y = fminf(v0.sy, fminf(v1.sy, v2.sy));
    float max_y = fmaxf(v0.sy, fmaxf(v1.sy, v2.sy));

    // Lossless pixel-center (px + 0.5, py + 0.5) tight bounding-box culling
    int px0 = max(0, int(ceilf(min_x - 0.5005f)));
    int px1 = min(W - 1, int(floorf(max_x - 0.4995f)));
    int py0 = max(0, int(ceilf(min_y - 0.5005f)));
    int py1 = min(H - 1, int(floorf(max_y - 0.4995f)));
    if (px0 > px1 || py0 > py1) return;

    int tx0 = px0 / UNIRASTER_TILE_SZ;
    int tx1 = px1 / UNIRASTER_TILE_SZ;
    int ty0 = py0 / UNIRASTER_TILE_SZ;
    int ty1 = py1 / UNIRASTER_TILE_SZ;

    int num_tiles = tiles_x * tiles_y;
    size_t env_tile_base = size_t(cam_i) * num_tiles;

    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            size_t flat_tile = env_tile_base + ty * tiles_x + tx;
            int slot = atomicAdd(&tile_counts[flat_tile], 1);
            if (slot < max_tile_tris) {
                tile_lists[flat_tile * size_t(max_tile_tris) + slot] = TileIdxT(tid);
            }
        }
    }
}

template <typename TileIdxT, bool UNISIM_SHADING = false>
__global__ void k_project_shade_and_bin_triangles_v4(
    const float* __restrict__ v_pos,
    const float* __restrict__ v_nrm,
    const float* __restrict__ v_col,
    const int* __restrict__ v_link,
    const int* __restrict__ tris,
    const float* __restrict__ poses,
    const UniRasterCam* __restrict__ cams,
    UniRasterProjVert* __restrict__ out_pv,
    int* __restrict__ tile_counts,
    TileIdxT* __restrict__ tile_lists,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    int tiles_x,
    int tiles_y,
    int max_tile_tris,
    float exp_scale,
    const float* __restrict__ link_mat_dr = nullptr,
    const float* __restrict__ world_light_dr = nullptr
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(N_cams) * T;
    if (idx >= total) return;
    int cam_i = int(idx / size_t(T));
    int tid = int(idx - size_t(cam_i) * T);

    const UniRasterCam cam = cams[cam_i];
    int i0 = tris[tid * 3 + 0];
    int i1 = tris[tid * 3 + 1];
    int i2 = tris[tid * 3 + 2];
    UniRasterProjVert v0 = project_and_shade_vertex<UNISIM_SHADING>(
        v_pos, v_nrm, v_col, v_link, poses, cam, i0, L, W, H, exp_scale, link_mat_dr, world_light_dr
    );
    UniRasterProjVert v1 = project_and_shade_vertex<UNISIM_SHADING>(
        v_pos, v_nrm, v_col, v_link, poses, cam, i1, L, W, H, exp_scale, link_mat_dr, world_light_dr
    );
    UniRasterProjVert v2 = project_and_shade_vertex<UNISIM_SHADING>(
        v_pos, v_nrm, v_col, v_link, poses, cam, i2, L, W, H, exp_scale, link_mat_dr, world_light_dr
    );

    if (v0.z_cm <= 1.2f || v1.z_cm <= 1.2f || v2.z_cm <= 1.2f) return;

    float area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v1.sy - v0.sy) * (v2.sx - v0.sx);
    if (fabsf(area) < 1e-4f) return;

    float min_x = fminf(v0.sx, fminf(v1.sx, v2.sx));
    float max_x = fmaxf(v0.sx, fmaxf(v1.sx, v2.sx));
    float min_y = fminf(v0.sy, fminf(v1.sy, v2.sy));
    float max_y = fmaxf(v0.sy, fmaxf(v1.sy, v2.sy));

    int px0 = max(0, int(ceilf(min_x - 0.5005f)));
    int px1 = min(W - 1, int(floorf(max_x - 0.4995f)));
    int py0 = max(0, int(ceilf(min_y - 0.5005f)));
    int py1 = min(H - 1, int(floorf(max_y - 0.4995f)));
    if (px0 > px1 || py0 > py1) return;

    UniRasterProjVert* pv = out_pv + size_t(cam_i) * V;
    pv[i0] = v0;
    pv[i1] = v1;
    pv[i2] = v2;

    int tx0 = px0 / UNIRASTER_TILE_SZ;
    int tx1 = px1 / UNIRASTER_TILE_SZ;
    int ty0 = py0 / UNIRASTER_TILE_SZ;
    int ty1 = py1 / UNIRASTER_TILE_SZ;

    int num_tiles = tiles_x * tiles_y;
    size_t env_tile_base = size_t(cam_i) * num_tiles;

    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            size_t flat_tile = env_tile_base + ty * tiles_x + tx;
            int slot = atomicAdd(&tile_counts[flat_tile], 1);
            if (slot < max_tile_tris) {
                tile_lists[flat_tile * size_t(max_tile_tris) + slot] = TileIdxT(tid);
            }
        }
    }
}

struct __align__(16) SharedTriV4 {
    float e0_a, e0_b, cx, mat;
    float e1_a, e1_b, cy, max_inv_z;
    float iz2, diz0, diz1, r2;
    float dr0, dr1, g2, dg0;
    float dg1, b2, db0, db1;
};

__device__ __forceinline__ void trace_single_probe_cubemap(
    cudaTextureObject_t rgbd_lin_tex,
    cudaTextureObject_t rgbd_nn_tex,
    int p_idx,
    float3 P_k,
    float3 eye,
    float3 d,
    float t_seed,
    float3& out_rgb,
    float& out_t,
    float& out_rel_err
) {
    float t = fmaxf(1.5f, t_seed);
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        float3 X = f3_add(eye, f3_mul(d, t));
        float3 u = f3_sub(X, P_k);
        float r_lin = texCubemapLayered<float4>(rgbd_lin_tex, u.y, u.z, u.x, p_idx).w * 100.0f;
        float r_nn = texCubemapLayered<float4>(rgbd_nn_tex, u.y, u.z, u.x, p_idx).w * 100.0f;
        float r_s = (fabsf(r_lin - r_nn) > 42.5f) ? r_nn : r_lin;
        float u2 = f3_dot(u, u);
        float inv_u = rsqrtf(fmaxf(u2, 1e-12f));
        float3 S_pt = f3_add(P_k, f3_mul(f3_mul(u, inv_u), r_s));
        float t_next = fmaxf(1.5f, f3_dot(f3_sub(S_pt, eye), d));
        if ((it == 1 || it == 3) && __all_sync(__activemask(), fabsf(t_next - t) < 0.1f)) {
            t = t_next;
            break;
        }
        t = t_next;
    }
    float3 X_fin = f3_add(eye, f3_mul(d, t));
    float3 u_fin = f3_sub(X_fin, P_k);
    float r_act = sqrtf(fmaxf(f3_dot(u_fin, u_fin), 1.0f));
    float4 fin_lin = texCubemapLayered<float4>(rgbd_lin_tex, u_fin.y, u_fin.z, u_fin.x, p_idx);
    float4 fin_nn = texCubemapLayered<float4>(rgbd_nn_tex, u_fin.y, u_fin.z, u_fin.x, p_idx);
    float r_lin = fin_lin.w * 100.0f;
    float r_nn = fin_nn.w * 100.0f;
    float r_prb = (fabsf(r_lin - r_nn) > 42.5f) ? r_nn : r_lin;
    out_rgb = make_float3(fin_lin.x, fin_lin.y, fin_lin.z);
    out_rel_err = fabsf(r_act - r_prb) / fmaxf(fminf(r_act, r_prb), 40.0f);
    out_t = t;
}

__device__ __forceinline__ void store_rgbd_f16_vec64(
    __half* __restrict__ out_rgbd_f16,
    size_t out_px,
    float r,
    float g,
    float b,
    float d_m
) {
    __half2 h01 = __halves2half2(__float2half(r), __float2half(g));
    __half2 h23 = __halves2half2(__float2half(b), __float2half(d_m));
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&h01);
    packed.y = *reinterpret_cast<const uint32_t*>(&h23);
    __stcs(reinterpret_cast<uint2*>(out_rgbd_f16) + out_px, packed);
}

template <bool USE_DEPTH_BOUND = false>
__device__ __forceinline__ void load_shared_tri_v4(
    const UniRasterProjVert* __restrict__ pv,
    const int* __restrict__ tris,
    int tri_id,
    SharedTriV4& st
) {
    UniRasterProjVert a = pv[tris[tri_id * 3 + 0]];
    UniRasterProjVert b = pv[tris[tri_id * 3 + 1]];
    UniRasterProjVert c = pv[tris[tri_id * 3 + 2]];
    float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
    if (area < 0.0f) {
        UniRasterProjVert tmp = b; b = c; c = tmp;
        area = -area;
    }
    if (area > 1e-6f) {
        float inv_a = __frcp_rn(area);
        st.e0_a = (b.sy - c.sy) * inv_a;
        st.e0_b = (c.sx - b.sx) * inv_a;
        st.cx = c.sx;
        st.e1_a = (c.sy - a.sy) * inv_a;
        st.e1_b = (a.sx - c.sx) * inv_a;
        st.cy = c.sy;
        st.iz2 = c.inv_z; st.diz0 = a.inv_z - c.inv_z; st.diz1 = b.inv_z - c.inv_z;
        st.r2 = c.r; st.dr0 = a.r - c.r; st.dr1 = b.r - c.r;
        st.g2 = c.g; st.dg0 = a.g - c.g; st.dg1 = b.g - c.g;
        st.b2 = c.b; st.db0 = a.b - c.b; st.db1 = b.b - c.b;
        st.mat = (a.pad < -1.5f && b.pad < -1.5f && c.pad < -1.5f) ? -2.0f : 0.0f;
        if (USE_DEPTH_BOUND) {
            // Leave slack for edge tolerance and floating-point rounding.
            st.max_inv_z = 1.0001f * fmaxf(a.inv_z, fmaxf(b.inv_z, c.inv_z));
        } else {
            st.max_inv_z = 1.0f;
        }
    } else {
        st.max_inv_z = -1.0f;
    }
}

template <bool USE_DEPTH_BOUND = false>
__device__ __forceinline__ bool raster_test_shared_tri_v4(
    const SharedTriV4& t,
    float sample_x,
    float sample_y,
    float best_inv_z,
    float& out_w0,
    float& out_w1,
    float& out_iz
) {
    if (USE_DEPTH_BOUND ? t.max_inv_z <= best_inv_z : t.max_inv_z < 0.0f) return false;
    float dx = sample_x - t.cx;
    float dy = sample_y - t.cy;
    float w0 = __fadd_rn(__fmul_rn(t.e0_a, dx), __fmul_rn(t.e0_b, dy));
    float w1 = __fadd_rn(__fmul_rn(t.e1_a, dx), __fmul_rn(t.e1_b, dy));
    // Evaluate all three edges before branching so lanes reject together.
    if ((w0 < -2e-6f) | (w1 < -2e-6f) | ((w0 + w1) > 1.000002f)) return false;
    float iz = fmaf(w0, t.diz0, fmaf(w1, t.diz1, t.iz2));
    if (!(iz > best_inv_z && iz > 1e-6f)) return false;
    out_w0 = w0;
    out_w1 = w1;
    out_iz = iz;
    return true;
}

// Ultra-lean L2-cached rasterizer for fixed-camera multi-env batches:
//   - count == 0 tiles execute a pure 64-bit L2->DRAM copy (bit-exact background, zero compute).
//   - count > 0 tiles rasterize SharedTriV4 dynamic foreground and depth-composite against L2 cache.
template <bool HAS_DYNAMIC, bool HAS_TABLETOP, typename TileIdxT, int TRI_BATCH = 32>
__global__ void __launch_bounds__(256, 4) k_raster_fixed_bg_v4(
    const uint2* __restrict__ fixed_bg_u2,     // [num_cameras, H, W] packed FP16 RGB-D
    const UniRasterCam* __restrict__ cams,
    const float* __restrict__ poses,
    const int* __restrict__ tris,
    const UniRasterProjVert* __restrict__ pv_all,
    const int* __restrict__ tile_counts,
    const TileIdxT* __restrict__ tile_lists,
    uint2* __restrict__ out_rgbd_u2,
    int N_cams,
    int num_cameras,
    int V,
    int T,
    int L,
    int W,
    int H,
    int tiles_x,
    int tiles_y,
    int max_tile_tris,
    int tiles_per_group,
    int num_groups,
    const float* __restrict__ world_table_dr = nullptr
) {
    __shared__ SharedTriV4 s_tris[HAS_DYNAMIC ? TRI_BATCH : 1];

    int cam_i = blockIdx.x / num_groups;
    int group_i = blockIdx.x - cam_i * num_groups;
    if (cam_i >= N_cams) return;

    int lin_tid = threadIdx.y * UNIRASTER_TILE_SZ + threadIdx.x;
    int c_local = (num_cameras > 1) ? (cam_i % num_cameras) : 0;
    int num_tiles = tiles_x * tiles_y;
    int group_end = min((group_i + 1) * tiles_per_group, num_tiles);
    const UniRasterProjVert* pv = HAS_DYNAMIC ? (pv_all + size_t(cam_i) * V) : nullptr;
    size_t bg_cam_base = size_t(c_local) * H * W;
    size_t out_cam_base = size_t(cam_i) * H * W;

    for (int tile_idx = group_i * tiles_per_group; tile_idx < group_end; ++tile_idx) {
        int tx = tile_idx % tiles_x;
        int ty = tile_idx / tiles_x;
        int px = tx * UNIRASTER_TILE_SZ + threadIdx.x;
        int py = ty * UNIRASTER_TILE_SZ + threadIdx.y;
        bool valid_px = (px < W && py < H);

        size_t flat_tile = size_t(cam_i) * num_tiles + tile_idx;
        // Truncated tile lists are not depth-safe; overflow tiles scan the full triangle set.
        bool tile_overflow = HAS_DYNAMIC && tile_counts[flat_tile] > max_tile_tris;
        int count = tile_overflow ? T : (HAS_DYNAMIC ? min(tile_counts[flat_tile], max_tile_tris) : 0);

        if (!HAS_DYNAMIC || count == 0) {
            if (valid_px) {
                size_t px_off = size_t(py) * W + px;
                __stcs(out_rgbd_u2 + out_cam_base + px_off, __ldg(fixed_bg_u2 + bg_cam_base + px_off));
            }
            continue;
        }

        float best_r = 0.0f, best_g = 0.0f, best_b = 0.0f;
        float best_inv_z = 0.0f;
        float best_mat = 0.0f;
        float sample_x = float(px) + 0.5f;
        float sample_y = float(py) + 0.5f;

        for (int base = 0; base < count; base += TRI_BATCH) {
            int chunk = min(TRI_BATCH, count - base);
            if (lin_tid < chunk) {
                int tri_id = tile_overflow ? base + lin_tid : int(tile_lists[flat_tile * size_t(max_tile_tris) + base + lin_tid]);
                SharedTriV4 st;
                load_shared_tri_v4(pv, tris, tri_id, st);
                s_tris[lin_tid] = st;
            }
            __syncthreads();
            if (valid_px) {
                #pragma unroll 4
                for (int k = 0; k < chunk; ++k) {
                    const SharedTriV4& t = s_tris[k];
                    float w0, w1, iz;
                    if (raster_test_shared_tri_v4(t, sample_x, sample_y, best_inv_z, w0, w1, iz)) {
                        best_inv_z = iz;
                        best_r = fmaf(w0, t.dr0, fmaf(w1, t.dr1, t.r2));
                        best_g = fmaf(w0, t.dg0, fmaf(w1, t.dg1, t.g2));
                        best_b = fmaf(w0, t.db0, fmaf(w1, t.db1, t.b2));
                        if (HAS_TABLETOP) best_mat = t.mat;
                    }
                }
            }
            __syncthreads();
        }

        if (valid_px) {
            size_t px_off = size_t(py) * W + px;
            uint2 bg_packed = __ldg(fixed_bg_u2 + bg_cam_base + px_off);
            if (best_inv_z <= 0.0f) {
                __stcs(out_rgbd_u2 + out_cam_base + px_off, bg_packed);
            } else {
                __half2 bg_h23 = *reinterpret_cast<const __half2*>(&bg_packed.y);
                float bg_d_m = __half2float(__high2half(bg_h23));
                float dyn_d_m = 0.01f / best_inv_z;
                if (bg_d_m <= 0.0f || dyn_d_m < bg_d_m) {
                    float far_m = cams[cam_i].pad2;
                    if (HAS_TABLETOP && best_mat < -1.5f) {
                        UniRasterCam cam = cams[cam_i];
                        float best_z = dyn_d_m * 100.0f;
                        float inv_focal = 1.0f / cam.focal;
                        float rx_o = (sample_x - cam.cx) * inv_focal;
                        float ry_o = (cam.cy - sample_y) * inv_focal;
                        float3 hit_w = make_float3(
                            cam.eye[0] + best_z * (cam.fwd[0] + rx_o * cam.right[0] + ry_o * cam.up[0]),
                            cam.eye[1] + best_z * (cam.fwd[1] + rx_o * cam.right[1] + ry_o * cam.up[1]),
                            cam.eye[2] + best_z * (cam.fwd[2] + rx_o * cam.right[2] + ry_o * cam.up[2])
                        );
                        float ao = 1.0f;
                        int world_i = cam.world_idx;
                        if (L >= 2) {
                            const float* env_tf = poses + size_t(world_i) * L * 7;
                            int l_max = (L > 2) ? (L - 1) : L;
                            for (int lid = 1; lid < l_max; ++lid) {
                                const float* ctf = env_tf + lid * 7;
                                float dz_above = ctf[2] - hit_w.z;
                                if (dz_above > 0.35f && dz_above < 16.0f) {
                                    float dx_o = hit_w.x - (ctf[0] + 0.18f * dz_above);
                                    float dy_o = hit_w.y - (ctf[1] + 0.12f * dz_above);
                                    float d2_o = (dx_o * dx_o + dy_o * dy_o) * (1.0f / 30.0f);
                                    if (d2_o < 3.0f) {
                                        float h_w = expf(-dz_above * 0.13f);
                                        ao *= (1.0f - 0.17f * h_w * expf(-d2_o));
                                    }
                                }
                            }
                            ao = fmaxf(ao, 0.68f);
                        }
                        float vign = 1.03f - 0.0005f * sqrtf((hit_w.x - 50.0f) * (hit_w.x - 50.0f) + hit_w.y * hit_w.y);
                        vign = fminf(fmaxf(vign, 0.88f), 1.04f);
                        float3 oak_c = world_table_dr != nullptr
                            ? eval_dr_tabletop_srgb(hit_w.x, hit_w.y, ao * vign, world_table_dr + size_t(world_i) * 8)
                            : eval_natural_oak_wood_srgb(hit_w.x, hit_w.y, ao * vign);
                        best_r = oak_c.x;
                        best_g = oak_c.y;
                        best_b = oak_c.z;
                    }
                    if (far_m > 0.0f) dyn_d_m = fminf(dyn_d_m, far_m);
                    __half2 h01 = __halves2half2(__float2half(best_r), __float2half(best_g));
                    __half2 h23 = __halves2half2(__float2half(best_b), __float2half(dyn_d_m));
                    uint2 out_p;
                    out_p.x = *reinterpret_cast<const uint32_t*>(&h01);
                    out_p.y = *reinterpret_cast<const uint32_t*>(&h23);
                    __stcs(out_rgbd_u2 + out_cam_base + px_off, out_p);
                } else {
                    __stcs(out_rgbd_u2 + out_cam_base + px_off, bg_packed);
                }
            }
        }
    }
}

template <bool HAS_DYNAMIC, bool USE_CUBEMAP, bool HAS_TABLETOP, typename TileIdxT, bool SINGLE_PROBE = false, int TRI_BATCH = 32>
__global__ void __launch_bounds__(256, 3) k_raster_lightfield_tiles_v4(
    const float* __restrict__ probes_pos_cm,
    const uint8_t* __restrict__ probes_rgb,
    const float* __restrict__ probes_rad_cm,
    cudaTextureObject_t rgb_texture,
    cudaTextureObject_t rgbd_lin_tex,
    cudaTextureObject_t rgbd_nn_tex,
    const UniRasterCam* __restrict__ cams,
    const float* __restrict__ poses,
    const int* __restrict__ tris,
    const UniRasterProjVert* __restrict__ pv_all,
    const int* __restrict__ tile_counts,
    const TileIdxT* __restrict__ tile_lists,
    uint8_t* __restrict__ out_rgb_u8,
    __half* __restrict__ out_rgbd_f16,
    int P,
    int S,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    int tiles_x,
    int tiles_y,
    int max_tile_tris,
    int shadow_mode,
    int mode,
    int tiles_per_group,
    int num_groups,
    const float* __restrict__ world_table_dr = nullptr
) {
    __shared__ SharedTriV4 s_tris[HAS_DYNAMIC ? TRI_BATCH : 1];
    __shared__ int s_pidx[3];
    __shared__ float s_pw[3];
    __shared__ float3 s_ppos[3];
    __shared__ const float* s_prad[3];
    __shared__ const uint8_t* s_prgb[3];
    __shared__ int s_kcount;
    __shared__ int s_zero_parallax;

    int cam_i = blockIdx.x / num_groups;
    int group_i = blockIdx.x - cam_i * num_groups;
    if (cam_i >= N_cams) return;

    int lin_tid = threadIdx.y * UNIRASTER_TILE_SZ + threadIdx.x;

    UniRasterCam cam = cams[cam_i];
    int world_i = cam.world_idx;
    float3 eye = make_float3(cam.eye[0], cam.eye[1], cam.eye[2]);
    float3 fwd = make_float3(cam.fwd[0], cam.fwd[1], cam.fwd[2]);
    float3 right = make_float3(cam.right[0], cam.right[1], cam.right[2]);
    float3 up = make_float3(cam.up[0], cam.up[1], cam.up[2]);
    float inv_focal = 1.0f / cam.focal;

    static_assert(!SINGLE_PROBE || !USE_CUBEMAP, "Single-probe specialization requires software sampling");
    float3 single_probe_pos{};
    float single_weight = 1.0f;
    if (SINGLE_PROBE) {
        // Probe ranking cannot change the selected index when P == 1.
        single_probe_pos = make_float3(probes_pos_cm[0], probes_pos_cm[1], probes_pos_cm[2]);
        float dx = eye.x - single_probe_pos.x;
        float dy = eye.y - single_probe_pos.y;
        float dz = eye.z - single_probe_pos.z;
        float d2 = dx * dx + dy * dy + dz * dz;
        float selected_d2 = (fabsf(dx) > 4500.0f || fabsf(dy) > 4500.0f) ? 1e30f : fminf(d2, 1e30f);
        float dist_cm = sqrtf(selected_d2);
        float wk = 1.0f / (6.0f + dist_cm * 0.035f * dist_cm);
        single_weight = wk * (1.0f / fmaxf(wk, 1e-8f));
    } else if (lin_tid == 0) {
        int k_use = min(P, 3);
        s_kcount = k_use;
        float best_score[3] = {1e30f, 1e30f, 1e30f};
        float best_d2[3] = {1e30f, 1e30f, 1e30f};
        int best_i[3] = {0, 0, 0};
        for (int pi = 0; pi < P; ++pi) {
            float dx = eye.x - probes_pos_cm[pi * 3 + 0];
            if (fabsf(dx) > 4500.0f) continue;
            float dy = eye.y - probes_pos_cm[pi * 3 + 1];
            if (fabsf(dy) > 4500.0f) continue;
            float dz = eye.z - probes_pos_cm[pi * 3 + 2];
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= best_score[2]) continue;
            float dist_cm = sqrtf(d2);
            float score = d2;
            if (dist_cm > 8.0f) {
                float wall_r = USE_CUBEMAP
                    ? (texCubemapLayered<float4>(rgbd_nn_tex, dy, dz, dx, pi).w * 100.0f)
                    : sample_probe_depth_nn(probes_rad_cm, pi, S, make_float3(dx, dy, dz));
                if (dist_cm > wall_r + 12.0f) {
                    score = d2 + 1.0e9f;
                }
            }
            if (score < best_score[0]) {
                best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                best_score[1] = best_score[0]; best_d2[1] = best_d2[0]; best_i[1] = best_i[0];
                best_score[0] = score;         best_d2[0] = d2;         best_i[0] = pi;
            } else if (score < best_score[1]) {
                best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                best_score[1] = score;         best_d2[1] = d2;         best_i[1] = pi;
            } else if (score < best_score[2]) {
                best_score[2] = score;         best_d2[2] = d2;         best_i[2] = pi;
            }
        }
        float wsum = 0.0f;
        for (int k = 0; k < k_use; ++k) {
            int pid = best_i[k];
            s_pidx[k] = pid;
            s_ppos[k] = make_float3(probes_pos_cm[pid * 3 + 0], probes_pos_cm[pid * 3 + 1], probes_pos_cm[pid * 3 + 2]);
            if (!USE_CUBEMAP) {
                s_prad[k] = probes_rad_cm + size_t(pid) * 6 * S * S;
                s_prgb[k] = probes_rgb + size_t(pid) * 6 * S * S * 3;
            }
            float dist_cm = sqrtf(best_d2[k]);
            float wk = 1.0f / (6.0f + dist_cm * 0.035f * dist_cm);
            if (best_score[k] >= 1.0e9f && k > 0) wk *= 1e-4f;
            if (k == 2) wk *= 0.25f;
            s_pw[k] = wk;
            wsum += wk;
        }
        float inv_w = 1.0f / fmaxf(wsum, 1e-8f);
        for (int k = 0; k < k_use; ++k) s_pw[k] *= inv_w;
        s_zero_parallax = (USE_CUBEMAP && best_d2[0] < 0.0625f && shadow_mode == 0) ? 1 : 0;
    }
    if (!SINGLE_PROBE) __syncthreads();

    int num_tiles = tiles_x * tiles_y;
    int group_end = min((group_i + 1) * tiles_per_group, num_tiles);
    const UniRasterProjVert* pv = HAS_DYNAMIC ? (pv_all + size_t(cam_i) * V) : nullptr;
    int p0 = SINGLE_PROBE ? 0 : s_pidx[0];

    for (int tile_idx = group_i * tiles_per_group; tile_idx < group_end; ++tile_idx) {
        int tx = tile_idx % tiles_x;
        int ty = tile_idx / tiles_x;
        int px = tx * UNIRASTER_TILE_SZ + threadIdx.x;
        int py = ty * UNIRASTER_TILE_SZ + threadIdx.y;
        bool valid_px = (px < W && py < H);

        float best_r = 0.0f, best_g = 0.0f, best_b = 0.0f;
        float best_z = 1e9f;
        float best_inv_z = 0.0f;
        float best_mat = 0.0f;

        if (USE_CUBEMAP && s_zero_parallax != 0) {
            // Ultra-Fast Path: Foreground-First Dynamic Rasterizer + Unified RGBA16F Cubemap TMU
            if (HAS_DYNAMIC) {
                size_t flat_tile = size_t(cam_i) * num_tiles + tile_idx;
                // Truncated tile lists are not depth-safe; overflow tiles scan the full triangle set.
                bool tile_overflow = tile_counts[flat_tile] > max_tile_tris;
                int count = tile_overflow ? T : min(tile_counts[flat_tile], max_tile_tris);
                if (count > 0) {
                    float sample_x = float(px) + 0.5f;
                    float sample_y = float(py) + 0.5f;
                    for (int base = 0; base < count; base += TRI_BATCH) {
                        int chunk = min(TRI_BATCH, count - base);
                        if (lin_tid < chunk) {
                            int tri_id = tile_overflow ? base + lin_tid : int(tile_lists[flat_tile * size_t(max_tile_tris) + base + lin_tid]);
                            SharedTriV4 st;
                            load_shared_tri_v4(pv, tris, tri_id, st);
                            s_tris[lin_tid] = st;
                        }
                        __syncthreads();
                        if (valid_px) {
                            #pragma unroll 4
                            for (int k = 0; k < chunk; ++k) {
                                const SharedTriV4& t = s_tris[k];
                                float w0, w1, iz;
                                if (raster_test_shared_tri_v4(t, sample_x, sample_y, best_inv_z, w0, w1, iz)) {
                                    best_inv_z = iz;
                                    best_r = fmaf(w0, t.dr0, fmaf(w1, t.dr1, t.r2));
                                    best_g = fmaf(w0, t.dg0, fmaf(w1, t.dg1, t.g2));
                                    best_b = fmaf(w0, t.db0, fmaf(w1, t.db1, t.b2));
                                    if (HAS_TABLETOP) best_mat = t.mat;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }

            if (valid_px) {
                float rx = (float(px) + 0.5f - cam.cx) * inv_focal;
                float ry = (cam.cy - (float(py) + 0.5f)) * inv_focal;
                float3 raw_ray = make_float3(
                    fwd.x + rx * right.x + ry * up.x,
                    fwd.y + rx * right.y + ry * up.y,
                    fwd.z + rx * right.z + ry * up.z
                );
                float inv_rlen = rsqrtf(fmaxf(f3_dot(raw_ray, raw_ray), 1e-12f));
                float3 d = f3_mul(raw_ray, inv_rlen);
                float cos_fwd = f3_dot(d, fwd);

                float4 c_lin = texCubemapLayered<float4>(rgbd_lin_tex, d.y, d.z, d.x, p0);
                float4 c_nn = texCubemapLayered<float4>(rgbd_nn_tex, d.y, d.z, d.x, p0);
                float d_lin = c_lin.w * 100.0f;
                float d_nn = c_nn.w * 100.0f;
                float bg_z_cm = ((fabsf(d_lin - d_nn) > 42.5f) ? d_nn : d_lin) * cos_fwd;

                if (HAS_DYNAMIC && best_inv_z > 0.0f && (best_inv_z * bg_z_cm) > 1.0f) {
                    best_z = 1.0f / best_inv_z;
                } else {
                    best_r = c_lin.x;
                    best_g = c_lin.y;
                    best_b = c_lin.z;
                    best_z = bg_z_cm;
                    best_mat = 0.0f;
                }
            }
        } else {
            // General 6-DoF Parallax Multi-Probe Path (Unified RGBA16F Cubemap TMU + Adaptive Early-Exit)
            if (valid_px) {
                float rx = (float(px) + 0.5f - cam.cx) * inv_focal;
                float ry = (cam.cy - (float(py) + 0.5f)) * inv_focal;
                float3 raw_ray = make_float3(
                    fwd.x + rx * right.x + ry * up.x,
                    fwd.y + rx * right.y + ry * up.y,
                    fwd.z + rx * right.z + ry * up.z
                );
                float inv_rlen = rsqrtf(fmaxf(f3_dot(raw_ray, raw_ray), 1e-12f));
                float3 d = f3_mul(raw_ray, inv_rlen);
                float cos_fwd = f3_dot(d, fwd);

                float d_init0 = USE_CUBEMAP
                    ? (texCubemapLayered<float4>(rgbd_nn_tex, d.y, d.z, d.x, p0).w * 100.0f)
                    : sample_probe_depth_nn(probes_rad_cm, p0, S, d);
                float d_init1 = d_init0;
                if (!SINGLE_PROBE && s_kcount > 1) {
                    d_init1 = USE_CUBEMAP
                        ? (texCubemapLayered<float4>(rgbd_nn_tex, d.y, d.z, d.x, s_pidx[1]).w * 100.0f)
                        : sample_probe_depth_nn(probes_rad_cm, s_pidx[1], S, d);
                }
                float t_min_seed = fminf(d_init0, d_init1);

                float3 prgb0;
                float pt0, perr0;
                if (USE_CUBEMAP) {
                    trace_single_probe_cubemap(
                        rgbd_lin_tex, rgbd_nn_tex, p0, SINGLE_PROBE ? single_probe_pos : s_ppos[0], eye, d, t_min_seed, prgb0, pt0, perr0
                    );
                } else {
                    trace_single_probe(
                        SINGLE_PROBE ? probes_rgb : s_prgb[0], SINGLE_PROBE ? probes_rad_cm : s_prad[0],
                        rgb_texture, p0, P * 6 * S, SINGLE_PROBE ? single_probe_pos : s_ppos[0], S, eye, d, t_min_seed, prgb0, pt0, perr0
                    );
                }

                float vis_w0 = (SINGLE_PROBE ? single_weight : s_pw[0]) / (1.0f + 42.0f * perr0 * perr0);
                float3 acc_rgb = f3_mul(prgb0, vis_w0);
                float acc_w = vis_w0;
                float best_err = perr0;
                float best_t_ray = pt0;

                if (!SINGLE_PROBE && s_kcount > 1 && (perr0 >= 0.015f || s_pw[1] >= 0.05f)) {
                    float3 prgb1;
                    float pt1, perr1;
                    if (USE_CUBEMAP) {
                        trace_single_probe_cubemap(
                            rgbd_lin_tex, rgbd_nn_tex, s_pidx[1], s_ppos[1], eye, d, d_init1, prgb1, pt1, perr1
                        );
                    } else {
                        trace_single_probe(
                            s_prgb[1], s_prad[1], rgb_texture, s_pidx[1], P * 6 * S, s_ppos[1], S, eye, d, d_init1, prgb1, pt1, perr1
                        );
                    }
                    float vis_w1 = s_pw[1] / (1.0f + 42.0f * perr1 * perr1);
                    acc_rgb = f3_add(acc_rgb, f3_mul(prgb1, vis_w1));
                    acc_w += vis_w1;
                    if (perr1 < best_err) {
                        best_err = perr1;
                        best_t_ray = pt1;
                    }
                }

                if (!SINGLE_PROBE && s_kcount > 2 && (best_err >= 0.015f || s_pw[2] >= 0.08f)) {
                    float d_init2 = USE_CUBEMAP
                        ? (texCubemapLayered<float4>(rgbd_nn_tex, d.y, d.z, d.x, s_pidx[2]).w * 100.0f)
                        : sample_probe_depth_nn(probes_rad_cm, s_pidx[2], S, d);
                    float3 prgb2;
                    float pt2, perr2;
                    if (USE_CUBEMAP) {
                        trace_single_probe_cubemap(
                            rgbd_lin_tex, rgbd_nn_tex, s_pidx[2], s_ppos[2], eye, d, d_init2, prgb2, pt2, perr2
                        );
                    } else {
                        trace_single_probe(
                            s_prgb[2], s_prad[2], rgb_texture, s_pidx[2], P * 6 * S, s_ppos[2], S, eye, d, d_init2, prgb2, pt2, perr2
                        );
                    }
                    float vis_w2 = s_pw[2] / (1.0f + 42.0f * perr2 * perr2);
                    acc_rgb = f3_add(acc_rgb, f3_mul(prgb2, vis_w2));
                    acc_w += vis_w2;
                    if (perr2 < best_err) {
                        best_err = perr2;
                        best_t_ray = pt2;
                    }
                }

                float inv_aw = 1.0f / fmaxf(acc_w, 1e-8f);
                best_r = acc_rgb.x * inv_aw;
                best_g = acc_rgb.y * inv_aw;
                best_b = acc_rgb.z * inv_aw;
                best_z = best_t_ray * cos_fwd;
                best_inv_z = (best_z > 1e-4f && best_z < 1e8f) ? (1.0f / best_z) : 0.0f;

                if (shadow_mode == 1 && best_z < 2200.0f && L >= 2) {
                    float3 w_pt = f3_add(eye, f3_mul(d, best_t_ray));
                    const float* env_tf = poses + size_t(world_i) * L * 7;
                    float sh_atten = 1.0f;
                    for (int lid = 1; lid < L; ++lid) {
                        const float* ctf = env_tf + lid * 7;
                        float dz_g = w_pt.z - ctf[2];
                        if (dz_g > -18.0f && dz_g < 18.0f) {
                            float3 rel_b = make_float3(w_pt.x - ctf[0], w_pt.y - ctf[1], 0.0f);
                            float4 q_inv = make_float4(-ctf[3], -ctf[4], -ctf[5], ctf[6]);
                            float3 loc_b = uniraster_quat_rotate(q_inv, rel_b);
                            float dx_b = fmaxf(fabsf(loc_b.x - 6.0f) - 19.0f, 0.0f) * (1.0f / 20.0f);
                            float dy_b = fmaxf(fabsf(loc_b.y - 5.0f) - 91.0f, 0.0f) * (1.0f / 20.0f);
                            float d2 = dx_b * dx_b + dy_b * dy_b;
                            if (d2 < 2.2f) {
                                sh_atten *= (1.0f - 0.36f * expf(-1.7f * d2));
                            }
                        }
                    }
                    best_r *= sh_atten;
                    best_g *= sh_atten;
                    best_b *= (sh_atten * 0.97f + 0.03f);
                }
            }

            if (HAS_DYNAMIC) {
                size_t flat_tile = size_t(cam_i) * num_tiles + tile_idx;
                // Truncated tile lists are not depth-safe; overflow tiles scan the full triangle set.
                bool tile_overflow = tile_counts[flat_tile] > max_tile_tris;
                int count = tile_overflow ? T : min(tile_counts[flat_tile], max_tile_tris);
                if (count > 0) {
                    float sample_x = float(px) + 0.5f;
                    float sample_y = float(py) + 0.5f;
                    bool dyn_hit = false;
                    for (int base = 0; base < count; base += TRI_BATCH) {
                        int chunk = min(TRI_BATCH, count - base);
                        if (lin_tid < chunk) {
                            int tri_id = tile_overflow ? base + lin_tid : int(tile_lists[flat_tile * size_t(max_tile_tris) + base + lin_tid]);
                            SharedTriV4 st;
                            load_shared_tri_v4<true>(pv, tris, tri_id, st);
                            s_tris[lin_tid] = st;
                        }
                        __syncthreads();
                        if (valid_px) {
                            #pragma unroll 4
                            for (int k = 0; k < chunk; ++k) {
                                const SharedTriV4& t = s_tris[k];
                                float w0, w1, iz;
                                if (raster_test_shared_tri_v4<true>(t, sample_x, sample_y, best_inv_z, w0, w1, iz)) {
                                    best_inv_z = iz;
                                    best_r = fmaf(w0, t.dr0, fmaf(w1, t.dr1, t.r2));
                                    best_g = fmaf(w0, t.dg0, fmaf(w1, t.dg1, t.g2));
                                    best_b = fmaf(w0, t.db0, fmaf(w1, t.db1, t.b2));
                                    if (HAS_TABLETOP) best_mat = t.mat;
                                    dyn_hit = true;
                                }
                            }
                        }
                        __syncthreads();
                    }
                    if (valid_px && dyn_hit) {
                        best_z = 1.0f / best_inv_z;
                    }
                }
            }
        }

        if (HAS_DYNAMIC && HAS_TABLETOP && valid_px && best_mat < -1.5f && best_z < 1e7f) {
            float rx_o = (float(px) + 0.5f - cam.cx) * inv_focal;
            float ry_o = (cam.cy - (float(py) + 0.5f)) * inv_focal;
            float3 hit_w = make_float3(
                eye.x + best_z * (fwd.x + rx_o * right.x + ry_o * up.x),
                eye.y + best_z * (fwd.y + rx_o * right.y + ry_o * up.y),
                eye.z + best_z * (fwd.z + rx_o * right.z + ry_o * up.z)
            );
            float ao = 1.0f;
            if (L >= 2) {
                const float* env_tf = poses + size_t(world_i) * L * 7;
                int l_max = (L > 2) ? (L - 1) : L;
                for (int lid = 1; lid < l_max; ++lid) {
                    const float* ctf = env_tf + lid * 7;
                    float dz_above = ctf[2] - hit_w.z;
                    if (dz_above > 0.35f && dz_above < 16.0f) {
                        float dx_o = hit_w.x - (ctf[0] + 0.18f * dz_above);
                        float dy_o = hit_w.y - (ctf[1] + 0.12f * dz_above);
                        float d2_o = (dx_o * dx_o + dy_o * dy_o) * (1.0f / 30.0f);
                        if (d2_o < 3.0f) {
                            float h_w = expf(-dz_above * 0.13f);
                            ao *= (1.0f - 0.17f * h_w * expf(-d2_o));
                        }
                    }
                }
                ao = fmaxf(ao, 0.68f);
            }
            float vign = 1.03f - 0.0005f * sqrtf((hit_w.x - 50.0f) * (hit_w.x - 50.0f) + hit_w.y * hit_w.y);
            vign = fminf(fmaxf(vign, 0.88f), 1.04f);
            float3 oak_c = world_table_dr != nullptr
                ? eval_dr_tabletop_srgb(hit_w.x, hit_w.y, ao * vign, world_table_dr + size_t(world_i) * 8)
                : eval_natural_oak_wood_srgb(hit_w.x, hit_w.y, ao * vign);
            best_r = oak_c.x;
            best_g = oak_c.y;
            best_b = oak_c.z;
        }

        if (valid_px) {
            size_t out_px = (size_t(cam_i) * H + py) * W + px;
            if (mode == 0) {
                out_rgb_u8[out_px * 3 + 0] = uint8_t(fminf(fmaxf(best_r * 255.0f + 0.5f, 0.0f), 255.0f));
                out_rgb_u8[out_px * 3 + 1] = uint8_t(fminf(fmaxf(best_g * 255.0f + 0.5f, 0.0f), 255.0f));
                out_rgb_u8[out_px * 3 + 2] = uint8_t(fminf(fmaxf(best_b * 255.0f + 0.5f, 0.0f), 255.0f));
            } else {
                float d_m = (best_z < 1e8f) ? (best_z * 0.01f) : 0.0f;
                if (cam.pad2 > 0.0f) d_m = fminf(d_m, cam.pad2);
                store_rgbd_f16_vec64(out_rgbd_f16, out_px, best_r, best_g, best_b, d_m);
            }
        }
    }
}

template <typename TileIdxT, bool UNISIM_SHADING = false>
static int launch_lightfield_v4_core(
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
    int num_cameras_fixed,
    const float* poses,
    UniRasterCam* cam_scratch,
    UniRasterProjVert* pv_scratch,
    int* tile_counts_scratch,
    TileIdxT* tile_lists_scratch,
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
    int has_tabletop,
    float exp_scale,
    int shadow_mode,
    int mode,
    const float* link_mat_dr,
    const float* world_light_dr,
    const float* world_table_dr,
    cudaStream_t stream
) {
    int tiles_x = (W + UNIRASTER_TILE_SZ - 1) / UNIRASTER_TILE_SZ;
    int tiles_y = (H + UNIRASTER_TILE_SZ - 1) / UNIRASTER_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    bool has_dynamic = V > 0 && T > 0;

    if (has_dynamic) {
        cudaMemsetAsync(tile_counts_scratch, 0, size_t(N_cams) * num_tiles * sizeof(int), stream);
        const int blk_sz = 128;
        if (V >= 2 * T) {
            size_t total_t = size_t(N_cams) * T;
            int grid_t = int((total_t + blk_sz - 1) / blk_sz);
            k_project_shade_and_bin_triangles_v4<TileIdxT, UNISIM_SHADING><<<grid_t, blk_sz, 0, stream>>>(
                v_pos, v_nrm, v_col, v_link, tris, poses, cam_scratch, pv_scratch,
                tile_counts_scratch, tile_lists_scratch, N_cams, V, T, L, W, H,
                tiles_x, tiles_y, max_tile_tris, exp_scale, link_mat_dr, world_light_dr
            );
        } else {
            size_t total_v = size_t(N_cams) * V;
            int grid_v = int((total_v + blk_sz - 1) / blk_sz);
            k_project_and_shade_verts_v4<UNISIM_SHADING><<<grid_v, blk_sz, 0, stream>>>(
                v_pos, v_nrm, v_col, v_link, poses, cam_scratch, pv_scratch,
                N_cams, V, L, W, H, exp_scale, link_mat_dr, world_light_dr
            );
            size_t total_t = size_t(N_cams) * T;
            int grid_t = int((total_t + blk_sz - 1) / blk_sz);
            k_bin_triangles_v4<TileIdxT><<<grid_t, blk_sz, 0, stream>>>(
                tris, pv_scratch, tile_counts_scratch, tile_lists_scratch,
                N_cams, V, T, W, H, tiles_x, tiles_y, max_tile_tris
            );
        }
    }

    dim3 blk_r(UNIRASTER_TILE_SZ, UNIRASTER_TILE_SZ, 1);

    // Larger batches amortize barriers in dense tiles. Keep the smaller
    // shared-memory allocation when tile lists are sized for sparse geometry.
    const bool use_large_tri_batch = max_tile_tris >= 256;

    if (fixed_bg_rgbd_f16 != nullptr && num_cameras_fixed > 0 && shadow_mode == 0 && mode == 1) {
        // Ultra-lean L2-cached fixed-camera fast path: fine-grained tile groups eliminate dynamic load imbalance.
        const int target_blocks = has_dynamic ? 65536 : 32768;
        int groups_per_camera = min(num_tiles, max(1, (target_blocks + N_cams - 1) / N_cams));
        int tiles_per_group = (num_tiles + groups_per_camera - 1) / groups_per_camera;
        int num_groups = (num_tiles + tiles_per_group - 1) / tiles_per_group;
        int total_blocks = num_groups * N_cams;
        const uint2* bg_u2 = reinterpret_cast<const uint2*>(fixed_bg_rgbd_f16);
        uint2* out_u2 = reinterpret_cast<uint2*>(out_frames);

        if (has_dynamic) {
            if (has_tabletop) {
                const auto raster = use_large_tri_batch
                    ? k_raster_fixed_bg_v4<true, true, TileIdxT, 128>
                    : k_raster_fixed_bg_v4<true, true, TileIdxT>;
                raster<<<total_blocks, blk_r, 0, stream>>>(
                    bg_u2, cam_scratch, poses, tris, pv_scratch, tile_counts_scratch, tile_lists_scratch,
                    out_u2, N_cams, num_cameras_fixed, V, T, L, W, H, tiles_x, tiles_y, max_tile_tris,
                    tiles_per_group, num_groups, world_table_dr
                );
            } else {
                const auto raster = use_large_tri_batch
                    ? k_raster_fixed_bg_v4<true, false, TileIdxT, 128>
                    : k_raster_fixed_bg_v4<true, false, TileIdxT>;
                raster<<<total_blocks, blk_r, 0, stream>>>(
                    bg_u2, cam_scratch, poses, tris, pv_scratch, tile_counts_scratch, tile_lists_scratch,
                    out_u2, N_cams, num_cameras_fixed, V, T, L, W, H, tiles_x, tiles_y, max_tile_tris,
                    tiles_per_group, num_groups, nullptr
                );
            }
        } else {
            k_raster_fixed_bg_v4<false, false, TileIdxT><<<total_blocks, blk_r, 0, stream>>>(
                bg_u2, cam_scratch, poses, tris, pv_scratch, tile_counts_scratch, tile_lists_scratch,
                out_u2, N_cams, num_cameras_fixed, V, T, L, W, H, tiles_x, tiles_y, max_tile_tris,
                tiles_per_group, num_groups, nullptr
            );
        }
        return int(cudaGetLastError());
    }

    const int target_blocks = 16384;
    int groups_per_camera = min(num_tiles, max(1, (target_blocks + N_cams - 1) / N_cams));
    int tiles_per_group = (num_tiles + groups_per_camera - 1) / groups_per_camera;
    int num_groups = (num_tiles + tiles_per_group - 1) / tiles_per_group;
    int total_blocks = num_groups * N_cams;

    const UniRasterProbeCubemaps* cm = reinterpret_cast<const UniRasterProbeCubemaps*>(cubemap_handle);
    bool use_cm = (cm != nullptr && cm->rgbd_lin_tex != 0 && cm->rgbd_nn_tex != 0);
    cudaTextureObject_t cm_lin = use_cm ? cm->rgbd_lin_tex : 0;
    cudaTextureObject_t cm_nn = use_cm ? cm->rgbd_nn_tex : 0;
    uint8_t* out_u8 = (mode == 0) ? reinterpret_cast<uint8_t*>(out_frames) : nullptr;
    __half* out_f16 = (mode == 1) ? reinterpret_cast<__half*>(out_frames) : nullptr;

    if (has_dynamic) {
        if (use_cm) {
            if (has_tabletop) {
                const auto raster = use_large_tri_batch
                    ? k_raster_lightfield_tiles_v4<true, true, true, TileIdxT, false, 128>
                    : k_raster_lightfield_tiles_v4<true, true, true, TileIdxT>;
                raster<<<total_blocks, blk_r, 0, stream>>>(
                    probes_pos_cm, probes_rgb, probes_rad_cm, cudaTextureObject_t(rgb_texture),
                    cm_lin, cm_nn, cam_scratch, poses, tris, pv_scratch,
                    tile_counts_scratch, tile_lists_scratch, out_u8, out_f16,
                    P, S, N_cams, V, T, L, W, H, tiles_x, tiles_y, max_tile_tris,
                    shadow_mode, mode, tiles_per_group, num_groups, world_table_dr
                );
            } else {
                const auto raster = use_large_tri_batch
                    ? k_raster_lightfield_tiles_v4<true, true, false, TileIdxT, false, 128>
                    : k_raster_lightfield_tiles_v4<true, true, false, TileIdxT>;
                raster<<<total_blocks, blk_r, 0, stream>>>(
                    probes_pos_cm, probes_rgb, probes_rad_cm, cudaTextureObject_t(rgb_texture),
                    cm_lin, cm_nn, cam_scratch, poses, tris, pv_scratch,
                    tile_counts_scratch, tile_lists_scratch, out_u8, out_f16,
                    P, S, N_cams, V, T, L, W, H, tiles_x, tiles_y, max_tile_tris,
                    shadow_mode, mode, tiles_per_group, num_groups, nullptr
                );
            }
        } else {
            if (has_tabletop) {
                const auto raster = use_large_tri_batch
                    ? k_raster_lightfield_tiles_v4<true, false, true, TileIdxT, false, 128>
                    : k_raster_lightfield_tiles_v4<true, false, true, TileIdxT>;
                raster<<<total_blocks, blk_r, 0, stream>>>(
                    probes_pos_cm, probes_rgb, probes_rad_cm, cudaTextureObject_t(rgb_texture),
                    0, 0, cam_scratch, poses, tris, pv_scratch,
                    tile_counts_scratch, tile_lists_scratch, out_u8, out_f16,
                    P, S, N_cams, V, T, L, W, H, tiles_x, tiles_y, max_tile_tris,
                    shadow_mode, mode, tiles_per_group, num_groups, world_table_dr
                );
            } else if (P == 1) {
                const auto raster = use_large_tri_batch
                    ? k_raster_lightfield_tiles_v4<true, false, false, TileIdxT, true, 128>
                    : k_raster_lightfield_tiles_v4<true, false, false, TileIdxT, true>;
                raster<<<total_blocks, blk_r, 0, stream>>>(
                    probes_pos_cm, probes_rgb, probes_rad_cm, cudaTextureObject_t(rgb_texture),
                    0, 0, cam_scratch, poses, tris, pv_scratch,
                    tile_counts_scratch, tile_lists_scratch, out_u8, out_f16,
                    P, S, N_cams, V, T, L, W, H, tiles_x, tiles_y, max_tile_tris,
                    shadow_mode, mode, tiles_per_group, num_groups, nullptr
                );
            } else {
                const auto raster = use_large_tri_batch
                    ? k_raster_lightfield_tiles_v4<true, false, false, TileIdxT, false, 128>
                    : k_raster_lightfield_tiles_v4<true, false, false, TileIdxT>;
                raster<<<total_blocks, blk_r, 0, stream>>>(
                    probes_pos_cm, probes_rgb, probes_rad_cm, cudaTextureObject_t(rgb_texture),
                    0, 0, cam_scratch, poses, tris, pv_scratch,
                    tile_counts_scratch, tile_lists_scratch, out_u8, out_f16,
                    P, S, N_cams, V, T, L, W, H, tiles_x, tiles_y, max_tile_tris,
                    shadow_mode, mode, tiles_per_group, num_groups, nullptr
                );
            }
        }
    } else {
        if (use_cm) {
            k_raster_lightfield_tiles_v4<false, true, false, TileIdxT><<<total_blocks, blk_r, 0, stream>>>(
                probes_pos_cm, probes_rgb, probes_rad_cm, cudaTextureObject_t(rgb_texture),
                cm_lin, cm_nn, cam_scratch, poses, tris, pv_scratch,
                tile_counts_scratch, tile_lists_scratch, out_u8, out_f16,
                P, S, N_cams, V, T, L, W, H, tiles_x, tiles_y, max_tile_tris,
                shadow_mode, mode, tiles_per_group, num_groups, nullptr
            );
        } else {
            k_raster_lightfield_tiles_v4<false, false, false, TileIdxT><<<total_blocks, blk_r, 0, stream>>>(
                probes_pos_cm, probes_rgb, probes_rad_cm, cudaTextureObject_t(rgb_texture),
                0, 0, cam_scratch, poses, tris, pv_scratch,
                tile_counts_scratch, tile_lists_scratch, out_u8, out_f16,
                P, S, N_cams, V, T, L, W, H, tiles_x, tiles_y, max_tile_tris,
                shadow_mode, mode, tiles_per_group, num_groups, nullptr
            );
        }
    }
    return int(cudaGetLastError());
}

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
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int k_cams = (cams_per_world > 1) ? cams_per_world : 1;
    (void)max_depth_m;
    k_build_cameras<<<(N_cams + 127) / 128, 128, 0, stream>>>(
        cam_deg, nullptr, cam_scratch, N_cams, W, fov_deg, k_cams, H, cam_intrinsics_dr
    );
    if (tile_idx_u16) {
        return launch_lightfield_v4_core<uint16_t>(
            v_pos, v_nrm, v_col, v_link, tris, probes_pos_cm, probes_rgb, probes_rad_cm,
            rgb_texture, cubemap_handle, nullptr, 0, poses, cam_scratch, pv_scratch,
            tile_counts_scratch, reinterpret_cast<uint16_t*>(tile_lists_scratch),
            out_frames, P, S, N_cams, V, T, L, W, H, max_tile_tris, has_tabletop, exp_scale,
            shadow_mode, mode, link_mat_dr, world_light_dr, world_table_dr, stream
        );
    }
    return launch_lightfield_v4_core<int>(
        v_pos, v_nrm, v_col, v_link, tris, probes_pos_cm, probes_rgb, probes_rad_cm,
        rgb_texture, cubemap_handle, nullptr, 0, poses, cam_scratch, pv_scratch,
        tile_counts_scratch, reinterpret_cast<int*>(tile_lists_scratch),
        out_frames, P, S, N_cams, V, T, L, W, H, max_tile_tris, has_tabletop, exp_scale,
        shadow_mode, mode, link_mat_dr, world_light_dr, world_table_dr, stream
    );
}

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
) {
    (void)total_envs;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int n_cams = env_count * num_cameras;
    bool has_dynamic = V > 0 && T > 0;
    const float deg2rad = 3.14159265358979323846f / 180.0f;
    float focal = 0.5f * float(H) / tanf(0.5f * fov_deg * deg2rad);

    int prep_items = max(n_cams, has_dynamic ? (env_count * num_bodies) : 0);
    if (prep_items > 0) {
        k_prepare_batch_state<<<(prep_items + 127) / 128, 128, 0, stream>>>(
            body_pos_w, body_quat_w, env_origins, cam_body_ids, cam_off_pos, cam_off_quat, cam_far_m,
            cam_scratch, has_dynamic ? packed_poses_scratch : nullptr,
            env_start, env_count, num_bodies, num_cameras, W, H, focal
        );
    }

    const void* bg_cache = (all_cameras_fixed != 0) ? fixed_bg_rgbd_f16 : nullptr;
    int n_cams_fixed = (bg_cache != nullptr) ? num_cameras : 0;

    if (tile_idx_u16) {
        return launch_lightfield_v4_core<uint16_t, true>(
            v_pos, v_nrm, v_col, v_link, tris, probes_pos_cm, probes_rgb, probes_rad_cm,
            rgb_texture, cubemap_handle, bg_cache, n_cams_fixed, packed_poses_scratch, cam_scratch, pv_scratch,
            tile_counts_scratch, reinterpret_cast<uint16_t*>(tile_lists_scratch),
            out_frames, P, S, n_cams, V, T, L, W, H, max_tile_tris, has_tabletop, exp_scale,
            shadow_mode, mode, nullptr, nullptr, nullptr, stream
        );
    }
    return launch_lightfield_v4_core<int, true>(
        v_pos, v_nrm, v_col, v_link, tris, probes_pos_cm, probes_rgb, probes_rad_cm,
        rgb_texture, cubemap_handle, bg_cache, n_cams_fixed, packed_poses_scratch, cam_scratch, pv_scratch,
        tile_counts_scratch, reinterpret_cast<int*>(tile_lists_scratch),
        out_frames, P, S, n_cams, V, T, L, W, H, max_tile_tris, has_tabletop, exp_scale,
        shadow_mode, mode, nullptr, nullptr, nullptr, stream
    );
}
