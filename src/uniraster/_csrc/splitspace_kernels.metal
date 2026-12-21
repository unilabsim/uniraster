// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//
// Metal Shading Language port of splitspace_kernels.cu. The coordinate system,
// light-field solver, tile capacity, depth semantics, and shading are kept equal.

#include <metal_stdlib>
using namespace metal;

constant int TILE_SZ = 16;
constant int MAX_TILE_TRIS = 4096;

struct alignas(16) UniRasterCam {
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

struct UniRasterProjVert {
    float sx;
    float sy;
    float inv_z;
    float z_cm;
    float r;
    float g;
    float b;
    float pad;
};

static_assert(sizeof(UniRasterCam) == 80, "C ABI camera layout must stay 80 bytes");
static_assert(sizeof(UniRasterProjVert) == 32, "Projected vertex layout must stay 32 bytes");

struct SharedTri {
    float x0, y0, z0, r0, g0, b0;
    float x1, y1, z1, r1, g1, b1;
    float x2, y2, z2, r2, g2, b2;
    float inv_area;
    float mat;
};

static inline float3 quat_rotate(float4 q, float3 v) {
    const float3 qv = q.xyz;
    const float3 tt = 2.0f * cross(qv, v);
    return v + q.w * tt + cross(qv, tt);
}

static inline float3 safe_normalize(float3 v) {
    return v * rsqrt(max(dot(v, v), 1e-12f));
}

static inline float aces_tonemap_srgb(float x, float exp_scale) {
    x = max(x * exp_scale, 0.0f);
    const float num = x * (2.51f * x + 0.03f);
    const float den = x * (2.43f * x + 0.59f) + 0.14f;
    return pow(clamp(num / den, 0.0f, 1.0f), 1.0f / 2.2f);
}

kernel void uniraster_build_cameras(
    const device float* cam_deg [[buffer(0)]],
    const device int* bg_indices [[buffer(1)]],
    device UniRasterCam* out_cams [[buffer(2)]],
    constant int& N_cams [[buffer(3)]],
    constant int& W [[buffer(4)]],
    constant float& fov_deg [[buffer(5)]],
    constant int& cams_per_world [[buffer(6)]],
    constant int& H [[buffer(7)]],
    const device float* cam_intrinsics [[buffer(8)]],
    constant bool& use_dr [[buffer(9)]],
    uint i [[thread_position_in_grid]]) {
    if ((int)i >= N_cams) return;
    const device float* c = cam_deg + i * 6;
    constexpr float deg2rad = 3.14159265358979323846f / 180.0f;
    const float sp = sin(c[3] * deg2rad), cp = cos(c[3] * deg2rad);
    const float sy = sin(c[4] * deg2rad), cy = cos(c[4] * deg2rad);
    const float sr = sin(c[5] * deg2rad), cr = cos(c[5] * deg2rad);

    UniRasterCam oc;
    oc.eye[0] = c[0]; oc.eye[1] = c[1]; oc.eye[2] = c[2]; oc.cx = 0.5f * float(W);
    oc.fwd[0] = cp * cy; oc.fwd[1] = cp * sy; oc.fwd[2] = sp; oc.cy = 0.5f * float(H);
    oc.right[0] = sr * sp * cy - cr * sy;
    oc.right[1] = sr * sp * sy + cr * cy;
    oc.right[2] = -sr * cp; oc.pad2 = 0.0f;
    oc.up[0] = -(cr * sp * cy + sr * sy);
    oc.up[1] = cy * sr - cr * sp * sy;
    oc.up[2] = cr * cp;
    oc.focal = 0.5f * float(W) / tan(0.5f * fov_deg * deg2rad);
    if (use_dr && cam_intrinsics != nullptr) {
        oc.focal = cam_intrinsics[i * 3];
        oc.cx = cam_intrinsics[i * 3 + 1];
        oc.cy = cam_intrinsics[i * 3 + 2];
    }
    // The host supplies a zero-filled background-index buffer for lightfield mode.
    oc.bg_idx = bg_indices[i];
    oc.world_idx = (cams_per_world > 1) ? ((int)i / cams_per_world) : (int)i;
    oc.pad3[0] = 0; oc.pad3[1] = 0;
    out_cams[i] = oc;
}

static inline UniRasterProjVert project_and_shade_vertex(
    const device float* v_pos,
    const device float* v_nrm,
    const device float* v_col,
    const device int* v_link,
    const device float* poses,
    const thread UniRasterCam& cam,
    int vid,
    int L,
    int W,
    int H,
    float exp_scale,
    const device float* link_mat_dr,
    const device float* world_light_dr,
    bool use_dr) {
    const int world_i = cam.world_idx;
    const int lid = v_link[vid];
    const device float* tf = poses + ((ulong)world_i * L + lid) * 7;
    const float3 p_link = float3(tf[0], tf[1], tf[2]);
    const float4 q_link = float4(tf[3], tf[4], tf[5], tf[6]);
    const float3 lp = float3(v_pos[vid * 3], v_pos[vid * 3 + 1], v_pos[vid * 3 + 2]);
    const float3 ln = float3(v_nrm[vid * 3], v_nrm[vid * 3 + 1], v_nrm[vid * 3 + 2]);
    const float3 wp = p_link + quat_rotate(q_link, lp);
    float3 wn = safe_normalize(quat_rotate(q_link, ln));

    const float3 eye = float3(cam.eye[0], cam.eye[1], cam.eye[2]);
    const float3 fwd = float3(cam.fwd[0], cam.fwd[1], cam.fwd[2]);
    const float3 right = float3(cam.right[0], cam.right[1], cam.right[2]);
    const float3 up = float3(cam.up[0], cam.up[1], cam.up[2]);
    const float3 rel = wp - eye;
    const float z_cm = dot(rel, fwd);

    UniRasterProjVert pv;
    pv.z_cm = z_cm;
    if (z_cm > 1.2f) {
        const float inv_z = 1.0f / z_cm;
        pv.inv_z = inv_z;
        pv.sx = cam.cx + cam.focal * dot(rel, right) * inv_z;
        pv.sy = cam.cy - cam.focal * dot(rel, up) * inv_z;
    } else {
        pv.inv_z = 0.0f;
        pv.sx = -1e5f;
        pv.sy = -1e5f;
    }

    const float3 v_dir = safe_normalize(-rel);
    if (dot(wn, v_dir) < 0.0f) wn = -wn;
    float3 base_c = float3(v_col[vid * 4], v_col[vid * 4 + 1], v_col[vid * 4 + 2]);
    float rough = v_col[vid * 4 + 3];

    if (rough < -1.5f) {
        pv.r = base_c.x; pv.g = base_c.y; pv.b = base_c.z; pv.pad = -2.0f;
        return pv;
    }
    if (use_dr && link_mat_dr != nullptr) {
        const device float* lm = link_mat_dr + ((ulong)world_i * L + lid) * 4;
        const float mw = lm[3];
        if (mw >= 0.0f) {
            base_c = saturate(float3(lm[0], lm[1], lm[2]));
            if (rough >= 0.0f) rough = clamp(mw, 0.03f, 0.98f);
        } else {
            base_c = saturate(base_c * float3(lm[0], lm[1], lm[2]));
            if (rough >= 0.0f) rough = clamp(rough + (-mw - 1.0f), 0.03f, 0.98f);
        }
    }
    if (rough < 0.0f) {
        pv.r = saturate(base_c.x); pv.g = saturate(base_c.y); pv.b = saturate(base_c.z); pv.pad = 0.0f;
        return pv;
    }

    float3 l_sun = safe_normalize(float3(-0.48f, -0.36f, 0.80f));
    float exp_eff = exp_scale;
    if (use_dr && world_light_dr != nullptr) {
        const device float* wl = world_light_dr + (ulong)world_i * 4;
        l_sun = safe_normalize(float3(wl[0], wl[1], wl[2]));
        exp_eff *= wl[3];
    }
    const float3 l_fill = safe_normalize(float3(0.42f, 0.55f, 0.72f));
    const float ndl1 = max(dot(wn, l_sun), 0.0f);
    const float ndl2 = max(dot(wn, l_fill), 0.0f);
    const float hemi = 0.5f * wn.z + 0.5f;
    const float3 amb = float3(
        0.30f + 0.16f * hemi + 0.08f * (1.0f - hemi),
        0.31f + 0.16f * hemi + 0.06f * (1.0f - hemi),
        0.33f + 0.17f * hemi + 0.03f * (1.0f - hemi));
    const float diff1 = 0.68f * ndl1;
    const float diff2 = 0.28f * ndl2;
    const float3 h1 = safe_normalize(l_sun + v_dir);
    const float spec_pow = max(8.0f, 96.0f * (1.0f - rough));
    const float spec = (0.06f + 0.12f * (1.0f - rough)) * pow(max(dot(wn, h1), 0.0f), spec_pow);
    const float lin_r = base_c.x * (amb.x + diff1 * 1.04f + diff2 * 0.94f) + spec;
    const float lin_g = base_c.y * (amb.y + diff1 * 1.00f + diff2 * 0.97f) + spec;
    const float lin_b = base_c.z * (amb.z + diff1 * 0.94f + diff2 * 1.04f) + spec;
    pv.r = aces_tonemap_srgb(lin_r, exp_eff);
    pv.g = aces_tonemap_srgb(lin_g, exp_eff);
    pv.b = aces_tonemap_srgb(lin_b, exp_eff);
    pv.pad = 0.0f;
    return pv;
}

kernel void uniraster_project_and_shade_verts(
    const device float* v_pos [[buffer(0)]],
    const device float* v_nrm [[buffer(1)]],
    const device float* v_col [[buffer(2)]],
    const device int* v_link [[buffer(3)]],
    const device float* poses [[buffer(4)]],
    const device UniRasterCam* cams [[buffer(5)]],
    device UniRasterProjVert* out_pv [[buffer(6)]],
    constant int& N_cams [[buffer(7)]],
    constant int& V [[buffer(8)]],
    constant int& L [[buffer(9)]],
    constant int& W [[buffer(10)]],
    constant int& H [[buffer(11)]],
    constant float& exp_scale [[buffer(12)]],
    const device float* link_mat_dr [[buffer(13)]],
    const device float* world_light_dr [[buffer(14)]],
    constant bool& use_dr [[buffer(15)]],
    uint2 pos [[thread_position_in_grid]]) {
    const int vid = (int)pos.x;
    const int cam_i = (int)pos.y;
    if (vid >= V || cam_i >= N_cams) return;
    const UniRasterCam cam = cams[cam_i];
    out_pv[(ulong)cam_i * V + vid] = project_and_shade_vertex(
        v_pos, v_nrm, v_col, v_link, poses, cam, vid, L, W, H, exp_scale, link_mat_dr, world_light_dr, use_dr);
}

kernel void uniraster_project_shade_and_bin_triangles(
    const device float* v_pos [[buffer(0)]],
    const device float* v_nrm [[buffer(1)]],
    const device float* v_col [[buffer(2)]],
    const device int* v_link [[buffer(3)]],
    const device int* tris [[buffer(4)]],
    const device float* poses [[buffer(5)]],
    const device UniRasterCam* cams [[buffer(6)]],
    device UniRasterProjVert* out_pv [[buffer(7)]],
    device atomic_int* tile_counts [[buffer(8)]],
    device int* tile_lists [[buffer(9)]],
    constant int& N_cams [[buffer(10)]],
    constant int& V [[buffer(11)]],
    constant int& T [[buffer(12)]],
    constant int& L [[buffer(13)]],
    constant int& W [[buffer(14)]],
    constant int& H [[buffer(15)]],
    constant float& exp_scale [[buffer(16)]],
    constant int& tiles_x [[buffer(17)]],
    constant int& tiles_y [[buffer(18)]],
    const device float* link_mat_dr [[buffer(19)]],
    const device float* world_light_dr [[buffer(20)]],
    constant bool& use_dr [[buffer(21)]],
    uint2 pos [[thread_position_in_grid]]) {
    const int tid = (int)pos.x;
    const int cam_i = (int)pos.y;
    if (tid >= T || cam_i >= N_cams) return;

    const UniRasterCam cam = cams[cam_i];
    const int i0 = tris[tid * 3];
    const int i1 = tris[tid * 3 + 1];
    const int i2 = tris[tid * 3 + 2];
    const UniRasterProjVert v0 = project_and_shade_vertex(
        v_pos, v_nrm, v_col, v_link, poses, cam, i0, L, W, H, exp_scale, link_mat_dr, world_light_dr, use_dr);
    const UniRasterProjVert v1 = project_and_shade_vertex(
        v_pos, v_nrm, v_col, v_link, poses, cam, i1, L, W, H, exp_scale, link_mat_dr, world_light_dr, use_dr);
    const UniRasterProjVert v2 = project_and_shade_vertex(
        v_pos, v_nrm, v_col, v_link, poses, cam, i2, L, W, H, exp_scale, link_mat_dr, world_light_dr, use_dr);

    if (v0.z_cm <= 1.2f || v1.z_cm <= 1.2f || v2.z_cm <= 1.2f) return;
    const float area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v1.sy - v0.sy) * (v2.sx - v0.sx);
    if (fabs(area) < 1e-4f) return;
    const float min_x = min(v0.sx, min(v1.sx, v2.sx));
    const float max_x = max(v0.sx, max(v1.sx, v2.sx));
    const float min_y = min(v0.sy, min(v1.sy, v2.sy));
    const float max_y = max(v0.sy, max(v1.sy, v2.sy));
    if (max_x < 0.0f || min_x >= float(W) || max_y < 0.0f || min_y >= float(H)) return;

    device UniRasterProjVert* pv = out_pv + (ulong)cam_i * V;
    pv[i0] = v0;
    pv[i1] = v1;
    pv[i2] = v2;

    const int tx0 = max(0, int(floor(min_x)) / TILE_SZ);
    const int tx1 = min(tiles_x - 1, int(floor(max_x)) / TILE_SZ);
    const int ty0 = max(0, int(floor(min_y)) / TILE_SZ);
    const int ty1 = min(tiles_y - 1, int(floor(max_y)) / TILE_SZ);
    const int num_tiles = tiles_x * tiles_y;
    const ulong env_tile_base = (ulong)cam_i * num_tiles;
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            const ulong flat_tile = env_tile_base + ty * tiles_x + tx;
            const int slot = atomic_fetch_add_explicit(&tile_counts[flat_tile], 1, memory_order_relaxed);
            if (slot < MAX_TILE_TRIS) tile_lists[flat_tile * MAX_TILE_TRIS + slot] = tid;
        }
    }
}

kernel void uniraster_bin_triangles(
    const device int* tris [[buffer(0)]],
    const device UniRasterProjVert* pv_all [[buffer(1)]],
    device atomic_int* tile_counts [[buffer(2)]],
    device int* tile_lists [[buffer(3)]],
    constant int& N_cams [[buffer(4)]],
    constant int& V [[buffer(5)]],
    constant int& T [[buffer(6)]],
    constant int& W [[buffer(7)]],
    constant int& H [[buffer(8)]],
    constant int& tiles_x [[buffer(9)]],
    constant int& tiles_y [[buffer(10)]],
    uint2 pos [[thread_position_in_grid]]) {
    const int tid = (int)pos.x;
    const int cam_i = (int)pos.y;
    if (tid >= T || cam_i >= N_cams) return;
    const device UniRasterProjVert* pv = pv_all + (ulong)cam_i * V;
    const UniRasterProjVert v0 = pv[tris[tid * 3]];
    const UniRasterProjVert v1 = pv[tris[tid * 3 + 1]];
    const UniRasterProjVert v2 = pv[tris[tid * 3 + 2]];
    if (v0.z_cm <= 1.2f || v1.z_cm <= 1.2f || v2.z_cm <= 1.2f) return;

    const float area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v1.sy - v0.sy) * (v2.sx - v0.sx);
    if (fabs(area) < 1e-4f) return;
    const float min_x = min(v0.sx, min(v1.sx, v2.sx));
    const float max_x = max(v0.sx, max(v1.sx, v2.sx));
    const float min_y = min(v0.sy, min(v1.sy, v2.sy));
    const float max_y = max(v0.sy, max(v1.sy, v2.sy));
    if (max_x < 0.0f || min_x >= float(W) || max_y < 0.0f || min_y >= float(H)) return;

    const int tx0 = max(0, int(floor(min_x)) / TILE_SZ);
    const int tx1 = min(tiles_x - 1, int(floor(max_x)) / TILE_SZ);
    const int ty0 = max(0, int(floor(min_y)) / TILE_SZ);
    const int ty1 = min(tiles_y - 1, int(floor(max_y)) / TILE_SZ);
    const int num_tiles = tiles_x * tiles_y;
    const ulong env_tile_base = (ulong)cam_i * num_tiles;
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            const ulong flat_tile = env_tile_base + ty * tiles_x + tx;
            const int slot = atomic_fetch_add_explicit(&tile_counts[flat_tile], 1, memory_order_relaxed);
            if (slot < MAX_TILE_TRIS) tile_lists[flat_tile * MAX_TILE_TRIS + slot] = tid;
        }
    }
}

static inline float hash2d_oak(float x, float y) {
    const float h = sin(x * 127.1f + y * 311.7f) * 43758.5453f;
    return h - floor(h);
}

static inline float vnoise2d_oak(float x, float y) {
    const float ix = floor(x), iy = floor(y);
    const float fx = x - ix, fy = y - iy;
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    const float a = hash2d_oak(ix, iy);
    const float b = hash2d_oak(ix + 1.0f, iy);
    const float c = hash2d_oak(ix, iy + 1.0f);
    const float d = hash2d_oak(ix + 1.0f, iy + 1.0f);
    return mix(mix(a, b, ux), mix(c, d, ux), uy);
}

static inline float3 eval_natural_oak_wood_srgb(float wx_cm, float wy_cm, float shade_mul) {
    const float u = wx_cm + 30.0f;
    const float v = wy_cm + 140.0f;
    const float plank_w = 24.0f;
    const float pid = floor(v / plank_w);
    const float v_loc = v - pid * plank_w - 0.5f * plank_w;
    const float p_seed = hash2d_oak(pid * 3.7f, 1.9f);
    const float u_off = u + p_seed * 95.0f;
    const float n1 = vnoise2d_oak(u_off * 0.048f, v * 0.20f);
    const float n2 = vnoise2d_oak(u_off * 0.16f, v * 0.65f);
    const float n3 = vnoise2d_oak(u_off * 0.72f, v * 5.20f);
    const float n4 = vnoise2d_oak(u_off * 2.10f, v * 16.5f);
    const float warp = (n1 - 0.5f) * 2.5f + (n2 - 0.5f) * 0.80f;
    const float cx_arch = (p_seed - 0.5f) * 9.5f;
    const float rad = sqrt((v_loc - cx_arch) * (v_loc - cx_arch) * 1.85f +
        (u_off * 0.078f) * (u_off * 0.078f) + 6.0f) + warp;
    const float ring_wave = 0.5f + 0.5f * sin(rad * 3.45f);
    const float ring = pow(saturate(ring_wave), 0.60f);
    const float fine_fibers = 0.5f + 0.5f * sin(v * 10.5f + warp * 3.4f + n3 * 2.1f);
    const float micro_pores = (n4 < 0.24f) ? (0.72f + 1.15f * n4) : 1.0f;
    const float grain_t = saturate(0.68f * ring + 0.20f * fine_fibers + 0.12f * n2);
    const float plank_tint = (0.985f + 0.03f * p_seed) * (0.94f + 0.06f * micro_pores);
    const float3 c_dark = float3(0.66f, 0.49f, 0.30f);
    const float3 c_lite = float3(0.86f, 0.72f, 0.52f);
    return saturate(mix(c_dark, c_lite, grain_t) * plank_tint * shade_mul);
}

static inline float3 eval_dr_tabletop_srgb(
    float wx_cm, float wy_cm, float shade_mul, const device float* tbl_dr) {
    int style = int(tbl_dr[0] + 0.5f);
    float off_u = tbl_dr[1];
    float off_v = tbl_dr[2];
    float sc = max(tbl_dr[3], 0.20f);
    float3 c_base = float3(tbl_dr[4], tbl_dr[5], tbl_dr[6]);
    float contrast = min(max(tbl_dr[7], 0.05f), 1.6f);

    float theta = (hash2d_oak(off_u * 0.037f, off_v * 0.053f) - 0.5f) * 3.14159265f;
    float st, ct;
    st = sin(theta); ct = cos(theta);
    float ru = (wx_cm * ct - wy_cm * st) * sc + off_u;
    float rv = (wx_cm * st + wy_cm * ct) * sc + off_v;

    float3 rgb = c_base;
    if (style == 0) {
        float plank_w = 22.0f;
        float pid = floor(rv / plank_w);
        float v_loc = rv - pid * plank_w - 0.5f * plank_w;
        float p_seed = hash2d_oak(pid * 3.7f + off_u * 0.01f, 1.9f);
        float u_off = ru + p_seed * 95.0f;
        float n1 = vnoise2d_oak(u_off * 0.048f, rv * 0.20f);
        float n2 = vnoise2d_oak(u_off * 0.16f, rv * 0.65f);
        float n3 = vnoise2d_oak(u_off * 0.72f, rv * 5.20f);
        float warp = (n1 - 0.5f) * 2.5f + (n2 - 0.5f) * 0.80f;
        float cx_arch = (p_seed - 0.5f) * 9.5f;
        float rad = sqrt((v_loc - cx_arch) * (v_loc - cx_arch) * 1.85f + (u_off * 0.078f) * (u_off * 0.078f) + 6.0f) + warp;
        float ring = pow(min(max(0.5f + 0.5f * sin(rad * 3.45f), 0.0f), 1.0f), 0.60f);
        float fibers = 0.5f + 0.5f * sin(rv * 10.5f + warp * 3.4f + n3 * 2.1f);
        float grain_t = min(max(0.68f * ring + 0.20f * fibers + 0.12f * n2, 0.0f), 1.0f);
        float plank_tint = 0.96f + 0.07f * p_seed;
        float lo = max(0.15f, 1.0f - 0.26f * contrast);
        float hi = 1.0f + 0.22f * contrast;
        float m = (lo + (hi - lo) * grain_t) * plank_tint;
        rgb = (c_base * m);
    } else if (style == 1) {
        float micro = vnoise2d_oak(ru * 1.65f, rv * 1.65f);
        float macro = vnoise2d_oak(ru * 0.055f, rv * 0.055f);
        float m = 1.0f + contrast * (0.09f * (micro - 0.5f) + 0.14f * (macro - 0.5f));
        rgb = (c_base * m);
    } else if (style == 2) {
        float cell_cm = 11.0f;
        float gx = ru / cell_cm;
        float gy = rv / cell_cm;
        float fx = gx - floor(gx);
        float fy = gy - floor(gy);
        float ax = min(fx, 1.0f - fx);
        float ay = min(fy, 1.0f - fy);
        float edge = min(max(min(ax, ay) * 18.0f, 0.0f), 1.0f);
        float parity = fmod(fabs(floor(gx) + floor(gy)), 2.0f);
        float pat = 0.5f + (parity - 0.5f) * edge;
        float grain = 0.97f + 0.06f * vnoise2d_oak(ru * 1.1f, rv * 1.1f);
        float lo = max(0.10f, 1.0f - 0.45f * contrast);
        float hi = 1.0f + 0.30f * contrast;
        float m = (lo + (hi - lo) * pat) * grain;
        rgb = (c_base * m);
    } else {
        float n1 = vnoise2d_oak(ru * 0.22f, rv * 0.22f);
        float n2 = vnoise2d_oak(ru * 0.85f, rv * 0.85f);
        float n3 = vnoise2d_oak(ru * 2.90f, rv * 2.90f);
        float fbm = 0.50f * n1 + 0.32f * n2 + 0.18f * n3;
        float chip_hi = (n3 > 0.78f) ? 0.22f : 0.0f;
        float chip_lo = (n2 < 0.20f && n3 < 0.35f) ? -0.20f : 0.0f;
        float m = 1.0f + contrast * ((fbm - 0.5f) * 0.45f + chip_hi + chip_lo);
        rgb = (c_base * m);
    }

    return float3(
        min(max(rgb.x * shade_mul, 0.0f), 1.0f),
        min(max(rgb.y * shade_mul, 0.0f), 1.0f),
        min(max(rgb.z * shade_mul, 0.0f), 1.0f)
    );
}

static inline void composite_dynamic_tiles(
    const device int* tris,
    const device UniRasterProjVert* pv_all,
    const device int* tile_counts,
    const device int* tile_lists,
    threadgroup SharedTri* s_tris,
    int cam_i,
    int tile_idx,
    int tiles_x,
    int tiles_y,
    int V,
    int lin_tid,
    bool valid_px,
    float sample_x,
    float sample_y,
    thread float& best_r,
    thread float& best_g,
    thread float& best_b,
    thread float& best_z,
    thread float& best_mat) {
    const int num_tiles = tiles_x * tiles_y;
    const ulong flat_tile = (ulong)cam_i * num_tiles + tile_idx;
    const int count = min(tile_counts[flat_tile], MAX_TILE_TRIS);
    const device UniRasterProjVert* pv = pv_all + (ulong)cam_i * V;

    for (int base = 0; base < count; base += 32) {
        const int chunk = min(32, count - base);
        if (lin_tid < chunk) {
            const int tri_id = tile_lists[flat_tile * MAX_TILE_TRIS + base + lin_tid];
            UniRasterProjVert a = pv[tris[tri_id * 3]];
            UniRasterProjVert b = pv[tris[tri_id * 3 + 1]];
            UniRasterProjVert c = pv[tris[tri_id * 3 + 2]];
            float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
            if (area < 0.0f) {
                const UniRasterProjVert tmp = b; b = c; c = tmp;
                area = -area;
            }
            SharedTri st;
            st.x0 = a.sx; st.y0 = a.sy; st.z0 = a.inv_z; st.r0 = a.r; st.g0 = a.g; st.b0 = a.b;
            st.x1 = b.sx; st.y1 = b.sy; st.z1 = b.inv_z; st.r1 = b.r; st.g1 = b.g; st.b1 = b.b;
            st.x2 = c.sx; st.y2 = c.sy; st.z2 = c.inv_z; st.r2 = c.r; st.g2 = c.g; st.b2 = c.b;
            st.inv_area = (area > 1e-6f) ? (1.0f / area) : 0.0f;
            st.mat = (a.pad < -1.5f && b.pad < -1.5f && c.pad < -1.5f) ? -2.0f : 0.0f;
            s_tris[lin_tid] = st;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_px) {
            for (int k = 0; k < chunk; ++k) {
                const threadgroup SharedTri& t = s_tris[k];
                if (t.inv_area == 0.0f) continue;
                float w0 = (t.x2 - t.x1) * (sample_y - t.y1) - (t.y2 - t.y1) * (sample_x - t.x1);
                float w1 = (t.x0 - t.x2) * (sample_y - t.y2) - (t.y0 - t.y2) * (sample_x - t.x2);
                float w2 = (t.x1 - t.x0) * (sample_y - t.y0) - (t.y1 - t.y0) * (sample_x - t.x0);
                float edge_tolerance = 1e-6f / t.inv_area;
                if (w0 >= -edge_tolerance && w1 >= -edge_tolerance && w2 >= -edge_tolerance) {
                    w0 *= t.inv_area; w1 *= t.inv_area; w2 *= t.inv_area;
                    const float iz = w0 * t.z0 + w1 * t.z1 + w2 * t.z2;
                    if (iz > 1e-6f) {
                        const float z_cm = 1.0f / iz;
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline void apply_oak_material(
    const UniRasterCam cam,
    const device float* poses,
    int world_i,
    int L,
    int W,
    int H,
    int px,
    int py,
    float best_z,
    thread float& best_r,
    thread float& best_g,
    thread float& best_b,
    const device float* world_table_dr,
    bool use_dr) {
    const float rx_o = (float(px) + 0.5f - cam.cx) / cam.focal;
    const float ry_o = (cam.cy - (float(py) + 0.5f)) / cam.focal;
    const float3 eye = float3(cam.eye[0], cam.eye[1], cam.eye[2]);
    const float3 fwd = float3(cam.fwd[0], cam.fwd[1], cam.fwd[2]);
    const float3 right = float3(cam.right[0], cam.right[1], cam.right[2]);
    const float3 up = float3(cam.up[0], cam.up[1], cam.up[2]);
    const float3 hit_w = eye + best_z * (fwd + rx_o * right + ry_o * up);
    float ao = 1.0f;
    if (L >= 2) {
        const device float* env_tf = poses + (ulong)world_i * L * 7;
        const int l_max = (L > 2) ? (L - 1) : L;
        for (int lid = 1; lid < l_max; ++lid) {
            const device float* ctf = env_tf + lid * 7;
            const float dz_above = ctf[2] - hit_w.z;
            if (dz_above > 0.35f && dz_above < 16.0f) {
                const float dx_o = hit_w.x - (ctf[0] + 0.18f * dz_above);
                const float dy_o = hit_w.y - (ctf[1] + 0.12f * dz_above);
                const float d2_o = (dx_o * dx_o + dy_o * dy_o) * (1.0f / 30.0f);
                if (d2_o < 3.0f) {
                    const float h_w = exp(-dz_above * 0.13f);
                    ao *= (1.0f - 0.17f * h_w * exp(-d2_o));
                }
            }
        }
        ao = max(ao, 0.68f);
    }
    float vign = 1.03f - 0.0005f * sqrt((hit_w.x - 50.0f) * (hit_w.x - 50.0f) + hit_w.y * hit_w.y);
    vign = clamp(vign, 0.88f, 1.04f);
    const float3 oak_c = (use_dr && world_table_dr != nullptr)
        ? eval_dr_tabletop_srgb(hit_w.x, hit_w.y, ao * vign, world_table_dr + (ulong)world_i * 8)
        : eval_natural_oak_wood_srgb(hit_w.x, hit_w.y, ao * vign);
    best_r = oak_c.x; best_g = oak_c.y; best_b = oak_c.z;
}

static inline void write_pixel(
    device uchar* out_rgb_u8,
    device half* out_rgbd_f16,
    ulong out_px,
    int mode,
    float r,
    float g,
    float b,
    float best_z) {
    if (mode == 0) {
        out_rgb_u8[out_px * 3] = uchar(clamp(r * 255.0f + 0.5f, 0.0f, 255.0f));
        out_rgb_u8[out_px * 3 + 1] = uchar(clamp(g * 255.0f + 0.5f, 0.0f, 255.0f));
        out_rgb_u8[out_px * 3 + 2] = uchar(clamp(b * 255.0f + 0.5f, 0.0f, 255.0f));
    } else {
        out_rgbd_f16[out_px * 4] = half(r);
        out_rgbd_f16[out_px * 4 + 1] = half(g);
        out_rgbd_f16[out_px * 4 + 2] = half(b);
        out_rgbd_f16[out_px * 4 + 3] = half(best_z < 1e8f ? best_z * 0.01f : 0.0f);
    }
}

kernel void uniraster_raster_gbuffer_tiles(
    const device uchar* bg_rgb [[buffer(0)]],
    const device float* bg_depth_cm [[buffer(1)]],
    const device UniRasterCam* cams [[buffer(2)]],
    const device float* poses [[buffer(3)]],
    const device int* tris [[buffer(4)]],
    const device UniRasterProjVert* pv_all [[buffer(5)]],
    const device int* tile_counts [[buffer(6)]],
    const device int* tile_lists [[buffer(7)]],
    device uchar* out_rgb_u8 [[buffer(8)]],
    device half* out_rgbd_f16 [[buffer(9)]],
    constant int& N_cams [[buffer(10)]],
    constant int& V [[buffer(11)]],
    constant int& L [[buffer(12)]],
    constant int& W [[buffer(13)]],
    constant int& H [[buffer(14)]],
    constant int& tiles_x [[buffer(15)]],
    constant int& tiles_y [[buffer(16)]],
    constant int& mode [[buffer(17)]],
    const device float* world_table_dr [[buffer(18)]],
    constant bool& use_dr [[buffer(19)]],
    uint2 tile_pos [[threadgroup_position_in_grid]],
    uint2 local_pos [[thread_position_in_threadgroup]]) {
    threadgroup SharedTri s_tris[32];
    const int tile_idx = tile_pos.x;
    const int cam_i = tile_pos.y;
    if (cam_i >= N_cams) return;
    const int tx = tile_idx % tiles_x;
    const int ty = tile_idx / tiles_x;
    const int px = tx * TILE_SZ + local_pos.x;
    const int py = ty * TILE_SZ + local_pos.y;
    const int lin_tid = local_pos.y * TILE_SZ + local_pos.x;
    const bool valid_px = (px < W && py < H);
    const UniRasterCam cam = cams[cam_i];
    const int world_i = cam.world_idx;
    const int bg_i = cam.bg_idx;
    const ulong bg_px_off = ((ulong)bg_i * H + min(py, H - 1)) * W + min(px, W - 1);

    float best_r = 0.0f, best_g = 0.0f, best_b = 0.0f;
    float best_z = 1e9f;
    float best_mat = 0.0f;
    if (valid_px) {
        best_r = float(bg_rgb[bg_px_off * 3]) * (1.0f / 255.0f);
        best_g = float(bg_rgb[bg_px_off * 3 + 1]) * (1.0f / 255.0f);
        best_b = float(bg_rgb[bg_px_off * 3 + 2]) * (1.0f / 255.0f);
        const float dz = bg_depth_cm[bg_px_off];
        best_z = (dz > 1.0f) ? dz : 1e9f;
        if (best_z < 380.0f && L >= 12) {
            const float rx = (float(px) + 0.5f - cam.cx) / cam.focal;
            const float ry = (cam.cy - (float(py) + 0.5f)) / cam.focal;
            const float3 eye = float3(cam.eye[0], cam.eye[1], cam.eye[2]);
            const float3 fwd = float3(cam.fwd[0], cam.fwd[1], cam.fwd[2]);
            const float3 right = float3(cam.right[0], cam.right[1], cam.right[2]);
            const float3 up = float3(cam.up[0], cam.up[1], cam.up[2]);
            const float3 w_pt = eye + best_z * (fwd + rx * right + ry * up);
            const device float* env_tf = poses + (ulong)world_i * L * 7;
            float sh_atten = 1.0f;
            const int caster_ids[4] = {0, 6, 8, 11};
            const float caster_rad[4] = {9.5f, 7.5f, 6.8f, 5.2f};
            for (int ci = 0; ci < 4; ++ci) {
                const device float* ctf = env_tf + caster_ids[ci] * 7;
                const float dz_c = ctf[2] - w_pt.z;
                if (dz_c > -1.5f && dz_c < 55.0f) {
                    const float sx_proj = ctf[0] + 0.22f * max(dz_c, 0.0f);
                    const float sy_proj = ctf[1] + 0.16f * max(dz_c, 0.0f);
                    const float dx = w_pt.x - sx_proj;
                    const float dy = w_pt.y - sy_proj;
                    const float r_eff = caster_rad[ci] + 0.14f * max(dz_c, 0.0f);
                    const float d2 = (dx * dx + dy * dy) / (r_eff * r_eff);
                    if (d2 < 1.8f) {
                        const float strength = (ci == 3 ? 0.34f : 0.22f) * exp(-1.6f * d2) /
                            (1.0f + 0.03f * max(dz_c, 0.0f));
                        sh_atten *= (1.0f - strength);
                    }
                }
            }
            best_r *= sh_atten; best_g *= sh_atten; best_b *= (sh_atten * 0.98f + 0.02f);
        }
    }

    composite_dynamic_tiles(tris, pv_all, tile_counts, tile_lists, s_tris, cam_i, tile_idx,
        tiles_x, tiles_y, V, lin_tid, valid_px, float(px) + 0.5f, float(py) + 0.5f,
        best_r, best_g, best_b, best_z, best_mat);
    if (!valid_px) return;
    if (best_mat < -1.5f && best_z < 1e7f) {
        apply_oak_material(cam, poses, world_i, L, W, H, px, py, best_z, best_r, best_g, best_b, world_table_dr, use_dr);
    }
    const ulong out_px = ((ulong)cam_i * H + py) * W + px;
    write_pixel(out_rgb_u8, out_rgbd_f16, out_px, mode, best_r, best_g, best_b, best_z);
}

static inline void dir_to_cubemap_uv(float3 d, int S, thread int& face, thread float& fx, thread float& fy) {
    const float ax = fabs(d.x), ay = fabs(d.y), az = fabs(d.z);
    float rx, ry;
    if (ax >= ay && ax >= az) {
        const float inv = 1.0f / max(ax, 1e-6f);
        if (d.x >= 0.0f) { face = 0; rx = d.y * inv; ry = d.z * inv; }
        else { face = 1; rx = -d.y * inv; ry = d.z * inv; }
    } else if (ay >= ax && ay >= az) {
        const float inv = 1.0f / max(ay, 1e-6f);
        if (d.y >= 0.0f) { face = 2; rx = -d.x * inv; ry = d.z * inv; }
        else { face = 3; rx = d.x * inv; ry = d.z * inv; }
    } else {
        const float inv = 1.0f / max(az, 1e-6f);
        if (d.z >= 0.0f) { face = 4; rx = d.y * inv; ry = -d.x * inv; }
        else { face = 5; rx = d.y * inv; ry = d.x * inv; }
    }
    const float hs = 0.5f * float(S);
    fx = clamp(hs * (1.0f + rx) - 0.5f, 0.0f, float(S - 1) - 1e-4f);
    fy = clamp(hs * (1.0f - ry) - 0.5f, 0.0f, float(S - 1) - 1e-4f);
}

static inline float sample_probe_depth_nn(const device float* probes_rad_cm, int p_idx, int S, float3 dir) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    const int ix = clamp(int(fx + 0.5f), 0, S - 1);
    const int iy = clamp(int(fy + 0.5f), 0, S - 1);
    const ulong idx = (((ulong)p_idx * 6 + face) * S + iy) * S + ix;
    return probes_rad_cm[idx];
}

static inline float sample_probe_depth_bilin(const device float* probes_rad_cm, int p_idx, int S, float3 dir) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    const int x0 = int(fx), y0 = int(fy);
    const int x1 = min(x0 + 1, S - 1), y1 = min(y0 + 1, S - 1);
    const float wx = fx - float(x0), wy = fy - float(y0);
    const ulong base = ((ulong)p_idx * 6 + face) * S * S;
    const float d00 = probes_rad_cm[base + y0 * S + x0];
    const float d10 = probes_rad_cm[base + y0 * S + x1];
    const float d01 = probes_rad_cm[base + y1 * S + x0];
    const float d11 = probes_rad_cm[base + y1 * S + x1];
    const float d_min = min(min(d00, d10), min(d01, d11));
    const float d_max = max(max(d00, d10), max(d01, d11));
    if (d_max - d_min > 85.0f) {
        const int ix = clamp(int(fx + 0.5f), 0, S - 1);
        const int iy = clamp(int(fy + 0.5f), 0, S - 1);
        return probes_rad_cm[base + iy * S + ix];
    }
    return (1.0f - wx) * (1.0f - wy) * d00 + wx * (1.0f - wy) * d10 +
        (1.0f - wx) * wy * d01 + wx * wy * d11;
}

static inline float3 sample_probe_rgb_bilin(const device uchar* probes_rgb, int p_idx, int S, float3 dir) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    const int x0 = int(fx), y0 = int(fy);
    const int x1 = min(x0 + 1, S - 1), y1 = min(y0 + 1, S - 1);
    const float wx = fx - float(x0), wy = fy - float(y0);
    const ulong base = ((ulong)p_idx * 6 + face) * S * S;
    const device uchar* p00 = probes_rgb + (base + y0 * S + x0) * 3;
    const device uchar* p10 = probes_rgb + (base + y0 * S + x1) * 3;
    const device uchar* p01 = probes_rgb + (base + y1 * S + x0) * 3;
    const device uchar* p11 = probes_rgb + (base + y1 * S + x1) * 3;
    const float w00 = (1.0f - wx) * (1.0f - wy);
    const float w10 = wx * (1.0f - wy);
    const float w01 = (1.0f - wx) * wy;
    const float w11 = wx * wy;
    return float3(
        (w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0]) * (1.0f / 255.0f),
        (w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1]) * (1.0f / 255.0f),
        (w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2]) * (1.0f / 255.0f));
}

static inline void trace_single_probe(
    const device uchar* probes_rgb,
    const device float* probes_rad_cm,
    int p_idx,
    float3 P_k,
    int S,
    float3 eye,
    float3 d,
    float t_seed,
    thread float3& out_rgb,
    thread float& out_t,
    thread float& out_rel_err) {
    float t = max(1.5f, t_seed);
    for (int it = 0; it < 5; ++it) {
        const float3 X = eye + d * t;
        const float3 u = X - P_k;
        const float r_s = sample_probe_depth_bilin(probes_rad_cm, p_idx, S, u);
        const float3 S_pt = P_k + safe_normalize(u) * r_s;
        t = max(1.5f, dot(S_pt - eye, d));
    }
    const float3 X_fin = eye + d * t;
    const float3 u_fin = X_fin - P_k;
    const float r_act = sqrt(max(dot(u_fin, u_fin), 1.0f));
    const float r_prb = sample_probe_depth_bilin(probes_rad_cm, p_idx, S, u_fin);
    out_rel_err = fabs(r_act - r_prb) / max(min(r_act, r_prb), 40.0f);
    out_rgb = sample_probe_rgb_bilin(probes_rgb, p_idx, S, u_fin);
    out_t = t;
}

kernel void uniraster_raster_lightfield_tiles(
    const device float* probes_pos_cm [[buffer(0)]],
    const device uchar* probes_rgb [[buffer(1)]],
    const device float* probes_rad_cm [[buffer(2)]],
    const device UniRasterCam* cams [[buffer(3)]],
    const device float* poses [[buffer(4)]],
    const device int* tris [[buffer(5)]],
    const device UniRasterProjVert* pv_all [[buffer(6)]],
    const device int* tile_counts [[buffer(7)]],
    const device int* tile_lists [[buffer(8)]],
    device uchar* out_rgb_u8 [[buffer(9)]],
    device half* out_rgbd_f16 [[buffer(10)]],
    constant int& P [[buffer(11)]],
    constant int& S [[buffer(12)]],
    constant int& N_cams [[buffer(13)]],
    constant int& V [[buffer(14)]],
    constant int& L [[buffer(15)]],
    constant int& W [[buffer(16)]],
    constant int& H [[buffer(17)]],
    constant int& tiles_x [[buffer(18)]],
    constant int& tiles_y [[buffer(19)]],
    constant int& shadow_mode [[buffer(20)]],
    constant int& mode [[buffer(21)]],
    const device float* world_table_dr [[buffer(22)]],
    constant bool& use_dr [[buffer(23)]],
    uint2 tile_pos [[threadgroup_position_in_grid]],
    uint2 local_pos [[thread_position_in_threadgroup]]) {
    threadgroup SharedTri s_tris[32];
    threadgroup int s_pidx[3];
    threadgroup float s_pw[3];
    threadgroup float3 s_ppos[3];
    threadgroup int s_kcount;
    const int tile_idx = tile_pos.x;
    const int cam_i = tile_pos.y;
    const int tx = tile_idx % tiles_x;
    const int ty = tile_idx / tiles_x;
    const int px = tx * TILE_SZ + local_pos.x;
    const int py = ty * TILE_SZ + local_pos.y;
    const int lin_tid = local_pos.y * TILE_SZ + local_pos.x;
    const bool valid_px = (px < W && py < H);
    const UniRasterCam cam = cams[cam_i];
    const int world_i = cam.world_idx;
    const float3 eye = float3(cam.eye[0], cam.eye[1], cam.eye[2]);
    const float3 fwd = float3(cam.fwd[0], cam.fwd[1], cam.fwd[2]);
    const float3 right = float3(cam.right[0], cam.right[1], cam.right[2]);
    const float3 up = float3(cam.up[0], cam.up[1], cam.up[2]);

    if (lin_tid == 0) {
        const int k_use = min(P, 3);
        s_kcount = k_use;
        float best_score[3] = {1e30f, 1e30f, 1e30f};
        float best_d2[3] = {1e30f, 1e30f, 1e30f};
        int best_i[3] = {0, 0, 0};
        for (int pi = 0; pi < P; ++pi) {
            const float dx = eye.x - probes_pos_cm[pi * 3];
            if (fabs(dx) > 4500.0f) continue;
            const float dy = eye.y - probes_pos_cm[pi * 3 + 1];
            if (fabs(dy) > 4500.0f) continue;
            const float dz = eye.z - probes_pos_cm[pi * 3 + 2];
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= best_score[2]) continue;
            const float dist_cm = sqrt(d2);
            float score = d2;
            if (dist_cm > 8.0f) {
                const float wall_r = sample_probe_depth_nn(probes_rad_cm, pi, S, float3(dx, dy, dz));
                if (dist_cm > wall_r + 12.0f) score = d2 + 1.0e9f;
            }
            if (score < best_score[0]) {
                best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                best_score[1] = best_score[0]; best_d2[1] = best_d2[0]; best_i[1] = best_i[0];
                best_score[0] = score; best_d2[0] = d2; best_i[0] = pi;
            } else if (score < best_score[1]) {
                best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                best_score[1] = score; best_d2[1] = d2; best_i[1] = pi;
            } else if (score < best_score[2]) {
                best_score[2] = score; best_d2[2] = d2; best_i[2] = pi;
            }
        }
        float wsum = 0.0f;
        for (int k = 0; k < k_use; ++k) {
            const int pid = best_i[k];
            s_pidx[k] = pid;
            s_ppos[k] = float3(probes_pos_cm[pid * 3], probes_pos_cm[pid * 3 + 1], probes_pos_cm[pid * 3 + 2]);
            const float dist_cm = sqrt(best_d2[k]);
            float wk = 1.0f / (6.0f + dist_cm * 0.035f * dist_cm);
            if (best_score[k] >= 1.0e9f && k > 0) wk *= 1e-4f;
            if (k == 2) wk *= 0.25f;
            s_pw[k] = wk;
            wsum += wk;
        }
        const float inv_w = 1.0f / max(wsum, 1e-8f);
        for (int k = 0; k < k_use; ++k) s_pw[k] *= inv_w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float best_r = 0.0f, best_g = 0.0f, best_b = 0.0f;
    float best_z = 1e9f;
    float best_mat = 0.0f;
    if (valid_px) {
        const float rx = (float(px) + 0.5f - cam.cx) / cam.focal;
        const float ry = (cam.cy - (float(py) + 0.5f)) / cam.focal;
        const float3 raw_ray = fwd + rx * right + ry * up;
        const float3 d = safe_normalize(raw_ray);
        const float cos_fwd = dot(d, fwd);
        const float d_init0 = sample_probe_depth_nn(probes_rad_cm, s_pidx[0], S, d);
        const float d_init1 = (s_kcount > 1) ? sample_probe_depth_nn(probes_rad_cm, s_pidx[1], S, d) : d_init0;
        const float t_min_seed = min(d_init0, d_init1);
        float acc_w = 0.0f;
        float3 acc_rgb = float3(0.0f);
        float best_err = 1e9f;
        float best_t_ray = d_init0;
        for (int k = 0; k < s_kcount; ++k) {
            float3 prgb;
            float pt, perr;
            const float seed_k = (k == 0) ? t_min_seed : sample_probe_depth_nn(probes_rad_cm, s_pidx[k], S, d);
            trace_single_probe(probes_rgb, probes_rad_cm, s_pidx[k], s_ppos[k], S, eye, d, seed_k, prgb, pt, perr);
            const float vis_w = s_pw[k] / (1.0f + 42.0f * perr * perr);
            acc_rgb += vis_w * prgb;
            acc_w += vis_w;
            if (perr < best_err) { best_err = perr; best_t_ray = pt; }
        }
        const float inv_aw = 1.0f / max(acc_w, 1e-8f);
        best_r = acc_rgb.x * inv_aw; best_g = acc_rgb.y * inv_aw; best_b = acc_rgb.z * inv_aw;
        best_z = best_t_ray * cos_fwd;

        if (shadow_mode == 1 && best_z < 2200.0f && L >= 2) {
            const float3 w_pt = eye + d * best_t_ray;
            const device float* env_tf = poses + (ulong)world_i * L * 7;
            float sh_atten = 1.0f;
            for (int lid = 1; lid < L; ++lid) {
                const device float* ctf = env_tf + lid * 7;
                const float dz_g = w_pt.z - ctf[2];
                if (dz_g > -18.0f && dz_g < 18.0f) {
                    const float3 rel_b = float3(w_pt.x - ctf[0], w_pt.y - ctf[1], 0.0f);
                    const float4 q_inv = float4(-ctf[3], -ctf[4], -ctf[5], ctf[6]);
                    const float3 loc_b = quat_rotate(q_inv, rel_b);
                    const float dx_b = max(fabs(loc_b.x - 6.0f) - 19.0f, 0.0f) * (1.0f / 20.0f);
                    const float dy_b = max(fabs(loc_b.y - 5.0f) - 91.0f, 0.0f) * (1.0f / 20.0f);
                    const float d2 = dx_b * dx_b + dy_b * dy_b;
                    if (d2 < 2.2f) sh_atten *= (1.0f - 0.36f * exp(-1.7f * d2));
                }
            }
            best_r *= sh_atten; best_g *= sh_atten; best_b *= (sh_atten * 0.97f + 0.03f);
        }
    }

    composite_dynamic_tiles(tris, pv_all, tile_counts, tile_lists, s_tris, cam_i, tile_idx,
        tiles_x, tiles_y, V, lin_tid, valid_px, float(px) + 0.5f, float(py) + 0.5f,
        best_r, best_g, best_b, best_z, best_mat);
    if (!valid_px) return;
    if (best_mat < -1.5f && best_z < 1e7f) {
        apply_oak_material(cam, poses, world_i, L, W, H, px, py, best_z, best_r, best_g, best_b, world_table_dr, use_dr);
    }
    const ulong out_px = ((ulong)cam_i * H + py) * W + px;
    write_pixel(out_rgb_u8, out_rgbd_f16, out_px, mode, best_r, best_g, best_b, best_z);
}


// Static-only light-field path: probe selection is camera-wide, not tile-wide.
struct alignas(16) UniRasterLightfieldProbeSet {
    int pidx[3];
    int kcount;
    float weights[3];
    float cx;
    float3 ppos[3];
};

kernel void uniraster_select_lightfield_probes(
    const device float* probes_pos_cm [[buffer(0)]],
    const device float* probes_rad_cm [[buffer(1)]],
    const device UniRasterCam* cams [[buffer(2)]],
    device UniRasterLightfieldProbeSet* selected [[buffer(3)]],
    constant int& P [[buffer(4)]],
    constant int& S [[buffer(5)]],
    constant int& N_cams [[buffer(6)]],
    uint cam_i [[thread_position_in_grid]]) {
    if (cam_i >= (uint)N_cams) return;
    const UniRasterCam cam = cams[cam_i];
    const float3 eye = float3(cam.eye[0], cam.eye[1], cam.eye[2]);
    const int k_use = min(P, 3);
    float best_score[3] = {1e30f, 1e30f, 1e30f};
    float best_d2[3] = {1e30f, 1e30f, 1e30f};
    int best_i[3] = {0, 0, 0};
    for (int pi = 0; pi < P; ++pi) {
        const float dx = eye.x - probes_pos_cm[pi * 3];
        if (fabs(dx) > 4500.0f) continue;
        const float dy = eye.y - probes_pos_cm[pi * 3 + 1];
        if (fabs(dy) > 4500.0f) continue;
        const float dz = eye.z - probes_pos_cm[pi * 3 + 2];
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= best_score[2]) continue;
        const float dist_cm = sqrt(d2);
        float score = d2;
        if (dist_cm > 8.0f) {
            const float wall_r = sample_probe_depth_nn(probes_rad_cm, pi, S, float3(dx, dy, dz));
            if (dist_cm > wall_r + 12.0f) score = d2 + 1.0e9f;
        }
        if (score < best_score[0]) {
            best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
            best_score[1] = best_score[0]; best_d2[1] = best_d2[0]; best_i[1] = best_i[0];
            best_score[0] = score; best_d2[0] = d2; best_i[0] = pi;
        } else if (score < best_score[1]) {
            best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
            best_score[1] = score; best_d2[1] = d2; best_i[1] = pi;
        } else if (score < best_score[2]) {
            best_score[2] = score; best_d2[2] = d2; best_i[2] = pi;
        }
    }

    UniRasterLightfieldProbeSet result;
    result.kcount = k_use;
    result.cx = 0.0f;
    float wsum = 0.0f;
    for (int k = 0; k < 3; ++k) {
        result.pidx[k] = best_i[k];
        result.ppos[k] = float3(0.0f);
        result.weights[k] = 0.0f;
        if (k >= k_use) continue;
        const int pid = best_i[k];
        result.ppos[k] = float3(probes_pos_cm[pid * 3], probes_pos_cm[pid * 3 + 1], probes_pos_cm[pid * 3 + 2]);
        const float dist_cm = sqrt(best_d2[k]);
        float wk = 1.0f / (6.0f + dist_cm * 0.035f * dist_cm);
        if (best_score[k] >= 1.0e9f && k > 0) wk *= 1e-4f;
        if (k == 2) wk *= 0.25f;
        result.weights[k] = wk;
        wsum += wk;
    }
    const float inv_w = 1.0f / max(wsum, 1e-8f);
    for (int k = 0; k < k_use; ++k) result.weights[k] *= inv_w;
    selected[cam_i] = result;
}

kernel void uniraster_raster_static_lightfield(
    const device float* probes_pos_cm [[buffer(0)]],
    const device uchar* probes_rgb [[buffer(1)]],
    const device float* probes_rad_cm [[buffer(2)]],
    const device UniRasterCam* cams [[buffer(3)]],
    const device UniRasterLightfieldProbeSet* selected [[buffer(4)]],
    device uchar* out_rgb_u8 [[buffer(5)]],
    device half* out_rgbd_f16 [[buffer(6)]],
    constant int& S [[buffer(7)]],
    constant int& N_cams [[buffer(8)]],
    constant int& W [[buffer(9)]],
    constant int& H [[buffer(10)]],
    constant int& mode [[buffer(11)]],
    uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= (uint)W || gid.y >= (uint)H || gid.z >= (uint)N_cams) return;
    const int px = (int)gid.x;
    const int py = (int)gid.y;
    const int cam_i = (int)gid.z;
    const UniRasterCam cam = cams[cam_i];
    const UniRasterLightfieldProbeSet probe_set = selected[cam_i];
    const float3 eye = float3(cam.eye[0], cam.eye[1], cam.eye[2]);
    const float3 fwd = float3(cam.fwd[0], cam.fwd[1], cam.fwd[2]);
    const float3 right = float3(cam.right[0], cam.right[1], cam.right[2]);
    const float3 up = float3(cam.up[0], cam.up[1], cam.up[2]);
    const float rx = (float(px) + 0.5f - cam.cx) / cam.focal;
    const float ry = (cam.cy - (float(py) + 0.5f)) / cam.focal;
    const float3 raw_ray = fwd + rx * right + ry * up;
    const float3 d = safe_normalize(raw_ray);
    const float cos_fwd = dot(d, fwd);
    const float d_init0 = sample_probe_depth_nn(probes_rad_cm, probe_set.pidx[0], S, d);
    const float d_init1 = (probe_set.kcount > 1) ? sample_probe_depth_nn(probes_rad_cm, probe_set.pidx[1], S, d) : d_init0;
    const float t_min_seed = min(d_init0, d_init1);
    float acc_w = 0.0f;
    float3 acc_rgb = float3(0.0f);
    float best_err = 1e9f;
    float best_t_ray = d_init0;
    for (int k = 0; k < 3; ++k) {
        if (k >= probe_set.kcount) break;
        float3 prgb;
        float pt, perr;
        const float seed_k = (k == 0) ? t_min_seed :
            ((k == 1) ? d_init1 : sample_probe_depth_nn(probes_rad_cm, probe_set.pidx[k], S, d));
        trace_single_probe(probes_rgb, probes_rad_cm, probe_set.pidx[k], probe_set.ppos[k], S, eye, d, seed_k, prgb, pt, perr);
        const float vis_w = probe_set.weights[k] / (1.0f + 42.0f * perr * perr);
        acc_rgb += vis_w * prgb;
        acc_w += vis_w;
        if (perr < best_err) { best_err = perr; best_t_ray = pt; }
    }
    const float inv_aw = 1.0f / max(acc_w, 1e-8f);
    const float best_r = acc_rgb.x * inv_aw;
    const float best_g = acc_rgb.y * inv_aw;
    const float best_b = acc_rgb.z * inv_aw;
    const float best_z = best_t_ray * cos_fwd;
    const ulong out_px = ((ulong)cam_i * H + py) * W + px;
    write_pixel(out_rgb_u8, out_rgbd_f16, out_px, mode, best_r, best_g, best_b, best_z);
}

static inline uint uniraster_splitmix32(ulong z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
    return uint(z ^ (z >> 31));
}
static inline float uniraster_rand_u01(ulong seed, uint cam_i, uint x, uint y, uint chan) {
    ulong h = seed ^ (ulong(cam_i) * 0x9e3779b97f4a7c15UL) ^ (ulong(y) * 0x517cc1b727220a95UL)
        ^ (ulong(x) * 0x94d049bb133111ebUL) ^ (ulong(chan) * 0xd6e8feb86659fd93UL);
    return float(uniraster_splitmix32(h) >> 8) * (1.0f / 16777216.0f);
}
static inline float2 uniraster_randn2(ulong seed, uint cam_i, uint x, uint y, uint tag) {
    float u1 = max(uniraster_rand_u01(seed, cam_i, x, y, tag * 2u), 1e-7f);
    float u2 = uniraster_rand_u01(seed, cam_i, x, y, tag * 2u + 1u);
    float r = sqrt(-2.0f * log(u1));
    return float2(r * cos(6.28318530718f * u2), r * sin(6.28318530718f * u2));
}
static inline float uniraster_patch_randn(ulong seed, uint cam_i, int px, int py) {
    float gx = float(px) / 7.0f, gy = float(py) / 7.0f;
    int ix = int(floor(gx)), iy = int(floor(gy));
    float fx = gx - float(ix), fy = gy - float(iy);
    float g00 = uniraster_randn2(seed, cam_i, uint(ix), uint(iy), 41u).x;
    float g10 = uniraster_randn2(seed, cam_i, uint(ix + 1), uint(iy), 41u).x;
    float g01 = uniraster_randn2(seed, cam_i, uint(ix), uint(iy + 1), 41u).x;
    float g11 = uniraster_randn2(seed, cam_i, uint(ix + 1), uint(iy + 1), 41u).x;
    float wx0 = 1.0f - fx, wy0 = 1.0f - fy;
    float interp = (wx0 * g00 + fx * g10) * wy0 + (wx0 * g01 + fx * g11) * fy;
    float variance = (wx0 * wx0 + fx * fx) * (wy0 * wy0 + fy * fy);
    return interp * rsqrt(max(variance, 1e-6f));
}
static inline half4 uniraster_load_rgbd(const device half* src, int cam, int x, int y, int W, int H) {
    x = clamp(x, 0, W - 1); y = clamp(y, 0, H - 1);
    ulong i = ((ulong)cam * H + y) * W + x;
    return half4(src[i * 4], src[i * 4 + 1], src[i * 4 + 2], src[i * 4 + 3]);
}
kernel void uniraster_apply_sensor_dr(
    const device half* clean [[buffer(0)]], device half* obs [[buffer(1)]],
    const device float* photo_params [[buffer(2)]], const device float* depth_params [[buffer(3)]],
    const device ulong* cam_base_seeds [[buffer(4)]], const device uint* cam_frame_idxs [[buffer(5)]],
    constant int& N_cams [[buffer(6)]], constant int& W [[buffer(7)]], constant int& H [[buffer(8)]],
    constant int& enable_photo [[buffer(9)]], constant int& enable_depth [[buffer(10)]],
    constant int& cam_offset [[buffer(11)]], constant ulong& fallback_seed [[buffer(12)]],
    constant uint& fallback_frame [[buffer(13)]], uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= (uint)W || gid.y >= (uint)H || gid.z >= (uint)N_cams) return;
    int px = int(gid.x), py = int(gid.y), cam = int(gid.z), global_cam = cam_offset + cam;
    ulong base_seed = cam_base_seeds != nullptr ? cam_base_seeds[cam] : fallback_seed;
    uint frame = cam_frame_idxs != nullptr ? cam_frame_idxs[cam] : fallback_frame;
    ulong frame_seed = base_seed ^ (ulong(frame) * 0x9e3779b97f4a7c15UL + 0xbf58476d1ce4e5b9UL);
    const device float* pp = enable_photo && photo_params != nullptr ? photo_params + (ulong)cam * 12 : nullptr;
    const device float* dp = enable_depth && depth_params != nullptr ? depth_params + (ulong)cam * 8 : nullptr;
    half4 center = uniraster_load_rgbd(clean, cam, px, py, W, H);
    float3 rgb = float3(center.xyz);
    float depth = float(center.w);
    if (pp != nullptr && pp[8] > 0.0f) {
        float3 blurred = float3(0.0f);
        const float weights[3] = {1.0f, 2.0f, 1.0f};
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx)
            blurred += float3(uniraster_load_rgbd(clean, cam, px + dx, py + dy, W, H).xyz) * (weights[dx + 1] * weights[dy + 1]);
        rgb = mix(rgb, blurred * (1.0f / 16.0f), clamp(pp[8], 0.0f, 1.0f));
    }
    if (pp != nullptr) {
        float3 c = rgb * float3(pp[0], pp[1], pp[2]) + pp[3];
        c = (c - 0.5f) * pp[4] + 0.5f;
        float sat = pp[6], hue = pp[7];
        if (sat != 1.0f || hue != 0.0f) {
            float mean = (c.r + c.g + c.b) / 3.0f;
            float3 chroma = c - mean;
            float3 k = cross(float3(0.577350269f), chroma);
            c = mean + sat * (chroma * cos(hue) + k * sin(hue));
        }
        float nx = (float(px) + 0.5f - 0.5f * W) / (0.5f * max(W, 1));
        float ny = (float(py) + 0.5f - 0.5f * H) / (0.5f * max(H, 1));
        c *= max(1.0f - pp[9] * 0.5f * (nx * nx + ny * ny), 0.15f);
        c = pow(saturate(c), pp[5]);
        float luma = max(dot(c, float3(0.2126f, 0.7152f, 0.0722f)), 0.0f);
        float sigma = sqrt(pp[10] * pp[10] * luma + pp[11] * pp[11]);
        float2 n01 = uniraster_randn2(frame_seed, global_cam, px, py, 1u);
        float n2 = uniraster_randn2(frame_seed, global_cam, px, py, 2u).x;
        rgb = saturate(c + sigma * float3(n01.x, n01.y, n2));
    }
    if (dp != nullptr) {
        if (depth < dp[0] || depth > dp[1]) depth = 0.0f;
        if (depth > 0.0f && dp[5] > 0.0f) {
            float jump = 0.0f;
            jump = max(jump, fabs(depth - float(uniraster_load_rgbd(clean, cam, px - 1, py, W, H).w)));
            jump = max(jump, fabs(depth - float(uniraster_load_rgbd(clean, cam, px + 1, py, W, H).w)));
            jump = max(jump, fabs(depth - float(uniraster_load_rgbd(clean, cam, px, py - 1, W, H).w)));
            jump = max(jump, fabs(depth - float(uniraster_load_rgbd(clean, cam, px, py + 1, W, H).w)));
            if (jump > dp[4] * max(depth, 0.15f) && uniraster_rand_u01(frame_seed, global_cam, px, py, 17u) < dp[5]) depth = 0.0f;
        }
        if (depth > 0.0f && dp[6] > -50.0f && uniraster_patch_randn(frame_seed, global_cam, px, py) < dp[6]) depth = 0.0f;
        if (depth > 0.0f && (dp[2] > 0.0f || dp[3] > 0.0f)) {
            float sigma = dp[2] + dp[3] * depth * depth;
            depth = max(0.0f, depth + sigma * uniraster_randn2(frame_seed, global_cam, px, py, 9u).x);
            if (depth < dp[0] || depth > dp[1]) depth = 0.0f;
        }
        if (depth > 0.0f && dp[7] > 0.0f) depth = floor(depth / dp[7] + 0.5f) * dp[7];
    }
    ulong out = ((ulong)cam * H + py) * W + px;
    obs[out * 4] = half(rgb.r); obs[out * 4 + 1] = half(rgb.g); obs[out * 4 + 2] = half(rgb.b); obs[out * 4 + 3] = half(depth);
}
