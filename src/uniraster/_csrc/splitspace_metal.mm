// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Objective-C++ host side of the Metal SplitSpace renderer. Compute dispatches
// intentionally mirror splitspace_kernels.cu; no graphics context is used.

#import "splitspace_metal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <unistd.h>

static constexpr uint kTileSize = 16;

@interface UniRasterMetalImpl : NSObject {
@private
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    id<MTLComputePipelineState> _buildCameras;
    id<MTLComputePipelineState> _projectVertices;
    id<MTLComputePipelineState> _projectShadeAndBinTriangles;
    id<MTLComputePipelineState> _binTriangles;
    id<MTLComputePipelineState> _rasterGBuffer;
    id<MTLComputePipelineState> _rasterLightfield;
    id<MTLComputePipelineState> _selectLightfieldProbes;
    id<MTLComputePipelineState> _rasterStaticLightfield;
    id<MTLComputePipelineState> _applySensorDR;
    id<MTLBuffer> _staticProbesPos;
    id<MTLBuffer> _staticProbesRGB;
    id<MTLBuffer> _staticProbesRad;
    id<MTLBuffer> _staticCamDeg;
    id<MTLBuffer> _staticBgIndices;
    id<MTLBuffer> _staticCams;
    id<MTLBuffer> _staticProbeSets;
    id<MTLBuffer> _staticOutput;
    const void* _staticProbesPosSource;
    const void* _staticProbesRGBSource;
    const void* _staticProbesRadSource;
    const void* _staticOutputSource;
    int _staticP, _staticS, _staticN, _staticW, _staticH, _staticMode;
    const float* _camIntrinsicsDR;
    const float* _linkMatDR;
    const float* _worldLightDR;
    const float* _worldTableDR;
    bool _use3DDR;
    NSString* _deviceName;
    std::string _lastError;
    double _lastGpuTimeMs;
}
- (BOOL)initialize:(const char*)shaderPath;
- (void)set3DRIntrinsics:(const float*)intrinsics linkMat:(const float*)linkMat
    worldLight:(const float*)worldLight worldTable:(const float*)worldTable enabled:(BOOL)enabled;
- (int)applySensorDR:(const void*)clean out:(void*)out photo:(const float*)photo depth:(const float*)depth
    baseSeeds:(const uint64_t*)baseSeeds frameIndices:(const uint32_t*)frameIndices nCams:(int)N_cams
    W:(int)W H:(int)H enablePhoto:(int)enablePhoto enableDepth:(int)enableDepth
    camOffset:(int)camOffset fallbackSeed:(uint64_t)fallbackSeed fallbackFrame:(uint32_t)fallbackFrame;
- (int)renderStaticLightfield:(const float*)probes_pos_cm
                    probesRGB:(const uint8_t*)probes_rgb
                    probesRad:(const float*)probes_rad_cm
                      camDeg:(const float*)cam_deg
                         out:(void*)out_frames
                           P:(int)P
                           S:(int)S
                       nCams:(int)N_cams
                           W:(int)W
                           H:(int)H
                         fov:(float)fov_deg
                        mode:(int)mode;
- (int)renderLightfield:(const float*)v_pos
                   vNrm:(const float*)v_nrm
                   vCol:(const float*)v_col
                  vLink:(const int*)v_link
                   tris:(const int*)tris
               probesPos:(const float*)probes_pos_cm
               probesRGB:(const uint8_t*)probes_rgb
               probesRad:(const float*)probes_rad_cm
                   poses:(const float*)poses
                  camDeg:(const float*)cam_deg
                     out:(void*)out_frames
                       P:(int)P
                       S:(int)S
                  nCams:(int)N_cams
                       V:(int)V
                       T:(int)T
                       L:(int)L
                       W:(int)W
                       H:(int)H
                    fov:(float)fov_deg
                exposure:(float)exp_scale
              shadowMode:(int)shadow_mode
                    mode:(int)mode
            camsPerWorld:(int)cams_per_world;
- (int)renderGBuffer:(const float*)v_pos
                vNrm:(const float*)v_nrm
                vCol:(const float*)v_col
               vLink:(const int*)v_link
                tris:(const int*)tris
               bgRGB:(const uint8_t*)bg_rgb
             bgDepth:(const float*)bg_depth_cm
                poses:(const float*)poses
               camDeg:(const float*)cam_deg
            bgIndices:(const int*)bg_indices
                  out:(void*)out_frames
                nCams:(int)N_cams
                    B:(int)B_bg
                    V:(int)V
                    T:(int)T
                    L:(int)L
                    W:(int)W
                    H:(int)H
                 fov:(float)fov_deg
             exposure:(float)exp_scale
                 mode:(int)mode
         camsPerWorld:(int)cams_per_world;
@end

@implementation UniRasterMetalImpl

- (BOOL)initialize:(const char*)shaderPath {
    @autoreleasepool {
        _device = MTLCreateSystemDefaultDevice();
        if (!_device) {
            _lastError = "No Metal-capable GPU is available (MTLCreateSystemDefaultDevice returned nil).";
            return NO;
        }
        _deviceName = [_device.name copy];
        _queue = [_device newCommandQueue];
        if (!_queue) {
            _lastError = "Could not create a Metal command queue.";
            return NO;
        }
        if (!shaderPath) {
            _lastError = "The Metal shader path is null.";
            return NO;
        }
        NSString* path = [NSString stringWithUTF8String:shaderPath];
        NSError* error = nil;
        NSString* source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error];
        if (!source) {
            _lastError = "Could not read Metal shader source: " + std::string(error.localizedDescription.UTF8String ?: "unknown error");
            return NO;
        }
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        id<MTLLibrary> library = [_device newLibraryWithSource:source options:options error:&error];
        if (!library) {
            _lastError = "Metal shader compilation failed: " + std::string(error.localizedDescription.UTF8String ?: "unknown error");
            return NO;
        }

        struct PipelineDesc { NSString* name; __strong id<MTLComputePipelineState>* target; };
        PipelineDesc descs[] = {
            {@"uniraster_build_cameras", &_buildCameras},
            {@"uniraster_project_and_shade_verts", &_projectVertices},
            {@"uniraster_project_shade_and_bin_triangles", &_projectShadeAndBinTriangles},
            {@"uniraster_bin_triangles", &_binTriangles},
            {@"uniraster_raster_gbuffer_tiles", &_rasterGBuffer},
            {@"uniraster_raster_lightfield_tiles", &_rasterLightfield},
            {@"uniraster_select_lightfield_probes", &_selectLightfieldProbes},
            {@"uniraster_raster_static_lightfield", &_rasterStaticLightfield},
            {@"uniraster_apply_sensor_dr", &_applySensorDR},
        };
        for (const auto& desc : descs) {
            id<MTLFunction> function = [library newFunctionWithName:desc.name];
            if (!function) {
                _lastError = "Missing Metal kernel: " + std::string(desc.name.UTF8String);
                return NO;
            }
            *(desc.target) = [_device newComputePipelineStateWithFunction:function error:&error];
            if (!*(desc.target)) {
                _lastError = "Could not create Metal pipeline " + std::string(desc.name.UTF8String) + ": " +
                    std::string(error.localizedDescription.UTF8String ?: "unknown error");
                return NO;
            }
        }
        return YES;
    }
}

- (void)set3DRIntrinsics:(const float*)intrinsics linkMat:(const float*)linkMat
    worldLight:(const float*)worldLight worldTable:(const float*)worldTable enabled:(BOOL)enabled {
    _camIntrinsicsDR = intrinsics;
    _linkMatDR = linkMat;
    _worldLightDR = worldLight;
    _worldTableDR = worldTable;
    _use3DDR = enabled;
}

- (id<MTLBuffer>)inputBuffer:(const void*)bytes length:(size_t)length {
    const size_t actualLength = std::max<size_t>(length, 1);
    id<MTLBuffer> buffer = [_device newBufferWithLength:actualLength options:MTLResourceStorageModeShared];
    if (buffer && bytes && length) {
        std::memcpy(buffer.contents, bytes, length);
    }
    return buffer;
}

- (void)setBuffer:(id<MTLBuffer>)buffer at:(NSUInteger)index encoder:(id<MTLComputeCommandEncoder>)encoder {
    [encoder setBuffer:buffer offset:0 atIndex:index];
}

- (int)finishCommand:(id<MTLCommandBuffer>)command output:(id<MTLBuffer>)output destination:(void*)destination bytes:(size_t)bytes {
    [command commit];
    [command waitUntilCompleted];
    if (command.status == MTLCommandBufferStatusError) {
        NSString* message = command.error.localizedDescription ?: @"unknown Metal command-buffer error";
        _lastError = std::string(message.UTF8String ?: "unknown Metal command-buffer error");
        return 2;
    }
    if (@available(macOS 10.15, *)) {
        _lastGpuTimeMs = (command.GPUEndTime - command.GPUStartTime) * 1000.0;
    }
    // GPU timestamps describe rendering only; the CPU readback below is excluded.
    if (destination != output.contents) {
        std::memcpy(destination, output.contents, bytes);
    }
    return 0;
}

- (void)encodeCommon:(id<MTLComputeCommandEncoder>)encoder
                vPos:(id<MTLBuffer>)vPos
                vNrm:(id<MTLBuffer>)vNrm
                vCol:(id<MTLBuffer>)vCol
               vLink:(id<MTLBuffer>)vLink
                tris:(id<MTLBuffer>)tris
                poses:(id<MTLBuffer>)poses
               camDeg:(id<MTLBuffer>)camDeg
            bgIndices:(id<MTLBuffer>)bgIndices
                cams:(id<MTLBuffer>)cams
            projVerts:(id<MTLBuffer>)projVerts
           tileCounts:(id<MTLBuffer>)tileCounts
            tileLists:(id<MTLBuffer>)tileLists
                nCams:(int)N_cams
                    V:(int)V
                    T:(int)T
                    L:(int)L
                    W:(int)W
                    H:(int)H
                 fov:(float)fov_deg
             exposure:(float)exp_scale
         camsPerWorld:(int)cams_per_world {
    [encoder setComputePipelineState:_buildCameras];
    [self setBuffer:camDeg at:0 encoder:encoder];
    [self setBuffer:bgIndices at:1 encoder:encoder];
    [self setBuffer:cams at:2 encoder:encoder];
    [encoder setBytes:&N_cams length:sizeof(N_cams) atIndex:3];
    [encoder setBytes:&W length:sizeof(W) atIndex:4];
    [encoder setBytes:&fov_deg length:sizeof(fov_deg) atIndex:5];
    [encoder setBytes:&cams_per_world length:sizeof(cams_per_world) atIndex:6];
    [encoder setBytes:&H length:sizeof(H) atIndex:7];
    id<MTLBuffer> bIntrinsics = [self inputBuffer:_camIntrinsicsDR length:_use3DDR ? size_t(N_cams) * 3 * sizeof(float) : 0];
    const int n_worlds = (N_cams + cams_per_world - 1) / cams_per_world;
    id<MTLBuffer> bLinkMat = [self inputBuffer:_linkMatDR length:_linkMatDR ? size_t(n_worlds) * L * 4 * sizeof(float) : 0];
    id<MTLBuffer> bWorldLight = [self inputBuffer:_worldLightDR length:_worldLightDR ? size_t(n_worlds) * 4 * sizeof(float) : 0];
    [self setBuffer:(_camIntrinsicsDR ? bIntrinsics : nil) at:8 encoder:encoder];
    [encoder setBytes:&_use3DDR length:sizeof(_use3DDR) atIndex:9];
    [encoder dispatchThreads:MTLSizeMake(N_cams, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (V > 0 && T > 0) {
        const int tiles_x = (W + kTileSize - 1) / kTileSize;
        const int tiles_y = (H + kTileSize - 1) / kTileSize;
        if (V >= 2 * T) {
            [encoder setComputePipelineState:_projectShadeAndBinTriangles];
            [self setBuffer:vPos at:0 encoder:encoder];
            [self setBuffer:vNrm at:1 encoder:encoder];
            [self setBuffer:vCol at:2 encoder:encoder];
            [self setBuffer:vLink at:3 encoder:encoder];
            [self setBuffer:tris at:4 encoder:encoder];
            [self setBuffer:poses at:5 encoder:encoder];
            [self setBuffer:cams at:6 encoder:encoder];
            [self setBuffer:projVerts at:7 encoder:encoder];
            [self setBuffer:tileCounts at:8 encoder:encoder];
            [self setBuffer:tileLists at:9 encoder:encoder];
            [encoder setBytes:&N_cams length:sizeof(N_cams) atIndex:10];
            [encoder setBytes:&V length:sizeof(V) atIndex:11];
            [encoder setBytes:&T length:sizeof(T) atIndex:12];
            [encoder setBytes:&L length:sizeof(L) atIndex:13];
            [encoder setBytes:&W length:sizeof(W) atIndex:14];
            [encoder setBytes:&H length:sizeof(H) atIndex:15];
            [encoder setBytes:&exp_scale length:sizeof(exp_scale) atIndex:16];
            [self setBuffer:(_linkMatDR ? bLinkMat : nil) at:19 encoder:encoder];
            [self setBuffer:(_worldLightDR ? bWorldLight : nil) at:20 encoder:encoder];
            [encoder setBytes:&_use3DDR length:sizeof(_use3DDR) atIndex:21];
            [encoder setBytes:&tiles_x length:sizeof(tiles_x) atIndex:17];
            [encoder setBytes:&tiles_y length:sizeof(tiles_y) atIndex:18];
            [encoder dispatchThreads:MTLSizeMake(T, N_cams, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [encoder setComputePipelineState:_projectVertices];
            [self setBuffer:vPos at:0 encoder:encoder];
            [self setBuffer:vNrm at:1 encoder:encoder];
            [self setBuffer:vCol at:2 encoder:encoder];
            [self setBuffer:vLink at:3 encoder:encoder];
            [self setBuffer:poses at:4 encoder:encoder];
            [self setBuffer:cams at:5 encoder:encoder];
            [self setBuffer:projVerts at:6 encoder:encoder];
            [encoder setBytes:&N_cams length:sizeof(N_cams) atIndex:7];
            [encoder setBytes:&V length:sizeof(V) atIndex:8];
            [encoder setBytes:&L length:sizeof(L) atIndex:9];
            [encoder setBytes:&W length:sizeof(W) atIndex:10];
            [encoder setBytes:&H length:sizeof(H) atIndex:11];
            [encoder setBytes:&exp_scale length:sizeof(exp_scale) atIndex:12];
            [self setBuffer:(_linkMatDR ? bLinkMat : nil) at:13 encoder:encoder];
            [self setBuffer:(_worldLightDR ? bWorldLight : nil) at:14 encoder:encoder];
            [encoder setBytes:&_use3DDR length:sizeof(_use3DDR) atIndex:15];
            [encoder dispatchThreads:MTLSizeMake(V, N_cams, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [encoder setComputePipelineState:_binTriangles];
            [self setBuffer:tris at:0 encoder:encoder];
            [self setBuffer:projVerts at:1 encoder:encoder];
            [self setBuffer:tileCounts at:2 encoder:encoder];
            [self setBuffer:tileLists at:3 encoder:encoder];
            [encoder setBytes:&N_cams length:sizeof(N_cams) atIndex:4];
            [encoder setBytes:&V length:sizeof(V) atIndex:5];
            [encoder setBytes:&T length:sizeof(T) atIndex:6];
            [encoder setBytes:&W length:sizeof(W) atIndex:7];
            [encoder setBytes:&H length:sizeof(H) atIndex:8];
            [encoder setBytes:&tiles_x length:sizeof(tiles_x) atIndex:9];
            [encoder setBytes:&tiles_y length:sizeof(tiles_y) atIndex:10];
            [encoder dispatchThreads:MTLSizeMake(T, N_cams, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
}

- (int)renderStaticLightfield:(const float*)probes_pos_cm
                    probesRGB:(const uint8_t*)probes_rgb
                    probesRad:(const float*)probes_rad_cm
                      camDeg:(const float*)cam_deg
                         out:(void*)out_frames
                           P:(int)P
                           S:(int)S
                       nCams:(int)N_cams
                           W:(int)W
                           H:(int)H
                         fov:(float)fov_deg
                        mode:(int)mode {
    @autoreleasepool {
        if (!_rasterStaticLightfield || N_cams <= 0 || P <= 0 || S <= 0 || W <= 0 || H <= 0 || !out_frames) {
            _lastError = "Invalid static lightfield render arguments or uninitialized renderer.";
            return 1;
        }
        const size_t out_bytes = mode == 0 ? size_t(N_cams) * H * W * 3 : size_t(N_cams) * H * W * 4 * sizeof(uint16_t);
        const bool reuse = _staticOutput && _staticProbesPosSource == probes_pos_cm &&
            _staticProbesRGBSource == probes_rgb && _staticProbesRadSource == probes_rad_cm &&
            _staticOutputSource == out_frames && _staticP == P && _staticS == S && _staticN == N_cams &&
            _staticW == W && _staticH == H && _staticMode == mode;
        if (!reuse) {
            _staticProbesPos = [self inputBuffer:probes_pos_cm length:size_t(P) * 3 * sizeof(float)];
            _staticProbesRGB = [self inputBuffer:probes_rgb length:size_t(P) * 6 * S * S * 3];
            _staticProbesRad = [self inputBuffer:probes_rad_cm length:size_t(P) * 6 * S * S * sizeof(float)];
            _staticCamDeg = [_device newBufferWithLength:size_t(N_cams) * 6 * sizeof(float) options:MTLResourceStorageModeShared];
            _staticBgIndices = [_device newBufferWithLength:size_t(N_cams) * sizeof(int) options:MTLResourceStorageModeShared];
            std::memset(_staticBgIndices.contents, 0, _staticBgIndices.length);
            _staticCams = [_device newBufferWithLength:size_t(N_cams) * 80 options:MTLResourceStorageModeShared];
            // Three int indices + kcount, three weights + padding, and three aligned float3 positions.
            _staticProbeSets = [_device newBufferWithLength:size_t(N_cams) * 80 options:MTLResourceStorageModeShared];
            const size_t page_bytes = (size_t)getpagesize();
            const size_t allocation_bytes = (out_bytes + page_bytes - 1) / page_bytes * page_bytes;
            _staticOutput = nil;
            if (((uintptr_t)out_frames % page_bytes) == 0) {
                _staticOutput = [_device newBufferWithBytesNoCopy:out_frames length:allocation_bytes
                    options:MTLResourceStorageModeShared deallocator:nil];
            }
            if (!_staticOutput) {
                _staticOutput = [_device newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
            }
            _staticProbesPosSource = probes_pos_cm;
            _staticProbesRGBSource = probes_rgb;
            _staticProbesRadSource = probes_rad_cm;
            _staticOutputSource = out_frames;
            _staticP = P; _staticS = S; _staticN = N_cams;
            _staticW = W; _staticH = H; _staticMode = mode;
        }
        std::memcpy(_staticCamDeg.contents, cam_deg, size_t(N_cams) * 6 * sizeof(float));
        id<MTLBuffer> bProbesPos = _staticProbesPos;
        id<MTLBuffer> bProbesRGB = _staticProbesRGB;
        id<MTLBuffer> bProbesRad = _staticProbesRad;
        id<MTLBuffer> bCamDeg = _staticCamDeg;
        id<MTLBuffer> bBgIndices = _staticBgIndices;
        id<MTLBuffer> bCams = _staticCams;
        id<MTLBuffer> bProbeSets = _staticProbeSets;
        id<MTLBuffer> bOutput = _staticOutput;

        id<MTLCommandBuffer> command = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        const int k_cams = 1;
        [encoder setComputePipelineState:_buildCameras];
        [self setBuffer:bCamDeg at:0 encoder:encoder];
        [self setBuffer:bBgIndices at:1 encoder:encoder];
        [self setBuffer:bCams at:2 encoder:encoder];
        [encoder setBytes:&N_cams length:sizeof(N_cams) atIndex:3];
        [encoder setBytes:&W length:sizeof(W) atIndex:4];
        [encoder setBytes:&fov_deg length:sizeof(fov_deg) atIndex:5];
        [encoder setBytes:&k_cams length:sizeof(k_cams) atIndex:6];
        [encoder setBytes:&H length:sizeof(H) atIndex:7];
        id<MTLBuffer> bIntrinsics = [self inputBuffer:_camIntrinsicsDR length:_use3DDR ? size_t(N_cams) * 3 * sizeof(float) : 0];
        [self setBuffer:(_camIntrinsicsDR ? bIntrinsics : nil) at:8 encoder:encoder];
        [encoder setBytes:&_use3DDR length:sizeof(_use3DDR) atIndex:9];
        [encoder dispatchThreads:MTLSizeMake(N_cams, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [encoder setComputePipelineState:_selectLightfieldProbes];
        [self setBuffer:bProbesPos at:0 encoder:encoder];
        [self setBuffer:bProbesRad at:1 encoder:encoder];
        [self setBuffer:bCams at:2 encoder:encoder];
        [self setBuffer:bProbeSets at:3 encoder:encoder];
        [encoder setBytes:&P length:sizeof(P) atIndex:4];
        [encoder setBytes:&S length:sizeof(S) atIndex:5];
        [encoder setBytes:&N_cams length:sizeof(N_cams) atIndex:6];
        [encoder dispatchThreads:MTLSizeMake(N_cams, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [encoder setComputePipelineState:_rasterStaticLightfield];
        [self setBuffer:bProbesPos at:0 encoder:encoder];
        [self setBuffer:bProbesRGB at:1 encoder:encoder];
        [self setBuffer:bProbesRad at:2 encoder:encoder];
        [self setBuffer:bCams at:3 encoder:encoder];
        [self setBuffer:bProbeSets at:4 encoder:encoder];
        [self setBuffer:bOutput at:5 encoder:encoder];
        [self setBuffer:bOutput at:6 encoder:encoder];
        [encoder setBytes:&S length:sizeof(S) atIndex:7];
        [encoder setBytes:&N_cams length:sizeof(N_cams) atIndex:8];
        [encoder setBytes:&W length:sizeof(W) atIndex:9];
        [encoder setBytes:&H length:sizeof(H) atIndex:10];
        [encoder setBytes:&mode length:sizeof(mode) atIndex:11];
        [encoder dispatchThreads:MTLSizeMake(W, H, N_cams)
                threadsPerThreadgroup:MTLSizeMake(kTileSize, kTileSize, 1)];
        [encoder endEncoding];
        return [self finishCommand:command output:bOutput destination:out_frames bytes:out_bytes];
    }
}

- (int)renderLightfield:(const float*)v_pos
                   vNrm:(const float*)v_nrm
                   vCol:(const float*)v_col
                  vLink:(const int*)v_link
                   tris:(const int*)tris
               probesPos:(const float*)probes_pos_cm
               probesRGB:(const uint8_t*)probes_rgb
               probesRad:(const float*)probes_rad_cm
                   poses:(const float*)poses
                  camDeg:(const float*)cam_deg
                     out:(void*)out_frames
                       P:(int)P
                       S:(int)S
                  nCams:(int)N_cams
                       V:(int)V
                       T:(int)T
                       L:(int)L
                       W:(int)W
                       H:(int)H
                    fov:(float)fov_deg
                exposure:(float)exp_scale
              shadowMode:(int)shadow_mode
                    mode:(int)mode
            camsPerWorld:(int)cams_per_world {
    @autoreleasepool {
        if (!_rasterLightfield || N_cams <= 0 || P <= 0 || S <= 0 || W <= 0 || H <= 0 || !out_frames) {
            _lastError = "Invalid lightfield render arguments or uninitialized renderer.";
            return 1;
        }
        if (V == 0 && T == 0 && L < 2) {
            return [self renderStaticLightfield:probes_pos_cm probesRGB:probes_rgb probesRad:probes_rad_cm
                camDeg:cam_deg out:out_frames P:P S:S nCams:N_cams W:W H:H fov:fov_deg mode:mode];
        }
        const int tiles_x = (W + kTileSize - 1) / kTileSize;
        const int tiles_y = (H + kTileSize - 1) / kTileSize;
        const int num_tiles = tiles_x * tiles_y;
        const int k_cams = std::max(1, cams_per_world);
        const int n_worlds = (N_cams + k_cams - 1) / k_cams;
        const size_t out_bytes = mode == 0 ? size_t(N_cams) * H * W * 3 : size_t(N_cams) * H * W * 4 * sizeof(uint16_t);

        id<MTLBuffer> bvPos = [self inputBuffer:v_pos length:size_t(std::max(V, 0)) * 3 * sizeof(float)];
        id<MTLBuffer> bvNrm = [self inputBuffer:v_nrm length:size_t(std::max(V, 0)) * 3 * sizeof(float)];
        id<MTLBuffer> bvCol = [self inputBuffer:v_col length:size_t(std::max(V, 0)) * 4 * sizeof(float)];
        id<MTLBuffer> bvLink = [self inputBuffer:v_link length:size_t(std::max(V, 0)) * sizeof(int)];
        id<MTLBuffer> bTris = [self inputBuffer:tris length:size_t(std::max(T, 0)) * 3 * sizeof(int)];
        id<MTLBuffer> bProbesPos = [self inputBuffer:probes_pos_cm length:size_t(P) * 3 * sizeof(float)];
        id<MTLBuffer> bProbesRGB = [self inputBuffer:probes_rgb length:size_t(P) * 6 * S * S * 3];
        id<MTLBuffer> bProbesRad = [self inputBuffer:probes_rad_cm length:size_t(P) * 6 * S * S * sizeof(float)];
        id<MTLBuffer> bPoses = [self inputBuffer:poses length:size_t(n_worlds) * std::max(L, 1) * 7 * sizeof(float)];
        id<MTLBuffer> bCamDeg = [self inputBuffer:cam_deg length:size_t(N_cams) * 6 * sizeof(float)];
        // build_cameras reads one index per camera, including in lightfield mode.
        id<MTLBuffer> bBgIndices = [_device newBufferWithLength:size_t(N_cams) * sizeof(int) options:MTLResourceStorageModeShared];
        std::memset(bBgIndices.contents, 0, bBgIndices.length);
        id<MTLBuffer> bCams = [_device newBufferWithLength:size_t(N_cams) * 80 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bProjVerts = [_device newBufferWithLength:std::max<size_t>(size_t(N_cams) * V * 32, 1) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bTileCounts = [_device newBufferWithLength:size_t(N_cams) * num_tiles * sizeof(int) options:MTLResourceStorageModeShared];
        const size_t tile_list_bytes = (V > 0 && T > 0) ? size_t(N_cams) * num_tiles * 4096 * sizeof(int) : 1;
        id<MTLBuffer> bTileLists = [_device newBufferWithLength:tile_list_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutput = [_device newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> command = [_queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
        [blit fillBuffer:bTileCounts range:NSMakeRange(0, bTileCounts.length) value:0];
        [blit endEncoding];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [self encodeCommon:encoder vPos:bvPos vNrm:bvNrm vCol:bvCol vLink:bvLink tris:bTris poses:bPoses camDeg:bCamDeg
            bgIndices:bBgIndices cams:bCams projVerts:bProjVerts tileCounts:bTileCounts tileLists:bTileLists
            nCams:N_cams V:V T:T L:L W:W H:H fov:fov_deg exposure:exp_scale camsPerWorld:k_cams];

        [encoder setComputePipelineState:_rasterLightfield];
        [self setBuffer:bProbesPos at:0 encoder:encoder];
        [self setBuffer:bProbesRGB at:1 encoder:encoder];
        [self setBuffer:bProbesRad at:2 encoder:encoder];
        [self setBuffer:bCams at:3 encoder:encoder];
        [self setBuffer:bPoses at:4 encoder:encoder];
        [self setBuffer:bTris at:5 encoder:encoder];
        [self setBuffer:bProjVerts at:6 encoder:encoder];
        [self setBuffer:bTileCounts at:7 encoder:encoder];
        [self setBuffer:bTileLists at:8 encoder:encoder];
        [self setBuffer:bOutput at:9 encoder:encoder];
        [self setBuffer:bOutput at:10 encoder:encoder];
        [encoder setBytes:&P length:sizeof(P) atIndex:11];
        [encoder setBytes:&S length:sizeof(S) atIndex:12];
        [encoder setBytes:&N_cams length:sizeof(N_cams) atIndex:13];
        [encoder setBytes:&V length:sizeof(V) atIndex:14];
        [encoder setBytes:&L length:sizeof(L) atIndex:15];
        [encoder setBytes:&W length:sizeof(W) atIndex:16];
        [encoder setBytes:&H length:sizeof(H) atIndex:17];
        [encoder setBytes:&tiles_x length:sizeof(tiles_x) atIndex:18];
        [encoder setBytes:&tiles_y length:sizeof(tiles_y) atIndex:19];
        [encoder setBytes:&shadow_mode length:sizeof(shadow_mode) atIndex:20];
        [encoder setBytes:&mode length:sizeof(mode) atIndex:21];
        id<MTLBuffer> bWorldTable = [self inputBuffer:_worldTableDR length:_worldTableDR ? size_t(n_worlds) * 8 * sizeof(float) : 0];
        [self setBuffer:(_worldTableDR ? bWorldTable : nil) at:22 encoder:encoder];
        [encoder setBytes:&_use3DDR length:sizeof(_use3DDR) atIndex:23];
        [encoder dispatchThreadgroups:MTLSizeMake(num_tiles, N_cams, 1)
                threadsPerThreadgroup:MTLSizeMake(kTileSize, kTileSize, 1)];
        [encoder endEncoding];
        return [self finishCommand:command output:bOutput destination:out_frames bytes:out_bytes];
    }
}

- (int)renderGBuffer:(const float*)v_pos
                vNrm:(const float*)v_nrm
                vCol:(const float*)v_col
               vLink:(const int*)v_link
                tris:(const int*)tris
               bgRGB:(const uint8_t*)bg_rgb
             bgDepth:(const float*)bg_depth_cm
                poses:(const float*)poses
               camDeg:(const float*)cam_deg
            bgIndices:(const int*)bg_indices
                  out:(void*)out_frames
                nCams:(int)N_cams
                    B:(int)B_bg
                    V:(int)V
                    T:(int)T
                    L:(int)L
                    W:(int)W
                    H:(int)H
                 fov:(float)fov_deg
             exposure:(float)exp_scale
                 mode:(int)mode
         camsPerWorld:(int)cams_per_world {
    @autoreleasepool {
        if (!_rasterGBuffer || N_cams <= 0 || B_bg <= 0 || W <= 0 || H <= 0 || !out_frames) {
            _lastError = "Invalid G-buffer render arguments or uninitialized renderer.";
            return 1;
        }
        const int tiles_x = (W + kTileSize - 1) / kTileSize;
        const int tiles_y = (H + kTileSize - 1) / kTileSize;
        const int num_tiles = tiles_x * tiles_y;
        const int k_cams = std::max(1, cams_per_world);
        const int n_worlds = (N_cams + k_cams - 1) / k_cams;
        const size_t out_bytes = mode == 0 ? size_t(N_cams) * H * W * 3 : size_t(N_cams) * H * W * 4 * sizeof(uint16_t);

        id<MTLBuffer> bvPos = [self inputBuffer:v_pos length:size_t(std::max(V, 0)) * 3 * sizeof(float)];
        id<MTLBuffer> bvNrm = [self inputBuffer:v_nrm length:size_t(std::max(V, 0)) * 3 * sizeof(float)];
        id<MTLBuffer> bvCol = [self inputBuffer:v_col length:size_t(std::max(V, 0)) * 4 * sizeof(float)];
        id<MTLBuffer> bvLink = [self inputBuffer:v_link length:size_t(std::max(V, 0)) * sizeof(int)];
        id<MTLBuffer> bTris = [self inputBuffer:tris length:size_t(std::max(T, 0)) * 3 * sizeof(int)];
        id<MTLBuffer> bBgRGB = [self inputBuffer:bg_rgb length:size_t(B_bg) * H * W * 3];
        id<MTLBuffer> bBgDepth = [self inputBuffer:bg_depth_cm length:size_t(B_bg) * H * W * sizeof(float)];
        id<MTLBuffer> bPoses = [self inputBuffer:poses length:size_t(n_worlds) * std::max(L, 1) * 7 * sizeof(float)];
        id<MTLBuffer> bCamDeg = [self inputBuffer:cam_deg length:size_t(N_cams) * 6 * sizeof(float)];
        id<MTLBuffer> bBgIndices = [self inputBuffer:bg_indices length:size_t(N_cams) * sizeof(int)];
        id<MTLBuffer> bCams = [_device newBufferWithLength:size_t(N_cams) * 80 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bProjVerts = [_device newBufferWithLength:std::max<size_t>(size_t(N_cams) * V * 32, 1) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bTileCounts = [_device newBufferWithLength:size_t(N_cams) * num_tiles * sizeof(int) options:MTLResourceStorageModeShared];
        const size_t tile_list_bytes = (V > 0 && T > 0) ? size_t(N_cams) * num_tiles * 4096 * sizeof(int) : 1;
        id<MTLBuffer> bTileLists = [_device newBufferWithLength:tile_list_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutput = [_device newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> command = [_queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
        [blit fillBuffer:bTileCounts range:NSMakeRange(0, bTileCounts.length) value:0];
        [blit endEncoding];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [self encodeCommon:encoder vPos:bvPos vNrm:bvNrm vCol:bvCol vLink:bvLink tris:bTris poses:bPoses camDeg:bCamDeg
            bgIndices:bBgIndices cams:bCams projVerts:bProjVerts tileCounts:bTileCounts tileLists:bTileLists
            nCams:N_cams V:V T:T L:L W:W H:H fov:fov_deg exposure:exp_scale camsPerWorld:k_cams];

        [encoder setComputePipelineState:_rasterGBuffer];
        [self setBuffer:bBgRGB at:0 encoder:encoder];
        [self setBuffer:bBgDepth at:1 encoder:encoder];
        [self setBuffer:bCams at:2 encoder:encoder];
        [self setBuffer:bPoses at:3 encoder:encoder];
        [self setBuffer:bTris at:4 encoder:encoder];
        [self setBuffer:bProjVerts at:5 encoder:encoder];
        [self setBuffer:bTileCounts at:6 encoder:encoder];
        [self setBuffer:bTileLists at:7 encoder:encoder];
        [self setBuffer:bOutput at:8 encoder:encoder];
        [self setBuffer:bOutput at:9 encoder:encoder];
        [encoder setBytes:&N_cams length:sizeof(N_cams) atIndex:10];
        [encoder setBytes:&V length:sizeof(V) atIndex:11];
        [encoder setBytes:&L length:sizeof(L) atIndex:12];
        [encoder setBytes:&W length:sizeof(W) atIndex:13];
        [encoder setBytes:&H length:sizeof(H) atIndex:14];
        [encoder setBytes:&tiles_x length:sizeof(tiles_x) atIndex:15];
        [encoder setBytes:&tiles_y length:sizeof(tiles_y) atIndex:16];
        [encoder setBytes:&mode length:sizeof(mode) atIndex:17];
        id<MTLBuffer> bWorldTable = [self inputBuffer:_worldTableDR length:_worldTableDR ? size_t(n_worlds) * 8 * sizeof(float) : 0];
        [self setBuffer:(_worldTableDR ? bWorldTable : nil) at:18 encoder:encoder];
        [encoder setBytes:&_use3DDR length:sizeof(_use3DDR) atIndex:19];
        [encoder dispatchThreadgroups:MTLSizeMake(num_tiles, N_cams, 1)
                threadsPerThreadgroup:MTLSizeMake(kTileSize, kTileSize, 1)];
        [encoder endEncoding];
        return [self finishCommand:command output:bOutput destination:out_frames bytes:out_bytes];
    }
}

- (int)applySensorDR:(const void*)clean out:(void*)out photo:(const float*)photo depth:(const float*)depth
    baseSeeds:(const uint64_t*)baseSeeds frameIndices:(const uint32_t*)frameIndices nCams:(int)N_cams
    W:(int)W H:(int)H enablePhoto:(int)enablePhoto enableDepth:(int)enableDepth
    camOffset:(int)camOffset fallbackSeed:(uint64_t)fallbackSeed fallbackFrame:(uint32_t)fallbackFrame {
    @autoreleasepool {
        if (!_applySensorDR || !clean || !out || N_cams <= 0 || W <= 0 || H <= 0) return 1;
        const size_t imageBytes = size_t(N_cams) * H * W * 4 * sizeof(uint16_t);
        id<MTLBuffer> bClean = [self inputBuffer:clean length:imageBytes];
        id<MTLBuffer> bObs = [_device newBufferWithLength:imageBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPhoto = [self inputBuffer:photo length:photo ? size_t(N_cams) * 12 * sizeof(float) : 0];
        id<MTLBuffer> bDepth = [self inputBuffer:depth length:depth ? size_t(N_cams) * 8 * sizeof(float) : 0];
        id<MTLBuffer> bSeeds = [self inputBuffer:baseSeeds length:baseSeeds ? size_t(N_cams) * sizeof(uint64_t) : 0];
        id<MTLBuffer> bFrames = [self inputBuffer:frameIndices length:frameIndices ? size_t(N_cams) * sizeof(uint32_t) : 0];
        id<MTLCommandBuffer> command = [_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:_applySensorDR];
        [self setBuffer:bClean at:0 encoder:encoder]; [self setBuffer:bObs at:1 encoder:encoder];
        [self setBuffer:bPhoto at:2 encoder:encoder]; [self setBuffer:bDepth at:3 encoder:encoder];
        [self setBuffer:bSeeds at:4 encoder:encoder]; [self setBuffer:bFrames at:5 encoder:encoder];
        [encoder setBytes:&N_cams length:sizeof(N_cams) atIndex:6];
        [encoder setBytes:&W length:sizeof(W) atIndex:7]; [encoder setBytes:&H length:sizeof(H) atIndex:8];
        [encoder setBytes:&enablePhoto length:sizeof(enablePhoto) atIndex:9];
        [encoder setBytes:&enableDepth length:sizeof(enableDepth) atIndex:10];
        [encoder setBytes:&camOffset length:sizeof(camOffset) atIndex:11];
        [encoder setBytes:&fallbackSeed length:sizeof(fallbackSeed) atIndex:12];
        [encoder setBytes:&fallbackFrame length:sizeof(fallbackFrame) atIndex:13];
        [encoder dispatchThreads:MTLSizeMake(W, H, N_cams) threadsPerThreadgroup:MTLSizeMake(kTileSize, kTileSize, 1)];
        [encoder endEncoding];
        return [self finishCommand:command output:bObs destination:out bytes:imageBytes];
    }
}

- (const char*)lastError { return _lastError.c_str(); }
- (const char*)deviceName { return _deviceName ? _deviceName.UTF8String : "Unknown Metal device"; }
- (double)lastGpuTimeMs { return _lastGpuTimeMs; }
- (uint64_t)recommendedWorkingSetSize {
    if (@available(macOS 10.15, *)) {
        return _device.recommendedMaxWorkingSetSize;
    }
    return 0;
}

@end

UniRasterMetalRenderer uniraster_metal_create(const char* shader_path) {
    @autoreleasepool {
        UniRasterMetalImpl* impl = [[UniRasterMetalImpl alloc] init];
        [impl initialize:shader_path];
        return (__bridge_retained UniRasterMetalRenderer)impl;
    }
}

void uniraster_metal_destroy(UniRasterMetalRenderer renderer) {
    if (!renderer) return;
    @autoreleasepool {
        UniRasterMetalImpl* impl = (__bridge_transfer UniRasterMetalImpl*)renderer;
        (void)impl;
    }
}

const char* uniraster_metal_last_error(UniRasterMetalRenderer renderer) {
    if (!renderer) return "Invalid Metal renderer handle.";
    return [(__bridge UniRasterMetalImpl*)renderer lastError];
}

const char* uniraster_metal_device_name(UniRasterMetalRenderer renderer) {
    if (!renderer) return "No Metal device";
    return [(__bridge UniRasterMetalImpl*)renderer deviceName];
}

double uniraster_metal_last_gpu_time_ms(UniRasterMetalRenderer renderer) {
    if (!renderer) return 0.0;
    return [(__bridge UniRasterMetalImpl*)renderer lastGpuTimeMs];
}

uint64_t uniraster_metal_recommended_working_set(UniRasterMetalRenderer renderer) {
    if (!renderer) return 0;
    return [(__bridge UniRasterMetalImpl*)renderer recommendedWorkingSetSize];
}

int uniraster_metal_kernel_version(void) { return 0x000100; }

int uniraster_metal_render_lightfield_batch(
    UniRasterMetalRenderer renderer, const float* v_pos, const float* v_nrm, const float* v_col,
    const int* v_link, const int* tris, const float* probes_pos_cm, const uint8_t* probes_rgb,
    const float* probes_rad_cm, const float* poses, const float* cam_deg, void* out_frames,
    int P, int S, int N_cams, int V, int T, int L, int W, int H, float fov_deg,
    float exp_scale, int shadow_mode, int mode, int cams_per_world) {
    if (!renderer) return 1;
    return [(__bridge UniRasterMetalImpl*)renderer renderLightfield:v_pos vNrm:v_nrm vCol:v_col vLink:v_link
        tris:tris probesPos:probes_pos_cm probesRGB:probes_rgb probesRad:probes_rad_cm poses:poses camDeg:cam_deg
        out:out_frames P:P S:S nCams:N_cams V:V T:T L:L W:W H:H fov:fov_deg exposure:exp_scale
        shadowMode:shadow_mode mode:mode camsPerWorld:cams_per_world];
}

int uniraster_metal_render_gbuffer_batch(
    UniRasterMetalRenderer renderer, const float* v_pos, const float* v_nrm, const float* v_col,
    const int* v_link, const int* tris, const uint8_t* bg_rgb, const float* bg_depth_cm,
    const float* poses, const float* cam_deg, const int* bg_indices, void* out_frames,
    int N_cams, int B_bg, int V, int T, int L, int W, int H, float fov_deg, float exp_scale,
    int mode, int cams_per_world) {
    if (!renderer) return 1;
    return [(__bridge UniRasterMetalImpl*)renderer renderGBuffer:v_pos vNrm:v_nrm vCol:v_col vLink:v_link
        tris:tris bgRGB:bg_rgb bgDepth:bg_depth_cm poses:poses camDeg:cam_deg bgIndices:bg_indices out:out_frames
        nCams:N_cams B:B_bg V:V T:T L:L W:W H:H fov:fov_deg exposure:exp_scale mode:mode camsPerWorld:cams_per_world];
}


int uniraster_metal_render_lightfield_dr_batch(
    UniRasterMetalRenderer renderer, const float* v_pos, const float* v_nrm, const float* v_col,
    const int* v_link, const int* tris, const float* probes_pos_cm, const uint8_t* probes_rgb,
    const float* probes_rad_cm, const float* poses, const float* cam_deg, const float* cam_intrinsics,
    const float* link_mat, const float* world_light, const float* world_table, void* out_frames,
    int P, int S, int N_cams, int V, int T, int L, int W, int H, float fov_deg,
    float exp_scale, int shadow_mode, int mode, int cams_per_world) {
    if (!renderer) return 1;
    UniRasterMetalImpl* impl = (__bridge UniRasterMetalImpl*)renderer;
    [impl set3DRIntrinsics:cam_intrinsics linkMat:link_mat worldLight:world_light worldTable:world_table enabled:YES];
    int rc = uniraster_metal_render_lightfield_batch(renderer, v_pos, v_nrm, v_col, v_link, tris,
        probes_pos_cm, probes_rgb, probes_rad_cm, poses, cam_deg, out_frames, P, S, N_cams, V, T, L,
        W, H, fov_deg, exp_scale, shadow_mode, mode, cams_per_world);
    [impl set3DRIntrinsics:nullptr linkMat:nullptr worldLight:nullptr worldTable:nullptr enabled:NO];
    return rc;
}

int uniraster_metal_render_gbuffer_dr_batch(
    UniRasterMetalRenderer renderer, const float* v_pos, const float* v_nrm, const float* v_col,
    const int* v_link, const int* tris, const uint8_t* bg_rgb, const float* bg_depth_cm,
    const float* poses, const float* cam_deg, const int* bg_indices, const float* link_mat,
    const float* world_light, const float* world_table, void* out_frames,
    int N_cams, int B_bg, int V, int T, int L, int W, int H, float fov_deg, float exp_scale,
    int mode, int cams_per_world) {
    if (!renderer) return 1;
    UniRasterMetalImpl* impl = (__bridge UniRasterMetalImpl*)renderer;
    [impl set3DRIntrinsics:nullptr linkMat:link_mat worldLight:world_light worldTable:world_table enabled:YES];
    int rc = uniraster_metal_render_gbuffer_batch(renderer, v_pos, v_nrm, v_col, v_link, tris,
        bg_rgb, bg_depth_cm, poses, cam_deg, bg_indices, out_frames, N_cams, B_bg, V, T, L,
        W, H, fov_deg, exp_scale, mode, cams_per_world);
    [impl set3DRIntrinsics:nullptr linkMat:nullptr worldLight:nullptr worldTable:nullptr enabled:NO];
    return rc;
}

int uniraster_metal_apply_sensor_dr_batch(
    UniRasterMetalRenderer renderer, const void* clean, void* out, const float* photo,
    const float* depth, const uint64_t* base_seeds, const uint32_t* frame_indices,
    int N_cams, int W, int H, int enable_photo, int enable_depth, int cam_offset,
    uint64_t fallback_seed, uint32_t fallback_frame) {
    if (!renderer) return 1;
    return [(__bridge UniRasterMetalImpl*)renderer applySensorDR:clean out:out photo:photo depth:depth
        baseSeeds:base_seeds frameIndices:frame_indices nCams:N_cams W:W H:H
        enablePhoto:enable_photo enableDepth:enable_depth camOffset:cam_offset
        fallbackSeed:fallback_seed fallbackFrame:fallback_frame];
}
