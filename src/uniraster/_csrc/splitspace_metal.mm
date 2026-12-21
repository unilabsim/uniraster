// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: LicenseRef-MITNC-1.0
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

// Each renderer owns one high-water-mark allocation per input/scratch role.
// Inputs are refreshed even when their addresses stay unchanged: callers may
// edit meshes, backgrounds, poses, cameras, and DR arrays in place between frames.
enum BufferSlot : NSUInteger {
    VPos, VNrm, VCol, VLink, Tris, BackgroundRGB, BackgroundDepth,
    Poses, CamDeg, BgIndices, Cams, ProjVerts, TileCounts, TileLists,
    DRIntrinsics, DRLinkMat, DRWorldLight, DRWorldTable,
    SensorClean, SensorPhoto, SensorDepth, SensorSeeds, SensorFrames, BufferCount
};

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
    const void* _staticProbesPosSource;
    const void* _staticProbesRGBSource;
    const void* _staticProbesRadSource;
    BOOL _staticProbesPosDirect;
    BOOL _staticProbesRGBDirect;
    BOOL _staticProbesRadDirect;
    int _staticP, _staticS, _staticCapacity;
    id<MTLBuffer> _dynamicBuffers[BufferCount];
    id<MTLBuffer> _dynamicOutputs[3];
    const void* _dynamicOutputSources[3];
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

- (id<MTLBuffer>)staticInputBuffer:(const void*)bytes length:(size_t)length direct:(BOOL*)direct {
    *direct = NO;
    id<MTLBuffer> buffer = nil;
    const size_t page = (size_t)getpagesize();
    if (bytes && ((uintptr_t)bytes % page) == 0) {
        const size_t paddedLength = (length + page - 1) / page * page;
        buffer = [_device newBufferWithBytesNoCopy:(void*)bytes length:paddedLength
            options:MTLResourceStorageModeShared deallocator:nil];
        *direct = buffer != nil;
    }
    return buffer ? buffer : [self inputBuffer:bytes length:length];
}

- (id<MTLBuffer>)persistentBuffer:(BufferSlot)slot bytes:(const void*)bytes length:(size_t)length {
    const size_t capacity = std::max<size_t>(length, 1);
    if (!_dynamicBuffers[slot] || _dynamicBuffers[slot].length < capacity) {
        _dynamicBuffers[slot] = [_device newBufferWithLength:capacity options:MTLResourceStorageModeShared];
    }
    id<MTLBuffer> buffer = _dynamicBuffers[slot];
    if (buffer && bytes && length) {
        std::memcpy(buffer.contents, bytes, length);
    }
    return buffer;
}

- (id<MTLBuffer>)persistentOutput:(void*)destination length:(size_t)length mode:(int)mode {
    const int slot = mode == 0 ? 0 : (mode == 1 ? 1 : 2);
    id<MTLBuffer> buffer = _dynamicOutputs[slot];
    if (!buffer || _dynamicOutputSources[slot] != destination || buffer.length < length) {
        buffer = nil;
        const size_t page = (size_t)getpagesize();
        // Python outputs are page-aligned, page-padded, and outlive this binding.
        // Unaligned C ABI callers retain the allocating copy-back fallback.
        if (((uintptr_t)destination % page) == 0) {
            const size_t paddedLength = (length + page - 1) / page * page;
            buffer = [_device newBufferWithBytesNoCopy:destination length:paddedLength
                options:MTLResourceStorageModeShared deallocator:nil];
        }
        if (!buffer) {
            buffer = [_device newBufferWithLength:length options:MTLResourceStorageModeShared];
        }
        _dynamicOutputs[slot] = buffer;
        _dynamicOutputSources[slot] = destination;
    }
    return buffer;
}

- (BOOL)updateStaticProbesPos:(const float*)probes_pos_cm
                    probesRGB:(const uint8_t*)probes_rgb
                    probesRad:(const float*)probes_rad_cm
                           P:(int)P
                           S:(int)S {
    const size_t pos_bytes = size_t(P) * 3 * sizeof(float);
    const size_t rgb_bytes = size_t(P) * 6 * S * S * 3;
    const size_t rad_bytes = size_t(P) * 6 * S * S * sizeof(float);
    const bool rebind = !_staticProbesPos || !_staticProbesRGB || !_staticProbesRad ||
        _staticProbesPosSource != probes_pos_cm || _staticProbesRGBSource != probes_rgb ||
        _staticProbesRadSource != probes_rad_cm || _staticP != P || _staticS != S;
    if (rebind) {
        _staticProbesPos = [self staticInputBuffer:probes_pos_cm length:pos_bytes direct:&_staticProbesPosDirect];
        _staticProbesRGB = [self staticInputBuffer:probes_rgb length:rgb_bytes direct:&_staticProbesRGBDirect];
        _staticProbesRad = [self staticInputBuffer:probes_rad_cm length:rad_bytes direct:&_staticProbesRadDirect];
        _staticProbesPosSource = probes_pos_cm;
        _staticProbesRGBSource = probes_rgb;
        _staticProbesRadSource = probes_rad_cm;
        _staticP = P;
        _staticS = S;
    }
    if (!_staticProbesPos || !_staticProbesRGB || !_staticProbesRad) {
        _lastError = "Could not allocate Metal light-field probe buffers.";
        return NO;
    }
    // Direct bindings observe in-place edits. Copy fallbacks must be refreshed
    // even at stable addresses so the C ABI has the same mutable-input contract.
    if (!_staticProbesPosDirect) std::memcpy(_staticProbesPos.contents, probes_pos_cm, pos_bytes);
    if (!_staticProbesRGBDirect) std::memcpy(_staticProbesRGB.contents, probes_rgb, rgb_bytes);
    if (!_staticProbesRadDirect) std::memcpy(_staticProbesRad.contents, probes_rad_cm, rad_bytes);
    return YES;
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

- (BOOL)encodeCommon:(id<MTLComputeCommandEncoder>)encoder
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
    const int n_worlds = (N_cams + cams_per_world - 1) / cams_per_world;
    id<MTLBuffer> bIntrinsics = [self persistentBuffer:DRIntrinsics bytes:_camIntrinsicsDR
        length:_use3DDR ? size_t(N_cams) * 3 * sizeof(float) : 0];
    id<MTLBuffer> bLinkMat = [self persistentBuffer:DRLinkMat bytes:_linkMatDR
        length:_linkMatDR ? size_t(n_worlds) * L * 4 * sizeof(float) : 0];
    id<MTLBuffer> bWorldLight = [self persistentBuffer:DRWorldLight bytes:_worldLightDR
        length:_worldLightDR ? size_t(n_worlds) * 4 * sizeof(float) : 0];
    if ((_camIntrinsicsDR && !bIntrinsics) || (_linkMatDR && !bLinkMat) || (_worldLightDR && !bWorldLight)) {
        _lastError = "Could not allocate Metal camera, material, or light DR buffers.";
        return NO;
    }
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
    return YES;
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
        if (![self updateStaticProbesPos:probes_pos_cm probesRGB:probes_rgb probesRad:probes_rad_cm P:P S:S]) {
            return 1;
        }
        if (!_staticCamDeg || !_staticBgIndices || !_staticCams || !_staticProbeSets || _staticCapacity < N_cams) {
            _staticCamDeg = [_device newBufferWithLength:size_t(N_cams) * 6 * sizeof(float) options:MTLResourceStorageModeShared];
            _staticBgIndices = [_device newBufferWithLength:size_t(N_cams) * sizeof(int) options:MTLResourceStorageModeShared];
            _staticCams = [_device newBufferWithLength:size_t(N_cams) * 80 options:MTLResourceStorageModeShared];
            // Three int indices + kcount, three weights + padding, and three aligned float3 positions.
            _staticProbeSets = [_device newBufferWithLength:size_t(N_cams) * 80 options:MTLResourceStorageModeShared];
            _staticCapacity = N_cams;
        }
        id<MTLBuffer> bOutput = [self persistentOutput:out_frames length:out_bytes mode:mode];
        id<MTLBuffer> bIntrinsics = [self persistentBuffer:DRIntrinsics bytes:_camIntrinsicsDR
            length:_use3DDR ? size_t(N_cams) * 3 * sizeof(float) : 0];
        if (!_staticCamDeg || !_staticBgIndices || !_staticCams || !_staticProbeSets || !bOutput ||
            (_camIntrinsicsDR && !bIntrinsics)) {
            _lastError = "Could not allocate Metal static lightfield buffers; reduce the camera batch size.";
            return 1;
        }
        std::memset(_staticBgIndices.contents, 0, size_t(N_cams) * sizeof(int));
        std::memcpy(_staticCamDeg.contents, cam_deg, size_t(N_cams) * 6 * sizeof(float));
        id<MTLBuffer> bProbesPos = _staticProbesPos;
        id<MTLBuffer> bProbesRGB = _staticProbesRGB;
        id<MTLBuffer> bProbesRad = _staticProbesRad;
        id<MTLBuffer> bCamDeg = _staticCamDeg;
        id<MTLBuffer> bBgIndices = _staticBgIndices;
        id<MTLBuffer> bCams = _staticCams;
        id<MTLBuffer> bProbeSets = _staticProbeSets;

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

        id<MTLBuffer> bvPos = [self persistentBuffer:VPos bytes:v_pos length:size_t(std::max(V, 0)) * 3 * sizeof(float)];
        id<MTLBuffer> bvNrm = [self persistentBuffer:VNrm bytes:v_nrm length:size_t(std::max(V, 0)) * 3 * sizeof(float)];
        id<MTLBuffer> bvCol = [self persistentBuffer:VCol bytes:v_col length:size_t(std::max(V, 0)) * 4 * sizeof(float)];
        id<MTLBuffer> bvLink = [self persistentBuffer:VLink bytes:v_link length:size_t(std::max(V, 0)) * sizeof(int)];
        id<MTLBuffer> bTris = [self persistentBuffer:Tris bytes:tris length:size_t(std::max(T, 0)) * 3 * sizeof(int)];
        if (![self updateStaticProbesPos:probes_pos_cm probesRGB:probes_rgb probesRad:probes_rad_cm P:P S:S]) {
            return 1;
        }
        id<MTLBuffer> bProbesPos = _staticProbesPos;
        id<MTLBuffer> bProbesRGB = _staticProbesRGB;
        id<MTLBuffer> bProbesRad = _staticProbesRad;
        id<MTLBuffer> bPoses = [self persistentBuffer:Poses bytes:poses length:size_t(n_worlds) * std::max(L, 1) * 7 * sizeof(float)];
        id<MTLBuffer> bCamDeg = [self persistentBuffer:CamDeg bytes:cam_deg length:size_t(N_cams) * 6 * sizeof(float)];
        // build_cameras reads one index per camera, including in lightfield mode.
        id<MTLBuffer> bBgIndices = [self persistentBuffer:BgIndices bytes:nullptr length:size_t(N_cams) * sizeof(int)];
        id<MTLBuffer> bCams = [self persistentBuffer:Cams bytes:nullptr length:size_t(N_cams) * 80];
        id<MTLBuffer> bProjVerts = [self persistentBuffer:ProjVerts bytes:nullptr length:size_t(N_cams) * std::max(V, 0) * 32];
        const size_t tile_count_bytes = size_t(N_cams) * num_tiles * sizeof(int);
        id<MTLBuffer> bTileCounts = [self persistentBuffer:TileCounts bytes:nullptr length:tile_count_bytes];
        const size_t tile_list_bytes = (V > 0 && T > 0) ? size_t(N_cams) * num_tiles * 4096 * sizeof(int) : 1;
        id<MTLBuffer> bTileLists = [self persistentBuffer:TileLists bytes:nullptr length:tile_list_bytes];
        id<MTLBuffer> bOutput = [self persistentOutput:out_frames length:out_bytes mode:mode];
        id<MTLBuffer> bWorldTable = [self persistentBuffer:DRWorldTable bytes:_worldTableDR
            length:_worldTableDR ? size_t(n_worlds) * 8 * sizeof(float) : 0];
        if (!bvPos || !bvNrm || !bvCol || !bvLink || !bTris || !bProbesPos || !bProbesRGB ||
            !bProbesRad || !bPoses || !bCamDeg || !bBgIndices || !bCams || !bProjVerts ||
            !bTileCounts || !bTileLists || !bOutput || !bWorldTable) {
            _lastError = "Could not allocate Metal lightfield buffers; reduce the camera batch size.";
            return 1;
        }
        std::memset(bBgIndices.contents, 0, size_t(N_cams) * sizeof(int));

        id<MTLCommandBuffer> command = [_queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
        [blit fillBuffer:bTileCounts range:NSMakeRange(0, tile_count_bytes) value:0];
        [blit endEncoding];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (![self encodeCommon:encoder vPos:bvPos vNrm:bvNrm vCol:bvCol vLink:bvLink tris:bTris poses:bPoses camDeg:bCamDeg
            bgIndices:bBgIndices cams:bCams projVerts:bProjVerts tileCounts:bTileCounts tileLists:bTileLists
            nCams:N_cams V:V T:T L:L W:W H:H fov:fov_deg exposure:exp_scale camsPerWorld:k_cams]) {
            [encoder endEncoding];
            return 1;
        }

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

        id<MTLBuffer> bvPos = [self persistentBuffer:VPos bytes:v_pos length:size_t(std::max(V, 0)) * 3 * sizeof(float)];
        id<MTLBuffer> bvNrm = [self persistentBuffer:VNrm bytes:v_nrm length:size_t(std::max(V, 0)) * 3 * sizeof(float)];
        id<MTLBuffer> bvCol = [self persistentBuffer:VCol bytes:v_col length:size_t(std::max(V, 0)) * 4 * sizeof(float)];
        id<MTLBuffer> bvLink = [self persistentBuffer:VLink bytes:v_link length:size_t(std::max(V, 0)) * sizeof(int)];
        id<MTLBuffer> bTris = [self persistentBuffer:Tris bytes:tris length:size_t(std::max(T, 0)) * 3 * sizeof(int)];
        id<MTLBuffer> bBgRGB = [self persistentBuffer:BackgroundRGB bytes:bg_rgb length:size_t(B_bg) * H * W * 3];
        id<MTLBuffer> bBgDepth = [self persistentBuffer:BackgroundDepth bytes:bg_depth_cm length:size_t(B_bg) * H * W * sizeof(float)];
        id<MTLBuffer> bPoses = [self persistentBuffer:Poses bytes:poses length:size_t(n_worlds) * std::max(L, 1) * 7 * sizeof(float)];
        id<MTLBuffer> bCamDeg = [self persistentBuffer:CamDeg bytes:cam_deg length:size_t(N_cams) * 6 * sizeof(float)];
        id<MTLBuffer> bBgIndices = [self persistentBuffer:BgIndices bytes:bg_indices length:size_t(N_cams) * sizeof(int)];
        id<MTLBuffer> bCams = [self persistentBuffer:Cams bytes:nullptr length:size_t(N_cams) * 80];
        id<MTLBuffer> bProjVerts = [self persistentBuffer:ProjVerts bytes:nullptr length:size_t(N_cams) * std::max(V, 0) * 32];
        const size_t tile_count_bytes = size_t(N_cams) * num_tiles * sizeof(int);
        id<MTLBuffer> bTileCounts = [self persistentBuffer:TileCounts bytes:nullptr length:tile_count_bytes];
        const size_t tile_list_bytes = (V > 0 && T > 0) ? size_t(N_cams) * num_tiles * 4096 * sizeof(int) : 1;
        id<MTLBuffer> bTileLists = [self persistentBuffer:TileLists bytes:nullptr length:tile_list_bytes];
        id<MTLBuffer> bOutput = [self persistentOutput:out_frames length:out_bytes mode:mode];
        id<MTLBuffer> bWorldTable = [self persistentBuffer:DRWorldTable bytes:_worldTableDR
            length:_worldTableDR ? size_t(n_worlds) * 8 * sizeof(float) : 0];
        if (!bvPos || !bvNrm || !bvCol || !bvLink || !bTris || !bBgRGB || !bBgDepth ||
            !bPoses || !bCamDeg || !bBgIndices || !bCams || !bProjVerts || !bTileCounts || !bTileLists ||
            !bOutput || !bWorldTable) {
            _lastError = "Could not allocate Metal G-buffer buffers; reduce the camera batch size.";
            return 1;
        }

        id<MTLCommandBuffer> command = [_queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
        [blit fillBuffer:bTileCounts range:NSMakeRange(0, tile_count_bytes) value:0];
        [blit endEncoding];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (![self encodeCommon:encoder vPos:bvPos vNrm:bvNrm vCol:bvCol vLink:bvLink tris:bTris poses:bPoses camDeg:bCamDeg
            bgIndices:bBgIndices cams:bCams projVerts:bProjVerts tileCounts:bTileCounts tileLists:bTileLists
            nCams:N_cams V:V T:T L:L W:W H:H fov:fov_deg exposure:exp_scale camsPerWorld:k_cams]) {
            [encoder endEncoding];
            return 1;
        }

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
        id<MTLBuffer> bClean = [self persistentBuffer:SensorClean bytes:clean length:imageBytes];
        id<MTLBuffer> bObs = [self persistentOutput:out length:imageBytes mode:2];
        id<MTLBuffer> bPhoto = [self persistentBuffer:SensorPhoto bytes:photo
            length:photo ? size_t(N_cams) * 12 * sizeof(float) : 0];
        id<MTLBuffer> bDepth = [self persistentBuffer:SensorDepth bytes:depth
            length:depth ? size_t(N_cams) * 8 * sizeof(float) : 0];
        id<MTLBuffer> bSeeds = [self persistentBuffer:SensorSeeds bytes:baseSeeds
            length:baseSeeds ? size_t(N_cams) * sizeof(uint64_t) : 0];
        id<MTLBuffer> bFrames = [self persistentBuffer:SensorFrames bytes:frameIndices
            length:frameIndices ? size_t(N_cams) * sizeof(uint32_t) : 0];
        if (!bClean || !bObs || !bPhoto || !bDepth || !bSeeds || !bFrames) {
            _lastError = "Could not allocate Metal sensor post-DR buffers; reduce the camera batch size.";
            return 1;
        }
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
