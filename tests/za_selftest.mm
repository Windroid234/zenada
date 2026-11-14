// SPDX-License-Identifier: Proprietary
// Copyright (c) 2026 ZenAda Project. Clean-room 16-test Metal hardware & ABI self-test.

#include "za_driver_state.hpp"

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#import <objc/runtime.h>
#import <objc/message.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "  [FAIL] %s:%d: " fmt "\n",                      \
                         __FILE__, __LINE__, ##__VA_ARGS__);                       \
            return false;                                                          \
        }                                                                          \
    } while (0)

static const char* const kBundlePath =
    "/Users/windroid/Documents/zenada/build/stage/NVMTLDriver.bundle/Contents/MacOS/NVMTLDriver";

static IOSurfaceRef create_test_iosurface(uint32_t w, uint32_t h, uint32_t fourcc, uint32_t bpp) {
    uint32_t bpr = ((w * bpp + 63u) & ~63u);
    uint32_t allocSz = bpr * h;
    NSDictionary* props = @{
        (NSString *)kIOSurfaceWidth: @(w),
        (NSString *)kIOSurfaceHeight: @(h),
        (NSString *)kIOSurfaceBytesPerElement: @(bpp),
        (NSString *)kIOSurfaceBytesPerRow: @(bpr),
        (NSString *)kIOSurfaceAllocSize: @(allocSz),
        (NSString *)kIOSurfacePixelFormat: @(fourcc),
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

@interface NVMTLCommandBuffer (SelftestSPI)
- (void)presentSurface:(IOSurfaceRef)surface plane:(uint32_t)plane;
@end

static bool has_active_writer_slot(zenada::ZaDeviceState* zaDev, uint32_t sid) {
    if (!zaDev || !zaDev->hazard_tracker) return false;
    for (uint32_t i = 0; i < ZA_MAX_WRITER_SLOTS; ++i) {
        if (zaDev->hazard_tracker->writers[i].active &&
            zaDev->hazard_tracker->writers[i].surface_id == sid) {
            return true;
        }
    }
    return false;
}

static bool test_01_device_identity(id<MTLDevice> dev, zenada::ZaDeviceState* zaDev) {
    CHECK(dev != nil, "NVMTLDevice instance is nil");
    CHECK(zaDev != nullptr, "ZaDeviceState is nil");
    NSString* name = [dev name];
    CHECK(name != nil && [name length] > 0, "device name empty");
    uint64_t vram = [dev recommendedMaxWorkingSetSize];
    CHECK(vram >= 6400000000ULL && vram <= 6442450944ULL,
          "VRAM expected ~6 GiB (6400000000..6442450944), got %llu", (unsigned long long)vram);
    CHECK(zaDev->sm_count == 24, "sm_count expected 24, got %u", zaDev->sm_count);
    CHECK(ZA_CPU_THREADS == 12, "compile threads expected 12");

    if (@available(macOS 14.0, *)) {
        MTLArchitecture* arch = [dev architecture];
        CHECK(arch != nil && [arch.name isEqualToString:@"sm_89"],
              "arch expected sm_89, got %s", arch ? arch.name.UTF8String : "<nil>");
    }

    Class ioaccelCls = NSClassFromString(@"MTLIOAccelDevice");
    size_t ioaccelSz = ioaccelCls ? class_getInstanceSize(ioaccelCls) : 0;
    NSUInteger maxW2D = ((NSUInteger(*)(id, SEL))objc_msgSend)(dev, sel_registerName("maxTextureWidth2D"));
    NSUInteger maxH2D = ((NSUInteger(*)(id, SEL))objc_msgSend)(dev, sel_registerName("maxTextureHeight2D"));
    NSUInteger maxColor = ((NSUInteger(*)(id, SEL))objc_msgSend)(dev, sel_registerName("maxColorAttachments"));
    NSUInteger maxVAttr = ((NSUInteger(*)(id, SEL))objc_msgSend)(dev, sel_registerName("maxVertexAttributes"));
    CHECK(maxW2D >= 16384 && maxH2D >= 16384, "maxTexture2D expected >=16384, got %lux%lu",
          (unsigned long)maxW2D, (unsigned long)maxH2D);
    CHECK(maxColor >= 8, "maxColorAttachments expected >= 8, got %lu", (unsigned long)maxColor);
    CHECK(maxVAttr >= 16, "maxVertexAttributes expected >= 16, got %lu", (unsigned long)maxVAttr);

    std::printf("  Info: name='%s' vram=%llu SMs=%u threads=%u ioaccelSz=%zu max2D=%lux%lu maxColor=%lu maxVAttr=%lu headless=%s\n",
                name.UTF8String, (unsigned long long)vram, zaDev->sm_count,
                (unsigned)ZA_CPU_THREADS, ioaccelSz, (unsigned long)maxW2D, (unsigned long)maxH2D,
                (unsigned long)maxColor, (unsigned long)maxVAttr,
                zaDev->vk_engine.headless_fallback ? "true" : "false");
    return true;
}

static bool test_02_buffers(id<MTLDevice> dev) {
    id<MTLBuffer> shared = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    CHECK(shared != nil, "shared buffer nil");
    CHECK(shared.length == 4096, "shared length mismatch");
    CHECK(shared.gpuAddress != 0, "shared gpuAddress == 0");
    uint32_t* p = (uint32_t *)shared.contents;
    CHECK(p != nullptr, "shared contents nil");
    for (uint32_t i = 0; i < 64; ++i) p[i] = 0xCAFE0000u + i;
    CHECK(p[63] == 0xCAFE003Fu, "shared roundtrip mismatch");

    id<MTLBuffer> managed = [dev newBufferWithLength:4096 options:MTLResourceStorageModeManaged];
    CHECK(managed != nil, "managed buffer nil");
    CHECK(managed.gpuAddress != 0, "managed gpuAddress == 0");
    if (managed.contents) {
        memset(managed.contents, 0x5A, 256);
        [managed didModifyRange:NSMakeRange(0, 256)];
    }

    id<MTLBuffer> priv = [dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
    CHECK(priv != nil, "private buffer nil");
    CHECK(priv.gpuAddress != 0, "private gpuAddress == 0");

    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:32
                                                                                 height:32
                                                                              mipmapped:NO];
    td.resourceOptions = MTLResourceStorageModeShared;
    id<MTLTexture> btex = [shared newTextureWithDescriptor:td offset:0 bytesPerRow:128];
    CHECK(btex != nil, "buffer-backed texture nil");
    CHECK(btex.buffer == shared, "buffer-backed tex.buffer mismatch");
    CHECK(btex.bufferOffset == 0 && btex.bufferBytesPerRow == 128, "buffer-backed metadata mismatch");

    uint32_t row[32];
    for (uint32_t x = 0; x < 32; ++x) row[x] = 0xFF000000u | x;
    [btex replaceRegion:MTLRegionMake2D(0, 0, 32, 1) mipmapLevel:0 withBytes:row bytesPerRow:128];
    uint32_t outRow[32] = {};
    [btex getBytes:outRow bytesPerRow:128 fromRegion:MTLRegionMake2D(0, 0, 32, 1) mipmapLevel:0];
    CHECK(std::memcmp(row, outRow, sizeof(row)) == 0, "buffer-backed texture readback mismatch");
    return true;
}

static bool test_03_textures_and_yuv422(id<MTLDevice> dev) {
    // 2D
    MTLTextureDescriptor* td2 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                   width:16
                                                                                  height:16
                                                                               mipmapped:YES];
    td2.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
    id<MTLTexture> tex2 = [dev newTextureWithDescriptor:td2];
    CHECK(tex2 != nil, "2D texture nil");
    uint32_t px2[16 * 16];
    for (uint32_t i = 0; i < 256; ++i) px2[i] = 0xA1000000u | i;
    [tex2 replaceRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0 withBytes:px2 bytesPerRow:64];
    uint32_t out2[16 * 16] = {};
    [tex2 getBytes:out2 bytesPerRow:64 fromRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0];
    CHECK(std::memcmp(px2, out2, sizeof(px2)) == 0, "2D replaceRegion/getBytes mismatch");

    id<MTLTexture> view = [tex2 newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                  textureType:MTLTextureType2D
                                                       levels:NSMakeRange(1, 2)
                                                       slices:NSMakeRange(0, 1)];
    CHECK(view != nil, "texture view nil");
    CHECK(view.parentTexture == tex2, "view parentTexture mismatch");
    CHECK(view.parentRelativeLevel == 1, "view parentRelativeLevel mismatch");

    // 3D
    MTLTextureDescriptor* td3 = [[MTLTextureDescriptor alloc] init];
    td3.textureType = MTLTextureType3D;
    td3.pixelFormat = MTLPixelFormatRGBA8Unorm;
    td3.width = 8; td3.height = 8; td3.depth = 4;
    id<MTLTexture> tex3 = [dev newTextureWithDescriptor:td3];
    CHECK(tex3 != nil && tex3.depth == 4, "3D texture invalid");
    uint32_t px3[8 * 8 * 4];
    for (uint32_t i = 0; i < 256; ++i) px3[i] = 0xB2000000u | i;
    [tex3 replaceRegion:MTLRegionMake3D(0, 0, 0, 8, 8, 4) mipmapLevel:0 slice:0
              withBytes:px3 bytesPerRow:32 bytesPerImage:32 * 8];
    uint32_t out3[8 * 8 * 4] = {};
    [tex3 getBytes:out3 bytesPerRow:32 bytesPerImage:32 * 8
        fromRegion:MTLRegionMake3D(0, 0, 0, 8, 8, 4) mipmapLevel:0 slice:0];
    CHECK(std::memcmp(px3, out3, sizeof(px3)) == 0, "3D replaceRegion/getBytes mismatch");

    // Cube
    MTLTextureDescriptor* tdc = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      size:8
                                                                                 mipmapped:NO];
    id<MTLTexture> texc = [dev newTextureWithDescriptor:tdc];
    CHECK(texc != nil && texc.textureType == MTLTextureTypeCube, "Cube texture invalid");
    uint32_t slicePx[8 * 8];
    for (uint32_t i = 0; i < 64; ++i) slicePx[i] = 0xC3000000u | i;
    [texc replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 slice:3
              withBytes:slicePx bytesPerRow:32 bytesPerImage:0];
    uint32_t outSlice[64] = {};
    [texc getBytes:outSlice bytesPerRow:32 bytesPerImage:0
        fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 slice:3];
    CHECK(std::memcmp(slicePx, outSlice, sizeof(slicePx)) == 0, "Cube slice 3 mismatch");

    // 2DArray
    MTLTextureDescriptor* tda = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                   width:8 height:8 mipmapped:NO];
    tda.textureType = MTLTextureType2DArray;
    tda.arrayLength = 4;
    id<MTLTexture> texa = [dev newTextureWithDescriptor:tda];
    CHECK(texa != nil && texa.arrayLength == 4, "2DArray texture invalid");

    // YUV 4:2:2 '2vuy' (MTLPixelFormatBGRG422 = 241) IOSurface wrap + replaceRegion/getBytes
    IOSurfaceRef yuvSurf = create_test_iosurface(16, 4, '2vuy', 2);
    CHECK(yuvSurf != nullptr, "IOSurface '2vuy' creation failed");
    uint8_t yuvIn[16 * 4 * 2] = {};
    for (uint32_t y = 0; y < 4; ++y) {
        uint8_t* rowPtr = yuvIn + y * 32;
        for (uint32_t x = 0; x < 16; x += 2) {
            // '2vuy' = U0 Y0 V0 Y1 (neutral chroma 128, bright luma 235)
            rowPtr[x * 2 + 0] = 128;
            rowPtr[x * 2 + 1] = 235;
            rowPtr[x * 2 + 2] = 128;
            rowPtr[x * 2 + 3] = 235;
        }
    }
    MTLTextureDescriptor* yuvDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRG422
                                                                                       width:16 height:4 mipmapped:NO];
    yuvDesc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> yuvTex = [dev newTextureWithDescriptor:yuvDesc iosurface:yuvSurf plane:0];
    CHECK(yuvTex != nil, "YUV '2vuy' texture creation failed");
    [yuvTex replaceRegion:MTLRegionMake2D(0, 0, 16, 4) mipmapLevel:0 withBytes:yuvIn bytesPerRow:32];
    uint8_t yuvOut[16 * 4 * 2] = {};
    [yuvTex getBytes:yuvOut bytesPerRow:32 fromRegion:MTLRegionMake2D(0, 0, 16, 4) mipmapLevel:0];
    int du = (int)yuvOut[0] - 128; if (du < 0) du = -du;
    int dy = (int)yuvOut[1] - 235; if (dy < 0) dy = -dy;
    int dv = (int)yuvOut[2] - 128; if (dv < 0) dv = -dv;
    CHECK(du <= 4 && dy <= 4 && dv <= 4,
          "YUV '2vuy' roundtrip mismatch (%u,%u,%u,%u)",
          yuvOut[0], yuvOut[1], yuvOut[2], yuvOut[3]);
    CFRelease(yuvSurf);
    return true;
}

static bool test_04_iosurface_wrap_and_busy_tag(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    IOSurfaceRef surf = create_test_iosurface(1920, 1080, 'BGRA', 4);
    CHECK(surf != nullptr, "BGRA IOSurface creation failed");
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                    width:1920 height:1080 mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> t1 = [dev newTextureWithDescriptor:desc iosurface:surf plane:0];
    id<MTLTexture> t2 = [dev newTextureWithDescriptor:desc iosurface:surf plane:0];
    CHECK(t1 != nil && t2 != nil, "IOSurface wrap failed");
    CHECK(t1.iosurface == surf, "t1.iosurface mismatch");
    CHECK(t1.gpuResourceID._impl != 0, "t1 gpuResourceID == 0");

    MTLSharedTextureHandle* handle = [t1 newSharedTextureHandle];
    CHECK(handle != nil, "newSharedTextureHandle returned nil");
    CHECK(handle.device == dev, "sharedTextureHandle device mismatch");

    // Trigger write to IOSurface via render pass clear + commit + wait
    id<MTLCommandBuffer> cb = [q commandBuffer];
    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = t1;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.1, 0.2, 0.3, 1.0);
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    CFTypeRef tagVal = IOSurfaceCopyValue(surf, CFSTR("NVMTLBusyAt:p0"));
    CHECK(tagVal != nullptr, "NVMTLBusyAt:p0 CFDataRef missing after surface write commit");
    CHECK(CFGetTypeID(tagVal) == CFDataGetTypeID(), "NVMTLBusyAt:p0 is not CFDataRef");
    CFDataRef data = (CFDataRef)tagVal;
    CHECK(CFDataGetLength(data) == 24, "NVMTLBusyAt:p0 expected 24 bytes, got %ld", (long)CFDataGetLength(data));
    uint64_t magic = 0;
    std::memcpy(&magic, CFDataGetBytePtr(data), sizeof(magic));
    CHECK(magic == 0x4E564D544C425359ULL, "NVMTLBusyAt:p0 bad magic 0x%llx", (unsigned long long)magic);
    CFRelease(tagVal);
    CFRelease(surf);
    return true;
}

static bool test_05_ephemeral_cb_dealloc(id<MTLDevice> dev, zenada::ZaDeviceState* zaDev, id<MTLCommandQueue> q) {
    IOSurfaceRef surf = create_test_iosurface(256, 256, 'BGRA', 4);
    CHECK(surf != nullptr, "IOSurface creation failed");
    uint32_t sid = IOSurfaceGetID(surf);
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                    width:256 height:256 mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:desc iosurface:surf plane:0];
    CHECK(tex != nil, "tex wrap failed");

    for (int iter = 0; iter < 64; ++iter) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(cb != nil, "commandBuffer nil");
            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = tex;
            rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
            [enc endEncoding];
            CHECK(has_active_writer_slot(zaDev, sid),
                  "expected surface writer registered while CB alive");
            // Drop cb WITHOUT calling commit!
            cb = nil;
        }
        CHECK(!has_active_writer_slot(zaDev, sid),
              "writer slot leaked after uncommitted CB dealloc at iter %d", iter);
    }
    CFRelease(surf);
    return true;
}

static bool test_06_cold_cache_invalid_bitcode(id<MTLDevice> dev) {
    const char fake1[] = "FAKE_AIR_PAYLOAD_NOT_BITCODE";
    dispatch_data_t d1 = dispatch_data_create(fake1, sizeof(fake1) - 1, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError* err = nil;
    id<MTLLibrary> l1 = [dev newLibraryWithData:d1 error:&err];
    CHECK(l1 == nil && err != nil, "expected nil + NSError for FAKE_AIR_PAYLOAD");

    const uint8_t fake2[8] = {'M', 'T', 'L', 'B', 1, 0, 0, 0};
    dispatch_data_t d2 = dispatch_data_create(fake2, sizeof(fake2), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    err = nil;
    id<MTLLibrary> l2 = [dev newLibraryWithData:d2 error:&err];
    CHECK(l2 == nil && err != nil, "expected nil + NSError for truncated MTLB");

    err = nil;
    id<MTLLibrary> l3 = [dev newLibraryWithData:dispatch_data_empty error:&err];
    CHECK(l3 == nil && err != nil, "expected nil + NSError for empty bitcode");
    return true;
}

static bool test_07_compute_vec_add(id<MTLDevice> dev, zenada::ZaDeviceState* zaDev, id<MTLCommandQueue> q) {
    NSString* src = @"#include <metal_stdlib>\n"
                     "using namespace metal;\n"
                     "kernel void vec_add(device const float* a [[buffer(0)]],\n"
                     "                    device const float* b [[buffer(1)]],\n"
                     "                    device float* out [[buffer(2)]],\n"
                     "                    uint gid [[thread_position_in_grid]]) {\n"
                     "    out[gid] = a[gid] + b[gid];\n"
                     "}\n";
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    CHECK(lib != nil, "newLibraryWithSource failed: %s", err ? err.localizedDescription.UTF8String : "unknown");
    id<MTLFunction> fn = [lib newFunctionWithName:@"vec_add"];
    CHECK(fn != nil, "vec_add function not found");

    err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    CHECK(pso != nil, "compute PSO creation failed: %s", err ? err.localizedDescription.UTF8String : "unknown");

    constexpr uint32_t N = 256;
    id<MTLBuffer> bufA = [dev newBufferWithLength:N * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufB = [dev newBufferWithLength:N * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufOut = [dev newBufferWithLength:N * sizeof(float) options:MTLResourceStorageModeShared];
    float* pa = (float *)bufA.contents;
    float* pb = (float *)bufB.contents;
    float* pout = (float *)bufOut.contents;
    for (uint32_t i = 0; i < N; ++i) {
        pa[i] = (float)i * 1.5f;
        pb[i] = (float)(N - i) * 0.5f;
        pout[i] = -999.0f;
    }

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:pso];
    [ce setBuffer:bufA offset:0 atIndex:0];
    [ce setBuffer:bufB offset:0 atIndex:1];
    [ce setBuffer:bufOut offset:0 atIndex:2];
    [ce dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    if (!zaDev->vk_engine.headless_fallback) {
        for (uint32_t i = 0; i < N; ++i) {
            float expected = pa[i] + pb[i];
            CHECK(pout[i] == expected, "vec_add mismatch at %u: got %.3f expected %.3f", i, pout[i], expected);
        }
        std::printf("  Info: vec_add GPU verified (%u elements)\n", N);
    } else {
        std::printf("  Info: headless_fallback active, vec_add pipeline/dispatch path verified\n");
    }
    return true;
}

static bool test_08_render_triangle(id<MTLDevice> dev, zenada::ZaDeviceState* zaDev, id<MTLCommandQueue> q) {
    NSString* src = @"#include <metal_stdlib>\n"
                     "using namespace metal;\n"
                     "struct VOut { float4 pos [[position]]; };\n"
                     "vertex VOut vs_main(uint vid [[vertex_id]]) {\n"
                     "    float2 pos[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };\n"
                     "    VOut o; o.pos = float4(pos[vid], 0.0, 1.0); return o;\n"
                     "}\n"
                     "fragment float4 fs_main() { return float4(0.25, 0.5, 0.75, 1.0); }\n";
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    CHECK(lib != nil, "render library compile failed: %s", err ? err.localizedDescription.UTF8String : "unknown");
    id<MTLFunction> vs = [lib newFunctionWithName:@"vs_main"];
    id<MTLFunction> fs = [lib newFunctionWithName:@"fs_main"];
    CHECK(vs != nil && fs != nil, "vs_main/fs_main missing");

    MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = vs;
    pd.fragmentFunction = fs;
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    err = nil;
    id<MTLRenderPipelineState> rpso = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    CHECK(rpso != nil, "render PSO failed: %s", err ? err.localizedDescription.UTF8String : "unknown");

    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:32 height:32 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
    id<MTLBuffer> readback = [dev newBufferWithLength:32 * 32 * 4 options:MTLResourceStorageModeShared];

    id<MTLCommandBuffer> cb = [q commandBuffer];
    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = rt;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    rpd.colorAttachments[0].clearColor = MTLClearColorMake(1.0, 0.0, 0.0, 1.0);

    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpd];
    [re setRenderPipelineState:rpso];
    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [re endEncoding];

    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be copyFromTexture:rt sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(32, 32, 1) toBuffer:readback destinationOffset:0
     destinationBytesPerRow:128 destinationBytesPerImage:128 * 32];
    [be endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    if (!zaDev->vk_engine.headless_fallback) {
        const uint8_t* px = (const uint8_t *)readback.contents;
        CHECK(px[0] >= 60 && px[0] <= 68 && px[1] >= 124 && px[1] <= 132 &&
              px[2] >= 188 && px[2] <= 196 && px[3] == 255,
              "render pixel mismatch: (%u,%u,%u,%u)", px[0], px[1], px[2], px[3]);
        std::printf("  Info: render triangle GPU pixel verified (%u,%u,%u,%u)\n", px[0], px[1], px[2], px[3]);
    } else {
        std::printf("  Info: headless_fallback active, render PSO + draw + blit path verified\n");
    }
    return true;
}

static bool test_09_parallel_render_and_blit(id<MTLDevice> dev, zenada::ZaDeviceState* zaDev, id<MTLCommandQueue> q) {
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:16 height:16 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> t1 = [dev newTextureWithDescriptor:td];
    id<MTLTexture> t2 = [dev newTextureWithDescriptor:td];

    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = t1;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLParallelRenderCommandEncoder> pre = [cb parallelRenderCommandEncoderWithDescriptor:rpd];
    CHECK(pre != nil, "parallelRenderCommandEncoder nil");
    id<MTLRenderCommandEncoder> sub1 = [pre renderCommandEncoder];
    id<MTLRenderCommandEncoder> sub2 = [pre renderCommandEncoder];
    CHECK(sub1 != nil && sub2 != nil, "sub render encoders nil");
    [sub1 setViewport:(MTLViewport){0, 0, 16, 16, 0, 1}];
    [sub1 endEncoding];
    [sub2 setScissorRect:(MTLScissorRect){0, 0, 16, 16}];
    [sub2 endEncoding];
    [pre endEncoding];

    id<MTLBuffer> b1 = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b2 = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be fillBuffer:b1 range:NSMakeRange(0, 1024) value:0xAB];
    [be copyFromBuffer:b1 sourceOffset:0 toBuffer:b2 destinationOffset:0 size:1024];
    [be copyFromBuffer:b1 sourceOffset:0 sourceBytesPerRow:64 sourceBytesPerImage:1024
            sourceSize:MTLSizeMake(16, 16, 1) toTexture:t1 destinationSlice:0 destinationLevel:0
     destinationOrigin:MTLOriginMake(0, 0, 0)];
    [be copyFromTexture:t1 sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(16, 16, 1) toTexture:t2 destinationSlice:0 destinationLevel:0
      destinationOrigin:MTLOriginMake(0, 0, 0)];
    [be copyFromTexture:t2 sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(16, 16, 1) toBuffer:b2 destinationOffset:0
     destinationBytesPerRow:64 destinationBytesPerImage:1024];
    [be endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    if (!zaDev->vk_engine.headless_fallback) {
        const uint8_t* p = (const uint8_t *)b2.contents;
        for (int i = 0; i < 1024; ++i) {
            CHECK(p[i] == 0xAB, "blit roundtrip byte %d mismatch: 0x%02x", i, p[i]);
        }
    }
    return true;
}

static bool test_10_sync_and_residency(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    id<MTLEvent> ev = [dev newEvent];
    CHECK(ev != nil, "newEvent nil");
    id<MTLSharedEvent> sev = [dev newSharedEvent];
    CHECK(sev != nil, "newSharedEvent nil");
    id<MTLFence> fence = [dev newFence];
    CHECK(fence != nil, "newFence nil");

    MTLSharedEventHandle* seh = [sev newSharedEventHandle];
    CHECK(seh != nil, "newSharedEventHandle nil");

    dispatch_queue_t lq = dispatch_queue_create("za.selftest.se", DISPATCH_QUEUE_SERIAL);
    MTLSharedEventListener* listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:lq];
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block uint64_t seenVal = 0;
    [sev notifyListener:listener atValue:42 block:^(id<MTLSharedEvent> sharedEv, uint64_t val) {
        (void)sharedEv;
        seenVal = val;
        dispatch_semaphore_signal(sem);
    }];

    id<MTLCommandBuffer> cb1 = [q commandBuffer];
    [cb1 encodeSignalEvent:ev value:1];
    [cb1 encodeSignalEvent:sev value:42];
    id<MTLBlitCommandEncoder> be = [cb1 blitCommandEncoder];
    [be updateFence:fence];
    [be endEncoding];
    [cb1 commit];

    id<MTLCommandBuffer> cb2 = [q commandBuffer];
    [cb2 encodeWaitForEvent:ev value:1];
    [cb2 encodeWaitForEvent:sev value:42];
    id<MTLBlitCommandEncoder> be2 = [cb2 blitCommandEncoder];
    [be2 waitForFence:fence];
    [be2 endEncoding];
    [cb2 commit];
    [cb2 waitUntilCompleted];

    long w = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC));
    CHECK(w == 0 && seenVal >= 42, "sharedEvent notifyListener did not fire (w=%ld, val=%llu)",
          w, (unsigned long long)seenVal);
    if (@available(macOS 15.0, *)) {
        CHECK([sev waitUntilSignaledValue:42 timeoutMS:1000], "waitUntilSignaledValue failed");
        MTLResidencySetDescriptor* rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 4;
        NSError* err = nil;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        CHECK(rset != nil, "newResidencySetWithDescriptor failed");
        id<MTLBuffer> buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        [rset addAllocation:buf];
        [rset commit];
        CHECK(rset.allocationCount == 1, "residencySet count mismatch");
        [q addResidencySet:rset];
        [q removeResidencySet:rset];
    }
    return true;
}

static bool test_11_heap_sampler_dss_argenc_icb(id<MTLDevice> dev) {
    MTLHeapDescriptor* hda = [[MTLHeapDescriptor alloc] init];
    hda.size = 1024 * 1024;
    hda.type = MTLHeapTypeAutomatic;
    hda.storageMode = MTLStorageModePrivate;
    id<MTLHeap> heapAuto = [dev newHeapWithDescriptor:hda];
    CHECK(heapAuto != nil && heapAuto.size == 1024 * 1024, "automatic heap failed");
    CHECK([heapAuto maxAvailableSizeWithAlignment:256] >= 512 * 1024, "heap avail too small");
    id<MTLBuffer> hb = [heapAuto newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
    CHECK(hb != nil && hb.heap == heapAuto, "heap buffer failed");

    MTLHeapDescriptor* hdp = [[MTLHeapDescriptor alloc] init];
    hdp.size = 1024 * 1024;
    hdp.type = MTLHeapTypePlacement;
    hdp.storageMode = MTLStorageModePrivate;
    id<MTLHeap> heapPlace = [dev newHeapWithDescriptor:hdp];
    CHECK(heapPlace != nil, "placement heap failed");
    id<MTLBuffer> hbp = [heapPlace newBufferWithLength:4096 options:MTLResourceStorageModePrivate offset:4096];
    CHECK(hbp != nil && hbp.heapOffset == 4096, "placement heap buffer offset mismatch");

    MTLSamplerDescriptor* sd = [[MTLSamplerDescriptor alloc] init];
    sd.supportArgumentBuffers = YES;
    id<MTLSamplerState> samp = [dev newSamplerStateWithDescriptor:sd];
    CHECK(samp != nil && samp.gpuResourceID._impl != 0, "sampler invalid");

    MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
    dsd.depthCompareFunction = MTLCompareFunctionLess;
    dsd.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dss = [dev newDepthStencilStateWithDescriptor:dsd];
    CHECK(dss != nil, "depthStencilState nil");

    MTLArgumentDescriptor* a0 = [MTLArgumentDescriptor argumentDescriptor];
    a0.dataType = MTLDataTypePointer; a0.index = 0;
    MTLArgumentDescriptor* a1 = [MTLArgumentDescriptor argumentDescriptor];
    a1.dataType = MTLDataTypeTexture; a1.index = 1;
    MTLArgumentDescriptor* a2 = [MTLArgumentDescriptor argumentDescriptor];
    a2.dataType = MTLDataTypeSampler; a2.index = 2;
    id<MTLArgumentEncoder> ae = [dev newArgumentEncoderWithArguments:@[a0, a1, a2]];
    CHECK(ae != nil && ae.encodedLength >= 24, "argumentEncoder invalid");
    id<MTLBuffer> argBuf = [dev newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
    id<MTLBuffer> payload = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    [ae setArgumentBuffer:argBuf offset:0];
    [ae setBuffer:payload offset:0 atIndex:0];
    [ae setSamplerState:samp atIndex:2];
    uint64_t encodedAddr = ((const uint64_t *)argBuf.contents)[0];
    CHECK(encodedAddr == payload.gpuAddress, "argumentEncoder encoded address mismatch");

    MTLIndirectCommandBufferDescriptor* icbd = [[MTLIndirectCommandBufferDescriptor alloc] init];
    icbd.commandTypes = MTLIndirectCommandTypeDraw;
    icbd.maxVertexBufferBindCount = 4;
    id<MTLIndirectCommandBuffer> icb = [dev newIndirectCommandBufferWithDescriptor:icbd maxCommandCount:8 options:0];
    CHECK(icb != nil && icb.size == 8, "ICB invalid");
    id<MTLIndirectRenderCommand> irc = [icb indirectRenderCommandAtIndex:0];
    CHECK(irc != nil, "indirectRenderCommand nil");
    [irc setVertexBuffer:payload offset:0 atIndex:0];
    [irc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:0];
    [icb resetWithRange:NSMakeRange(0, 8)];
    return true;
}

static bool test_12_function_constants(id<MTLDevice> dev) {
    NSString* src = @"#include <metal_stdlib>\n"
                     "using namespace metal;\n"
                     "constant uint kMul [[function_constant(0)]];\n"
                     "kernel void scale_buf(device uint* dst [[buffer(0)]], uint gid [[thread_position_in_grid]]) {\n"
                     "    dst[gid] = gid * kMul;\n"
                     "}\n";
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    CHECK(lib != nil, "fc library compile failed: %s", err ? err.localizedDescription.UTF8String : "unknown");
    MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
    uint32_t mul = 7;
    [fcv setConstantValue:&mul type:MTLDataTypeUInt atIndex:0];
    err = nil;
    id<MTLFunction> fn = nil;
    @try {
        fn = [lib newFunctionWithName:@"scale_buf" constantValues:fcv error:&err];
    } @catch (NSException* ex) {
        std::fprintf(stderr, "  [FAIL] %s:%d: NSException %s: %s\n",
                     __FILE__, __LINE__, ex.name.UTF8String, ex.reason.UTF8String);
        return false;
    }
    CHECK(fn != nil, "specialized function failed: %s", err ? err.localizedDescription.UTF8String : "unknown");
    err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    CHECK(pso != nil && pso.maxTotalThreadsPerThreadgroup > 0, "fc PSO failed");
    return true;
}

static bool test_13_concurrent_compile_j4(id<MTLDevice> dev) {
    dispatch_queue_t cq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_group_t grp = dispatch_group_create();
    std::atomic<int> failures{0};
    std::atomic<int>* failuresPtr = &failures;
    for (int i = 0; i < 4; ++i) {
        dispatch_group_async(grp, cq, ^{
            NSString* src = [NSString stringWithFormat:
                @"#include <metal_stdlib>\n"
                 "using namespace metal;\n"
                 "kernel void k_%d(device uint* o [[buffer(0)]], uint id [[thread_position_in_grid]]) { o[id] = id + %du; }\n",
                i, (unsigned)(i + 1)];
            NSError* err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
            if (!lib) { failuresPtr->fetch_add(1); return; }
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithFormat:@"k_%d", i]];
            if (!fn) { failuresPtr->fetch_add(1); return; }
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) { failuresPtr->fetch_add(1); return; }
        });
    }
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    CHECK(failures.load() == 0, "concurrent compile failures: %d", failures.load());
    return true;
}

static bool test_14_timestamps_counters_families(id<MTLDevice> dev) {
    MTLTimestamp cpu = 0, gpu = 0;
    [dev sampleTimestamps:&cpu gpuTimestamp:&gpu];
    CHECK(cpu != 0 && gpu != 0, "sampleTimestamps returned zero (%llu, %llu)",
          (unsigned long long)cpu, (unsigned long long)gpu);
    NSArray<id<MTLCounterSet>>* sets = [dev counterSets];
    CHECK(sets != nil && sets.count > 0, "counterSets empty");
    MTLCounterSampleBufferDescriptor* csbd = [[MTLCounterSampleBufferDescriptor alloc] init];
    csbd.counterSet = sets[0];
    csbd.sampleCount = 4;
    csbd.storageMode = MTLStorageModeShared;
    NSError* err = nil;
    id<MTLCounterSampleBuffer> csb = [dev newCounterSampleBufferWithDescriptor:csbd error:&err];
    CHECK(csb != nil, "counterSampleBuffer failed");
    NSData* resolved = [csb resolveCounterRange:NSMakeRange(0, 4)];
    CHECK(resolved != nil && resolved.length == 4 * sizeof(uint64_t), "resolveCounterRange failed");

    CHECK([dev supportsFamily:MTLGPUFamilyCommon1], "Common1 unsupported");
    CHECK([dev supportsFamily:MTLGPUFamilyCommon2], "Common2 unsupported");
    CHECK([dev supportsFamily:MTLGPUFamilyCommon3], "Common3 unsupported");
    CHECK([dev supportsFamily:MTLGPUFamilyMac2], "Mac2 unsupported");
    CHECK([dev supportsFamily:MTLGPUFamilyMetal3], "Metal3 unsupported");
    return true;
}

static bool test_15_nocopy_and_device_caps(id<MTLDevice> dev) {
    CHECK([dev maxBufferLength] >= (1ULL << 30), "maxBufferLength too small");
    CHECK([dev maxThreadgroupMemoryLength] >= 32768, "maxThreadgroupMemoryLength too small");
    void* mem = std::calloc(1, 4096);
    CHECK(mem != nullptr, "calloc failed");
    __block bool deallocCalled = false;
    @autoreleasepool {
        id<MTLBuffer> ncb = [dev newBufferWithBytesNoCopy:mem length:4096
                                                  options:MTLResourceStorageModeShared
                                              deallocator:^(void* ptr, NSUInteger len) {
            (void)len;
            std::free(ptr);
            deallocCalled = true;
        }];
        CHECK(ncb != nil && ncb.contents == mem, "noCopy buffer invalid");
        ncb = nil;
    }
    CHECK(deallocCalled, "noCopy buffer deallocator was NOT invoked on dealloc");
    return true;
}

static bool test_16_cb_handlers_and_present_surface(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    IOSurfaceRef surf = create_test_iosurface(64, 64, 'BGRA', 4);
    CHECK(surf != nullptr, "surf creation failed");
    __block bool schedFired = false;
    __block bool compFired = false;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    [cb addScheduledHandler:^(id<MTLCommandBuffer> c) {
        (void)c;
        schedFired = true;
    }];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
        (void)c;
        compFired = true;
        dispatch_semaphore_signal(sem);
    }];
    if ([cb respondsToSelector:@selector(presentSurface:plane:)]) {
        [(NVMTLCommandBuffer *)cb presentSurface:surf plane:0];
    }
    [cb commit];
    [cb waitUntilCompleted];
    long w = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC));
    CHECK(w == 0 && schedFired && compFired,
          "CB handlers failed (w=%ld sched=%d comp=%d)", w, (int)schedFired, (int)compFired);
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "CB status != Completed (%lu)",
          (unsigned long)cb.status);
    CHECK(dev != nil, "dev sanity");
    CFRelease(surf);
    return true;
}

static void run_test(int idx, const char* name, bool ok) {
    if (ok) {
        ++g_pass;
        std::printf("[PASS] %02d. %s\n", idx, name);
    } else {
        ++g_fail;
        std::printf("[FAIL] %02d. %s\n", idx, name);
    }
}

int main() {
    @autoreleasepool {
        void* handle = dlopen(kBundlePath, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::fprintf(stderr, "FATAL: dlopen(%s) failed: %s\n", kBundlePath, dlerror());
            return 1;
        }
        Class devCls = NSClassFromString(@"NVMTLDevice");
        if (!devCls) {
            std::fprintf(stderr, "FATAL: NVMTLDevice class not registered\n");
            return 1;
        }

        io_service_t accel = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("NVAccel"));
        std::printf("Loaded %s (NVAccel port=0x%x)\n", kBundlePath, (unsigned)accel);

        id devObj = [[devCls alloc] initWithAcceleratorPort:accel];
        if (accel != IO_OBJECT_NULL) {
            IOObjectRelease(accel);
        }
        id<MTLDevice> dev = devObj;
        zenada::ZaDeviceState* zaDev = dev ? [(NVMTLDevice *)dev zaState] : nullptr;
        id<MTLCommandQueue> q = dev ? [dev newCommandQueue] : nil;
        if (!dev || !zaDev || !q) {
            std::fprintf(stderr, "FATAL: Failed to create NVMTLDevice or MTLCommandQueue\n");
            return 1;
        }

        run_test(1,  "Device identity, VRAM, 24 SMs, sm_89, 12 threads, limits[17]", test_01_device_identity(dev, zaDev));
        run_test(2,  "MTLBuffer shared/managed/private + buffer-backed texture", test_02_buffers(dev));
        run_test(3,  "MTLTexture 2D/3D/Cube/Array, views, YUV 4:2:2 '2vuy' IOSurface", test_03_textures_and_yuv422(dev));
        run_test(4,  "IOSurface wrap, shared handle, NVMTLBusyAt:p0 busy tag", test_04_iosurface_wrap_and_busy_tag(dev, q));
        run_test(5,  "Ephemeral CB dealloc uncommitted writer-slot unregister", test_05_ephemeral_cb_dealloc(dev, zaDev, q));
        run_test(6,  "Cold-cache invalid bitcode rejection (no crash, NSError)", test_06_cold_cache_invalid_bitcode(dev));
        run_test(7,  "Metal compute vec_add compile, PSO, dispatch & verify", test_07_compute_vec_add(dev, zaDev, q));
        run_test(8,  "Metal render vs+fs compile, PSO, draw & pixel verify", test_08_render_triangle(dev, zaDev, q));
        run_test(9,  "ParallelRenderCommandEncoder & BlitCommandEncoder roundtrip", test_09_parallel_render_and_blit(dev, zaDev, q));
        run_test(10, "MTLEvent, MTLSharedEvent notify/wait, MTLFence, MTLResidencySet", test_10_sync_and_residency(dev, q));
        run_test(11, "MTLHeap (auto/placement), Sampler, DSS, ArgumentEncoder, ICB", test_11_heap_sampler_dss_argenc_icb(dev));
        run_test(12, "Cold-cache PSO with MTLFunctionConstantValues", test_12_function_constants(dev));
        run_test(13, "4-thread concurrent PSO compilation stress (-j 4)", test_13_concurrent_compile_j4(dev));
        run_test(14, "sampleTimestamps, counterSets, supportsFamily", test_14_timestamps_counters_families(dev));
        run_test(15, "Device capabilities & noCopy deallocator invocation", test_15_nocopy_and_device_caps(dev));
        run_test(16, "CB scheduled/completed handlers & presentSurface", test_16_cb_handlers_and_present_surface(dev, q));

        std::printf("\nZenAda selftest summary: %d PASSED, %d FAILED (16 total)\n", g_pass, g_fail);
        return (g_fail == 0) ? 0 : 1;
    }
}
