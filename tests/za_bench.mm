// ZenAda Clean-Room Metal Driver — Section 6.2 Microbenchmark & Pipeline Build Harness
// Standalone ObjC++20 binary: explicitly dlopen's staged NVMTLDriver.bundle,
// opens live NVAccel IOKit service port, and benchmarks NVMTLDevice directly.

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

#include <dlfcn.h>
#include <mach/mach_time.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

@protocol NVMTLDeviceLoader <MTLDevice>
- (nullable instancetype)initWithAcceleratorPort:(mach_port_t)port;
@end

static const char* const kStagedDriverPath =
    "/Users/windroid/Documents/zenada/build/stage/NVMTLDriver.bundle/Contents/MacOS/NVMTLDriver";

// ============================================================================
// High-resolution mach_absolute_time timing helpers
// ============================================================================

static mach_timebase_info_data_t g_tb = {0, 0};

static inline uint64_t now_ticks(void) {
    return mach_absolute_time();
}

static inline double ticks_to_ns(uint64_t dt) {
    return static_cast<double>(dt) * static_cast<double>(g_tb.numer) /
           static_cast<double>(g_tb.denom);
}

static int cmp_double_asc(const void* a, const void* b) {
    const double da = *static_cast<const double*>(a);
    const double db = *static_cast<const double*>(b);
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

struct BenchResult {
    const char* name;
    double baseline_ns;
    double median_ns;
    double p95_ns;
    double min_ns;
    double ops_per_sec;
    bool passed;
};

static BenchResult summarize_samples(const char* name,
                                     double baseline_ns,
                                     double* samples,
                                     size_t count) {
    qsort(samples, count, sizeof(double), cmp_double_asc);
    double median = 0.0;
    if (count > 0) {
        if (count & 1u) {
            median = samples[count / 2u];
        } else {
            median = 0.5 * (samples[(count / 2u) - 1u] + samples[count / 2u]);
        }
    }
    size_t p95_idx = (count > 0) ? ((count * 95u) / 100u) : 0u;
    if (p95_idx >= count && count > 0) p95_idx = count - 1u;

    BenchResult r{};
    r.name = name;
    r.baseline_ns = baseline_ns;
    r.median_ns = median;
    r.p95_ns = count > 0 ? samples[p95_idx] : 0.0;
    r.min_ns = count > 0 ? samples[0] : 0.0;
    r.ops_per_sec = (median > 0.0) ? (1e9 / median) : 0.0;
    r.passed = (median > 0.0) && (median <= baseline_ns);
    return r;
}

static void print_result(const BenchResult& r) {
    const double delta_pct =
        (r.baseline_ns > 0.0)
            ? ((r.median_ns - r.baseline_ns) / r.baseline_ns) * 100.0
            : 0.0;
    printf("%-34s | %10.2f ns | %10.1f ops/s | base %10.2f ns | %+7.2f%% | %s\n",
           r.name,
           r.median_ns,
           r.ops_per_sec,
           r.baseline_ns,
           delta_pct,
           r.passed ? "PASS" : "OVER");
}

// ============================================================================
// Shader compilation helpers
// ============================================================================

static id<MTLComputePipelineState> build_compute_pso(id<MTLDevice> dev,
                                                     NSString* source,
                                                     NSString* fnName,
                                                     NSError** outErr) {
    MTLCompileOptions* opts = [MTLCompileOptions new];
    id<MTLLibrary> lib = [dev newLibraryWithSource:source options:opts error:outErr];
    if (!lib) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:fnName];
    if (!fn) return nil;
    return [dev newComputePipelineStateWithFunction:fn error:outErr];
}

static id<MTLRenderPipelineState> build_render_pso(id<MTLDevice> dev,
                                                   NSString* source,
                                                   NSString* vfnName,
                                                   NSString* ffnName,
                                                   MTLPixelFormat colorFmt,
                                                   NSError** outErr) {
    MTLCompileOptions* opts = [MTLCompileOptions new];
    id<MTLLibrary> lib = [dev newLibraryWithSource:source options:opts error:outErr];
    if (!lib) return nil;
    id<MTLFunction> vfn = [lib newFunctionWithName:vfnName];
    id<MTLFunction> ffn = [lib newFunctionWithName:ffnName];
    if (!vfn || !ffn) return nil;

    MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = vfn;
    desc.fragmentFunction = ffn;
    desc.colorAttachments[0].pixelFormat = colorFmt;
    return [dev newRenderPipelineStateWithDescriptor:desc error:outErr];
}

// ============================================================================
// IOSurface helper
// ============================================================================

static IOSurfaceRef create_bgra_iosurface(uint32_t width, uint32_t height) {
    const uint32_t bpe = 4u;
    const uint32_t bpr = ((width * bpe) + 63u) & ~63u;
    const uint32_t size = bpr * height;

    NSDictionary* props = @{
        (id)kIOSurfaceWidth : @(width),
        (id)kIOSurfaceHeight : @(height),
        (id)kIOSurfaceBytesPerElement : @(bpe),
        (id)kIOSurfaceBytesPerRow : @(bpr),
        (id)kIOSurfaceAllocSize : @(size),
        (id)kIOSurfacePixelFormat : @((uint32_t)'BGRA'),
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

// ============================================================================
// Benchmarks 1..3: Command Buffer Roundtrip & Batch100
// ============================================================================

static BenchResult bench_cb_roundtrip(id<MTLCommandQueue> queue, id<MTLBuffer> buf) {
    constexpr size_t kWarmup = 20;
    constexpr size_t kIters = 200;
    double samples[kIters];

    for (size_t i = 0; i < kWarmup; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit fillBuffer:buf range:NSMakeRange(0, 256) value:0xA5];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }

    for (size_t i = 0; i < kIters; ++i) {
        const uint64_t t0 = now_ticks();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit fillBuffer:buf range:NSMakeRange(0, 256) value:0x5A];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        const uint64_t t1 = now_ticks();
        samples[i] = ticks_to_ns(t1 - t0);
    }

    return summarize_samples("cb_roundtrip_encode_commit_wait", 169548.00, samples, kIters);
}

static BenchResult bench_cb_batch100(id<MTLCommandQueue> queue,
                                     id<MTLBuffer> buf,
                                     bool includeWait) {
    constexpr size_t kWarmup = 3;
    constexpr size_t kBatches = 25;
    constexpr size_t kBatchSize = 100;
    double samples[kBatches];

    for (size_t b = 0; b < kWarmup; ++b) {
        id<MTLCommandBuffer> last = nil;
        @autoreleasepool {
            for (size_t k = 0; k < kBatchSize; ++k) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit fillBuffer:buf range:NSMakeRange(0, 64) value:static_cast<uint8_t>(k)];
                [blit endEncoding];
                [cb commit];
                last = cb;
            }
            [last waitUntilCompleted];
        }
    }

    for (size_t b = 0; b < kBatches; ++b) {
        uint64_t t0 = 0;
        uint64_t t1 = 0;
        @autoreleasepool {
            id<MTLCommandBuffer> last = nil;
            t0 = now_ticks();
            for (size_t k = 0; k < kBatchSize; ++k) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit fillBuffer:buf range:NSMakeRange(0, 64) value:static_cast<uint8_t>(k)];
                [blit endEncoding];
                [cb commit];
                last = cb;
            }
            if (includeWait) {
                [last waitUntilCompleted];
                t1 = now_ticks();
            } else {
                t1 = now_ticks();
                [last waitUntilCompleted];
            }
        }
        samples[b] = ticks_to_ns(t1 - t0) / static_cast<double>(kBatchSize);
    }

    return summarize_samples(includeWait ? "cb_batch100_total_with_wait"
                                         : "cb_batch100_encode_commit",
                             includeWait ? 78954.80 : 76051.85,
                             samples,
                             kBatches);
}

// ============================================================================
// Benchmarks 4 & 5: Render Redundant vs Churn Encode
// ============================================================================

static BenchResult bench_render_encode(id<MTLDevice> dev,
                                       id<MTLCommandQueue> queue,
                                       id<MTLRenderPipelineState> pso0,
                                       id<MTLRenderPipelineState> pso1,
                                       bool churn) {
    MTLTextureDescriptor* rtDesc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                           width:256
                                                          height:256
                                                       mipmapped:NO];
    rtDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    rtDesc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> rt = [dev newTextureWithDescriptor:rtDesc];

    MTLTextureDescriptor* texDesc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:64
                                                          height:64
                                                       mipmapped:NO];
    texDesc.usage = MTLTextureUsageShaderRead;
    texDesc.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex0 = [dev newTextureWithDescriptor:texDesc];
    id<MTLTexture> tex1 = [dev newTextureWithDescriptor:texDesc];

    MTLSamplerDescriptor* smpDesc = [MTLSamplerDescriptor new];
    smpDesc.minFilter = MTLSamplerMinMagFilterNearest;
    smpDesc.magFilter = MTLSamplerMinMagFilterNearest;
    id<MTLSamplerState> smp0 = [dev newSamplerStateWithDescriptor:smpDesc];
    smpDesc.minFilter = MTLSamplerMinMagFilterLinear;
    smpDesc.magFilter = MTLSamplerMinMagFilterLinear;
    id<MTLSamplerState> smp1 = [dev newSamplerStateWithDescriptor:smpDesc];

    id<MTLBuffer> vbuf0 = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> vbuf1 = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    {
        const float tri[12] = {
            -1.0f, -1.0f, 0.0f, 1.0f,
             3.0f, -1.0f, 0.0f, 1.0f,
            -1.0f,  3.0f, 0.0f, 1.0f,
        };
        memcpy([vbuf0 contents], tri, sizeof(tri));
        memcpy(static_cast<uint8_t*>([vbuf1 contents]) + 256, tri, sizeof(tri));
        uint8_t px[64 * 64 * 4];
        memset(px, 0xFF, sizeof(px));
        MTLRegion reg = MTLRegionMake2D(0, 0, 64, 64);
        [tex0 replaceRegion:reg mipmapLevel:0 withBytes:px bytesPerRow:64 * 4];
        [tex1 replaceRegion:reg mipmapLevel:0 withBytes:px bytesPerRow:64 * 4];
    }

    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = rt;
    rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

    const MTLViewport vp0{0.0, 0.0, 256.0, 256.0, 0.0, 1.0};
    const MTLViewport vp1{0.0, 0.0, 128.0, 128.0, 0.0, 1.0};
    const MTLScissorRect sc0{0, 0, 256, 256};
    const MTLScissorRect sc1{0, 0, 128, 128};

    constexpr size_t kOpsPerSample = 64;
    constexpr size_t kWarmup = 16;
    constexpr size_t kSamples = 200;
    double samples[kSamples];

    auto run_batch = [&](size_t count, double* out_samples) {
        size_t done = 0;
        while (done < count) {
            const size_t chunk = (count - done > 2) ? 2 : (count - done);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
                [enc setRenderPipelineState:pso0];
                [enc setViewport:vp0];
                [enc setScissorRect:sc0];
                [enc setCullMode:MTLCullModeNone];
                [enc setFrontFacingWinding:MTLWindingCounterClockwise];
                [enc setVertexBuffer:vbuf0 offset:0 atIndex:0];
                [enc setFragmentTexture:tex0 atIndex:0];
                [enc setFragmentSamplerState:smp0 atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

                for (size_t s = 0; s < chunk; ++s) {
                    const uint64_t t0 = now_ticks();
                    for (size_t k = 0; k < kOpsPerSample; ++k) {
                        const bool alt = churn && ((k & 1u) != 0);
                        [enc setRenderPipelineState:(alt ? pso1 : pso0)];
                        [enc setViewport:(alt ? vp1 : vp0)];
                        [enc setScissorRect:(alt ? sc1 : sc0)];
                        [enc setCullMode:(alt ? MTLCullModeBack : MTLCullModeNone)];
                        [enc setFrontFacingWinding:(alt ? MTLWindingClockwise
                                                        : MTLWindingCounterClockwise)];
                        [enc setVertexBuffer:(alt ? vbuf1 : vbuf0) offset:(alt ? 256 : 0) atIndex:0];
                        [enc setFragmentTexture:(alt ? tex1 : tex0) atIndex:0];
                        [enc setFragmentSamplerState:(alt ? smp1 : smp0) atIndex:0];
                        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    }
                    const uint64_t t1 = now_ticks();
                    if (out_samples) {
                        out_samples[done + s] =
                            ticks_to_ns(t1 - t0) / static_cast<double>(kOpsPerSample);
                    }
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            done += chunk;
        }
    };

    run_batch(kWarmup, nullptr);
    run_batch(kSamples, samples);

    return summarize_samples(churn ? "render_dirty_churn_encode"
                                   : "render_dirty_redundant_encode",
                             churn ? 4140.89 : 2829.31,
                             samples,
                             kSamples);
}

// ============================================================================
// Benchmarks 6 & 7: Compute Redundant vs Churn Encode
// ============================================================================

static BenchResult bench_compute_encode(id<MTLDevice> dev,
                                        id<MTLCommandQueue> queue,
                                        id<MTLComputePipelineState> pso0,
                                        id<MTLComputePipelineState> pso1,
                                        bool churn) {
    id<MTLBuffer> buf0 = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf1 = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];

    MTLTextureDescriptor* texDesc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:64
                                                          height:64
                                                       mipmapped:NO];
    texDesc.usage = MTLTextureUsageShaderRead;
    texDesc.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex0 = [dev newTextureWithDescriptor:texDesc];
    id<MTLTexture> tex1 = [dev newTextureWithDescriptor:texDesc];

    MTLSamplerDescriptor* smpDesc = [MTLSamplerDescriptor new];
    id<MTLSamplerState> smp0 = [dev newSamplerStateWithDescriptor:smpDesc];
    smpDesc.minFilter = MTLSamplerMinMagFilterLinear;
    id<MTLSamplerState> smp1 = [dev newSamplerStateWithDescriptor:smpDesc];

    const uint32_t params0[4] = {1u, 2u, 3u, 4u};
    const uint32_t params1[4] = {5u, 6u, 7u, 8u};
    {
        float* f0 = static_cast<float*>([buf0 contents]);
        float* f1 = static_cast<float*>([buf1 contents]);
        for (uint32_t i = 0; i < 1024; ++i) {
            f0[i] = 1.0f;
            f1[i] = 2.0f;
        }
        uint8_t px[64 * 64 * 4];
        memset(px, 0x80, sizeof(px));
        MTLRegion reg = MTLRegionMake2D(0, 0, 64, 64);
        [tex0 replaceRegion:reg mipmapLevel:0 withBytes:px bytesPerRow:64 * 4];
        [tex1 replaceRegion:reg mipmapLevel:0 withBytes:px bytesPerRow:64 * 4];
    }
    const MTLSize tgGrid = MTLSizeMake(1, 1, 1);
    const MTLSize tgSize = MTLSizeMake(32, 1, 1);

    constexpr size_t kOpsPerSample = 64;
    constexpr size_t kWarmup = 16;
    constexpr size_t kSamples = 200;
    double samples[kSamples];

    auto run_batch = [&](size_t count, double* out_samples) {
        size_t done = 0;
        while (done < count) {
            const size_t chunk = (count - done > 2) ? 2 : (count - done);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso0];
                [enc setBuffer:buf0 offset:0 atIndex:0];
                [enc setBuffer:buf1 offset:0 atIndex:1];
                [enc setBytes:params0 length:sizeof(params0) atIndex:2];
                [enc setTexture:tex0 atIndex:0];
                [enc setSamplerState:smp0 atIndex:0];
                [enc setThreadgroupMemoryLength:256 atIndex:0];
                [enc dispatchThreadgroups:tgGrid threadsPerThreadgroup:tgSize];

                for (size_t s = 0; s < chunk; ++s) {
                    const uint64_t t0 = now_ticks();
                    for (size_t k = 0; k < kOpsPerSample; ++k) {
                        const bool alt = churn && ((k & 1u) != 0);
                        [enc setComputePipelineState:(alt ? pso1 : pso0)];
                        [enc setBuffer:(alt ? buf1 : buf0) offset:(alt ? 256 : 0) atIndex:0];
                        [enc setBuffer:(alt ? buf0 : buf1) offset:(alt ? 256 : 0) atIndex:1];
                        [enc setBytes:(alt ? params1 : params0)
                               length:sizeof(params0)
                              atIndex:2];
                        [enc setTexture:(alt ? tex1 : tex0) atIndex:0];
                        [enc setSamplerState:(alt ? smp1 : smp0) atIndex:0];
                        [enc setThreadgroupMemoryLength:(alt ? 512 : 256) atIndex:0];
                        [enc dispatchThreadgroups:tgGrid threadsPerThreadgroup:tgSize];
                    }
                    const uint64_t t1 = now_ticks();
                    if (out_samples) {
                        out_samples[done + s] =
                            ticks_to_ns(t1 - t0) / static_cast<double>(kOpsPerSample);
                    }
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            done += chunk;
        }
    };

    run_batch(kWarmup, nullptr);
    run_batch(kSamples, samples);

    return summarize_samples(churn ? "compute_dirty_churn_encode"
                                   : "compute_dirty_redundant_encode",
                             churn ? 8324.11 : 6633.73,
                             samples,
                             kSamples);
}

// ============================================================================
// Benchmarks 8 & 9: IOSurface Wrap 1920x1200 (LRU vs Alias)
// ============================================================================

static BenchResult bench_iosurface_wrap(id<MTLDevice> dev, bool lru) {
    constexpr size_t kPoolCount = 32;
    IOSurfaceRef surfaces[kPoolCount]{};
    const size_t activeCount = lru ? kPoolCount : 1u;

    for (size_t i = 0; i < activeCount; ++i) {
        surfaces[i] = create_bgra_iosurface(1920, 1200);
    }

    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                           width:1920
                                                          height:1200
                                                       mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    desc.storageMode = MTLStorageModeShared;

    // Pre-warm cache entries so LRU measures steady-state cache lookup + LRU bump
    for (size_t i = 0; i < activeCount; ++i) {
        @autoreleasepool {
            id<MTLTexture> t = [dev newTextureWithDescriptor:desc
                                                   iosurface:surfaces[i]
                                                       plane:0];
            (void)t;
        }
    }

    constexpr size_t kOpsPerSample = 64;
    constexpr size_t kWarmup = 20;
    constexpr size_t kSamples = 300;
    double samples[kSamples];

    for (size_t w = 0; w < kWarmup; ++w) {
        @autoreleasepool {
            for (size_t k = 0; k < kOpsPerSample; ++k) {
                id<MTLTexture> t = [dev newTextureWithDescriptor:desc
                                                       iosurface:surfaces[k % activeCount]
                                                           plane:0];
                (void)t;
            }
        }
    }

    for (size_t s = 0; s < kSamples; ++s) {
        uint64_t t0 = 0;
        uint64_t t1 = 0;
        @autoreleasepool {
            t0 = now_ticks();
            for (size_t k = 0; k < kOpsPerSample; ++k) {
                id<MTLTexture> t = [dev newTextureWithDescriptor:desc
                                                       iosurface:surfaces[k % activeCount]
                                                           plane:0];
                (void)t;
            }
            t1 = now_ticks();
        }
        samples[s] = ticks_to_ns(t1 - t0) / static_cast<double>(kOpsPerSample);
    }

    for (size_t i = 0; i < activeCount; ++i) {
        if (surfaces[i]) CFRelease(surfaces[i]);
    }

    return summarize_samples(lru ? "iosurface_wrap_1920x1200_lru"
                                 : "iosurface_wrap_1920x1200_alias",
                             lru ? 1484.55 : 1279.60,
                             samples,
                             kSamples);
}

// ============================================================================
// Benchmark 10: 10x Cold-Cache bench_pipeline_build (-j 4 max concurrency)
// ============================================================================

static bool run_bench_pipeline_build_10x(id<MTLDevice> dev) {
    constexpr size_t kRuns = 10;
    constexpr long kMaxConcurrency = 4;

    dispatch_semaphore_t sem = dispatch_semaphore_create(kMaxConcurrency);
    dispatch_group_t grp = dispatch_group_create();
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    __block int pass_count = 0;
    double run_ms_buf[kRuns]{};
    double* run_ms = run_ms_buf;

    const uint64_t salt = now_ticks();
    const uint64_t t0_all = now_ticks();

    for (size_t idx = 0; idx < kRuns; ++idx) {
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        dispatch_group_async(grp, q, ^{
            @autoreleasepool {
                const uint64_t t0 = now_ticks();
                NSString* fnName = [NSString stringWithFormat:@"cold_k_%zu", idx];
                // Unique source per iteration guarantees SHA-256 disk-cache miss (cold cache)
                NSString* src = [NSString stringWithFormat:
                    @"#include <metal_stdlib>\n"
                    @"using namespace metal;\n"
                    @"constant uint kSalt = %lluU;\n"
                    @"kernel void %@(device const float* a [[buffer(0)]],\n"
                    @"               device float* out [[buffer(1)]],\n"
                    @"               uint gid [[thread_position_in_grid]]) {\n"
                    @"    out[gid] = a[gid] * float(%zu + 1) + float((kSalt + gid) & 0xFFu);\n"
                    @"}\n",
                    static_cast<unsigned long long>(salt + idx),
                    fnName,
                    idx];

                NSError* err = nil;
                id<MTLComputePipelineState> pso = build_compute_pso(dev, src, fnName, &err);
                const uint64_t t1 = now_ticks();
                run_ms[idx] = ticks_to_ns(t1 - t0) / 1e6;

                if (pso != nil) {
                    __sync_fetch_and_add(&pass_count, 1);
                } else {
                    fprintf(stderr,
                            "  [bench_pipeline_build run %zu] FAIL: %s\n",
                            idx,
                            err ? [[err localizedDescription] UTF8String] : "nil PSO");
                }
            }
            dispatch_semaphore_signal(sem);
        });
    }

    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    const uint64_t t1_all = now_ticks();
    const double total_ms = ticks_to_ns(t1_all - t0_all) / 1e6;

    double sum_ms = 0.0;
    for (size_t i = 0; i < kRuns; ++i) sum_ms += run_ms[i];

    printf("bench_pipeline_build (10x cold-cache, -j 4) : %d / %zu PASS | wall %.2f ms | avg %.2f ms/build\n",
           pass_count,
           kRuns,
           total_ms,
           sum_ms / static_cast<double>(kRuns));
    return pass_count == static_cast<int>(kRuns);
}

// ============================================================================
// Main entry
// ============================================================================

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    mach_timebase_info(&g_tb);

    @autoreleasepool {
        void* handle = dlopen(kStagedDriverPath, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            fprintf(stderr, "FATAL: dlopen(%s) failed: %s\n", kStagedDriverPath, dlerror());
            return 1;
        }

        Class nvDevCls = NSClassFromString(@"NVMTLDevice");
        if (!nvDevCls) {
            fprintf(stderr, "FATAL: NSClassFromString(@\"NVMTLDevice\") returned nil\n");
            return 1;
        }

        io_service_t accel = IOServiceGetMatchingService(
            kIOMainPortDefault, IOServiceMatching("NVAccel"));
        if (accel == MACH_PORT_NULL) {
            fprintf(stderr, "WARN: IOServiceMatching(\"NVAccel\") returned MACH_PORT_NULL; using MACH_PORT_NULL\n");
        }

        id<MTLDevice> dev = [((id<NVMTLDeviceLoader>)[nvDevCls alloc])
            initWithAcceleratorPort:accel];
        if (accel != MACH_PORT_NULL) {
            IOObjectRelease(accel);
        }
        if (!dev) {
            fprintf(stderr, "FATAL: NVMTLDevice initWithAcceleratorPort: failed\n");
            return 1;
        }

        printf("=== ZenAda Clean-Room Benchmark Harness ===\n");
        printf("Bundle : %s\n", kStagedDriverPath);
        printf("Device : %s (regID=0x%llx, recMaxVRAM=%llu MB)\n\n",
               [[dev name] UTF8String],
               static_cast<unsigned long long>([dev registryID]),
               static_cast<unsigned long long>([dev recommendedMaxWorkingSetSize] / (1024ULL * 1024ULL)));

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            fprintf(stderr, "FATAL: newCommandQueue returned nil\n");
            return 1;
        }

        NSString* computeSrc0 =
            @"#include <metal_stdlib>\n"
            @"using namespace metal;\n"
            @"struct P { uint a; uint b; uint c; uint d; };\n"
            @"kernel void c0(device const float* in0 [[buffer(0)]],\n"
            @"               device float* out0 [[buffer(1)]],\n"
            @"               constant P& p [[buffer(2)]],\n"
            @"               texture2d<float> t [[texture(0)]],\n"
            @"               sampler s [[sampler(0)]],\n"
            @"               uint gid [[thread_position_in_grid]]) {\n"
            @"    float4 v = t.sample(s, float2(0.5f, 0.5f));\n"
            @"    out0[gid] = in0[gid] + float(p.a) + v.x;\n"
            @"}\n";

        NSString* computeSrc1 =
            @"#include <metal_stdlib>\n"
            @"using namespace metal;\n"
            @"struct P { uint a; uint b; uint c; uint d; };\n"
            @"kernel void c1(device const float* in0 [[buffer(0)]],\n"
            @"               device float* out0 [[buffer(1)]],\n"
            @"               constant P& p [[buffer(2)]],\n"
            @"               texture2d<float> t [[texture(0)]],\n"
            @"               sampler s [[sampler(0)]],\n"
            @"               uint gid [[thread_position_in_grid]]) {\n"
            @"    float4 v = t.sample(s, float2(0.25f, 0.25f));\n"
            @"    out0[gid] = in0[gid] * float(p.b + 1u) + v.y;\n"
            @"}\n";

        NSString* renderSrc0 =
            @"#include <metal_stdlib>\n"
            @"using namespace metal;\n"
            @"struct VOut { float4 pos [[position]]; float2 uv; };\n"
            @"vertex VOut v0(device const float4* verts [[buffer(0)]], uint vid [[vertex_id]]) {\n"
            @"    VOut o; o.pos = verts[vid]; o.uv = float2(0.5f, 0.5f); return o;\n"
            @"}\n"
            @"fragment float4 f0(VOut in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {\n"
            @"    return t.sample(s, in.uv);\n"
            @"}\n";

        NSString* renderSrc1 =
            @"#include <metal_stdlib>\n"
            @"using namespace metal;\n"
            @"struct VOut { float4 pos [[position]]; float2 uv; };\n"
            @"vertex VOut v1(device const float4* verts [[buffer(0)]], uint vid [[vertex_id]]) {\n"
            @"    VOut o; o.pos = verts[vid] * 0.5f; o.uv = float2(0.25f, 0.75f); return o;\n"
            @"}\n"
            @"fragment float4 f1(VOut in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {\n"
            @"    return t.sample(s, in.uv) * 0.5f;\n"
            @"}\n";

        NSError* err = nil;
        id<MTLComputePipelineState> cpso0 = build_compute_pso(dev, computeSrc0, @"c0", &err);
        if (!cpso0) {
            fprintf(stderr, "WARN: compute PSO 0 failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
        }
        id<MTLComputePipelineState> cpso1 = build_compute_pso(dev, computeSrc1, @"c1", &err);
        if (!cpso1) {
            fprintf(stderr, "WARN: compute PSO 1 failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
        }

        id<MTLRenderPipelineState> rpso0 =
            build_render_pso(dev, renderSrc0, @"v0", @"f0", MTLPixelFormatBGRA8Unorm, &err);
        if (!rpso0) {
            fprintf(stderr, "WARN: render PSO 0 failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
        }
        id<MTLRenderPipelineState> rpso1 =
            build_render_pso(dev, renderSrc1, @"v1", @"f1", MTLPixelFormatBGRA8Unorm, &err);
        if (!rpso1) {
            fprintf(stderr, "WARN: render PSO 1 failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
        }

        id<MTLBuffer> scratchBuf =
            [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];

        BenchResult results[9]{};
        bool ran[9]{};

        printf("[1/10] cb_roundtrip_encode_commit_wait...\n"); fflush(stdout);
        results[0] = bench_cb_roundtrip(queue, scratchBuf);
        ran[0] = true;
        printf("[2/10] cb_batch100_encode_commit...\n"); fflush(stdout);
        results[1] = bench_cb_batch100(queue, scratchBuf, false);
        ran[1] = true;
        printf("[3/10] cb_batch100_total_with_wait...\n"); fflush(stdout);
        results[2] = bench_cb_batch100(queue, scratchBuf, true);
        ran[2] = true;

        if (rpso0 && rpso1) {
            printf("[4/10] render_dirty_redundant_encode...\n"); fflush(stdout);
            results[3] = bench_render_encode(dev, queue, rpso0, rpso1, false);
            ran[3] = true;
            printf("[5/10] render_dirty_churn_encode...\n"); fflush(stdout);
            results[4] = bench_render_encode(dev, queue, rpso0, rpso1, true);
            ran[4] = true;
        } else {
            results[3].name = "render_dirty_redundant_encode";
            results[3].baseline_ns = 2829.31;
            results[4].name = "render_dirty_churn_encode";
            results[4].baseline_ns = 4140.89;
        }

        if (cpso0 && cpso1) {
            printf("[6/10] compute_dirty_redundant_encode...\n"); fflush(stdout);
            results[5] = bench_compute_encode(dev, queue, cpso0, cpso1, false);
            ran[5] = true;
            printf("[7/10] compute_dirty_churn_encode...\n"); fflush(stdout);
            results[6] = bench_compute_encode(dev, queue, cpso0, cpso1, true);
            ran[6] = true;
        } else {
            results[5].name = "compute_dirty_redundant_encode";
            results[5].baseline_ns = 6633.73;
            results[6].name = "compute_dirty_churn_encode";
            results[6].baseline_ns = 8324.11;
        }

        printf("[8/10] iosurface_wrap_1920x1200_lru...\n"); fflush(stdout);
        results[7] = bench_iosurface_wrap(dev, true);
        ran[7] = true;
        printf("[9/10] iosurface_wrap_1920x1200_alias...\n"); fflush(stdout);
        results[8] = bench_iosurface_wrap(dev, false);
        ran[8] = true;

        printf("%-34s | %-13s | %-16s | %-18s | %-8s | %s\n",
               "Benchmark", "Median", "Throughput", "Stage 1C Target", "Delta", "Status");
        printf("-----------------------------------+---------------+------------------+--------------------+----------+-------\n");
        int microPass = 0;
        for (size_t i = 0; i < 9; ++i) {
            if (ran[i]) {
                print_result(results[i]);
                if (results[i].passed) ++microPass;
            } else {
                printf("%-34s | %13s | %16s | base %10.2f ns | %8s | %s\n",
                       results[i].name, "N/A", "N/A", results[i].baseline_ns, "N/A", "FAIL(PSO)");
            }
        }
        printf("\n");

        const bool psoPass = run_bench_pipeline_build_10x(dev);
        printf("Summary: %d / 9 microbenchmarks <= Stage 1C baseline | pipeline_build=%s\n",
               microPass,
               psoPass ? "PASS (10/10)" : "FAIL");
        return (psoPass && microPass == 9) ? 0 : 2;
    }
}
