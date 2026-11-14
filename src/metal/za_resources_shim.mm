// SPDX-License-Identifier: Proprietary
// Copyright (c) 2026 ZenAda Project. Clean-room Metal resource, queue, and CB shims.

#include "za_driver_state.hpp"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include <cstdlib>
#include <cstring>

using namespace zenada;

// Forward SPI declarations for MTLSharedTextureHandle and standin initializers.
@interface MTLSharedTextureHandle (NVMTLSPI)
- (instancetype)initWithIOSurface:(IOSurfaceRef)ioSurface label:(NSString *)label;
- (IOSurfaceRef)ioSurface;
@end

@interface NVMTLBuffer (NVMTLInternal)
- (instancetype)initStandinWithDevice:(NVMTLDevice *)device
                        bytesNoCopy:(void *)pointer
                             length:(NSUInteger)length
                        deallocator:(void (^)(void *pointer, NSUInteger length))deallocator;
@end

@interface NVMTLTexture (NVMTLInternal)
- (void)zaSetParentTexture:(id<MTLTexture>)parent;
- (void)zaSetBackingBuffer:(id<MTLBuffer>)buffer;
- (void)zaSetHeap:(id<MTLHeap>)heap;
@end

@interface NVMTLBuffer ()
- (void)zaSetHeap:(id<MTLHeap>)heap;
@end

#if __has_feature(objc_arc)
#define ZA_OBJC_RETAIN(obj) (obj)
#define ZA_OBJC_RELEASE(obj) do { (void)(obj); } while (0)
#define ZA_OBJC_AUTORELEASE(obj) (obj)
#define ZA_OBJC_SUPER_DEALLOC() do {} while (0)
#define ZA_OBJC_BRIDGE_VOID(obj) ((__bridge void *)(obj))
#define ZA_OBJC_BRIDGE_ID(type, ptr) ((__bridge type)(ptr))
#else
#define ZA_OBJC_RETAIN(obj) [(obj) retain]
#define ZA_OBJC_RELEASE(obj) do { if (obj) [(obj) release]; } while (0)
#define ZA_OBJC_AUTORELEASE(obj) [(obj) autorelease]
#define ZA_OBJC_SUPER_DEALLOC() [super dealloc]
#define ZA_OBJC_BRIDGE_VOID(obj) ((void *)(obj))
#define ZA_OBJC_BRIDGE_ID(type, ptr) ((type)(ptr))
#endif

// ============================================================================
// Command Buffer ObjC Block Trampoline
// ============================================================================

namespace {

static void za_objc_block_trampoline(void* ctx) {
    if (!ctx) return;
#if __has_feature(objc_arc)
    void (^blk)(void) = (__bridge_transfer void (^)(void))ctx;
    blk();
#else
    void (^blk)(void) = (void (^)(void))ctx;
    blk();
    [blk release];
#endif
}

static inline MTLResourceID za_make_resource_id(uint64_t val) {
    MTLResourceID rid;
    rid._impl = val;
    return rid;
}

static uint32_t za_bytes_per_pixel_approx(MTLPixelFormat pf) {
    switch ((uint32_t)pf) {
        case 10: case 12: case 13: case 14: case 1: return 1;
        case 20: case 22: case 23: case 24: case 25: case 30: case 32: case 33:
        case 34: case 40: case 41: case 42: case 43: case 250: return 2;
        case 53: case 54: case 55: case 60: case 62: case 63: case 64: case 65:
        case 70: case 71: case 72: case 73: case 74: case 80: case 81: case 90:
        case 91: case 92: case 93: case 94: case 252: case 255: case 260: return 4;
        case 103: case 104: case 105: case 110: case 112: case 113: case 114:
        case 115: case 261: return 8;
        case 123: case 124: case 125: case 126: return 16;
        default: return 4;
    }
}

static uint64_t za_extract_resource_id(id obj) {
    if (!obj) return 0;
    if ([obj isKindOfClass:[NVMTLBuffer class]]) {
        ZaBufferState* st = [(NVMTLBuffer *)obj zaState];
        return st ? st->gpu_address : 0;
    }
    if ([obj isKindOfClass:[NVMTLTexture class]]) {
        ZaTextureState* st = [(NVMTLTexture *)obj zaState];
        return st ? st->gpu_resource_id : 0;
    }
    if ([obj isKindOfClass:[NVMTLSamplerState class]]) {
        ZaSamplerState* st = [(NVMTLSamplerState *)obj zaState];
        return st ? st->gpu_resource_id : 0;
    }
    if ([obj isKindOfClass:[NVMTLRenderPipelineState class]]) {
        ZaRenderPipelineState* st = [(NVMTLRenderPipelineState *)obj zaState];
        return st ? st->gpu_resource_id : 0;
    }
    if ([obj isKindOfClass:[NVMTLComputePipelineState class]]) {
        ZaComputePipelineState* st = [(NVMTLComputePipelineState *)obj zaState];
        return st ? st->gpu_resource_id : 0;
    }
    return 0;
}

} // namespace

// ============================================================================
// NVMTLCommandQueue
// ============================================================================

@implementation NVMTLCommandQueue {
    NVMTLDevice* _device;
    ZaCommandQueueState* _state;
    NSString* _label;
    dispatch_queue_t _completionQueue;
    dispatch_queue_t _commitQueue;
    dispatch_queue_t _submissionQueue;
    int32_t _backgroundTrackingPID;
    BOOL _executionEnabled;
    BOOL _profilingEnabled;
    BOOL _skipRender;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device state:(ZaCommandQueueState *)state {
    self = [super init];
    if (self) {
        _device = ZA_OBJC_RETAIN(device);
        _state = state;
        _executionEnabled = YES;
    }
    return self;
}

- (void)dealloc {
    if (_state) {
        za_cmd_queue_destroy(_state->dev, _state);
        _state = nullptr;
    }
    ZA_OBJC_RELEASE(_device);
    _device = nil;
    ZA_OBJC_RELEASE(_label);
    _label = nil;
    ZA_OBJC_SUPER_DEALLOC();
}

- (ZaCommandQueueState *)zaState {
    return _state;
}

- (NSString *)label {
    return _label;
}

- (void)setLabel:(NSString *)label {
    if (_label != label) {
        ZA_OBJC_RELEASE(_label);
        _label = [label copy];
    }
}

- (id<MTLDevice>)device {
    return _device;
}

- (id<MTLCommandBuffer>)commandBuffer {
    if (!_state) return nil;
    ZaCommandBufferState* cb = za_cmd_buffer_create(_state, true, 0);
    if (!cb) return nil;
    return ZA_OBJC_AUTORELEASE([[NVMTLCommandBuffer alloc] initWithQueue:self state:cb]);
}

- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences {
    if (!_state) return nil;
    ZaCommandBufferState* cb = za_cmd_buffer_create(_state, false, 0);
    if (!cb) return nil;
    return ZA_OBJC_AUTORELEASE([[NVMTLCommandBuffer alloc] initWithQueue:self state:cb]);
}

- (id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)descriptor {
    if (!_state) return nil;
    bool retained = descriptor ? descriptor.retainedReferences : true;
    uint64_t errOpts = descriptor ? (uint64_t)descriptor.errorOptions : 0;
    ZaCommandBufferState* cb = za_cmd_buffer_create(_state, retained, errOpts);
    if (!cb) return nil;
    return ZA_OBJC_AUTORELEASE([[NVMTLCommandBuffer alloc] initWithQueue:self state:cb]);
}

- (void)insertDebugCaptureBoundary {
}

- (void)addResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    (void)residencySet;
}

- (void)addResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    (void)residencySets;
    (void)count;
}

- (void)removeResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    (void)residencySet;
}

- (void)removeResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    (void)residencySets;
    (void)count;
}

- (void)finish {
    if (_state && _state->dev && !_state->dev->vk_engine.headless_fallback &&
        _state->dev->vk_engine.vulkan_ready && _state->dev->vk_engine.vk.vkQueueWaitIdle &&
        _state->dev->vk_engine.gfx_queue) {
        _state->dev->vk_engine.vk.vkQueueWaitIdle(_state->dev->vk_engine.gfx_queue);
    }
}

- (dispatch_queue_t)completionQueue { return _completionQueue; }
- (void)setCompletionQueue:(dispatch_queue_t)queue { _completionQueue = queue; }
- (dispatch_queue_t)commitQueue { return _commitQueue; }
- (void)setSubmissionQueue:(dispatch_queue_t)queue { _submissionQueue = queue; }
- (BOOL)setGPUPriority:(NSUInteger)priority { if (_state) _state->gpu_priority = (uint32_t)priority; return YES; }
- (BOOL)setGPUPriority:(NSUInteger)priority offset:(uint16_t)offset { (void)offset; return [self setGPUPriority:priority]; }
- (NSUInteger)getGPUPriority { return _state ? _state->gpu_priority : 1u; }
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority { if (_state) _state->bg_gpu_priority = (uint32_t)priority; return YES; }
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority offset:(uint16_t)offset { (void)offset; return [self setBackgroundGPUPriority:priority]; }
- (NSUInteger)getBackgroundGPUPriority { return _state ? _state->bg_gpu_priority : 0u; }
- (BOOL)disableCrossQueueHazardTracking { return NO; }
- (int32_t)backgroundTrackingPID { return _backgroundTrackingPID; }
- (void)setBackgroundTrackingPID:(int32_t)pid { _backgroundTrackingPID = pid; }
- (BOOL)commitSynchronously { return NO; }
- (BOOL)commitsWithQoS { return NO; }
- (BOOL)executionEnabled { return _executionEnabled; }
- (void)setExecutionEnabled:(BOOL)enabled { _executionEnabled = enabled; }
- (BOOL)isOpenGLQueue { return NO; }
- (BOOL)isProfilingEnabled { return _profilingEnabled; }
- (void)setProfilingEnabled:(BOOL)enabled { _profilingEnabled = enabled; }
- (NSUInteger)maxCommandBufferCount { return _state ? _state->max_command_buffers : 64u; }
- (NSUInteger)qosLevel { return 0; }
- (BOOL)skipRender { return _skipRender; }
- (void)setSkipRender:(BOOL)skip { _skipRender = skip; }

@end

// ============================================================================
// NVMTLCommandBuffer
// ============================================================================

@implementation NVMTLCommandBuffer {
    NVMTLCommandQueue* _queue;
    ZaCommandBufferState* _state;
    NSString* _label;
    NSError* _error;
    NSMutableArray* _retainedRefs;
    NSMutableDictionary* _userDictionary;
    id<MTLLogContainer> _logs;
    os_unfair_lock _spiLock;
    BOOL _profilingEnabled;
    BOOL _sharedIndirectionTable;
    unsigned long long _protectionOptions;
    id _privateData;
    NSUInteger _privateDataOffset;
    id _privateLoggingBuffer;
}

- (instancetype)initWithQueue:(NVMTLCommandQueue *)queue state:(ZaCommandBufferState *)state {
    self = [super init];
    if (self) {
        _queue = ZA_OBJC_RETAIN(queue);
        _state = state;
        _spiLock = OS_UNFAIR_LOCK_INIT;
    }
    return self;
}

- (void)dealloc {
    if (_state) {
        for (uint32_t i = 0; i < _state->scheduled_count && i < ZA_MAX_CB_CALLBACKS; ++i) {
            if (_state->scheduled_fns[i] == za_objc_block_trampoline && _state->scheduled_ctx[i]) {
#if __has_feature(objc_arc)
                id obj = (__bridge_transfer id)_state->scheduled_ctx[i];
                (void)obj;
#else
                [(id)_state->scheduled_ctx[i] release];
#endif
                _state->scheduled_ctx[i] = nullptr;
                _state->scheduled_fns[i] = nullptr;
            }
        }
        _state->scheduled_count = 0;

        for (uint32_t i = 0; i < _state->completed_count && i < ZA_MAX_CB_CALLBACKS; ++i) {
            if (_state->completed_fns[i] == za_objc_block_trampoline && _state->completed_ctx[i]) {
#if __has_feature(objc_arc)
                id obj = (__bridge_transfer id)_state->completed_ctx[i];
                (void)obj;
#else
                [(id)_state->completed_ctx[i] release];
#endif
                _state->completed_ctx[i] = nullptr;
                _state->completed_fns[i] = nullptr;
            }
        }
        _state->completed_count = 0;

        za_cmd_buffer_destroy(_state);
        _state = nullptr;
    }
    ZA_OBJC_RELEASE(_queue);
    _queue = nil;
    ZA_OBJC_RELEASE(_label);
    _label = nil;
    ZA_OBJC_RELEASE(_error);
    _error = nil;
    ZA_OBJC_RELEASE(_retainedRefs);
    _retainedRefs = nil;
    ZA_OBJC_SUPER_DEALLOC();
}

- (ZaCommandBufferState *)zaState {
    return _state;
}

- (NVMTLDevice *)zaDevice {
    return _queue ? (NVMTLDevice *)_queue.device : nil;
}

- (id<MTLDevice>)device {
    return _queue ? _queue.device : nil;
}

- (id<MTLCommandQueue>)commandQueue {
    return _queue;
}

- (BOOL)retainedReferences {
    return _state ? (BOOL)_state->retained_references : YES;
}

- (MTLCommandBufferErrorOption)errorOptions {
    return _state ? (MTLCommandBufferErrorOption)_state->error_options : MTLCommandBufferErrorOptionNone;
}

- (NSString *)label {
    return _label;
}

- (void)setLabel:(NSString *)label {
    if (_label != label) {
        ZA_OBJC_RELEASE(_label);
        _label = [label copy];
    }
}

- (CFTimeInterval)kernelStartTime {
    return _state ? (CFTimeInterval)_state->kernel_start_ns * 1e-9 : 0.0;
}

- (CFTimeInterval)kernelEndTime {
    return _state ? (CFTimeInterval)_state->kernel_end_ns * 1e-9 : 0.0;
}

- (CFTimeInterval)GPUStartTime {
    return _state ? (CFTimeInterval)_state->gpu_start_ns * 1e-9 : 0.0;
}

- (CFTimeInterval)GPUEndTime {
    return _state ? (CFTimeInterval)_state->gpu_end_ns * 1e-9 : 0.0;
}

- (id<MTLLogContainer>)logs {
    return nil;
}

- (MTLCommandBufferStatus)status {
    return _state ? (MTLCommandBufferStatus)_state->status : MTLCommandBufferStatusNotEnqueued;
}

- (NSError *)error {
    return _error;
}

- (void)enqueue {
    if (_state) {
        za_cmd_buffer_enqueue(_state);
    }
}

- (void)commit {
    if (!_state) return;
    za_cmd_buffer_commit(_state);
    if (_state->completed_count > 0 && _state->status == 3 /* Scheduled */ && _state->queue) {
        dispatch_queue_t cq = _state->queue->completion_queue
            ? ZA_OBJC_BRIDGE_ID(dispatch_queue_t, _state->queue->completion_queue)
            : dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        NVMTLCommandBuffer* strongSelf = self;
        dispatch_async(cq, ^{
            ZaCommandBufferState* s = [strongSelf zaState];
            if (s) {
                za_cmd_buffer_wait_completed(s);
            }
        });
    }
}

- (void)addScheduledHandler:(MTLCommandBufferHandler)block {
    if (!_state || !block) return;
    MTLCommandBufferHandler copied = [block copy];
#if __has_feature(objc_arc)
    __weak NVMTLCommandBuffer* weakSelf = self;
    void (^wrapper)(void) = ^{
        NVMTLCommandBuffer* strongSelf = weakSelf;
        copied(strongSelf);
    };
    void* ctx = (__bridge_retained void*)[wrapper copy];
#else
    __block NVMTLCommandBuffer* unretainedSelf = self;
    void (^wrapper)(void) = ^{
        copied(unretainedSelf);
    };
    void* ctx = (void*)[wrapper copy];
    [copied release];
#endif
    za_cmd_buffer_add_scheduled_handler(_state, za_objc_block_trampoline, ctx);
}

- (void)addCompletedHandler:(MTLCommandBufferHandler)block {
    if (!_state || !block) return;
    MTLCommandBufferHandler copied = [block copy];
#if __has_feature(objc_arc)
    __weak NVMTLCommandBuffer* weakSelf = self;
    void (^wrapper)(void) = ^{
        NVMTLCommandBuffer* strongSelf = weakSelf;
        copied(strongSelf);
    };
    void* ctx = (__bridge_retained void*)[wrapper copy];
#else
    __block NVMTLCommandBuffer* unretainedSelf = self;
    void (^wrapper)(void) = ^{
        copied(unretainedSelf);
    };
    void* ctx = (void*)[wrapper copy];
    [copied release];
#endif
    za_cmd_buffer_add_completed_handler(_state, za_objc_block_trampoline, ctx);
}

- (void)zaRecordDrawableSurface:(id<MTLDrawable>)drawable {
    if (!_state || !drawable) return;
    if ([drawable respondsToSelector:@selector(texture)]) {
        id tex = [(id)drawable performSelector:@selector(texture)];
        if (tex && [tex isKindOfClass:[NVMTLTexture class]]) {
            ZaTextureState* ts = [(NVMTLTexture *)tex zaState];
            if (ts && ts->iosurface_id != 0) {
                za_cmd_buffer_present_surface(_state, ts->iosurface_id, ts->iosurface_plane);
            }
        }
    }
    if (_state->retained_references) {
        if (!_retainedRefs) _retainedRefs = [[NSMutableArray alloc] initWithCapacity:4];
        [_retainedRefs addObject:drawable];
    }
}

- (void)presentDrawable:(id<MTLDrawable>)drawable {
    if (!drawable) return;
    [self zaRecordDrawableSurface:drawable];
    [self addScheduledHandler:^(id<MTLCommandBuffer> cb) {
        (void)cb;
        [drawable present];
    }];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)presentationTime {
    if (!drawable) return;
    [self zaRecordDrawableSurface:drawable];
    [self addScheduledHandler:^(id<MTLCommandBuffer> cb) {
        (void)cb;
        [drawable presentAtTime:presentationTime];
    }];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable afterMinimumDuration:(CFTimeInterval)duration {
    if (!drawable) return;
    [self zaRecordDrawableSurface:drawable];
    [self addScheduledHandler:^(id<MTLCommandBuffer> cb) {
        (void)cb;
        [drawable presentAfterMinimumDuration:duration];
    }];
}

- (void)presentSurface:(IOSurfaceRef)surface plane:(uint32_t)plane {
    if (!_state || !surface) return;
    za_cmd_buffer_present_surface(_state, IOSurfaceGetID(surface), plane);
}

- (void)presentSurface:(IOSurfaceRef)surface {
    [self presentSurface:surface plane:0];
}

- (void)waitUntilScheduled {
    if (_state) {
        za_cmd_buffer_wait_scheduled(_state);
    }
}

- (void)waitUntilCompleted {
    if (_state) {
        za_cmd_buffer_wait_completed(_state);
    }
}

- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
    if (!_state) return nil;
    ZaBlitEncoderState* st = za_blit_enc_begin(_state);
    if (!st) return nil;
    return ZA_OBJC_AUTORELEASE([[NVMTLBlitCommandEncoder alloc] initWithCommandBuffer:self state:st]);
}

- (id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor *)blitPassDescriptor {
    (void)blitPassDescriptor;
    return [self blitCommandEncoder];
}

- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor {
    if (!_state) return nil;
    ZaRenderPassDesc rpd;
    memset(&rpd, 0, sizeof(rpd));

    uint32_t maxW = 0, maxH = 0, maxSamples = 1;
    if (renderPassDescriptor) {
        for (NSUInteger i = 0; i < 8; ++i) {
            MTLRenderPassColorAttachmentDescriptor* ca = renderPassDescriptor.colorAttachments[i];
            if (!ca) continue;
            rpd.colors[i].load_action = (uint32_t)ca.loadAction;
            rpd.colors[i].store_action = (uint32_t)ca.storeAction;
            rpd.colors[i].clear_color[0] = ca.clearColor.red;
            rpd.colors[i].clear_color[1] = ca.clearColor.green;
            rpd.colors[i].clear_color[2] = ca.clearColor.blue;
            rpd.colors[i].clear_color[3] = ca.clearColor.alpha;
            if (ca.texture && [ca.texture isKindOfClass:[NVMTLTexture class]]) {
                ZaTextureState* ts = [(NVMTLTexture *)ca.texture zaState];
                rpd.colors[i].texture = ts;
                if (ts) {
                    uint32_t lw = ts->width >> (uint32_t)ca.level;
                    uint32_t lh = ts->height >> (uint32_t)ca.level;
                    if (lw == 0) lw = 1;
                    if (lh == 0) lh = 1;
                    if (lw > maxW) maxW = lw;
                    if (lh > maxH) maxH = lh;
                    if (ts->sample_count > maxSamples) maxSamples = ts->sample_count;
                }
                if (_state->retained_references) {
                    if (!_retainedRefs) _retainedRefs = [[NSMutableArray alloc] initWithCapacity:4];
                    [_retainedRefs addObject:ca.texture];
                }
            }
            if (ca.resolveTexture && [ca.resolveTexture isKindOfClass:[NVMTLTexture class]]) {
                rpd.colors[i].resolve_texture = [(NVMTLTexture *)ca.resolveTexture zaState];
            }
        }

        MTLRenderPassDepthAttachmentDescriptor* da = renderPassDescriptor.depthAttachment;
        if (da) {
            rpd.depth.load_action = (uint32_t)da.loadAction;
            rpd.depth.store_action = (uint32_t)da.storeAction;
            rpd.depth.clear_depth = da.clearDepth;
            if (da.texture && [da.texture isKindOfClass:[NVMTLTexture class]]) {
                ZaTextureState* ts = [(NVMTLTexture *)da.texture zaState];
                rpd.depth.texture = ts;
                if (ts) {
                    uint32_t lw = ts->width >> (uint32_t)da.level;
                    uint32_t lh = ts->height >> (uint32_t)da.level;
                    if (lw == 0) lw = 1;
                    if (lh == 0) lh = 1;
                    if (lw > maxW) maxW = lw;
                    if (lh > maxH) maxH = lh;
                    if (ts->sample_count > maxSamples) maxSamples = ts->sample_count;
                }
            }
            if (da.resolveTexture && [da.resolveTexture isKindOfClass:[NVMTLTexture class]]) {
                rpd.depth.resolve_texture = [(NVMTLTexture *)da.resolveTexture zaState];
            }
        }

        MTLRenderPassStencilAttachmentDescriptor* sa = renderPassDescriptor.stencilAttachment;
        if (sa) {
            rpd.stencil.load_action = (uint32_t)sa.loadAction;
            rpd.stencil.store_action = (uint32_t)sa.storeAction;
            rpd.stencil.clear_stencil = sa.clearStencil;
            if (sa.texture && [sa.texture isKindOfClass:[NVMTLTexture class]]) {
                rpd.stencil.texture = [(NVMTLTexture *)sa.texture zaState];
            }
            if (sa.resolveTexture && [sa.resolveTexture isKindOfClass:[NVMTLTexture class]]) {
                rpd.stencil.resolve_texture = [(NVMTLTexture *)sa.resolveTexture zaState];
            }
        }

        rpd.render_target_width = renderPassDescriptor.renderTargetWidth ? (uint32_t)renderPassDescriptor.renderTargetWidth : maxW;
        rpd.render_target_height = renderPassDescriptor.renderTargetHeight ? (uint32_t)renderPassDescriptor.renderTargetHeight : maxH;
        rpd.render_target_array_length = renderPassDescriptor.renderTargetArrayLength ? (uint32_t)renderPassDescriptor.renderTargetArrayLength : 1;
        rpd.sample_count = maxSamples;
    }

    ZaRenderEncoderState* st = za_render_enc_begin(_state, &rpd);
    if (!st) return nil;
    return ZA_OBJC_AUTORELEASE([[NVMTLRenderCommandEncoder alloc] initWithCommandBuffer:self state:st]);
}

- (id<MTLParallelRenderCommandEncoder>)parallelRenderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)renderPassDescriptor {
    if (!_state) return nil;
    return ZA_OBJC_AUTORELEASE([[NVMTLParallelRenderCommandEncoder alloc] initWithCommandBuffer:self descriptor:renderPassDescriptor]);
}

- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    return [self computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
}

- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType {
    if (!_state) return nil;
    ZaComputeEncoderState* st = za_compute_enc_begin(_state, (uint32_t)dispatchType);
    if (!st) return nil;
    return ZA_OBJC_AUTORELEASE([[NVMTLComputeCommandEncoder alloc] initWithCommandBuffer:self state:st]);
}

- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor *)computePassDescriptor {
    MTLDispatchType dt = computePassDescriptor ? computePassDescriptor.dispatchType : MTLDispatchTypeSerial;
    return [self computeCommandEncoderWithDispatchType:dt];
}

- (id<MTLResourceStateCommandEncoder>)resourceStateCommandEncoder {
    if (!_state) return nil;
    return ZA_OBJC_AUTORELEASE([[NVMTLResourceStateCommandEncoder alloc] initWithCommandBuffer:self]);
}

- (id<MTLResourceStateCommandEncoder>)resourceStateCommandEncoderWithDescriptor:(MTLResourceStatePassDescriptor *)resourceStatePassDescriptor {
    (void)resourceStatePassDescriptor;
    return [self resourceStateCommandEncoder];
}

- (id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoder {
    if (!_state) return nil;
    return ZA_OBJC_AUTORELEASE([[NVMTLAccelerationStructureCommandEncoder alloc] initWithCommandBuffer:self]);
}

- (id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoderWithDescriptor:(MTLAccelerationStructurePassDescriptor *)descriptor {
    (void)descriptor;
    return [self accelerationStructureCommandEncoder];
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if (!_state || !event) return;
    if ([event isKindOfClass:[NVMTLSharedEvent class]]) {
        ZaSharedEventState* ev = [(NVMTLSharedEvent *)event zaState];
        if (ev) {
            za_cmd_buffer_encode_wait(_state, ev, value);
        }
    }
}

- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if (!_state || !event) return;
    if ([event isKindOfClass:[NVMTLSharedEvent class]]) {
        ZaSharedEventState* ev = [(NVMTLSharedEvent *)event zaState];
        if (ev) {
            za_cmd_buffer_encode_signal(_state, ev, value);
        }
    }
}

- (void)pushDebugGroup:(NSString *)string {
    (void)string;
}

- (void)popDebugGroup {
}

- (void)useResidencySet:(id<MTLResidencySet>)residencySet API_AVAILABLE(macos(15.0)) {
    (void)residencySet;
}

- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets count:(NSUInteger)count API_AVAILABLE(macos(15.0)) {
    (void)residencySets;
    (void)count;
}

- (id)deadlineProfile { return nil; }
- (void)__waitUntilCompletedAsync:(void (^)(id<MTLCommandBuffer>))handler {
    [self addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        if (handler) handler(cb);
    }];
}
- (void)__waitUntilScheduledAsync:(void (^)(id<MTLCommandBuffer>))handler {
    [self addScheduledHandler:^(id<MTLCommandBuffer> cb) {
        if (handler) handler(cb);
    }];
}
- (void)addPurgedHeap:(id<MTLHeap>)heap { (void)heap; }
- (void)addPurgedResource:(id<MTLResource>)resource { (void)resource; }
- (BOOL)commitAndWaitUntilSubmitted {
    [self commit];
    return YES;
}
- (BOOL)commitAndWaitUntilSubmittedWithDeadline:(uint64_t)deadline {
    (void)deadline;
    return [self commitAndWaitUntilSubmitted];
}
- (void)commitWithDeadline:(uint64_t)deadline {
    (void)deadline;
    [self commit];
}
- (void)encodeConditionalAbortEvent:(id<MTLEvent>)event { (void)event; }
- (void)encodeDashboardFinalizeForResourceGroup:(id)group dashboard:(uint64_t)dashboard value:(uint64_t)value forIndex:(uint64_t)index {
    (void)group; (void)dashboard; (void)value; (void)index;
}
- (void)encodeDashboardFinalizeForResourceGroup:(id)group dashboard:(uint64_t)dashboard values:(const uint64_t*)values indices:(const uint64_t*)indices count:(NSUInteger)count {
    (void)group; (void)dashboard; (void)values; (void)indices; (void)count;
}
- (void)encodeDashboardTagForResourceGroup:(id)group { (void)group; }
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value agentMask:(uint64_t)agentMask {
    (void)agentMask;
    [self encodeSignalEvent:event value:value];
}
- (BOOL)isProfilingEnabled { return _profilingEnabled; }
- (void)setProfilingEnabled:(BOOL)enabled { _profilingEnabled = enabled; }
- (NSDictionary*)profilingResults { return @{}; }
- (void)presentDrawable:(id<MTLDrawable>)drawable options:(NSDictionary*)options {
    (void)options;
    [self presentDrawable:drawable];
}
- (void)setLogs:(id<MTLLogContainer>)logs { _logs = logs; }
- (void)setResponsibleTaskIDs:(const uint32_t*)taskIDs count:(uint32_t)count { (void)taskIDs; (void)count; }
- (BOOL)sharedIndirectionTable { return _sharedIndirectionTable; }
- (void)setSharedIndirectionTable:(BOOL)val { _sharedIndirectionTable = val; }
- (NSMutableDictionary*)userDictionary {
    os_unfair_lock_lock(&_spiLock);
    if (!_userDictionary) _userDictionary = [[NSMutableDictionary alloc] init];
    NSMutableDictionary* d = _userDictionary;
    os_unfair_lock_unlock(&_spiLock);
    return d;
}
- (unsigned long long)protectionOptions { return _protectionOptions; }
- (void)setProtectionOptions:(unsigned long long)options { _protectionOptions = options; }
- (unsigned long long)globalTraceObjectID { return (uint64_t)(uintptr_t)_state; }
- (void)commitAndHold { [self commit]; }
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dispatchType substreamCount:(uint32_t)substreamCount {
    (void)substreamCount;
    return [self computeCommandEncoderWithDispatchType:dispatchType];
}
- (void)encodeSignalEventScheduled:(id<MTLEvent>)event value:(uint64_t)value {
    [self encodeSignalEvent:event value:value];
}
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(uint32_t)timeout {
    (void)timeout;
    [self encodeWaitForEvent:event value:value];
}
- (id)privateData { return _privateData; }
- (void)setPrivateData:(id)data { _privateData = data; }
- (NSUInteger)privateDataOffset { return _privateDataOffset; }
- (void)setPrivateDataOffset:(NSUInteger)off { _privateDataOffset = off; }
- (id)privateLoggingBuffer { return _privateLoggingBuffer; }
- (void)setPrivateLoggingBuffer:(id)buf { _privateLoggingBuffer = buf; }
- (NSUInteger)getListIndex { return 0; }
- (void)configWithCommandBufferDescriptor:(MTLCommandBufferDescriptor*)desc { (void)desc; }
- (void)dropResourceGroups:(const id __unsafe_unretained [])groups count:(NSUInteger)count { (void)groups; (void)count; }
- (void)setResourceGroups:(const id __unsafe_unretained [])groups count:(NSUInteger)count { (void)groups; (void)count; }
- (void)encodeCacheHintTag:(NSUInteger)tag resourceGroups:(const id __unsafe_unretained [])groups count:(NSUInteger)count { (void)tag; (void)groups; (void)count; }
- (void)encodeCacheHintFinalize:(NSUInteger)tag resourceGroups:(const id __unsafe_unretained [])groups count:(NSUInteger)count { (void)tag; (void)groups; (void)count; }
- (id)debugCommandEncoder { return nil; }
- (id)videoCommandEncoder { return nil; }

@end

// ============================================================================
// NVMTLBuffer
// ============================================================================

@implementation NVMTLBuffer {
    NVMTLDevice* _device;
    ZaBufferState* _state;
    NSString* _label;
    id<MTLHeap> _heap;
    void* _standinPtr;
    NSUInteger _standinLength;
    void (^_standinDealloc)(void*, NSUInteger);
    int32_t _responsiblePid;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device state:(ZaBufferState *)state {
    self = [super init];
    if (self) {
        _device = ZA_OBJC_RETAIN(device);
        _state = state;
    }
    return self;
}

- (instancetype)initStandinWithDevice:(NVMTLDevice *)device
                        bytesNoCopy:(void *)pointer
                             length:(NSUInteger)length
                        deallocator:(void (^)(void *pointer, NSUInteger length))deallocator {
    self = [super init];
    if (self) {
        _device = ZA_OBJC_RETAIN(device);
        ZaDeviceState* devState = device ? [device zaState] : nullptr;
        if (devState && length > 0) {
#if __has_feature(objc_arc)
            void* blk = deallocator ? (__bridge_retained void*)[deallocator copy] : nullptr;
#else
            void* blk = deallocator ? (void*)[deallocator copy] : nullptr;
#endif
            _state = za_buffer_create(devState, (uint64_t)length, pointer, 0, true, blk, nullptr);
            if (!_state && blk) {
#if __has_feature(objc_arc)
                void (^releaseBlk)(void*, NSUInteger) = (__bridge_transfer void (^)(void*, NSUInteger))blk;
                (void)releaseBlk;
#else
                [(id)blk release];
#endif
            }
        }
        if (!_state) {
            _standinPtr = pointer;
            _standinLength = length;
            _standinDealloc = [deallocator copy];
        }
    }
    return self;
}

- (void)dealloc {
    if (_state) {
        void (^deallocBlock)(void*, NSUInteger) = nil;
        void* ptr = _state->contents;
        uint64_t len = _state->length;
        if (_state->deallocator_block) {
#if __has_feature(objc_arc)
            deallocBlock = (__bridge_transfer void (^)(void*, NSUInteger))_state->deallocator_block;
#else
            deallocBlock = (void (^)(void*, NSUInteger))_state->deallocator_block;
#endif
            _state->deallocator_block = nullptr;
        }
        za_buffer_destroy(_state);
        _state = nullptr;
        if (deallocBlock) {
            deallocBlock(ptr, (NSUInteger)len);
            ZA_OBJC_RELEASE(deallocBlock);
        }
    } else if (_standinDealloc) {
        void (^deallocBlock)(void*, NSUInteger) = _standinDealloc;
        _standinDealloc = nil;
        deallocBlock(_standinPtr, _standinLength);
        ZA_OBJC_RELEASE(deallocBlock);
    }
    ZA_OBJC_RELEASE(_device);
    _device = nil;
    ZA_OBJC_RELEASE(_label);
    _label = nil;
    ZA_OBJC_RELEASE(_heap);
    _heap = nil;
    ZA_OBJC_SUPER_DEALLOC();
}

- (ZaBufferState *)zaState {
    return _state;
}

- (void)zaSetHeap:(id<MTLHeap>)heap {
    if (_heap != heap) {
        ZA_OBJC_RELEASE(_heap);
        _heap = ZA_OBJC_RETAIN(heap);
    }
}

- (NSString *)label {
    return _label;
}

- (void)setLabel:(NSString *)label {
    if (_label != label) {
        ZA_OBJC_RELEASE(_label);
        _label = [label copy];
    }
}

- (id<MTLDevice>)device {
    return _device;
}

- (MTLCPUCacheMode)cpuCacheMode {
    return _state ? (MTLCPUCacheMode)_state->cpu_cache_mode : MTLCPUCacheModeDefaultCache;
}

- (MTLStorageMode)storageMode {
    return _state ? (MTLStorageMode)_state->storage_mode : MTLStorageModeShared;
}

- (MTLHazardTrackingMode)hazardTrackingMode {
    return _state ? (MTLHazardTrackingMode)_state->hazard_mode : MTLHazardTrackingModeDefault;
}

- (MTLResourceOptions)resourceOptions {
    return _state ? (MTLResourceOptions)_state->resource_options : 0;
}

- (id<MTLHeap>)heap {
    return _heap;
}

- (NSUInteger)heapOffset {
    return _state ? (NSUInteger)_state->heap_offset : 0;
}

- (NSUInteger)allocatedSize {
    if (!_state) return (NSUInteger)_standinLength;
    return _state->alloc.size ? (NSUInteger)_state->alloc.size : (NSUInteger)_state->length;
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    if (!_state) return MTLPurgeableStateNonVolatile;
    uint32_t prev = _state->purgeable_state;
    if (state != MTLPurgeableStateKeepCurrent) {
        _state->purgeable_state = (uint32_t)state;
    }
    return (MTLPurgeableState)prev;
}

- (void)makeAliasable {
    if (_state) {
        _state->aliasable = true;
    }
}

- (BOOL)isAliasable {
    return _state ? (BOOL)_state->aliasable : NO;
}

- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)task_id_token {
    (void)task_id_token;
    return KERN_SUCCESS;
}

- (NSUInteger)length {
    return _state ? (NSUInteger)_state->length : _standinLength;
}

- (void *)contents {
    return _state ? _state->contents : _standinPtr;
}

- (void)didModifyRange:(NSRange)range {
    if (_state) {
        za_buffer_did_modify_range(_state, (uint64_t)range.location, (uint64_t)range.length);
    }
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                    offset:(NSUInteger)offset
                               bytesPerRow:(NSUInteger)bytesPerRow {
    if (!_state || !descriptor) return nil;
    ZaTextureState* ts = za_texture_create_from_buffer(
        _state,
        (uint32_t)descriptor.textureType,
        (uint32_t)descriptor.pixelFormat,
        (uint32_t)descriptor.width,
        (uint32_t)descriptor.height,
        (uint64_t)offset,
        (uint64_t)bytesPerRow);
    if (!ts) return nil;
    NVMTLTexture* tex = [[NVMTLTexture alloc] initWithDevice:_device state:ts];
    [tex zaSetBackingBuffer:self];
    return tex;
}

- (void)addDebugMarker:(NSString *)marker range:(NSRange)range {
    (void)marker;
    (void)range;
}

- (void)removeAllDebugMarkers {
}

- (id<MTLBuffer>)remoteStorageBuffer {
    return nil;
}

- (id<MTLBuffer>)newRemoteBufferViewForDevice:(id<MTLDevice>)device {
    (void)device;
    return nil;
}

- (uint64_t)gpuAddress {
    return _state ? _state->gpu_address : (uint64_t)(uintptr_t)_standinPtr;
}

- (nullable id <MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor *)descriptor
                                            offset:(NSUInteger)offset
                                             error:(__autoreleasing NSError * _Nullable * _Nullable)error API_AVAILABLE(macos(26.0)) {
    (void)descriptor;
    (void)offset;
    if (error) *error = nil;
    return nil;
}

- (MTLBufferSparseTier)sparseBufferTier API_AVAILABLE(macos(26.0)) {
    return MTLBufferSparseTierNone;
}

- (IOSurfaceRef)_aneIOSurface { return _state ? _state->iosurface : nullptr; }
- (IOSurfaceRef)iosurface { return _state ? _state->iosurface : nullptr; }
- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)descriptor offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bytesPerRow bytesPerImage:(NSUInteger)bytesPerImage {
    (void)bytesPerImage;
    return [self newTextureWithDescriptor:descriptor offset:offset bytesPerRow:bytesPerRow];
}
- (id<MTLTexture>)newTiledTextureWithDescriptor:(MTLTextureDescriptor *)descriptor offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bytesPerRow {
    return [self newTextureWithDescriptor:descriptor offset:offset bytesPerRow:bytesPerRow];
}
- (BOOL)isComplete { return YES; }
- (BOOL)isWriteComplete { return YES; }
- (void)waitUntilComplete {}
- (uint64_t)allocationID { return (uint64_t)(uintptr_t)_state; }
- (BOOL)doesAliasResource:(id<MTLResource>)resource { (void)resource; return NO; }
- (BOOL)doesAliasAllResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count { (void)resources; (void)count; return NO; }
- (BOOL)doesAliasAnyResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count { (void)resources; (void)count; return NO; }
- (BOOL)isPurgeable { return _state && _state->purgeable_state != MTLPurgeableStateNonVolatile; }
- (NSUInteger)protectionOptions { return 0; }
- (int)responsibleProcess { return _responsiblePid; }
- (void)setResponsibleProcess:(int)pid { _responsiblePid = pid; }
- (MTLResourceOptions)unfilteredResourceOptions { return _state ? (MTLResourceOptions)_state->resource_options : 0; }
- (NSUInteger)resourceIndex { return 0; }
- (uint64_t)parentGPUAddress { return 0; }
- (void)setParentGPUAddress:(uint64_t)addr { (void)addr; }
- (uint64_t)parentGPUSize { return 0; }
- (void)setParentGPUSize:(uint64_t)sz { (void)sz; }

@end

// ============================================================================
// NVMTLSharedTextureHandle
// ============================================================================

@interface NVMTLSharedTextureHandle : MTLSharedTextureHandle
- (instancetype)initWithDevice:(NVMTLDevice *)device
                     ioSurface:(IOSurfaceRef)ioSurface
                         label:(NSString *)label;
- (IOSurfaceRef)ioSurface;
- (mach_port_t)createMachPort;
@end

@implementation NVMTLSharedTextureHandle {
    NVMTLDevice* _device;
    IOSurfaceRef _ioSurface;
    NSString* _label;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device
                     ioSurface:(IOSurfaceRef)ioSurface
                         label:(NSString *)label {
    self = [super init];
    if (self) {
        _device = ZA_OBJC_RETAIN(device);
        _ioSurface = ioSurface;
        if (_ioSurface) {
            CFRetain(_ioSurface);
        }
        _label = [label copy];
    }
    return self;
}

- (void)dealloc {
    if (_ioSurface) {
        CFRelease(_ioSurface);
        _ioSurface = nullptr;
    }
    ZA_OBJC_RELEASE(_label);
    _label = nil;
    ZA_OBJC_RELEASE(_device);
    _device = nil;
    ZA_OBJC_SUPER_DEALLOC();
}

- (id<MTLDevice>)device {
    return _device;
}

- (NSString *)label {
    return _label;
}

- (IOSurfaceRef)ioSurface {
    return _ioSurface;
}

- (mach_port_t)createMachPort {
    return _ioSurface ? IOSurfaceCreateMachPort(_ioSurface) : MACH_PORT_NULL;
}

+ (BOOL)supportsSecureCoding {
    return YES;
}

- (void)encodeWithCoder:(NSCoder *)coder {
    if (!coder) return;
    uint32_t sid = _ioSurface ? IOSurfaceGetID(_ioSurface) : 0u;
    [coder encodeInt32:(int32_t)sid forKey:@"NVMTLIOSurfaceID"];
    if (_label) {
        [coder encodeObject:_label forKey:@"NVMTLSharedTextureLabel"];
    }
}

- (instancetype)initWithCoder:(NSCoder *)coder {
    if (!coder) return nil;
    uint32_t sid = (uint32_t)[coder decodeInt32ForKey:@"NVMTLIOSurfaceID"];
    IOSurfaceRef surf = sid ? IOSurfaceLookup(sid) : nullptr;
    NSString* lbl = [coder decodeObjectOfClass:[NSString class] forKey:@"NVMTLSharedTextureLabel"];
    self = [self initWithDevice:nil ioSurface:surf label:lbl];
    if (surf) {
        CFRelease(surf);
    }
    return self;
}

@end

// ============================================================================
// NVMTLTexture
// ============================================================================

@implementation NVMTLTexture {
    NVMTLDevice* _device;
    ZaTextureState* _state;
    NSString* _label;
    id<MTLTexture> _parentTexture;
    id<MTLBuffer> _backingBuffer;
    id<MTLHeap> _heap;
    MTLTextureSwizzleChannels _swizzle;
    int32_t _responsiblePid;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device state:(ZaTextureState *)state {
    self = [super init];
    if (self) {
        _device = ZA_OBJC_RETAIN(device);
        _state = state;
        _swizzle = MTLTextureSwizzleChannelsMake(
            MTLTextureSwizzleRed, MTLTextureSwizzleGreen,
            MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha);
    }
    return self;
}

- (void)dealloc {
    if (_state) {
        za_texture_destroy(_state);
        _state = nullptr;
    }
    ZA_OBJC_RELEASE(_device);
    _device = nil;
    ZA_OBJC_RELEASE(_label);
    _label = nil;
    ZA_OBJC_RELEASE(_parentTexture);
    _parentTexture = nil;
    ZA_OBJC_RELEASE(_backingBuffer);
    _backingBuffer = nil;
    ZA_OBJC_RELEASE(_heap);
    _heap = nil;
    ZA_OBJC_SUPER_DEALLOC();
}

- (ZaTextureState *)zaState {
    return _state;
}

- (void)zaSetParentTexture:(id<MTLTexture>)parent {
    if (_parentTexture != parent) {
        ZA_OBJC_RELEASE(_parentTexture);
        _parentTexture = ZA_OBJC_RETAIN(parent);
    }
}

- (void)zaSetBackingBuffer:(id<MTLBuffer>)buffer {
    if (_backingBuffer != buffer) {
        ZA_OBJC_RELEASE(_backingBuffer);
        _backingBuffer = ZA_OBJC_RETAIN(buffer);
    }
}

- (void)zaSetHeap:(id<MTLHeap>)heap {
    if (_heap != heap) {
        ZA_OBJC_RELEASE(_heap);
        _heap = ZA_OBJC_RETAIN(heap);
    }
}

- (NSString *)label {
    return _label;
}

- (void)setLabel:(NSString *)label {
    if (_label != label) {
        ZA_OBJC_RELEASE(_label);
        _label = [label copy];
    }
}

- (id<MTLDevice>)device {
    return _device;
}

- (MTLCPUCacheMode)cpuCacheMode {
    return _state ? (MTLCPUCacheMode)_state->cpu_cache_mode : MTLCPUCacheModeDefaultCache;
}

- (MTLStorageMode)storageMode {
    return _state ? (MTLStorageMode)_state->storage_mode : MTLStorageModePrivate;
}

- (MTLHazardTrackingMode)hazardTrackingMode {
    return _state ? (MTLHazardTrackingMode)_state->hazard_mode : MTLHazardTrackingModeDefault;
}

- (MTLResourceOptions)resourceOptions {
    return _state ? (MTLResourceOptions)_state->resource_options : 0;
}

- (id<MTLHeap>)heap {
    return _heap;
}

- (NSUInteger)heapOffset {
    return _state ? (NSUInteger)_state->heap_offset : 0;
}

- (NSUInteger)allocatedSize {
    return _state ? (NSUInteger)_state->allocated_size : 0;
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    if (!_state) return MTLPurgeableStateNonVolatile;
    uint32_t prev = _state->purgeable_state;
    if (state != MTLPurgeableStateKeepCurrent) {
        _state->purgeable_state = (uint32_t)state;
    }
    return (MTLPurgeableState)prev;
}

- (void)makeAliasable {
    if (_state) {
        _state->aliasable = true;
    }
}

- (BOOL)isAliasable {
    return _state ? (BOOL)_state->aliasable : NO;
}

- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)task_id_token {
    (void)task_id_token;
    return KERN_SUCCESS;
}

- (id<MTLResource>)rootResource {
    id<MTLTexture> p = _parentTexture;
    while (p) {
        id<MTLTexture> next = p.parentTexture;
        if (!next) {
            id<MTLBuffer> b = p.buffer;
            return b ? (id<MTLResource>)b : (id<MTLResource>)p;
        }
        p = next;
    }
    if (_backingBuffer) return _backingBuffer;
    return self;
}

- (id<MTLTexture>)parentTexture {
    return _parentTexture;
}

- (NSUInteger)parentRelativeLevel {
    return _state ? (NSUInteger)_state->parent_rel_level : 0;
}

- (NSUInteger)parentRelativeSlice {
    return _state ? (NSUInteger)_state->parent_rel_slice : 0;
}

- (id<MTLBuffer>)buffer {
    return _backingBuffer;
}

- (NSUInteger)bufferOffset {
    return _state ? (NSUInteger)_state->buffer_offset : 0;
}

- (NSUInteger)bufferBytesPerRow {
    return _state ? (NSUInteger)_state->buffer_bytes_per_row : 0;
}

- (IOSurfaceRef)iosurface {
    return _state ? _state->iosurface : nullptr;
}

- (NSUInteger)iosurfacePlane {
    return _state ? (NSUInteger)_state->iosurface_plane : 0;
}

- (MTLTextureType)textureType {
    return _state ? (MTLTextureType)_state->texture_type : MTLTextureType2D;
}

- (MTLPixelFormat)pixelFormat {
    return _state ? (MTLPixelFormat)_state->pixel_format : MTLPixelFormatInvalid;
}

- (NSUInteger)width {
    return _state ? (NSUInteger)_state->width : 0;
}

- (NSUInteger)height {
    return _state ? (NSUInteger)_state->height : 0;
}

- (NSUInteger)depth {
    return _state ? (NSUInteger)_state->depth : 0;
}

- (NSUInteger)mipmapLevelCount {
    return _state ? (NSUInteger)_state->mip_levels : 1;
}

- (NSUInteger)sampleCount {
    return _state ? (NSUInteger)_state->sample_count : 1;
}

- (NSUInteger)arrayLength {
    return _state ? (NSUInteger)_state->array_length : 1;
}

- (MTLTextureUsage)usage {
    return _state ? (MTLTextureUsage)_state->usage : MTLTextureUsageShaderRead;
}

- (BOOL)isShareable {
    return _state ? (BOOL)_state->shareable : NO;
}

- (BOOL)isFramebufferOnly {
    return _state ? (BOOL)_state->framebuffer_only : NO;
}

- (NSUInteger)firstMipmapInTail {
    return _state ? (NSUInteger)_state->mip_levels : 0;
}

- (NSUInteger)tailSizeInBytes {
    return 0;
}

- (BOOL)isSparse {
    return _state ? (BOOL)_state->is_sparse : NO;
}

- (BOOL)allowGPUOptimizedContents {
    return YES;
}

- (MTLTextureCompressionType)compressionType {
    return MTLTextureCompressionTypeLossless;
}

- (MTLTextureSwizzleChannels)swizzle {
    return _swizzle;
}

- (MTLResourceID)gpuResourceID {
    return za_make_resource_id(_state ? _state->gpu_resource_id : 0);
}

- (MTLTextureSparseTier)sparseTextureTier API_AVAILABLE(macos(26.0)) {
    return MTLTextureSparseTierNone;
}

- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
   bytesPerImage:(NSUInteger)bytesPerImage
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level
           slice:(NSUInteger)slice {
    if (!_state || !pixelBytes) return;
    za_texture_get_bytes(
        _state, pixelBytes,
        (uint64_t)bytesPerRow, (uint64_t)bytesPerImage,
        (uint32_t)region.origin.x, (uint32_t)region.origin.y, (uint32_t)region.origin.z,
        (uint32_t)region.size.width, (uint32_t)region.size.height, (uint32_t)region.size.depth,
        (uint32_t)level, (uint32_t)slice);
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage {
    if (!_state || !pixelBytes) return;
    za_texture_replace_region(
        _state,
        (uint32_t)region.origin.x, (uint32_t)region.origin.y, (uint32_t)region.origin.z,
        (uint32_t)region.size.width, (uint32_t)region.size.height, (uint32_t)region.size.depth,
        (uint32_t)level, (uint32_t)slice,
        pixelBytes, (uint64_t)bytesPerRow, (uint64_t)bytesPerImage);
}

- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level {
    [self getBytes:pixelBytes
       bytesPerRow:bytesPerRow
     bytesPerImage:0
        fromRegion:region
       mipmapLevel:level
             slice:0];
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow {
    [self replaceRegion:region
            mipmapLevel:level
                  slice:0
              withBytes:pixelBytes
            bytesPerRow:bytesPerRow
          bytesPerImage:0];
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat {
    if (!_state) return nil;
    ZaTextureState* view = za_texture_create_view(
        _state, (uint32_t)pixelFormat, _state->texture_type,
        0, _state->mip_levels, 0, _state->array_length);
    if (!view) return nil;
    NVMTLTexture* tex = [[NVMTLTexture alloc] initWithDevice:_device state:view];
    [tex zaSetParentTexture:self];
    return tex;
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                    textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange
                                         slices:(NSRange)sliceRange {
    if (!_state) return nil;
    ZaTextureState* view = za_texture_create_view(
        _state, (uint32_t)pixelFormat, (uint32_t)textureType,
        (uint32_t)levelRange.location, (uint32_t)levelRange.length,
        (uint32_t)sliceRange.location, (uint32_t)sliceRange.length);
    if (!view) return nil;
    NVMTLTexture* tex = [[NVMTLTexture alloc] initWithDevice:_device state:view];
    [tex zaSetParentTexture:self];
    return tex;
}

- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pixelFormat
                                    textureType:(MTLTextureType)textureType
                                         levels:(NSRange)levelRange
                                         slices:(NSRange)sliceRange
                                        swizzle:(MTLTextureSwizzleChannels)swizzle {
    NVMTLTexture* tex = (NVMTLTexture *)[self newTextureViewWithPixelFormat:pixelFormat
                                                                textureType:textureType
                                                                     levels:levelRange
                                                                     slices:sliceRange];
    if (tex) {
        tex->_swizzle = swizzle;
    }
    return tex;
}

- (id<MTLTexture>)newTextureViewWithDescriptor:(MTLTextureViewDescriptor *)descriptor API_AVAILABLE(macos(26.0)) {
    if (!descriptor) return nil;
    return [self newTextureViewWithPixelFormat:descriptor.pixelFormat
                                   textureType:descriptor.textureType
                                        levels:descriptor.levelRange
                                        slices:descriptor.sliceRange
                                       swizzle:descriptor.swizzle];
}

- (MTLSharedTextureHandle *)newSharedTextureHandle {
    if (!_state || !_state->iosurface) return nil;
    NVMTLSharedTextureHandle* handle = [[NVMTLSharedTextureHandle alloc]
        initWithDevice:_device
             ioSurface:(IOSurfaceRef)_state->iosurface
                 label:_label];
    return ZA_OBJC_AUTORELEASE(handle);
}

- (id<MTLTexture>)remoteStorageTexture {
    return nil;
}

- (id<MTLTexture>)newRemoteTextureViewForDevice:(id<MTLDevice>)device {
    (void)device;
    return nil;
}

- (NSUInteger)colorSpaceConversionMatrix { return 0; }
- (NSInteger)compressionFeedback { return 0; }
- (NSUInteger)compressionFootprint { return 0; }
- (void)didModifyData {}
- (uint64_t)gpuHandle { return _state ? _state->gpu_resource_id : (uint64_t)(uintptr_t)_state; }
- (BOOL)isCompressed { return NO; }
- (BOOL)isDrawable { return _state && _state->iosurface != nullptr; }
- (NSUInteger)numFaces {
    if (!_state) return 1;
    return (_state->texture_type == MTLTextureTypeCube || _state->texture_type == MTLTextureTypeCubeArray) ? 6u : 1u;
}
- (NSUInteger)rotation { return 0; }
- (NSUInteger)sparseSurfaceDefaultValue { return 0; }
- (uint32_t)swizzleKey { return 0; }
- (BOOL)isComplete { return YES; }
- (BOOL)isWriteComplete { return YES; }
- (void)waitUntilComplete {}
- (uint64_t)allocationID { return (uint64_t)(uintptr_t)_state; }
- (BOOL)doesAliasResource:(id<MTLResource>)resource { (void)resource; return NO; }
- (BOOL)doesAliasAllResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count { (void)resources; (void)count; return NO; }
- (BOOL)doesAliasAnyResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count { (void)resources; (void)count; return NO; }
- (BOOL)isPurgeable { return _state && _state->purgeable_state != MTLPurgeableStateNonVolatile; }
- (NSUInteger)protectionOptions { return 0; }
- (int)responsibleProcess { return _responsiblePid; }
- (void)setResponsibleProcess:(int)pid { _responsiblePid = pid; }
- (MTLResourceOptions)unfilteredResourceOptions { return _state ? (MTLResourceOptions)_state->resource_options : 0; }
- (uint64_t)uniqueIdentifier { return (uint64_t)(uintptr_t)_state; }
- (BOOL)canGenerateMipmapLevels { return NO; }
- (void)generateMipmapLevel:(NSUInteger)level slice:(NSUInteger)slice { (void)level; (void)slice; }
- (uint64_t)gpuAddress { return _state ? _state->gpu_resource_id : 0; }
- (NSUInteger)resourceIndex { return 0; }
- (NSInteger)writeAccessPattern { return 0; }

@end

// ============================================================================
// NVMTLHeap
// ============================================================================

@implementation NVMTLHeap {
    NVMTLDevice* _device;
    ZaHeapState* _state;
    NSString* _label;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device state:(ZaHeapState *)state {
    self = [super init];
    if (self) {
        _device = ZA_OBJC_RETAIN(device);
        _state = state;
    }
    return self;
}

- (void)dealloc {
    if (_state) {
        za_heap_destroy(_state);
        _state = nullptr;
    }
    ZA_OBJC_RELEASE(_device);
    _device = nil;
    ZA_OBJC_RELEASE(_label);
    _label = nil;
    ZA_OBJC_SUPER_DEALLOC();
}

- (ZaHeapState *)zaState {
    return _state;
}

- (NSString *)label {
    return _label;
}

- (void)setLabel:(NSString *)label {
    if (_label != label) {
        ZA_OBJC_RELEASE(_label);
        _label = [label copy];
    }
}

- (id<MTLDevice>)device {
    return _device;
}

- (MTLStorageMode)storageMode {
    return _state ? (MTLStorageMode)_state->storage_mode : MTLStorageModePrivate;
}

- (MTLCPUCacheMode)cpuCacheMode {
    return _state ? (MTLCPUCacheMode)_state->cpu_cache_mode : MTLCPUCacheModeDefaultCache;
}

- (MTLHazardTrackingMode)hazardTrackingMode {
    return _state ? (MTLHazardTrackingMode)_state->hazard_mode : MTLHazardTrackingModeDefault;
}

- (MTLResourceOptions)resourceOptions {
    return _state ? (MTLResourceOptions)_state->resource_options : 0;
}

- (NSUInteger)size {
    return _state ? (NSUInteger)_state->size : 0;
}

- (NSUInteger)usedSize {
    return _state ? (NSUInteger)_state->used_size : 0;
}

- (NSUInteger)allocatedSize API_AVAILABLE(macos(15.0)) {
    return _state ? (NSUInteger)_state->size : 0;
}

- (NSUInteger)currentAllocatedSize {
    return _state ? (NSUInteger)_state->size : 0;
}

- (MTLHeapType)type {
    return _state ? (MTLHeapType)_state->type : MTLHeapTypeAutomatic;
}

- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment {
    if (!_state) return 0;
    uint64_t align = alignment ? (uint64_t)alignment : 64ULL;
    SpinGuard g(_state->lock);
    uint64_t aligned = za_align_up(_state->used_size, align);
    if (aligned >= _state->size) return 0;
    return (NSUInteger)(_state->size - aligned);
}

- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    if (!_state || !_device) return nil;
    uint64_t offset = 0;
    {
        SpinGuard g(_state->lock);
        uint64_t aligned = za_align_up(_state->used_size, 256ULL);
        if (aligned + length > _state->size) return nil;
        offset = aligned;
        _state->used_size = aligned + length;
    }
    return [self newBufferWithLength:length options:options offset:(NSUInteger)offset];
}

- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length
                             options:(MTLResourceOptions)options
                              offset:(NSUInteger)offset {
    if (!_state || !_device) return nil;
    ZaDeviceState* devState = [_device zaState];
    ZaBufferState* bs = za_buffer_create(devState, (uint64_t)length, nullptr, (uint32_t)options, false, nullptr, nullptr);
    if (!bs) return nil;
    bs->heap = _state;
    bs->heap_offset = (uint64_t)offset;
    NVMTLBuffer* buf = [[NVMTLBuffer alloc] initWithDevice:_device state:bs];
    [buf zaSetHeap:self];
    return buf;
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor {
    if (!_state || !_device || !descriptor) return nil;
    uint64_t bpp = za_bytes_per_pixel_approx(descriptor.pixelFormat);
    uint64_t estSize = (uint64_t)descriptor.width * (uint64_t)descriptor.height *
                       (uint64_t)descriptor.depth * (uint64_t)descriptor.arrayLength * bpp;
    if (estSize < 256) estSize = 256;
    uint64_t offset = 0;
    {
        SpinGuard g(_state->lock);
        uint64_t aligned = za_align_up(_state->used_size, 4096ULL);
        if (aligned + estSize <= _state->size) {
            offset = aligned;
            _state->used_size = aligned + estSize;
        }
    }
    return [self newTextureWithDescriptor:descriptor offset:(NSUInteger)offset];
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor offset:(NSUInteger)offset {
    if (!_state || !_device || !descriptor) return nil;
    ZaDeviceState* devState = [_device zaState];
    ZaTextureState* ts = za_texture_create(
        devState,
        (uint32_t)descriptor.textureType,
        (uint32_t)descriptor.pixelFormat,
        (uint32_t)descriptor.width,
        (uint32_t)descriptor.height,
        (uint32_t)descriptor.depth,
        (uint32_t)descriptor.mipmapLevelCount,
        (uint32_t)descriptor.sampleCount,
        (uint32_t)descriptor.arrayLength,
        (uint32_t)descriptor.usage,
        (uint32_t)descriptor.resourceOptions,
        _state,
        (uint64_t)offset);
    if (!ts) return nil;
    NVMTLTexture* tex = [[NVMTLTexture alloc] initWithDevice:_device state:ts];
    [tex zaSetHeap:self];
    return tex;
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    if (!_state) return MTLPurgeableStateNonVolatile;
    uint32_t prev = _state->purgeable_state;
    if (state != MTLPurgeableStateKeepCurrent) {
        _state->purgeable_state = (uint32_t)state;
    }
    return (MTLPurgeableState)prev;
}

- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size {
    if (!_state || !_device) return nil;
    ZaDeviceState* devState = [_device zaState];
    ZaBufferState* bs = za_buffer_create(devState, size ? size : 256, nullptr, (uint32_t)_state->resource_options, false, nullptr, nullptr);
    if (!bs) return nil;
    bs->heap = _state;
    return [[NVMTLAccelerationStructure alloc] initWithDevice:_device state:bs size:size];
}

- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size offset:(NSUInteger)offset {
    if (!_state || !_device) return nil;
    ZaDeviceState* devState = [_device zaState];
    ZaBufferState* bs = za_buffer_create(devState, size ? size : 256, nullptr, (uint32_t)_state->resource_options, false, nullptr, nullptr);
    if (!bs) return nil;
    bs->heap = _state;
    bs->heap_offset = (uint64_t)offset;
    return [[NVMTLAccelerationStructure alloc] initWithDevice:_device state:bs size:size];
}

- (id<MTLAccelerationStructure>)newAccelerationStructureWithDescriptor:(MTLAccelerationStructureDescriptor *)descriptor {
    (void)descriptor;
    return [self newAccelerationStructureWithSize:4096];
}

- (id<MTLAccelerationStructure>)newAccelerationStructureWithDescriptor:(MTLAccelerationStructureDescriptor *)descriptor
                                                                offset:(NSUInteger)offset {
    (void)descriptor;
    return [self newAccelerationStructureWithSize:4096 offset:offset];
}

- (NSString *)formattedDescription:(NSUInteger)depth {
    (void)depth;
    return [NSString stringWithFormat:@"<NVMTLHeap %p size=%llu>", self, (unsigned long long)(_state ? _state->size : 0ULL)];
}
- (NSUInteger)memoryPoolId { return 0; }
- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size offset:(NSUInteger)offset resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newAccelerationStructureWithSize:size offset:offset];
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newAccelerationStructureWithSize:size];
}
- (MTLResourceOptions)unfilteredResourceOptions { return _state ? (MTLResourceOptions)_state->resource_options : 0; }
- (uint64_t)gpuAddress { return 0; }
- (NSUInteger)protectionOptions { return 0; }

@end

// ============================================================================
// NVMTLSamplerState & NVMTLDepthStencilState
// ============================================================================

@implementation NVMTLSamplerState {
    NVMTLDevice* _device;
    ZaSamplerState* _state;
    NSString* _label;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device state:(ZaSamplerState *)state label:(NSString *)label {
    self = [super init];
    if (self) {
        _device = ZA_OBJC_RETAIN(device);
        _state = state;
        _label = [label copy];
    }
    return self;
}

- (void)dealloc {
    if (_state) {
        za_sampler_destroy(_state);
        _state = nullptr;
    }
    ZA_OBJC_RELEASE(_device);
    _device = nil;
    ZA_OBJC_RELEASE(_label);
    _label = nil;
    ZA_OBJC_SUPER_DEALLOC();
}

- (ZaSamplerState *)zaState {
    return _state;
}

- (NSString *)label {
    return _label;
}

- (id<MTLDevice>)device {
    return _device;
}

- (MTLResourceID)gpuResourceID {
    return za_make_resource_id(_state ? _state->gpu_resource_id : 0);
}

- (MTLPixelFormat)pixelFormat { return MTLPixelFormatInvalid; }

@end

@implementation NVMTLDepthStencilState {
    NVMTLDevice* _device;
    ZaDepthStencilState* _state;
    NSString* _label;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device state:(ZaDepthStencilState *)state label:(NSString *)label {
    self = [super init];
    if (self) {
        _device = ZA_OBJC_RETAIN(device);
        _state = state;
        _label = [label copy];
    }
    return self;
}

- (void)dealloc {
    if (_state) {
        za_dss_destroy(_state);
        _state = nullptr;
    }
    ZA_OBJC_RELEASE(_device);
    _device = nil;
    ZA_OBJC_RELEASE(_label);
    _label = nil;
    ZA_OBJC_SUPER_DEALLOC();
}

- (ZaDepthStencilState *)zaState {
    return _state;
}

- (NSString *)label {
    return _label;
}

- (id<MTLDevice>)device {
    return _device;
}

- (BOOL)readsDepth {
    return _state ? (BOOL)_state->reads_depth : NO;
}

- (BOOL)writesDepth {
    return _state ? (BOOL)_state->writes_depth : NO;
}

- (BOOL)readsStencil {
    return _state ? (BOOL)_state->reads_stencil : NO;
}

- (BOOL)writesStencil {
    return _state ? (BOOL)_state->writes_stencil : NO;
}

- (MTLResourceID)gpuResourceID API_AVAILABLE(macos(26.0)) {
    return za_make_resource_id((uint64_t)(uintptr_t)_state);
}

- (uint64_t)uniqueIdentifier { return (uint64_t)(uintptr_t)_state; }
- (NSUInteger)resourceIndex { return 0; }

@end

// ============================================================================
// NVMTLArgumentEncoder
// ============================================================================

namespace {
struct ZaArgSlot {
    uint32_t index;
    uint32_t offset;
    uint32_t size;
    uint32_t array_len;
};
} // namespace

@implementation NVMTLArgumentEncoder {
    NVMTLDevice* _device;
    NSString* _label;
    id<MTLBuffer> _argBuffer;
    NSUInteger _argOffset;
    ZaArgSlot* _slots;
    uint32_t _slotCount;
    NSUInteger _encodedLength;
    NSUInteger _alignment;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device arguments:(NSArray<MTLArgumentDescriptor *> *)arguments {
    self = [super init];
    if (self) {
        _device = ZA_OBJC_RETAIN(device);
        _alignment = 16;
        uint32_t count = arguments ? (uint32_t)arguments.count : 0;
        _slotCount = count;
        if (count > 0) {
            _slots = (ZaArgSlot *)std::calloc(count, sizeof(ZaArgSlot));
            uint32_t cursor = 0;
            for (uint32_t i = 0; i < count; ++i) {
                MTLArgumentDescriptor* desc = arguments[i];
                uint32_t arrLen = (desc && desc.arrayLength > 0) ? (uint32_t)desc.arrayLength : 1;
                uint32_t elemSize = 8;
                uint32_t elemAlign = 8;
                if (desc) {
                    switch (desc.dataType) {
                        case MTLDataTypeFloat4:
                        case MTLDataTypeInt4:
                        case MTLDataTypeUInt4:
                            elemSize = 16; elemAlign = 16; break;
                        case MTLDataTypeFloat4x4:
                            elemSize = 64; elemAlign = 16; break;
                        case MTLDataTypeFloat3x3:
                            elemSize = 48; elemAlign = 16; break;
                        case MTLDataTypeHalf:
                        case MTLDataTypeShort:
                        case MTLDataTypeUShort:
                            elemSize = 2; elemAlign = 2; break;
                        case MTLDataTypeChar:
                        case MTLDataTypeUChar:
                        case MTLDataTypeBool:
                            elemSize = 1; elemAlign = 1; break;
                        case MTLDataTypeFloat:
                        case MTLDataTypeInt:
                        case MTLDataTypeUInt:
                            elemSize = 4; elemAlign = 4; break;
                        default:
                            elemSize = 8; elemAlign = 8; break;
                    }
                }
                cursor = (cursor + elemAlign - 1u) & ~(elemAlign - 1u);
                _slots[i].index = desc ? (uint32_t)desc.index : i;
                _slots[i].offset = cursor;
                _slots[i].size = elemSize;
                _slots[i].array_len = arrLen;
                cursor += elemSize * arrLen;
            }
            _encodedLength = (cursor + 15u) & ~15u;
            if (_encodedLength == 0) _encodedLength = 64;
        } else {
            _encodedLength = 64;
        }
    }
    return self;
}

- (void)dealloc {
    if (_slots) {
        std::free(_slots);
        _slots = nullptr;
    }
    ZA_OBJC_RELEASE(_device);
    _device = nil;
    ZA_OBJC_RELEASE(_label);
    _label = nil;
    ZA_OBJC_RELEASE(_argBuffer);
    _argBuffer = nil;
    ZA_OBJC_SUPER_DEALLOC();
}

- (const ZaArgSlot *)zaFindSlot:(NSUInteger)index {
    for (uint32_t i = 0; i < _slotCount; ++i) {
        if (_slots[i].index == (uint32_t)index) return &_slots[i];
    }
    if (index < _slotCount) return &_slots[index];
    return nullptr;
}

- (uint8_t *)zaPtrForIndex:(NSUInteger)index sizeOut:(uint32_t *)outSize {
    if (!_argBuffer) return nullptr;
    void* base = _argBuffer.contents;
    if (!base) return nullptr;
    NSUInteger bufLen = _argBuffer.length;
    const ZaArgSlot* slot = [self zaFindSlot:index];
    uint32_t off = slot ? slot->offset : (uint32_t)(index * 8);
    uint32_t sz = slot ? slot->size : 8;
    NSUInteger totalOff = _argOffset + (NSUInteger)off;
    if (totalOff + sz > bufLen) return nullptr;
    if (outSize) *outSize = sz;
    return (uint8_t *)base + totalOff;
}

- (id<MTLDevice>)device {
    return _device;
}

- (NSString *)label {
    return _label;
}

- (void)setLabel:(NSString *)label {
    if (_label != label) {
        ZA_OBJC_RELEASE(_label);
        _label = [label copy];
    }
}

- (NSUInteger)encodedLength {
    return _encodedLength;
}

- (NSUInteger)alignment {
    return _alignment;
}

- (void)setArgumentBuffer:(id<MTLBuffer>)argumentBuffer offset:(NSUInteger)offset {
    if (_argBuffer != argumentBuffer) {
        ZA_OBJC_RELEASE(_argBuffer);
        _argBuffer = ZA_OBJC_RETAIN(argumentBuffer);
    }
    _argOffset = offset;
}

- (void)setArgumentBuffer:(id<MTLBuffer>)argumentBuffer
               startOffset:(NSUInteger)startOffset
              arrayElement:(NSUInteger)arrayElement {
    if (_argBuffer != argumentBuffer) {
        ZA_OBJC_RELEASE(_argBuffer);
        _argBuffer = ZA_OBJC_RETAIN(argumentBuffer);
    }
    _argOffset = startOffset + arrayElement * _encodedLength;
}

- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    uint8_t* dst = [self zaPtrForIndex:index sizeOut:nullptr];
    if (!dst) return;
    uint64_t val = 0;
    if (buffer) {
        uint64_t base = za_extract_resource_id(buffer);
        if (base == 0 && [buffer respondsToSelector:@selector(gpuAddress)]) {
            base = buffer.gpuAddress;
        }
        val = base + (uint64_t)offset;
    }
    memcpy(dst, &val, sizeof(val));
}

- (void)setBuffers:(const id <MTLBuffer> __nullable [__nonnull])buffers offsets:(const NSUInteger [__nonnull])offsets withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setBuffer:(buffers ? buffers[i] : nil)
                 offset:(offsets ? offsets[i] : 0)
                atIndex:(range.location + i)];
    }
}

- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    uint8_t* dst = [self zaPtrForIndex:index sizeOut:nullptr];
    if (!dst) return;
    uint64_t val = za_extract_resource_id(texture);
    memcpy(dst, &val, sizeof(val));
}

- (void)setTextures:(const id <MTLTexture> __nullable [__nonnull])textures withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setTexture:(textures ? textures[i] : nil) atIndex:(range.location + i)];
    }
}

- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    uint8_t* dst = [self zaPtrForIndex:index sizeOut:nullptr];
    if (!dst) return;
    uint64_t val = za_extract_resource_id(sampler);
    memcpy(dst, &val, sizeof(val));
}

- (void)setSamplerStates:(const id <MTLSamplerState> __nullable [__nonnull])samplers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setSamplerState:(samplers ? samplers[i] : nil) atIndex:(range.location + i)];
    }
}

- (void *)constantDataAtIndex:(NSUInteger)index {
    return [self zaPtrForIndex:index sizeOut:nullptr];
}

- (id<MTLArgumentEncoder>)newArgumentEncoderForBufferAtIndex:(NSUInteger)index {
    (void)index;
    return [[NVMTLArgumentEncoder alloc] initWithDevice:_device arguments:nil];
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipeline atIndex:(NSUInteger)index {
    uint8_t* dst = [self zaPtrForIndex:index sizeOut:nullptr];
    if (!dst) return;
    uint64_t val = za_extract_resource_id(pipeline);
    memcpy(dst, &val, sizeof(val));
}

- (void)setRenderPipelineStates:(const id <MTLRenderPipelineState> __nullable [__nonnull])pipelines withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setRenderPipelineState:(pipelines ? pipelines[i] : nil) atIndex:(range.location + i)];
    }
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipeline atIndex:(NSUInteger)index {
    uint8_t* dst = [self zaPtrForIndex:index sizeOut:nullptr];
    if (!dst) return;
    uint64_t val = za_extract_resource_id(pipeline);
    memcpy(dst, &val, sizeof(val));
}

- (void)setComputePipelineStates:(const id <MTLComputePipelineState> __nullable [__nonnull])pipelines withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setComputePipelineState:(pipelines ? pipelines[i] : nil) atIndex:(range.location + i)];
    }
}

- (void)setIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer atIndex:(NSUInteger)index {
    uint8_t* dst = [self zaPtrForIndex:index sizeOut:nullptr];
    if (!dst) return;
    uint64_t val = indirectCommandBuffer ? indirectCommandBuffer.gpuResourceID._impl : 0;
    memcpy(dst, &val, sizeof(val));
}

- (void)setIndirectCommandBuffers:(const id <MTLIndirectCommandBuffer> __nullable [__nonnull])buffers withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setIndirectCommandBuffer:(buffers ? buffers[i] : nil) atIndex:(range.location + i)];
    }
}

- (void)setAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atIndex:(NSUInteger)index {
    uint8_t* dst = [self zaPtrForIndex:index sizeOut:nullptr];
    if (!dst) return;
    uint64_t val = accelerationStructure ? accelerationStructure.gpuResourceID._impl : 0;
    memcpy(dst, &val, sizeof(val));
}

- (void)setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)visibleFunctionTable atIndex:(NSUInteger)index {
    uint8_t* dst = [self zaPtrForIndex:index sizeOut:nullptr];
    if (!dst) return;
    uint64_t val = visibleFunctionTable ? visibleFunctionTable.gpuResourceID._impl : 0;
    memcpy(dst, &val, sizeof(val));
}

- (void)setVisibleFunctionTables:(const id <MTLVisibleFunctionTable> __nullable [__nonnull])visibleFunctionTables withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setVisibleFunctionTable:(visibleFunctionTables ? visibleFunctionTables[i] : nil) atIndex:(range.location + i)];
    }
}

- (void)setIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atIndex:(NSUInteger)index {
    uint8_t* dst = [self zaPtrForIndex:index sizeOut:nullptr];
    if (!dst) return;
    uint64_t val = intersectionFunctionTable ? intersectionFunctionTable.gpuResourceID._impl : 0;
    memcpy(dst, &val, sizeof(val));
}

- (void)setIntersectionFunctionTables:(const id <MTLIntersectionFunctionTable> __nullable [__nonnull])intersectionFunctionTables withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setIntersectionFunctionTable:(intersectionFunctionTables ? intersectionFunctionTables[i] : nil) atIndex:(range.location + i)];
    }
}

- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState atIndex:(NSUInteger)index API_AVAILABLE(macos(26.0)) {
    uint8_t* dst = [self zaPtrForIndex:index sizeOut:nullptr];
    if (!dst) return;
    uint64_t val = depthStencilState ? (uint64_t)(uintptr_t)ZA_OBJC_BRIDGE_VOID(depthStencilState) : 0;
    memcpy(dst, &val, sizeof(val));
}

- (void)setDepthStencilStates:(const id<MTLDepthStencilState> __nullable [__nonnull])depthStencilStates withRange:(NSRange)range API_AVAILABLE(macos(26.0)) {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setDepthStencilState:(depthStencilStates ? depthStencilStates[i] : nil) atIndex:(range.location + i)];
    }
}

- (id)layout { return nil; }

@end

// ============================================================================
// NVMTLIndirectCommandBuffer & NVMTLIndirectCommand
// ============================================================================

namespace {
struct ZaIndirectSlot {
    uint64_t render_pso;
    uint64_t compute_pso;
    uint64_t vert_addrs[32];
    uint64_t frag_addrs[32];
    uint64_t kern_addrs[32];
    uint32_t vert_strides[32];
    uint32_t kind; // 0 = empty, 1 = draw, 2 = drawIndexed, 3 = dispatchThreadgroups, 4 = dispatchThreads
    uint32_t p0, p1, p2, p3, p4, p5;
    uint64_t index_addr;
    uint32_t index_type;
    MTLSize tg_count;
    MTLSize tg_size;
};
} // namespace

@interface NVMTLIndirectCommand : NSObject <MTLIndirectRenderCommand, MTLIndirectComputeCommand>
- (instancetype)initWithSlot:(ZaIndirectSlot *)slot;
@end

@implementation NVMTLIndirectCommand {
    ZaIndirectSlot* _slot;
}

- (instancetype)initWithSlot:(ZaIndirectSlot *)slot {
    self = [super init];
    if (self) {
        _slot = slot;
    }
    return self;
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    if (_slot) _slot->render_pso = za_extract_resource_id(pipelineState);
}

- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_slot && index < 32) {
        _slot->vert_addrs[index] = buffer ? (za_extract_resource_id(buffer) + offset) : 0;
        _slot->vert_strides[index] = 0;
    }
}

- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (_slot && index < 32) {
        _slot->vert_addrs[index] = buffer ? (za_extract_resource_id(buffer) + offset) : 0;
        _slot->vert_strides[index] = (uint32_t)stride;
    }
}

- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_slot && index < 32) {
        _slot->frag_addrs[index] = buffer ? (za_extract_resource_id(buffer) + offset) : 0;
    }
}

- (void)setObjectBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    (void)buffer; (void)offset; (void)index;
}

- (void)setMeshBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    (void)buffer; (void)offset; (void)index;
}

- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    (void)length; (void)index;
}

- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
         patchStart:(NSUInteger)patchStart
         patchCount:(NSUInteger)patchCount
patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
      instanceCount:(NSUInteger)instanceCount
       baseInstance:(NSUInteger)baseInstance
tessellationFactorBuffer:(id<MTLBuffer>)buffer
tessellationFactorBufferOffset:(NSUInteger)offset
tessellationFactorBufferInstanceStride:(NSUInteger)instanceStride {
    (void)numberOfPatchControlPoints; (void)patchStart; (void)patchCount;
    (void)patchIndexBuffer; (void)patchIndexBufferOffset;
    (void)instanceCount; (void)baseInstance;
    (void)buffer; (void)offset; (void)instanceStride;
}

- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
                patchStart:(NSUInteger)patchStart
                patchCount:(NSUInteger)patchCount
          patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
    patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
   controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
             instanceCount:(NSUInteger)instanceCount
              baseInstance:(NSUInteger)baseInstance
tessellationFactorBuffer:(id<MTLBuffer>)buffer
tessellationFactorBufferOffset:(NSUInteger)offset
tessellationFactorBufferInstanceStride:(NSUInteger)instanceStride {
    (void)numberOfPatchControlPoints; (void)patchStart; (void)patchCount;
    (void)patchIndexBuffer; (void)patchIndexBufferOffset;
    (void)controlPointIndexBuffer; (void)controlPointIndexBufferOffset;
    (void)instanceCount; (void)baseInstance;
    (void)buffer; (void)offset; (void)instanceStride;
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    if (!_slot) return;
    _slot->kind = 1;
    _slot->p0 = (uint32_t)primitiveType;
    _slot->p1 = (uint32_t)vertexStart;
    _slot->p2 = (uint32_t)vertexCount;
    _slot->p3 = (uint32_t)instanceCount;
    _slot->p4 = (uint32_t)baseInstance;
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    if (!_slot) return;
    _slot->kind = 2;
    _slot->p0 = (uint32_t)primitiveType;
    _slot->p1 = (uint32_t)indexCount;
    _slot->index_type = (uint32_t)indexType;
    _slot->index_addr = indexBuffer ? (za_extract_resource_id(indexBuffer) + indexBufferOffset) : 0;
    _slot->p2 = (uint32_t)instanceCount;
    _slot->p3 = (uint32_t)(int32_t)baseVertex;
    _slot->p4 = (uint32_t)baseInstance;
}

- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid
 threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
   threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    (void)threadgroupsPerGrid;
    (void)threadsPerObjectThreadgroup;
    (void)threadsPerMeshThreadgroup;
}

- (void)drawMeshThreads:(MTLSize)threadsPerGrid
threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    (void)threadsPerGrid;
    (void)threadsPerObjectThreadgroup;
    (void)threadsPerMeshThreadgroup;
}

- (void)setBarrier {
}

- (void)clearBarrier {
}

- (void)setDepthStencilState:(nullable id<MTLDepthStencilState>)depthStencilState API_AVAILABLE(macos(26.0)) {
    (void)depthStencilState;
}

- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp API_AVAILABLE(macos(26.0)) {
    (void)depthBias; (void)slopeScale; (void)clamp;
}

- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode API_AVAILABLE(macos(26.0)) {
    (void)depthClipMode;
}

- (void)setCullMode:(MTLCullMode)cullMode API_AVAILABLE(macos(26.0)) {
    (void)cullMode;
}

- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding API_AVAILABLE(macos(26.0)) {
    (void)frontFacingWinding;
}

- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode API_AVAILABLE(macos(26.0)) {
    (void)fillMode;
}

- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height {
    (void)width; (void)height;
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipelineState {
    if (_slot) _slot->compute_pso = za_extract_resource_id(pipelineState);
}

- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_slot && index < 32) {
        _slot->kern_addrs[index] = buffer ? (za_extract_resource_id(buffer) + offset) : 0;
    }
}

- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    (void)stride;
    [self setKernelBuffer:buffer offset:offset atIndex:index];
}

- (void)concurrentDispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (!_slot) return;
    _slot->kind = 3;
    _slot->tg_count = threadgroupsPerGrid;
    _slot->tg_size = threadsPerThreadgroup;
}

- (void)concurrentDispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (!_slot) return;
    _slot->kind = 4;
    _slot->tg_count = threadsPerGrid;
    _slot->tg_size = threadsPerThreadgroup;
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    (void)length; (void)index;
}

- (void)setStageInRegion:(MTLRegion)region {
    (void)region;
}

- (void)reset {
    if (_slot) {
        memset(_slot, 0, sizeof(ZaIndirectSlot));
    }
}

@end

@implementation NVMTLIndirectCommandBuffer {
    NVMTLDevice* _device;
    NSString* _label;
    MTLIndirectCommandBufferDescriptor* _descriptor;
    NSUInteger _maxCount;
    MTLResourceOptions _options;
    ZaIndirectSlot* _slots;
    uint32_t _purgeable;
    BOOL _aliasable;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device
                    descriptor:(MTLIndirectCommandBufferDescriptor *)descriptor
               maxCommandCount:(NSUInteger)maxCount
                       options:(MTLResourceOptions)options {
    self = [super init];
    if (self) {
        _device = ZA_OBJC_RETAIN(device);
        _descriptor = [descriptor copy];
        _maxCount = maxCount;
        _options = options;
        _purgeable = MTLPurgeableStateNonVolatile;
        if (maxCount > 0) {
            _slots = (ZaIndirectSlot *)za_zalloc_aligned(maxCount * sizeof(ZaIndirectSlot), 64);
        }
    }
    return self;
}

- (void)dealloc {
    if (_slots) {
        za_free_aligned(_slots);
        _slots = nullptr;
    }
    ZA_OBJC_RELEASE(_device);
    _device = nil;
    ZA_OBJC_RELEASE(_label);
    _label = nil;
    ZA_OBJC_RELEASE(_descriptor);
    _descriptor = nil;
    ZA_OBJC_SUPER_DEALLOC();
}

- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label {
    if (_label != label) {
        ZA_OBJC_RELEASE(_label);
        _label = [label copy];
    }
}
- (id<MTLDevice>)device { return _device; }
- (MTLCPUCacheMode)cpuCacheMode { return (MTLCPUCacheMode)(_options & 0xF); }
- (MTLStorageMode)storageMode { return (MTLStorageMode)((_options >> 4) & 0xF); }
- (MTLHazardTrackingMode)hazardTrackingMode { return (MTLHazardTrackingMode)((_options >> 8) & 0x3); }
- (MTLResourceOptions)resourceOptions { return _options; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (NSUInteger)allocatedSize { return _maxCount * sizeof(ZaIndirectSlot); }

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    uint32_t prev = _purgeable;
    if (state != MTLPurgeableStateKeepCurrent) _purgeable = (uint32_t)state;
    return (MTLPurgeableState)prev;
}

- (void)makeAliasable { _aliasable = YES; }
- (BOOL)isAliasable { return _aliasable; }

- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)task_id_token {
    (void)task_id_token;
    return KERN_SUCCESS;
}

- (NSUInteger)size {
    return _maxCount;
}

- (MTLResourceID)gpuResourceID {
    return za_make_resource_id((uint64_t)(uintptr_t)_slots);
}

- (void)resetWithRange:(NSRange)range {
    if (!_slots) return;
    NSUInteger end = range.location + range.length;
    if (end > _maxCount) end = _maxCount;
    for (NSUInteger i = range.location; i < end; ++i) {
        memset(&_slots[i], 0, sizeof(ZaIndirectSlot));
    }
}

- (id<MTLIndirectRenderCommand>)indirectRenderCommandAtIndex:(NSUInteger)commandIndex {
    if (!_slots || commandIndex >= _maxCount) return nil;
    return ZA_OBJC_AUTORELEASE([[NVMTLIndirectCommand alloc] initWithSlot:&_slots[commandIndex]]);
}

- (id<MTLIndirectComputeCommand>)indirectComputeCommandAtIndex:(NSUInteger)commandIndex {
    if (!_slots || commandIndex >= _maxCount) return nil;
    return ZA_OBJC_AUTORELEASE([[NVMTLIndirectCommand alloc] initWithSlot:&_slots[commandIndex]]);
}

- (uint64_t)uniqueIdentifier { return (uint64_t)(uintptr_t)_slots; }
- (void)getHeader:(void**)header headerSize:(NSUInteger*)size {
    if (header) *header = _slots;
    if (size) *size = _slots ? (_maxCount * sizeof(ZaIndirectSlot)) : 0;
}
- (uint64_t)gpuHandle { return (uint64_t)(uintptr_t)_slots; }

@end

// ============================================================================
// NVMTLAccelerationStructure, Visible & Intersection Function Tables
// ============================================================================

@implementation NVMTLAccelerationStructure {
    NSUInteger _asSize;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device state:(ZaBufferState *)state size:(NSUInteger)size {
    self = [super initWithDevice:device state:state];
    if (self) {
        _asSize = size;
    }
    return self;
}

- (NSUInteger)size {
    return _asSize;
}

- (MTLResourceID)gpuResourceID {
    ZaBufferState* bs = [self zaState];
    return za_make_resource_id(bs ? bs->gpu_address : 0);
}

@end

@implementation NVMTLVisibleFunctionTable {
    NVMTLDevice* _device;
    NSString* _label;
    NSMutableArray* _functions;
    NSUInteger _count;
    uint32_t _purgeable;
    BOOL _aliasable;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLVisibleFunctionTableDescriptor *)descriptor {
    self = [super init];
    if (self) {
        _device = ZA_OBJC_RETAIN(device);
        _count = descriptor ? descriptor.functionCount : 0;
        _purgeable = MTLPurgeableStateNonVolatile;
        _functions = [[NSMutableArray alloc] initWithCapacity:_count];
        for (NSUInteger i = 0; i < _count; ++i) {
            [_functions addObject:[NSNull null]];
        }
    }
    return self;
}

- (void)dealloc {
    ZA_OBJC_RELEASE(_device);
    _device = nil;
    ZA_OBJC_RELEASE(_label);
    _label = nil;
    ZA_OBJC_RELEASE(_functions);
    _functions = nil;
    ZA_OBJC_SUPER_DEALLOC();
}

- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label {
    if (_label != label) {
        ZA_OBJC_RELEASE(_label);
        _label = [label copy];
    }
}
- (id<MTLDevice>)device { return _device; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLStorageMode)storageMode { return MTLStorageModePrivate; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeDefault; }
- (MTLResourceOptions)resourceOptions { return MTLResourceStorageModePrivate; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (NSUInteger)allocatedSize { return _count * sizeof(uint64_t); }

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    uint32_t prev = _purgeable;
    if (state != MTLPurgeableStateKeepCurrent) _purgeable = (uint32_t)state;
    return (MTLPurgeableState)prev;
}

- (void)makeAliasable { _aliasable = YES; }
- (BOOL)isAliasable { return _aliasable; }

- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)task_id_token {
    (void)task_id_token;
    return KERN_SUCCESS;
}

- (MTLResourceID)gpuResourceID {
    return za_make_resource_id((uint64_t)(uintptr_t)ZA_OBJC_BRIDGE_VOID(self));
}

- (void)setFunction:(id<MTLFunctionHandle>)function atIndex:(NSUInteger)index {
    if (index < _functions.count) {
        _functions[index] = function ? (id)function : [NSNull null];
    }
}

- (void)setFunctions:(const id <MTLFunctionHandle> __nullable [__nonnull])functions withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setFunction:(functions ? functions[i] : nil) atIndex:(range.location + i)];
    }
}

@end

@implementation NVMTLIntersectionFunctionTable {
    NVMTLDevice* _device;
    NSString* _label;
    NSMutableArray* _functions;
    NSUInteger _count;
    uint32_t _purgeable;
    BOOL _aliasable;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLIntersectionFunctionTableDescriptor *)descriptor {
    self = [super init];
    if (self) {
        _device = ZA_OBJC_RETAIN(device);
        _count = descriptor ? descriptor.functionCount : 0;
        _purgeable = MTLPurgeableStateNonVolatile;
        _functions = [[NSMutableArray alloc] initWithCapacity:_count];
        for (NSUInteger i = 0; i < _count; ++i) {
            [_functions addObject:[NSNull null]];
        }
    }
    return self;
}

- (void)dealloc {
    ZA_OBJC_RELEASE(_device);
    _device = nil;
    ZA_OBJC_RELEASE(_label);
    _label = nil;
    ZA_OBJC_RELEASE(_functions);
    _functions = nil;
    ZA_OBJC_SUPER_DEALLOC();
}

- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label {
    if (_label != label) {
        ZA_OBJC_RELEASE(_label);
        _label = [label copy];
    }
}
- (id<MTLDevice>)device { return _device; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLStorageMode)storageMode { return MTLStorageModePrivate; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeDefault; }
- (MTLResourceOptions)resourceOptions { return MTLResourceStorageModePrivate; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (NSUInteger)allocatedSize { return _count * sizeof(uint64_t); }

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    uint32_t prev = _purgeable;
    if (state != MTLPurgeableStateKeepCurrent) _purgeable = (uint32_t)state;
    return (MTLPurgeableState)prev;
}

- (void)makeAliasable { _aliasable = YES; }
- (BOOL)isAliasable { return _aliasable; }

- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)task_id_token {
    (void)task_id_token;
    return KERN_SUCCESS;
}

- (MTLResourceID)gpuResourceID {
    return za_make_resource_id((uint64_t)(uintptr_t)ZA_OBJC_BRIDGE_VOID(self));
}

- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    (void)buffer; (void)offset; (void)index;
}

- (void)setBuffers:(const id <MTLBuffer> __nullable [__nonnull])buffers offsets:(const NSUInteger [__nonnull])offsets withRange:(NSRange)range {
    (void)buffers; (void)offsets; (void)range;
}

- (void)setFunction:(id<MTLFunctionHandle>)function atIndex:(NSUInteger)index {
    if (index < _functions.count) {
        _functions[index] = function ? (id)function : [NSNull null];
    }
}

- (void)setFunctions:(const id <MTLFunctionHandle> __nullable [__nonnull])functions withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setFunction:(functions ? functions[i] : nil) atIndex:(range.location + i)];
    }
}

- (void)setOpaqueTriangleIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature atIndex:(NSUInteger)index {
    (void)signature; (void)index;
}

- (void)setOpaqueTriangleIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature withRange:(NSRange)range {
    (void)signature; (void)range;
}

- (void)setOpaqueCurveIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature atIndex:(NSUInteger)index {
    (void)signature; (void)index;
}

- (void)setOpaqueCurveIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature withRange:(NSRange)range {
    (void)signature; (void)range;
}

- (void)setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)functionTable atBufferIndex:(NSUInteger)bufferIndex {
    (void)functionTable; (void)bufferIndex;
}

- (void)setVisibleFunctionTables:(const id <MTLVisibleFunctionTable> __nullable [__nonnull])functionTables withBufferRange:(NSRange)bufferRange {
    (void)functionTables; (void)bufferRange;
}

@end

// ============================================================================
// NVMTLCounter, NVMTLCounterSet, NVMTLCounterSampleBuffer
// ============================================================================

@implementation NVMTLCounter {
    NSString* _name;
}

- (instancetype)initWithName:(NSString *)name {
    self = [super init];
    if (self) {
        _name = [name copy];
    }
    return self;
}

- (void)dealloc {
    ZA_OBJC_RELEASE(_name);
    _name = nil;
    ZA_OBJC_SUPER_DEALLOC();
}

- (NSString *)name {
    return _name;
}

@end

@implementation NVMTLCounterSet {
    NSString* _name;
    NSArray<id<MTLCounter>>* _counters;
}

- (instancetype)initWithName:(NSString *)name counters:(NSArray<id<MTLCounter>> *)counters {
    self = [super init];
    if (self) {
        _name = [name copy];
        _counters = [counters copy];
    }
    return self;
}

- (void)dealloc {
    ZA_OBJC_RELEASE(_name);
    _name = nil;
    ZA_OBJC_RELEASE(_counters);
    _counters = nil;
    ZA_OBJC_SUPER_DEALLOC();
}

- (NSString *)name {
    return _name;
}

- (NSArray<id<MTLCounter>> *)counters {
    return _counters;
}

@end

@implementation NVMTLCounterSampleBuffer {
    NVMTLDevice* _device;
    NSString* _label;
    NSUInteger _sampleCount;
    uint64_t* _samples;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLCounterSampleBufferDescriptor *)descriptor {
    self = [super init];
    if (self) {
        _device = ZA_OBJC_RETAIN(device);
        _label = descriptor ? [descriptor.label copy] : nil;
        _sampleCount = descriptor ? descriptor.sampleCount : 0;
        if (_sampleCount > 0) {
            _samples = (uint64_t *)za_zalloc_aligned(_sampleCount * sizeof(uint64_t), 64);
        }
    }
    return self;
}

- (void)dealloc {
    if (_samples) {
        za_free_aligned(_samples);
        _samples = nullptr;
    }
    ZA_OBJC_RELEASE(_device);
    _device = nil;
    ZA_OBJC_RELEASE(_label);
    _label = nil;
    ZA_OBJC_SUPER_DEALLOC();
}

- (id<MTLDevice>)device {
    return _device;
}

- (NSString *)label {
    return _label;
}

- (NSUInteger)sampleCount {
    return _sampleCount;
}

- (NSData *)resolveCounterRange:(NSRange)range {
    if (!_samples || range.location >= _sampleCount) return [NSData data];
    NSUInteger count = range.length;
    if (range.location + count > _sampleCount) {
        count = _sampleCount - range.location;
    }
    return [NSData dataWithBytes:&_samples[range.location] length:count * sizeof(uint64_t)];
}

@end
