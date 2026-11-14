#import "za_driver_state.hpp"
#import <objc/runtime.h>
#include <os/lock.h>

namespace zenada {
void za_render_enc_set_fill_mode(ZaRenderEncoderState* enc, uint32_t fill_mode) noexcept;
void za_render_enc_set_depth_clip_mode(ZaRenderEncoderState* enc, uint32_t depth_clip_mode) noexcept;
void za_render_enc_set_depth_bounds(ZaRenderEncoderState* enc, float min_bound, float max_bound) noexcept;
void za_render_enc_set_line_width(ZaRenderEncoderState* enc, float width) noexcept;
void za_render_enc_set_buffer_offset(ZaRenderEncoderState* enc, uint32_t stage, uint64_t offset, uint32_t stride, uint32_t index) noexcept;
void za_compute_enc_set_buffer_offset(ZaComputeEncoderState* enc, uint64_t offset, uint32_t index) noexcept;
void za_blit_generate_mipmaps(ZaBlitEncoderState* enc, ZaTextureState* tex);
void za_blit_synchronize_resource(ZaBlitEncoderState* enc, ZaBufferState* buf, ZaTextureState* tex);
} // namespace zenada

namespace {

static Class s_cls_buf = nil;
static Class s_cls_tex = nil;
static Class s_cls_samp = nil;
static Class s_cls_dss = nil;
static Class s_cls_rpso = nil;
static Class s_cls_cpso = nil;

static inline zenada::ZaBufferState* za_unwrap_buffer(id<MTLBuffer> buf) noexcept {
    if (!buf) return nullptr;
    if (__builtin_expect(!s_cls_buf, 0)) s_cls_buf = objc_lookUpClass("NVMTLBuffer");
    if (__builtin_expect(object_getClass((id)buf) == s_cls_buf, 1)) {
        return [(NVMTLBuffer *)buf zaState];
    }
    if ([buf respondsToSelector:@selector(zaState)]) {
        return [(NVMTLBuffer *)buf zaState];
    }
    return nullptr;
}

static inline zenada::ZaTextureState* za_unwrap_texture(id<MTLTexture> tex) noexcept {
    if (!tex) return nullptr;
    if (__builtin_expect(!s_cls_tex, 0)) s_cls_tex = objc_lookUpClass("NVMTLTexture");
    if (__builtin_expect(object_getClass((id)tex) == s_cls_tex, 1)) {
        return [(NVMTLTexture *)tex zaState];
    }
    if ([tex respondsToSelector:@selector(zaState)]) {
        return [(NVMTLTexture *)tex zaState];
    }
    return nullptr;
}

static inline zenada::ZaSamplerState* za_unwrap_sampler(id<MTLSamplerState> samp) noexcept {
    if (!samp) return nullptr;
    if (__builtin_expect(!s_cls_samp, 0)) s_cls_samp = objc_lookUpClass("NVMTLSamplerState");
    if (__builtin_expect(object_getClass((id)samp) == s_cls_samp, 1)) {
        return [(NVMTLSamplerState *)samp zaState];
    }
    if ([samp respondsToSelector:@selector(zaState)]) {
        return [(NVMTLSamplerState *)samp zaState];
    }
    return nullptr;
}

static inline zenada::ZaDepthStencilState* za_unwrap_dss(id<MTLDepthStencilState> dss) noexcept {
    if (!dss) return nullptr;
    if (__builtin_expect(!s_cls_dss, 0)) s_cls_dss = objc_lookUpClass("NVMTLDepthStencilState");
    if (__builtin_expect(object_getClass((id)dss) == s_cls_dss, 1)) {
        return [(NVMTLDepthStencilState *)dss zaState];
    }
    if ([dss respondsToSelector:@selector(zaState)]) {
        return [(NVMTLDepthStencilState *)dss zaState];
    }
    return nullptr;
}

static inline zenada::ZaRenderPipelineState* za_unwrap_rpso(id<MTLRenderPipelineState> pso) noexcept {
    if (!pso) return nullptr;
    if (__builtin_expect(!s_cls_rpso, 0)) s_cls_rpso = objc_lookUpClass("NVMTLRenderPipelineState");
    if (__builtin_expect(object_getClass((id)pso) == s_cls_rpso, 1)) {
        return [(NVMTLRenderPipelineState *)pso zaState];
    }
    if ([pso respondsToSelector:@selector(zaState)]) {
        return [(NVMTLRenderPipelineState *)pso zaState];
    }
    return nullptr;
}

static inline zenada::ZaComputePipelineState* za_unwrap_cpso(id<MTLComputePipelineState> pso) noexcept {
    if (!pso) return nullptr;
    if (__builtin_expect(!s_cls_cpso, 0)) s_cls_cpso = objc_lookUpClass("NVMTLComputePipelineState");
    if (__builtin_expect(object_getClass((id)pso) == s_cls_cpso, 1)) {
        return [(NVMTLComputePipelineState *)pso zaState];
    }
    if ([pso respondsToSelector:@selector(zaState)]) {
        return [(NVMTLComputePipelineState *)pso zaState];
    }
    return nullptr;
}

static inline uint32_t za_cull_from_mtl(MTLCullMode mode) noexcept {
    switch (mode) {
        case MTLCullModeFront: return VK_CULL_MODE_FRONT_BIT;
        case MTLCullModeBack: return VK_CULL_MODE_BACK_BIT;
        case MTLCullModeNone:
        default: return VK_CULL_MODE_NONE;
    }
}

static inline uint32_t za_front_face_from_mtl(MTLWinding winding) noexcept {
    return (winding == MTLWindingClockwise)
               ? static_cast<uint32_t>(VK_FRONT_FACE_CLOCKWISE)
               : static_cast<uint32_t>(VK_FRONT_FACE_COUNTER_CLOCKWISE);
}

static inline uint32_t za_prim_from_mtl(MTLPrimitiveType pt) noexcept {
    return static_cast<uint32_t>(pt);
}

static inline uint32_t za_index_from_mtl(MTLIndexType it) noexcept {
    return static_cast<uint32_t>(it);
}

static inline uint64_t za_next_trace_id(NVMTLDevice* dev, void* fallback) noexcept {
    if (dev) {
        zenada::ZaDeviceState* ds = [dev zaState];
        if (ds) {
            return ds->next_trace_id.fetch_add(1ULL, std::memory_order_relaxed);
        }
    }
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fallback));
}

static inline void za_fill_render_pass_desc(
    MTLRenderPassDescriptor* descriptor,
    zenada::ZaRenderPassDesc* out_desc) noexcept
{
    memset(out_desc, 0, sizeof(*out_desc));
    if (!descriptor) return;

    out_desc->render_target_width = static_cast<uint32_t>(descriptor.renderTargetWidth);
    out_desc->render_target_height = static_cast<uint32_t>(descriptor.renderTargetHeight);
    out_desc->render_target_array_length = static_cast<uint32_t>(descriptor.renderTargetArrayLength);
    out_desc->sample_count = 1u;

    for (NSUInteger i = 0; i < 8; ++i) {
        MTLRenderPassColorAttachmentDescriptor* att = descriptor.colorAttachments[i];
        if (!att || !att.texture) continue;
        zenada::ZaTextureState* tex = za_unwrap_texture(att.texture);
        out_desc->colors[i].texture = tex;
        out_desc->colors[i].resolve_texture = za_unwrap_texture(att.resolveTexture);
        out_desc->colors[i].load_action = static_cast<uint32_t>(att.loadAction);
        out_desc->colors[i].store_action = static_cast<uint32_t>(att.storeAction);
        out_desc->colors[i].clear_color[0] = att.clearColor.red;
        out_desc->colors[i].clear_color[1] = att.clearColor.green;
        out_desc->colors[i].clear_color[2] = att.clearColor.blue;
        out_desc->colors[i].clear_color[3] = att.clearColor.alpha;
        if (tex && tex->sample_count > out_desc->sample_count) {
            out_desc->sample_count = tex->sample_count;
        }
    }

    if (descriptor.depthAttachment && descriptor.depthAttachment.texture) {
        MTLRenderPassDepthAttachmentDescriptor* datt = descriptor.depthAttachment;
        out_desc->depth.texture = za_unwrap_texture(datt.texture);
        out_desc->depth.resolve_texture = za_unwrap_texture(datt.resolveTexture);
        out_desc->depth.load_action = static_cast<uint32_t>(datt.loadAction);
        out_desc->depth.store_action = static_cast<uint32_t>(datt.storeAction);
        out_desc->depth.clear_depth = datt.clearDepth;
    }

    if (descriptor.stencilAttachment && descriptor.stencilAttachment.texture) {
        MTLRenderPassStencilAttachmentDescriptor* satt = descriptor.stencilAttachment;
        out_desc->stencil.texture = za_unwrap_texture(satt.texture);
        out_desc->stencil.resolve_texture = za_unwrap_texture(satt.resolveTexture);
        out_desc->stencil.load_action = static_cast<uint32_t>(satt.loadAction);
        out_desc->stencil.store_action = static_cast<uint32_t>(satt.storeAction);
        out_desc->stencil.clear_stencil = satt.clearStencil;
    }
}

} // namespace

// ============================================================================
// NVMTLRenderCommandEncoder
// ============================================================================

@implementation NVMTLRenderCommandEncoder {
    NVMTLCommandBuffer* _cb;
    NVMTLDevice* _device;
    zenada::ZaRenderEncoderState* _state;
    NSString* _label;
    uint64_t _traceID;
    BOOL _ended;
}

- (instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)cb state:(zenada::ZaRenderEncoderState *)state {
    self = [super init];
    if (self) {
        _cb = cb;
        _device = [cb zaDevice];
        _state = state;
        _traceID = za_next_trace_id(_device, (__bridge void *)self);
        _ended = NO;
    }
    return self;
}

- (void)dealloc {
    if (_state && !_ended && !_state->ended) {
        zenada::za_render_enc_end(_state);
    }
}

- (id<MTLDevice>)device {
    return _device;
}

- (id<MTLCommandBuffer>)commandBuffer {
    return _cb;
}

- (NSString *)label {
    return _label;
}

- (void)setLabel:(NSString *)label {
    _label = [label copy];
}

- (unsigned long long)globalTraceObjectID {
    return _traceID;
}

- (NSUInteger)tileWidth {
    return 32;
}

- (NSUInteger)tileHeight {
    return 32;
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    if (_state) {
        zenada::za_render_enc_end(_state);
    }
}

- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages API_AVAILABLE(macos(26.0), ios(26.0)) {
    (void)afterQueueStages;
    (void)beforeStages;
    if (_state && _state->cb) {
        zenada::za_hazard_flush_barriers(_state->cb);
    }
}

- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    if (_state) zenada::za_render_enc_set_pso(_state, za_unwrap_rpso(pipelineState));
}

- (void)setViewport:(MTLViewport)viewport {
    if (!_state) return;
    VkViewport vp = {
        static_cast<float>(viewport.originX),
        static_cast<float>(viewport.originY),
        static_cast<float>(viewport.width),
        static_cast<float>(viewport.height),
        static_cast<float>(viewport.znear),
        static_cast<float>(viewport.zfar)
    };
    zenada::za_render_enc_set_viewports(_state, &vp, 1u);
}

- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count {
    if (!_state || !viewports || count == 0) return;
    if (count > 16) count = 16;
    VkViewport vps[16];
    for (NSUInteger i = 0; i < count; ++i) {
        vps[i] = {
            static_cast<float>(viewports[i].originX),
            static_cast<float>(viewports[i].originY),
            static_cast<float>(viewports[i].width),
            static_cast<float>(viewports[i].height),
            static_cast<float>(viewports[i].znear),
            static_cast<float>(viewports[i].zfar)
        };
    }
    zenada::za_render_enc_set_viewports(_state, vps, static_cast<uint32_t>(count));
}

- (void)setScissorRect:(MTLScissorRect)rect {
    if (!_state) return;
    VkRect2D r = {
        {static_cast<int32_t>(rect.x), static_cast<int32_t>(rect.y)},
        {static_cast<uint32_t>(rect.width), static_cast<uint32_t>(rect.height)}
    };
    zenada::za_render_enc_set_scissors(_state, &r, 1u);
}

- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count {
    if (!_state || !scissorRects || count == 0) return;
    if (count > 16) count = 16;
    VkRect2D rects[16];
    for (NSUInteger i = 0; i < count; ++i) {
        rects[i] = {
            {static_cast<int32_t>(scissorRects[i].x), static_cast<int32_t>(scissorRects[i].y)},
            {static_cast<uint32_t>(scissorRects[i].width), static_cast<uint32_t>(scissorRects[i].height)}
        };
    }
    zenada::za_render_enc_set_scissors(_state, rects, static_cast<uint32_t>(count));
}

- (void)setCullMode:(MTLCullMode)cullMode {
    if (_state) zenada::za_render_enc_set_cull(_state, za_cull_from_mtl(cullMode));
}

- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    if (_state) zenada::za_render_enc_set_front_face(_state, za_front_face_from_mtl(frontFacingWinding));
}

- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {
    if (_state) zenada::za_render_enc_set_depth_clip_mode(_state, static_cast<uint32_t>(depthClipMode));
}

- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    if (_state) zenada::za_render_enc_set_depth_bias(_state, depthBias, slopeScale, clamp);
}

- (void)setDepthTestMinBound:(float)minBound maxBound:(float)maxBound API_AVAILABLE(macos(26.0), ios(26.0)) {
    if (_state) zenada::za_render_enc_set_depth_bounds(_state, minBound, maxBound);
}

- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode {
    if (_state) zenada::za_render_enc_set_fill_mode(_state, static_cast<uint32_t>(fillMode));
}

- (void)setLineWidth:(float)width {
    if (_state) zenada::za_render_enc_set_line_width(_state, width);
}

- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    if (_state) zenada::za_render_enc_set_blend_color(_state, red, green, blue, alpha);
}

- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState {
    if (_state) zenada::za_render_enc_set_dss(_state, za_unwrap_dss(depthStencilState));
}

- (void)setStencilReferenceValue:(uint32_t)referenceValue {
    if (_state) zenada::za_render_enc_set_stencil_ref(_state, referenceValue, referenceValue);
}

- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue backReferenceValue:(uint32_t)backReferenceValue {
    if (_state) zenada::za_render_enc_set_stencil_ref(_state, frontReferenceValue, backReferenceValue);
}

- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset {
    (void)mode;
    (void)offset;
}

- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex { (void)storeAction; (void)colorAttachmentIndex; }
- (void)setDepthStoreAction:(MTLStoreAction)storeAction { (void)storeAction; }
- (void)setStencilStoreAction:(MTLStoreAction)storeAction { (void)storeAction; }
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions atIndex:(NSUInteger)colorAttachmentIndex { (void)storeActionOptions; (void)colorAttachmentIndex; }
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions { (void)storeActionOptions; }
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions { (void)storeActionOptions; }
- (void)setColorAttachmentMap:(MTLLogicalToPhysicalColorAttachmentMap *)mapping API_AVAILABLE(macos(26.0), ios(26.0)) { (void)mapping; }
- (void)setVertexAmplificationCount:(NSUInteger)count viewMappings:(const MTLVertexAmplificationViewMapping *)viewMappings { (void)count; (void)viewMappings; }
- (void)setProvokingVertexMode:(NSUInteger)mode { (void)mode; }
- (void)setPrimitiveRestartEnabled:(BOOL)enabled index:(NSUInteger)index { (void)enabled; (void)index; }
- (void)setDepthCleared {}
- (void)setStencilCleared {}

// --- Stage 0: Vertex ---
- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_bytes(_state, 0u, bytes, static_cast<uint32_t>(length), 0u, static_cast<uint32_t>(index));
}
- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_bytes(_state, 0u, bytes, static_cast<uint32_t>(length), static_cast<uint32_t>(stride), static_cast<uint32_t>(index));
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_buffer(_state, 0u, za_unwrap_buffer(buffer), offset, 0u, static_cast<uint32_t>(index));
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_buffer(_state, 0u, za_unwrap_buffer(buffer), offset, static_cast<uint32_t>(stride), static_cast<uint32_t>(index));
}
- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_buffer_offset(_state, 0u, offset, 0u, static_cast<uint32_t>(index));
}
- (void)setVertexBufferOffset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_buffer_offset(_state, 0u, offset, static_cast<uint32_t>(stride), static_cast<uint32_t>(index));
}
- (void)setVertexBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range {
    if (!_state || !buffers || !offsets) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_buffer(_state, 0u, za_unwrap_buffer(buffers[i]), offsets[i], 0u, static_cast<uint32_t>(range.location + i));
    }
}
- (void)setVertexBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger [])offsets attributeStrides:(const NSUInteger [])strides withRange:(NSRange)range {
    if (!_state || !buffers || !offsets || !strides) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_buffer(_state, 0u, za_unwrap_buffer(buffers[i]), offsets[i], static_cast<uint32_t>(strides[i]), static_cast<uint32_t>(range.location + i));
    }
}
- (void)setVertexTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_texture(_state, 0u, za_unwrap_texture(texture), static_cast<uint32_t>(index));
}
- (void)setVertexTextures:(const id<MTLTexture> __unsafe_unretained [])textures withRange:(NSRange)range {
    if (!_state || !textures) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_texture(_state, 0u, za_unwrap_texture(textures[i]), static_cast<uint32_t>(range.location + i));
    }
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_sampler(_state, 0u, za_unwrap_sampler(sampler), 0.0f, 1000.0f, static_cast<uint32_t>(index));
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_sampler(_state, 0u, za_unwrap_sampler(sampler), lodMinClamp, lodMaxClamp, static_cast<uint32_t>(index));
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers withRange:(NSRange)range {
    if (!_state || !samplers) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_sampler(_state, 0u, za_unwrap_sampler(samplers[i]), 0.0f, 1000.0f, static_cast<uint32_t>(range.location + i));
    }
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers lodMinClamps:(const float [])lodMinClamps lodMaxClamps:(const float [])lodMaxClamps withRange:(NSRange)range {
    if (!_state || !samplers || !lodMinClamps || !lodMaxClamps) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_sampler(_state, 0u, za_unwrap_sampler(samplers[i]), lodMinClamps[i], lodMaxClamps[i], static_cast<uint32_t>(range.location + i));
    }
}
- (void)setVertexVisibleFunctionTable:(id<MTLVisibleFunctionTable>)functionTable atBufferIndex:(NSUInteger)bufferIndex { (void)functionTable; (void)bufferIndex; }
- (void)setVertexVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained [])functionTables withBufferRange:(NSRange)range { (void)functionTables; (void)range; }
- (void)setVertexIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex { (void)intersectionFunctionTable; (void)bufferIndex; }
- (void)setVertexIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> __unsafe_unretained [])intersectionFunctionTables withBufferRange:(NSRange)range { (void)intersectionFunctionTables; (void)range; }
- (void)setVertexAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    if (_state) zenada::za_render_enc_set_buffer(_state, 0u, za_unwrap_buffer((id<MTLBuffer>)accelerationStructure), 0u, 0u, static_cast<uint32_t>(bufferIndex));
}

// --- Stage 1: Fragment ---
- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_bytes(_state, 1u, bytes, static_cast<uint32_t>(length), 0u, static_cast<uint32_t>(index));
}
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_buffer(_state, 1u, za_unwrap_buffer(buffer), offset, 0u, static_cast<uint32_t>(index));
}
- (void)setFragmentBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_buffer_offset(_state, 1u, offset, 0u, static_cast<uint32_t>(index));
}
- (void)setFragmentBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range {
    if (!_state || !buffers || !offsets) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_buffer(_state, 1u, za_unwrap_buffer(buffers[i]), offsets[i], 0u, static_cast<uint32_t>(range.location + i));
    }
}
- (void)setFragmentTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_texture(_state, 1u, za_unwrap_texture(texture), static_cast<uint32_t>(index));
}
- (void)setFragmentTextures:(const id<MTLTexture> __unsafe_unretained [])textures withRange:(NSRange)range {
    if (!_state || !textures) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_texture(_state, 1u, za_unwrap_texture(textures[i]), static_cast<uint32_t>(range.location + i));
    }
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_sampler(_state, 1u, za_unwrap_sampler(sampler), 0.0f, 1000.0f, static_cast<uint32_t>(index));
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_sampler(_state, 1u, za_unwrap_sampler(sampler), lodMinClamp, lodMaxClamp, static_cast<uint32_t>(index));
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers withRange:(NSRange)range {
    if (!_state || !samplers) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_sampler(_state, 1u, za_unwrap_sampler(samplers[i]), 0.0f, 1000.0f, static_cast<uint32_t>(range.location + i));
    }
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers lodMinClamps:(const float [])lodMinClamps lodMaxClamps:(const float [])lodMaxClamps withRange:(NSRange)range {
    if (!_state || !samplers || !lodMinClamps || !lodMaxClamps) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_sampler(_state, 1u, za_unwrap_sampler(samplers[i]), lodMinClamps[i], lodMaxClamps[i], static_cast<uint32_t>(range.location + i));
    }
}
- (void)setFragmentVisibleFunctionTable:(id<MTLVisibleFunctionTable>)functionTable atBufferIndex:(NSUInteger)bufferIndex { (void)functionTable; (void)bufferIndex; }
- (void)setFragmentVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained [])functionTables withBufferRange:(NSRange)range { (void)functionTables; (void)range; }
- (void)setFragmentIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex { (void)intersectionFunctionTable; (void)bufferIndex; }
- (void)setFragmentIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> __unsafe_unretained [])intersectionFunctionTables withBufferRange:(NSRange)range { (void)intersectionFunctionTables; (void)range; }
- (void)setFragmentAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    if (_state) zenada::za_render_enc_set_buffer(_state, 1u, za_unwrap_buffer((id<MTLBuffer>)accelerationStructure), 0u, 0u, static_cast<uint32_t>(bufferIndex));
}

// --- Stage 2: Tile ---
- (void)setTileBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_bytes(_state, 2u, bytes, static_cast<uint32_t>(length), 0u, static_cast<uint32_t>(index));
}
- (void)setTileBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_buffer(_state, 2u, za_unwrap_buffer(buffer), offset, 0u, static_cast<uint32_t>(index));
}
- (void)setTileBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_buffer_offset(_state, 2u, offset, 0u, static_cast<uint32_t>(index));
}
- (void)setTileBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range {
    if (!_state || !buffers || !offsets) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_buffer(_state, 2u, za_unwrap_buffer(buffers[i]), offsets[i], 0u, static_cast<uint32_t>(range.location + i));
    }
}
- (void)setTileTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_texture(_state, 2u, za_unwrap_texture(texture), static_cast<uint32_t>(index));
}
- (void)setTileTextures:(const id<MTLTexture> __unsafe_unretained [])textures withRange:(NSRange)range {
    if (!_state || !textures) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_texture(_state, 2u, za_unwrap_texture(textures[i]), static_cast<uint32_t>(range.location + i));
    }
}
- (void)setTileSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_sampler(_state, 2u, za_unwrap_sampler(sampler), 0.0f, 1000.0f, static_cast<uint32_t>(index));
}
- (void)setTileSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_sampler(_state, 2u, za_unwrap_sampler(sampler), lodMinClamp, lodMaxClamp, static_cast<uint32_t>(index));
}
- (void)setTileSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers withRange:(NSRange)range {
    if (!_state || !samplers) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_sampler(_state, 2u, za_unwrap_sampler(samplers[i]), 0.0f, 1000.0f, static_cast<uint32_t>(range.location + i));
    }
}
- (void)setTileSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers lodMinClamps:(const float [])lodMinClamps lodMaxClamps:(const float [])lodMaxClamps withRange:(NSRange)range {
    if (!_state || !samplers || !lodMinClamps || !lodMaxClamps) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_sampler(_state, 2u, za_unwrap_sampler(samplers[i]), lodMinClamps[i], lodMaxClamps[i], static_cast<uint32_t>(range.location + i));
    }
}
- (void)setTileVisibleFunctionTable:(id<MTLVisibleFunctionTable>)functionTable atBufferIndex:(NSUInteger)bufferIndex { (void)functionTable; (void)bufferIndex; }
- (void)setTileVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained [])functionTables withBufferRange:(NSRange)range { (void)functionTables; (void)range; }
- (void)setTileIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex { (void)intersectionFunctionTable; (void)bufferIndex; }
- (void)setTileIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> __unsafe_unretained [])intersectionFunctionTables withBufferRange:(NSRange)range { (void)intersectionFunctionTables; (void)range; }
- (void)setTileAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    if (_state) zenada::za_render_enc_set_buffer(_state, 2u, za_unwrap_buffer((id<MTLBuffer>)accelerationStructure), 0u, 0u, static_cast<uint32_t>(bufferIndex));
}

// --- Stage 3: Object ---
- (void)setObjectBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_bytes(_state, 3u, bytes, static_cast<uint32_t>(length), 0u, static_cast<uint32_t>(index));
}
- (void)setObjectBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_buffer(_state, 3u, za_unwrap_buffer(buffer), offset, 0u, static_cast<uint32_t>(index));
}
- (void)setObjectBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_buffer_offset(_state, 3u, offset, 0u, static_cast<uint32_t>(index));
}
- (void)setObjectBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range {
    if (!_state || !buffers || !offsets) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_buffer(_state, 3u, za_unwrap_buffer(buffers[i]), offsets[i], 0u, static_cast<uint32_t>(range.location + i));
    }
}
- (void)setObjectTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_texture(_state, 3u, za_unwrap_texture(texture), static_cast<uint32_t>(index));
}
- (void)setObjectTextures:(const id<MTLTexture> __unsafe_unretained [])textures withRange:(NSRange)range {
    if (!_state || !textures) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_texture(_state, 3u, za_unwrap_texture(textures[i]), static_cast<uint32_t>(range.location + i));
    }
}
- (void)setObjectSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_sampler(_state, 3u, za_unwrap_sampler(sampler), 0.0f, 1000.0f, static_cast<uint32_t>(index));
}
- (void)setObjectSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_sampler(_state, 3u, za_unwrap_sampler(sampler), lodMinClamp, lodMaxClamp, static_cast<uint32_t>(index));
}
- (void)setObjectSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers withRange:(NSRange)range {
    if (!_state || !samplers) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_sampler(_state, 3u, za_unwrap_sampler(samplers[i]), 0.0f, 1000.0f, static_cast<uint32_t>(range.location + i));
    }
}
- (void)setObjectSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers lodMinClamps:(const float [])lodMinClamps lodMaxClamps:(const float [])lodMaxClamps withRange:(NSRange)range {
    if (!_state || !samplers || !lodMinClamps || !lodMaxClamps) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_sampler(_state, 3u, za_unwrap_sampler(samplers[i]), lodMinClamps[i], lodMaxClamps[i], static_cast<uint32_t>(range.location + i));
    }
}
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index { (void)length; (void)index; }

// --- Stage 4: Mesh ---
- (void)setMeshBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_bytes(_state, 4u, bytes, static_cast<uint32_t>(length), 0u, static_cast<uint32_t>(index));
}
- (void)setMeshBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_buffer(_state, 4u, za_unwrap_buffer(buffer), offset, 0u, static_cast<uint32_t>(index));
}
- (void)setMeshBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_buffer_offset(_state, 4u, offset, 0u, static_cast<uint32_t>(index));
}
- (void)setMeshBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range {
    if (!_state || !buffers || !offsets) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_buffer(_state, 4u, za_unwrap_buffer(buffers[i]), offsets[i], 0u, static_cast<uint32_t>(range.location + i));
    }
}
- (void)setMeshTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_texture(_state, 4u, za_unwrap_texture(texture), static_cast<uint32_t>(index));
}
- (void)setMeshTextures:(const id<MTLTexture> __unsafe_unretained [])textures withRange:(NSRange)range {
    if (!_state || !textures) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_texture(_state, 4u, za_unwrap_texture(textures[i]), static_cast<uint32_t>(range.location + i));
    }
}
- (void)setMeshSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_sampler(_state, 4u, za_unwrap_sampler(sampler), 0.0f, 1000.0f, static_cast<uint32_t>(index));
}
- (void)setMeshSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    if (_state) zenada::za_render_enc_set_sampler(_state, 4u, za_unwrap_sampler(sampler), lodMinClamp, lodMaxClamp, static_cast<uint32_t>(index));
}
- (void)setMeshSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers withRange:(NSRange)range {
    if (!_state || !samplers) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_sampler(_state, 4u, za_unwrap_sampler(samplers[i]), 0.0f, 1000.0f, static_cast<uint32_t>(range.location + i));
    }
}
- (void)setMeshSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers lodMinClamps:(const float [])lodMinClamps lodMaxClamps:(const float [])lodMaxClamps withRange:(NSRange)range {
    if (!_state || !samplers || !lodMinClamps || !lodMaxClamps) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_render_enc_set_sampler(_state, 4u, za_unwrap_sampler(samplers[i]), lodMinClamps[i], lodMaxClamps[i], static_cast<uint32_t>(range.location + i));
    }
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    (void)length;
    (void)offset;
    (void)index;
}

// --- Draws ---
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount {
    if (_state) {
        zenada::za_render_enc_draw(
            _state, za_prim_from_mtl(primitiveType),
            static_cast<uint32_t>(vertexStart), static_cast<uint32_t>(vertexCount), 1u, 0u);
    }
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount {
    if (_state) {
        zenada::za_render_enc_draw(
            _state, za_prim_from_mtl(primitiveType),
            static_cast<uint32_t>(vertexStart), static_cast<uint32_t>(vertexCount),
            static_cast<uint32_t>(instanceCount), 0u);
    }
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount baseInstance:(NSUInteger)baseInstance {
    if (_state) {
        zenada::za_render_enc_draw(
            _state, za_prim_from_mtl(primitiveType),
            static_cast<uint32_t>(vertexStart), static_cast<uint32_t>(vertexCount),
            static_cast<uint32_t>(instanceCount), static_cast<uint32_t>(baseInstance));
    }
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType indirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (_state) {
        zenada::za_render_enc_draw_indirect(
            _state, za_prim_from_mtl(primitiveType), za_unwrap_buffer(indirectBuffer), indirectBufferOffset);
    }
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset {
    if (_state) {
        zenada::za_render_enc_draw_indexed(
            _state, za_prim_from_mtl(primitiveType),
            static_cast<uint32_t>(indexCount), za_index_from_mtl(indexType),
            za_unwrap_buffer(indexBuffer), indexBufferOffset, 1u, 0, 0u);
    }
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset instanceCount:(NSUInteger)instanceCount {
    if (_state) {
        zenada::za_render_enc_draw_indexed(
            _state, za_prim_from_mtl(primitiveType),
            static_cast<uint32_t>(indexCount), za_index_from_mtl(indexType),
            za_unwrap_buffer(indexBuffer), indexBufferOffset,
            static_cast<uint32_t>(instanceCount), 0, 0u);
    }
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset instanceCount:(NSUInteger)instanceCount baseVertex:(NSInteger)baseVertex baseInstance:(NSUInteger)baseInstance {
    if (_state) {
        zenada::za_render_enc_draw_indexed(
            _state, za_prim_from_mtl(primitiveType),
            static_cast<uint32_t>(indexCount), za_index_from_mtl(indexType),
            za_unwrap_buffer(indexBuffer), indexBufferOffset,
            static_cast<uint32_t>(instanceCount), static_cast<int32_t>(baseVertex),
            static_cast<uint32_t>(baseInstance));
    }
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset indirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (_state) {
        zenada::za_render_enc_draw_indexed_indirect(
            _state, za_prim_from_mtl(primitiveType), za_index_from_mtl(indexType),
            za_unwrap_buffer(indexBuffer), indexBufferOffset,
            za_unwrap_buffer(indirectBuffer), indirectBufferOffset);
    }
}

- (void)setTessellationFactorBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset instanceStride:(NSUInteger)instanceStride {
    (void)buffer; (void)offset; (void)instanceStride;
}
- (void)setTessellationFactorScale:(float)scale { (void)scale; }
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints patchStart:(NSUInteger)patchStart patchCount:(NSUInteger)patchCount patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset instanceCount:(NSUInteger)instanceCount baseInstance:(NSUInteger)baseInstance {
    (void)numberOfPatchControlPoints; (void)patchStart; (void)patchCount; (void)patchIndexBuffer; (void)patchIndexBufferOffset; (void)instanceCount; (void)baseInstance;
}
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset indirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    (void)numberOfPatchControlPoints; (void)patchIndexBuffer; (void)patchIndexBufferOffset; (void)indirectBuffer; (void)indirectBufferOffset;
}
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints patchStart:(NSUInteger)patchStart patchCount:(NSUInteger)patchCount patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset instanceCount:(NSUInteger)instanceCount baseInstance:(NSUInteger)baseInstance {
    (void)numberOfPatchControlPoints; (void)patchStart; (void)patchCount; (void)patchIndexBuffer; (void)patchIndexBufferOffset; (void)controlPointIndexBuffer; (void)controlPointIndexBufferOffset; (void)instanceCount; (void)baseInstance;
}
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset indirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    (void)numberOfPatchControlPoints; (void)patchIndexBuffer; (void)patchIndexBufferOffset; (void)controlPointIndexBuffer; (void)controlPointIndexBufferOffset; (void)indirectBuffer; (void)indirectBufferOffset;
}
- (void)dispatchThreadsPerTile:(MTLSize)threadsPerTile { (void)threadsPerTile; }
- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    (void)threadgroupsPerGrid; (void)threadsPerObjectThreadgroup; (void)threadsPerMeshThreadgroup;
}
- (void)drawMeshThreads:(MTLSize)threadsPerGrid threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    (void)threadsPerGrid; (void)threadsPerObjectThreadgroup; (void)threadsPerMeshThreadgroup;
}
- (void)drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    (void)indirectBuffer; (void)indirectBufferOffset; (void)threadsPerObjectThreadgroup; (void)threadsPerMeshThreadgroup;
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)executionRange { (void)indirectCommandBuffer; (void)executionRange; }
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandbuffer indirectBuffer:(id<MTLBuffer>)indirectRangeBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    (void)indirectCommandbuffer; (void)indirectRangeBuffer; (void)indirectBufferOffset;
}

// --- Sync, Residency, Counters ---
- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages { (void)fence; (void)stages; }
- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages { (void)fence; (void)stages; }
- (void)textureBarrier {
    if (_state && _state->cb) zenada::za_hazard_flush_barriers(_state->cb);
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {
    (void)scope; (void)after; (void)before;
    if (_state && _state->cb) zenada::za_hazard_flush_barriers(_state->cb);
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {
    (void)resources; (void)count; (void)after; (void)before;
    if (_state && _state->cb) zenada::za_hazard_flush_barriers(_state->cb);
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage { (void)resource; (void)usage; }
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages { (void)resource; (void)usage; (void)stages; }
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage { (void)resources; (void)count; (void)usage; }
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages { (void)resources; (void)count; (void)usage; (void)stages; }
- (void)useHeap:(id<MTLHeap>)heap { (void)heap; }
- (void)useHeap:(id<MTLHeap>)heap stages:(MTLRenderStages)stages { (void)heap; (void)stages; }
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained [])heaps count:(NSUInteger)count { (void)heaps; (void)count; }
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained [])heaps count:(NSUInteger)count stages:(MTLRenderStages)stages { (void)heaps; (void)count; (void)stages; }
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer atSampleIndex:(NSUInteger)sampleIndex withBarrier:(BOOL)barrier {
    (void)sampleBuffer; (void)sampleIndex; (void)barrier;
}

- (void)addSplitHandler:(void (^)(id<MTLCommandEncoder>))handler { (void)handler; }
- (BOOL)isMemorylessRender { return NO; }
- (void)setDepthClipModeSPI:(NSUInteger)depthClipMode { [self setDepthClipMode:(MTLDepthClipMode)depthClipMode]; }
- (void)setFragmentTexture:(id<MTLTexture>)texture atTextureIndex:(NSUInteger)textureIndex samplerState:(id<MTLSamplerState>)sampler atSamplerIndex:(NSUInteger)samplerIndex {
    [self setFragmentTexture:texture atIndex:textureIndex];
    [self setFragmentSamplerState:sampler atIndex:samplerIndex];
}
- (void)setMeshVisibleFunctionTable:(id<MTLVisibleFunctionTable>)functionTable atBufferIndex:(NSUInteger)bufferIndex { (void)functionTable; (void)bufferIndex; }
- (void)setMeshVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained [])functionTables withBufferRange:(NSRange)bufferRange { (void)functionTables; (void)bufferRange; }
- (void)setObjectVisibleFunctionTable:(id<MTLVisibleFunctionTable>)functionTable atBufferIndex:(NSUInteger)bufferIndex { (void)functionTable; (void)bufferIndex; }
- (void)setObjectVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained [])functionTables withBufferRange:(NSRange)bufferRange { (void)functionTables; (void)bufferRange; }
- (void)setToolsDispatchBufferSPI:(uint64_t)addr atIndex:(NSUInteger)index stages:(NSUInteger)stages { (void)addr; (void)index; (void)stages; }
- (void)setVertexAmplificationMode:(NSUInteger)mode value:(NSUInteger)value { (void)mode; (void)value; }
- (void)useResidencySet:(id<MTLResidencySet>)residencySet { (void)residencySet; }
- (void)useResidencySets:(const id<MTLResidencySet> __unsafe_unretained [])residencySets count:(NSUInteger)count { (void)residencySets; (void)count; }
- (id)endEncodingAndRetrieveProgramAddressTable { [self endEncoding]; return nil; }
- (void)insertSplit {}

@end

// ============================================================================
// NVMTLDeferredRenderCommandEncoder (Sub-encoder for ParallelRenderCommandEncoder)
// ============================================================================

typedef void (^ZaRenderReplayBlock)(NVMTLRenderCommandEncoder* target);

@interface NVMTLDeferredRenderCommandEncoder : NSObject <MTLRenderCommandEncoder>
- (instancetype)initWithParent:(NVMTLParallelRenderCommandEncoder *)parent device:(NVMTLDevice *)device commandBuffer:(NVMTLCommandBuffer *)cb;
- (void)replayInto:(NVMTLRenderCommandEncoder *)target;
@end

@implementation NVMTLDeferredRenderCommandEncoder {
    __weak NVMTLParallelRenderCommandEncoder* _parent;
    NVMTLDevice* _device;
    NVMTLCommandBuffer* _cb;
    NSString* _label;
    uint64_t _traceID;
    NSMutableArray<ZaRenderReplayBlock>* _commands;
    os_unfair_lock _lock;
    BOOL _ended;
}

- (instancetype)initWithParent:(NVMTLParallelRenderCommandEncoder *)parent device:(NVMTLDevice *)device commandBuffer:(NVMTLCommandBuffer *)cb {
    self = [super init];
    if (self) {
        _parent = parent;
        _device = device;
        _cb = cb;
        _traceID = za_next_trace_id(device, (__bridge void *)self);
        _commands = [[NSMutableArray alloc] initWithCapacity:32];
        _lock = OS_UNFAIR_LOCK_INIT;
        _ended = NO;
    }
    return self;
}

- (void)record:(ZaRenderReplayBlock)block {
    os_unfair_lock_lock(&_lock);
    if (!_ended && block) {
        [_commands addObject:block];
    }
    os_unfair_lock_unlock(&_lock);
}

- (void)replayInto:(NVMTLRenderCommandEncoder *)target {
    os_unfair_lock_lock(&_lock);
    NSArray<ZaRenderReplayBlock>* snapshot = [_commands copy];
    os_unfair_lock_unlock(&_lock);
    for (ZaRenderReplayBlock blk in snapshot) {
        blk(target);
    }
}

- (id<MTLDevice>)device { return _device; }
- (id<MTLCommandBuffer>)commandBuffer { return _cb; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (unsigned long long)globalTraceObjectID { return _traceID; }
- (NSUInteger)tileWidth { return 32; }
- (NSUInteger)tileHeight { return 32; }

- (void)endEncoding {
    os_unfair_lock_lock(&_lock);
    _ended = YES;
    os_unfair_lock_unlock(&_lock);
}

- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages API_AVAILABLE(macos(26.0), ios(26.0)) {
    [self record:^(NVMTLRenderCommandEncoder* t) {
        if (@available(macOS 26.0, *)) {
            [t barrierAfterQueueStages:afterQueueStages beforeStages:beforeStages];
        }
    }];
}

- (void)insertDebugSignpost:(NSString *)string {
    NSString* s = [string copy];
    [self record:^(NVMTLRenderCommandEncoder* t) { [t insertDebugSignpost:s]; }];
}
- (void)pushDebugGroup:(NSString *)string {
    NSString* s = [string copy];
    [self record:^(NVMTLRenderCommandEncoder* t) { [t pushDebugGroup:s]; }];
}
- (void)popDebugGroup {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t popDebugGroup]; }];
}

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setRenderPipelineState:pipelineState]; }];
}
- (void)setViewport:(MTLViewport)viewport {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setViewport:viewport]; }];
}
- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count {
    if (!viewports || count == 0) return;
    NSData* data = [NSData dataWithBytes:viewports length:count * sizeof(MTLViewport)];
    [self record:^(NVMTLRenderCommandEncoder* t) {
        [t setViewports:static_cast<const MTLViewport*>(data.bytes) count:count];
    }];
}
- (void)setScissorRect:(MTLScissorRect)rect {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setScissorRect:rect]; }];
}
- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count {
    if (!scissorRects || count == 0) return;
    NSData* data = [NSData dataWithBytes:scissorRects length:count * sizeof(MTLScissorRect)];
    [self record:^(NVMTLRenderCommandEncoder* t) {
        [t setScissorRects:static_cast<const MTLScissorRect*>(data.bytes) count:count];
    }];
}
- (void)setCullMode:(MTLCullMode)cullMode {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setCullMode:cullMode]; }];
}
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setFrontFacingWinding:frontFacingWinding]; }];
}
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setDepthClipMode:depthClipMode]; }];
}
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setDepthBias:depthBias slopeScale:slopeScale clamp:clamp]; }];
}
- (void)setDepthTestMinBound:(float)minBound maxBound:(float)maxBound API_AVAILABLE(macos(26.0), ios(26.0)) {
    [self record:^(NVMTLRenderCommandEncoder* t) {
        if (@available(macOS 26.0, *)) {
            [t setDepthTestMinBound:minBound maxBound:maxBound];
        }
    }];
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setTriangleFillMode:fillMode]; }];
}
- (void)setLineWidth:(float)width {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setLineWidth:width]; }];
}
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setBlendColorRed:red green:green blue:blue alpha:alpha]; }];
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setDepthStencilState:depthStencilState]; }];
}
- (void)setStencilReferenceValue:(uint32_t)referenceValue {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setStencilReferenceValue:referenceValue]; }];
}
- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue backReferenceValue:(uint32_t)backReferenceValue {
    [self record:^(NVMTLRenderCommandEncoder* t) {
        [t setStencilFrontReferenceValue:frontReferenceValue backReferenceValue:backReferenceValue];
    }];
}
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setVisibilityResultMode:mode offset:offset]; }];
}
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex { (void)storeAction; (void)colorAttachmentIndex; }
- (void)setDepthStoreAction:(MTLStoreAction)storeAction { (void)storeAction; }
- (void)setStencilStoreAction:(MTLStoreAction)storeAction { (void)storeAction; }
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions atIndex:(NSUInteger)colorAttachmentIndex { (void)storeActionOptions; (void)colorAttachmentIndex; }
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions { (void)storeActionOptions; }
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions { (void)storeActionOptions; }
- (void)setColorAttachmentMap:(MTLLogicalToPhysicalColorAttachmentMap *)mapping API_AVAILABLE(macos(26.0), ios(26.0)) {
    [self record:^(NVMTLRenderCommandEncoder* t) {
        if (@available(macOS 26.0, *)) {
            [t setColorAttachmentMap:mapping];
        }
    }];
}
- (void)setVertexAmplificationCount:(NSUInteger)count viewMappings:(const MTLVertexAmplificationViewMapping *)viewMappings {
    NSData* data = (viewMappings && count > 0) ? [NSData dataWithBytes:viewMappings length:count * sizeof(MTLVertexAmplificationViewMapping)] : nil;
    [self record:^(NVMTLRenderCommandEncoder* t) {
        [t setVertexAmplificationCount:count viewMappings:data ? static_cast<const MTLVertexAmplificationViewMapping*>(data.bytes) : nullptr];
    }];
}
- (void)setProvokingVertexMode:(NSUInteger)mode { (void)mode; }
- (void)setPrimitiveRestartEnabled:(BOOL)enabled index:(NSUInteger)index { (void)enabled; (void)index; }
- (void)setDepthCleared {}
- (void)setStencilCleared {}

// Helper macro-free wrappers for deferred pointer copies
static NSArray* za_copy_obj_array(const id __unsafe_unretained *objs, NSUInteger count) {
    NSMutableArray* arr = [[NSMutableArray alloc] initWithCapacity:count];
    id nullSentinel = [NSNull null];
    for (NSUInteger i = 0; i < count; ++i) {
        [arr addObject:(objs[i] ? objs[i] : nullSentinel)];
    }
    return arr;
}

- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || length == 0) return;
    NSData* data = [NSData dataWithBytes:bytes length:length];
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setVertexBytes:data.bytes length:data.length atIndex:index]; }];
}
- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (!bytes || length == 0) return;
    NSData* data = [NSData dataWithBytes:bytes length:length];
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setVertexBytes:data.bytes length:data.length attributeStride:stride atIndex:index]; }];
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setVertexBuffer:buffer offset:offset atIndex:index]; }];
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setVertexBuffer:buffer offset:offset attributeStride:stride atIndex:index]; }];
}
- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setVertexBufferOffset:offset atIndex:index]; }];
}
- (void)setVertexBufferOffset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setVertexBufferOffset:offset attributeStride:stride atIndex:index]; }];
}
- (void)setVertexBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range {
    if (!buffers || !offsets || range.length == 0) return;
    NSArray* bufArr = za_copy_obj_array(buffers, range.length);
    NSData* offData = [NSData dataWithBytes:offsets length:range.length * sizeof(NSUInteger)];
    [self record:^(NVMTLRenderCommandEncoder* t) {
        const NSUInteger* offs = static_cast<const NSUInteger*>(offData.bytes);
        id nullSentinel = [NSNull null];
        for (NSUInteger i = 0; i < range.length; ++i) {
            id obj = bufArr[i];
            [t setVertexBuffer:(obj == nullSentinel ? nil : obj) offset:offs[i] atIndex:range.location + i];
        }
    }];
}
- (void)setVertexBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger [])offsets attributeStrides:(const NSUInteger [])strides withRange:(NSRange)range {
    if (!buffers || !offsets || !strides || range.length == 0) return;
    NSArray* bufArr = za_copy_obj_array(buffers, range.length);
    NSData* offData = [NSData dataWithBytes:offsets length:range.length * sizeof(NSUInteger)];
    NSData* strData = [NSData dataWithBytes:strides length:range.length * sizeof(NSUInteger)];
    [self record:^(NVMTLRenderCommandEncoder* t) {
        const NSUInteger* offs = static_cast<const NSUInteger*>(offData.bytes);
        const NSUInteger* strs = static_cast<const NSUInteger*>(strData.bytes);
        id nullSentinel = [NSNull null];
        for (NSUInteger i = 0; i < range.length; ++i) {
            id obj = bufArr[i];
            [t setVertexBuffer:(obj == nullSentinel ? nil : obj) offset:offs[i] attributeStride:strs[i] atIndex:range.location + i];
        }
    }];
}
- (void)setVertexTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setVertexTexture:texture atIndex:index]; }];
}
- (void)setVertexTextures:(const id<MTLTexture> __unsafe_unretained [])textures withRange:(NSRange)range {
    if (!textures || range.length == 0) return;
    NSArray* arr = za_copy_obj_array(textures, range.length);
    [self record:^(NVMTLRenderCommandEncoder* t) {
        id nullSentinel = [NSNull null];
        for (NSUInteger i = 0; i < range.length; ++i) {
            id obj = arr[i];
            [t setVertexTexture:(obj == nullSentinel ? nil : obj) atIndex:range.location + i];
        }
    }];
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setVertexSamplerState:sampler atIndex:index]; }];
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setVertexSamplerState:sampler lodMinClamp:lodMinClamp lodMaxClamp:lodMaxClamp atIndex:index]; }];
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers withRange:(NSRange)range {
    if (!samplers || range.length == 0) return;
    NSArray* arr = za_copy_obj_array(samplers, range.length);
    [self record:^(NVMTLRenderCommandEncoder* t) {
        id nullSentinel = [NSNull null];
        for (NSUInteger i = 0; i < range.length; ++i) {
            id obj = arr[i];
            [t setVertexSamplerState:(obj == nullSentinel ? nil : obj) atIndex:range.location + i];
        }
    }];
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers lodMinClamps:(const float [])lodMinClamps lodMaxClamps:(const float [])lodMaxClamps withRange:(NSRange)range {
    if (!samplers || !lodMinClamps || !lodMaxClamps || range.length == 0) return;
    NSArray* arr = za_copy_obj_array(samplers, range.length);
    NSData* minD = [NSData dataWithBytes:lodMinClamps length:range.length * sizeof(float)];
    NSData* maxD = [NSData dataWithBytes:lodMaxClamps length:range.length * sizeof(float)];
    [self record:^(NVMTLRenderCommandEncoder* t) {
        const float* mins = static_cast<const float*>(minD.bytes);
        const float* maxs = static_cast<const float*>(maxD.bytes);
        id nullSentinel = [NSNull null];
        for (NSUInteger i = 0; i < range.length; ++i) {
            id obj = arr[i];
            [t setVertexSamplerState:(obj == nullSentinel ? nil : obj) lodMinClamp:mins[i] lodMaxClamp:maxs[i] atIndex:range.location + i];
        }
    }];
}
- (void)setVertexVisibleFunctionTable:(id<MTLVisibleFunctionTable>)functionTable atBufferIndex:(NSUInteger)bufferIndex {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setVertexVisibleFunctionTable:functionTable atBufferIndex:bufferIndex]; }];
}
- (void)setVertexVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained [])functionTables withBufferRange:(NSRange)range { (void)functionTables; (void)range; }
- (void)setVertexIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setVertexIntersectionFunctionTable:intersectionFunctionTable atBufferIndex:bufferIndex]; }];
}
- (void)setVertexIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> __unsafe_unretained [])intersectionFunctionTables withBufferRange:(NSRange)range { (void)intersectionFunctionTables; (void)range; }
- (void)setVertexAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setVertexAccelerationStructure:accelerationStructure atBufferIndex:bufferIndex]; }];
}

- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || length == 0) return;
    NSData* data = [NSData dataWithBytes:bytes length:length];
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setFragmentBytes:data.bytes length:data.length atIndex:index]; }];
}
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setFragmentBuffer:buffer offset:offset atIndex:index]; }];
}
- (void)setFragmentBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setFragmentBufferOffset:offset atIndex:index]; }];
}
- (void)setFragmentBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range {
    if (!buffers || !offsets || range.length == 0) return;
    NSArray* bufArr = za_copy_obj_array(buffers, range.length);
    NSData* offData = [NSData dataWithBytes:offsets length:range.length * sizeof(NSUInteger)];
    [self record:^(NVMTLRenderCommandEncoder* t) {
        const NSUInteger* offs = static_cast<const NSUInteger*>(offData.bytes);
        id nullSentinel = [NSNull null];
        for (NSUInteger i = 0; i < range.length; ++i) {
            id obj = bufArr[i];
            [t setFragmentBuffer:(obj == nullSentinel ? nil : obj) offset:offs[i] atIndex:range.location + i];
        }
    }];
}
- (void)setFragmentTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setFragmentTexture:texture atIndex:index]; }];
}
- (void)setFragmentTextures:(const id<MTLTexture> __unsafe_unretained [])textures withRange:(NSRange)range {
    if (!textures || range.length == 0) return;
    NSArray* arr = za_copy_obj_array(textures, range.length);
    [self record:^(NVMTLRenderCommandEncoder* t) {
        id nullSentinel = [NSNull null];
        for (NSUInteger i = 0; i < range.length; ++i) {
            id obj = arr[i];
            [t setFragmentTexture:(obj == nullSentinel ? nil : obj) atIndex:range.location + i];
        }
    }];
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setFragmentSamplerState:sampler atIndex:index]; }];
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setFragmentSamplerState:sampler lodMinClamp:lodMinClamp lodMaxClamp:lodMaxClamp atIndex:index]; }];
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers withRange:(NSRange)range {
    if (!samplers || range.length == 0) return;
    NSArray* arr = za_copy_obj_array(samplers, range.length);
    [self record:^(NVMTLRenderCommandEncoder* t) {
        id nullSentinel = [NSNull null];
        for (NSUInteger i = 0; i < range.length; ++i) {
            id obj = arr[i];
            [t setFragmentSamplerState:(obj == nullSentinel ? nil : obj) atIndex:range.location + i];
        }
    }];
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers lodMinClamps:(const float [])lodMinClamps lodMaxClamps:(const float [])lodMaxClamps withRange:(NSRange)range {
    if (!samplers || !lodMinClamps || !lodMaxClamps || range.length == 0) return;
    NSArray* arr = za_copy_obj_array(samplers, range.length);
    NSData* minD = [NSData dataWithBytes:lodMinClamps length:range.length * sizeof(float)];
    NSData* maxD = [NSData dataWithBytes:lodMaxClamps length:range.length * sizeof(float)];
    [self record:^(NVMTLRenderCommandEncoder* t) {
        const float* mins = static_cast<const float*>(minD.bytes);
        const float* maxs = static_cast<const float*>(maxD.bytes);
        id nullSentinel = [NSNull null];
        for (NSUInteger i = 0; i < range.length; ++i) {
            id obj = arr[i];
            [t setFragmentSamplerState:(obj == nullSentinel ? nil : obj) lodMinClamp:mins[i] lodMaxClamp:maxs[i] atIndex:range.location + i];
        }
    }];
}
- (void)setFragmentVisibleFunctionTable:(id<MTLVisibleFunctionTable>)functionTable atBufferIndex:(NSUInteger)bufferIndex {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setFragmentVisibleFunctionTable:functionTable atBufferIndex:bufferIndex]; }];
}
- (void)setFragmentVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained [])functionTables withBufferRange:(NSRange)range { (void)functionTables; (void)range; }
- (void)setFragmentIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setFragmentIntersectionFunctionTable:intersectionFunctionTable atBufferIndex:bufferIndex]; }];
}
- (void)setFragmentIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> __unsafe_unretained [])intersectionFunctionTables withBufferRange:(NSRange)range { (void)intersectionFunctionTables; (void)range; }
- (void)setFragmentAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setFragmentAccelerationStructure:accelerationStructure atBufferIndex:bufferIndex]; }];
}

- (void)setTileBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || length == 0) return;
    NSData* data = [NSData dataWithBytes:bytes length:length];
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setTileBytes:data.bytes length:data.length atIndex:index]; }];
}
- (void)setTileBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setTileBuffer:buffer offset:offset atIndex:index]; }];
}
- (void)setTileBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setTileBufferOffset:offset atIndex:index]; }];
}
- (void)setTileBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range { (void)buffers; (void)offsets; (void)range; }
- (void)setTileTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setTileTexture:texture atIndex:index]; }];
}
- (void)setTileTextures:(const id<MTLTexture> __unsafe_unretained [])textures withRange:(NSRange)range { (void)textures; (void)range; }
- (void)setTileSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setTileSamplerState:sampler atIndex:index]; }];
}
- (void)setTileSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setTileSamplerState:sampler lodMinClamp:lodMinClamp lodMaxClamp:lodMaxClamp atIndex:index]; }];
}
- (void)setTileSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers withRange:(NSRange)range { (void)samplers; (void)range; }
- (void)setTileSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers lodMinClamps:(const float [])lodMinClamps lodMaxClamps:(const float [])lodMaxClamps withRange:(NSRange)range { (void)samplers; (void)lodMinClamps; (void)lodMaxClamps; (void)range; }
- (void)setTileVisibleFunctionTable:(id<MTLVisibleFunctionTable>)functionTable atBufferIndex:(NSUInteger)bufferIndex { (void)functionTable; (void)bufferIndex; }
- (void)setTileVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained [])functionTables withBufferRange:(NSRange)range { (void)functionTables; (void)range; }
- (void)setTileIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex { (void)intersectionFunctionTable; (void)bufferIndex; }
- (void)setTileIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> __unsafe_unretained [])intersectionFunctionTables withBufferRange:(NSRange)range { (void)intersectionFunctionTables; (void)range; }
- (void)setTileAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex { (void)accelerationStructure; (void)bufferIndex; }

- (void)setObjectBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || length == 0) return;
    NSData* data = [NSData dataWithBytes:bytes length:length];
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setObjectBytes:data.bytes length:data.length atIndex:index]; }];
}
- (void)setObjectBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setObjectBuffer:buffer offset:offset atIndex:index]; }];
}
- (void)setObjectBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setObjectBufferOffset:offset atIndex:index]; }];
}
- (void)setObjectBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range { (void)buffers; (void)offsets; (void)range; }
- (void)setObjectTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setObjectTexture:texture atIndex:index]; }];
}
- (void)setObjectTextures:(const id<MTLTexture> __unsafe_unretained [])textures withRange:(NSRange)range { (void)textures; (void)range; }
- (void)setObjectSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setObjectSamplerState:sampler atIndex:index]; }];
}
- (void)setObjectSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setObjectSamplerState:sampler lodMinClamp:lodMinClamp lodMaxClamp:lodMaxClamp atIndex:index]; }];
}
- (void)setObjectSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers withRange:(NSRange)range { (void)samplers; (void)range; }
- (void)setObjectSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers lodMinClamps:(const float [])lodMinClamps lodMaxClamps:(const float [])lodMaxClamps withRange:(NSRange)range { (void)samplers; (void)lodMinClamps; (void)lodMaxClamps; (void)range; }
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index { (void)length; (void)index; }

- (void)setMeshBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!bytes || length == 0) return;
    NSData* data = [NSData dataWithBytes:bytes length:length];
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setMeshBytes:data.bytes length:data.length atIndex:index]; }];
}
- (void)setMeshBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setMeshBuffer:buffer offset:offset atIndex:index]; }];
}
- (void)setMeshBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setMeshBufferOffset:offset atIndex:index]; }];
}
- (void)setMeshBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range { (void)buffers; (void)offsets; (void)range; }
- (void)setMeshTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setMeshTexture:texture atIndex:index]; }];
}
- (void)setMeshTextures:(const id<MTLTexture> __unsafe_unretained [])textures withRange:(NSRange)range { (void)textures; (void)range; }
- (void)setMeshSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setMeshSamplerState:sampler atIndex:index]; }];
}
- (void)setMeshSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t setMeshSamplerState:sampler lodMinClamp:lodMinClamp lodMaxClamp:lodMaxClamp atIndex:index]; }];
}
- (void)setMeshSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers withRange:(NSRange)range { (void)samplers; (void)range; }
- (void)setMeshSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers lodMinClamps:(const float [])lodMinClamps lodMaxClamps:(const float [])lodMaxClamps withRange:(NSRange)range { (void)samplers; (void)lodMinClamps; (void)lodMaxClamps; (void)range; }

- (void)setThreadgroupMemoryLength:(NSUInteger)length offset:(NSUInteger)offset atIndex:(NSUInteger)index { (void)length; (void)offset; (void)index; }

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount {
    [self record:^(NVMTLRenderCommandEncoder* t) {
        [t drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount];
    }];
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount {
    [self record:^(NVMTLRenderCommandEncoder* t) {
        [t drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount instanceCount:instanceCount];
    }];
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount baseInstance:(NSUInteger)baseInstance {
    [self record:^(NVMTLRenderCommandEncoder* t) {
        [t drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount instanceCount:instanceCount baseInstance:baseInstance];
    }];
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType indirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    [self record:^(NVMTLRenderCommandEncoder* t) {
        [t drawPrimitives:primitiveType indirectBuffer:indirectBuffer indirectBufferOffset:indirectBufferOffset];
    }];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset {
    [self record:^(NVMTLRenderCommandEncoder* t) {
        [t drawIndexedPrimitives:primitiveType indexCount:indexCount indexType:indexType indexBuffer:indexBuffer indexBufferOffset:indexBufferOffset];
    }];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset instanceCount:(NSUInteger)instanceCount {
    [self record:^(NVMTLRenderCommandEncoder* t) {
        [t drawIndexedPrimitives:primitiveType indexCount:indexCount indexType:indexType indexBuffer:indexBuffer indexBufferOffset:indexBufferOffset instanceCount:instanceCount];
    }];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset instanceCount:(NSUInteger)instanceCount baseVertex:(NSInteger)baseVertex baseInstance:(NSUInteger)baseInstance {
    [self record:^(NVMTLRenderCommandEncoder* t) {
        [t drawIndexedPrimitives:primitiveType indexCount:indexCount indexType:indexType indexBuffer:indexBuffer indexBufferOffset:indexBufferOffset instanceCount:instanceCount baseVertex:baseVertex baseInstance:baseInstance];
    }];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexType:(MTLIndexType)indexType indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset indirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    [self record:^(NVMTLRenderCommandEncoder* t) {
        [t drawIndexedPrimitives:primitiveType indexType:indexType indexBuffer:indexBuffer indexBufferOffset:indexBufferOffset indirectBuffer:indirectBuffer indirectBufferOffset:indirectBufferOffset];
    }];
}

- (void)setTessellationFactorBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset instanceStride:(NSUInteger)instanceStride { (void)buffer; (void)offset; (void)instanceStride; }
- (void)setTessellationFactorScale:(float)scale { (void)scale; }
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints patchStart:(NSUInteger)patchStart patchCount:(NSUInteger)patchCount patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset instanceCount:(NSUInteger)instanceCount baseInstance:(NSUInteger)baseInstance { (void)numberOfPatchControlPoints; (void)patchStart; (void)patchCount; (void)patchIndexBuffer; (void)patchIndexBufferOffset; (void)instanceCount; (void)baseInstance; }
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset indirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset { (void)numberOfPatchControlPoints; (void)patchIndexBuffer; (void)patchIndexBufferOffset; (void)indirectBuffer; (void)indirectBufferOffset; }
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints patchStart:(NSUInteger)patchStart patchCount:(NSUInteger)patchCount patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset instanceCount:(NSUInteger)instanceCount baseInstance:(NSUInteger)baseInstance { (void)numberOfPatchControlPoints; (void)patchStart; (void)patchCount; (void)patchIndexBuffer; (void)patchIndexBufferOffset; (void)controlPointIndexBuffer; (void)controlPointIndexBufferOffset; (void)instanceCount; (void)baseInstance; }
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset indirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset { (void)numberOfPatchControlPoints; (void)patchIndexBuffer; (void)patchIndexBufferOffset; (void)controlPointIndexBuffer; (void)controlPointIndexBufferOffset; (void)indirectBuffer; (void)indirectBufferOffset; }
- (void)dispatchThreadsPerTile:(MTLSize)threadsPerTile { (void)threadsPerTile; }
- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup { (void)threadgroupsPerGrid; (void)threadsPerObjectThreadgroup; (void)threadsPerMeshThreadgroup; }
- (void)drawMeshThreads:(MTLSize)threadsPerGrid threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup { (void)threadsPerGrid; (void)threadsPerObjectThreadgroup; (void)threadsPerMeshThreadgroup; }
- (void)drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup { (void)indirectBuffer; (void)indirectBufferOffset; (void)threadsPerObjectThreadgroup; (void)threadsPerMeshThreadgroup; }
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)executionRange { (void)indirectCommandBuffer; (void)executionRange; }
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandbuffer indirectBuffer:(id<MTLBuffer>)indirectRangeBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset { (void)indirectCommandbuffer; (void)indirectRangeBuffer; (void)indirectBufferOffset; }
- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages { (void)fence; (void)stages; }
- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages { (void)fence; (void)stages; }
- (void)textureBarrier {
    [self record:^(NVMTLRenderCommandEncoder* t) {
        [t memoryBarrierWithScope:MTLBarrierScopeRenderTargets
                      afterStages:MTLRenderStageFragment
                     beforeStages:MTLRenderStageFragment];
    }];
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {
    [self record:^(NVMTLRenderCommandEncoder* t) { [t memoryBarrierWithScope:scope afterStages:after beforeStages:before]; }];
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count afterStages:(MTLRenderStages)after beforeStages:(MTLRenderStages)before {
    (void)resources; (void)count;
    [self record:^(NVMTLRenderCommandEncoder* t) { [t memoryBarrierWithScope:MTLBarrierScopeBuffers afterStages:after beforeStages:before]; }];
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage { (void)resource; (void)usage; }
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages { (void)resource; (void)usage; (void)stages; }
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage { (void)resources; (void)count; (void)usage; }
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage stages:(MTLRenderStages)stages { (void)resources; (void)count; (void)usage; (void)stages; }
- (void)useHeap:(id<MTLHeap>)heap { (void)heap; }
- (void)useHeap:(id<MTLHeap>)heap stages:(MTLRenderStages)stages { (void)heap; (void)stages; }
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained [])heaps count:(NSUInteger)count { (void)heaps; (void)count; }
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained [])heaps count:(NSUInteger)count stages:(MTLRenderStages)stages { (void)heaps; (void)count; (void)stages; }
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer atSampleIndex:(NSUInteger)sampleIndex withBarrier:(BOOL)barrier { (void)sampleBuffer; (void)sampleIndex; (void)barrier; }

@end

// ============================================================================
// NVMTLParallelRenderCommandEncoder
// ============================================================================

@implementation NVMTLParallelRenderCommandEncoder {
    NVMTLCommandBuffer* _cb;
    NVMTLDevice* _device;
    MTLRenderPassDescriptor* _descriptor;
    NSString* _label;
    NSMutableArray<NVMTLDeferredRenderCommandEncoder*>* _subEncoders;
    os_unfair_lock _lock;
    MTLStoreAction _colorStoreActions[8];
    BOOL _hasColorStoreAction[8];
    MTLStoreAction _depthStoreAction;
    BOOL _hasDepthStoreAction;
    MTLStoreAction _stencilStoreAction;
    BOOL _hasStencilStoreAction;
    BOOL _ended;
    BOOL _separateCommits;
}

- (instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)cb descriptor:(MTLRenderPassDescriptor *)descriptor {
    self = [super init];
    if (self) {
        _cb = cb;
        _device = [cb zaDevice];
        _descriptor = [descriptor copy];
        _subEncoders = [[NSMutableArray alloc] initWithCapacity:8];
        _lock = OS_UNFAIR_LOCK_INIT;
        _ended = NO;
    }
    return self;
}

- (id<MTLDevice>)device { return _device; }
- (id<MTLCommandBuffer>)commandBuffer { return _cb; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }

- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages API_AVAILABLE(macos(26.0), ios(26.0)) {
    (void)afterQueueStages;
    (void)beforeStages;
    if (_cb && [_cb zaState]) {
        zenada::za_hazard_flush_barriers([_cb zaState]);
    }
}

- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}

- (id<MTLRenderCommandEncoder>)renderCommandEncoder {
    os_unfair_lock_lock(&_lock);
    if (_ended) {
        os_unfair_lock_unlock(&_lock);
        return nil;
    }
    NVMTLDeferredRenderCommandEncoder* sub =
        [[NVMTLDeferredRenderCommandEncoder alloc] initWithParent:self device:_device commandBuffer:_cb];
    [_subEncoders addObject:sub];
    os_unfair_lock_unlock(&_lock);
    return sub;
}

- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {
    if (colorAttachmentIndex < 8) {
        os_unfair_lock_lock(&_lock);
        _colorStoreActions[colorAttachmentIndex] = storeAction;
        _hasColorStoreAction[colorAttachmentIndex] = YES;
        os_unfair_lock_unlock(&_lock);
    }
}

- (void)setDepthStoreAction:(MTLStoreAction)storeAction {
    os_unfair_lock_lock(&_lock);
    _depthStoreAction = storeAction;
    _hasDepthStoreAction = YES;
    os_unfair_lock_unlock(&_lock);
}

- (void)setStencilStoreAction:(MTLStoreAction)storeAction {
    os_unfair_lock_lock(&_lock);
    _stencilStoreAction = storeAction;
    _hasStencilStoreAction = YES;
    os_unfair_lock_unlock(&_lock);
}

- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions atIndex:(NSUInteger)colorAttachmentIndex {
    (void)storeActionOptions; (void)colorAttachmentIndex;
}
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions { (void)storeActionOptions; }
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions { (void)storeActionOptions; }

- (void)endEncoding {
    os_unfair_lock_lock(&_lock);
    if (_ended) {
        os_unfair_lock_unlock(&_lock);
        return;
    }
    _ended = YES;
    NSArray<NVMTLDeferredRenderCommandEncoder*>* subs = [_subEncoders copy];

    zenada::ZaRenderPassDesc passDesc;
    za_fill_render_pass_desc(_descriptor, &passDesc);
    for (NSUInteger i = 0; i < 8; ++i) {
        if (_hasColorStoreAction[i]) {
            passDesc.colors[i].store_action = static_cast<uint32_t>(_colorStoreActions[i]);
        }
    }
    if (_hasDepthStoreAction) {
        passDesc.depth.store_action = static_cast<uint32_t>(_depthStoreAction);
    }
    if (_hasStencilStoreAction) {
        passDesc.stencil.store_action = static_cast<uint32_t>(_stencilStoreAction);
    }
    os_unfair_lock_unlock(&_lock);

    zenada::ZaCommandBufferState* cbState = _cb ? [_cb zaState] : nullptr;
    if (!cbState) return;

    zenada::ZaRenderEncoderState* encState = zenada::za_render_enc_begin(cbState, &passDesc);
    if (!encState) return;

    NVMTLRenderCommandEncoder* realEnc =
        [[NVMTLRenderCommandEncoder alloc] initWithCommandBuffer:_cb state:encState];
    for (NVMTLDeferredRenderCommandEncoder* sub in subs) {
        [sub replayInto:realEnc];
    }
    [realEnc endEncoding];
}

- (BOOL)separateCommits { return _separateCommits; }
- (void)setSeparateCommits:(BOOL)separateCommits { _separateCommits = separateCommits; }
- (id)endEncodingAndRetrieveProgramAddressTable { [self endEncoding]; return nil; }
- (void)insertSplit {}

@end

// ============================================================================
// NVMTLComputeCommandEncoder
// ============================================================================

@implementation NVMTLComputeCommandEncoder {
    NVMTLCommandBuffer* _cb;
    NVMTLDevice* _device;
    zenada::ZaComputeEncoderState* _state;
    NSString* _label;
    uint64_t _traceID;
    BOOL _ended;
}

- (instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)cb state:(zenada::ZaComputeEncoderState *)state {
    self = [super init];
    if (self) {
        _cb = cb;
        _device = [cb zaDevice];
        _state = state;
        _traceID = za_next_trace_id(_device, (__bridge void *)self);
        _ended = NO;
    }
    return self;
}

- (void)dealloc {
    if (_state && !_ended && !_state->ended) {
        zenada::za_compute_enc_end(_state);
    }
}

- (id<MTLDevice>)device { return _device; }
- (id<MTLCommandBuffer>)commandBuffer { return _cb; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (unsigned long long)globalTraceObjectID { return _traceID; }

- (MTLDispatchType)dispatchType {
    return _state ? static_cast<MTLDispatchType>(_state->dispatch_type) : MTLDispatchTypeSerial;
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    if (_state) zenada::za_compute_enc_end(_state);
}

- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages API_AVAILABLE(macos(26.0), ios(26.0)) {
    (void)afterQueueStages;
    (void)beforeStages;
    if (_state && _state->cb) {
        zenada::za_hazard_flush_barriers(_state->cb);
    }
}

- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    if (_state) zenada::za_compute_enc_set_pso(_state, za_unwrap_cpso(state));
}

- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_state) zenada::za_compute_enc_set_buffer(_state, za_unwrap_buffer(buffer), offset, 0u, static_cast<uint32_t>(index));
}

- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (_state) zenada::za_compute_enc_set_buffer(_state, za_unwrap_buffer(buffer), offset, static_cast<uint32_t>(stride), static_cast<uint32_t>(index));
}

- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (_state) zenada::za_compute_enc_set_buffer_offset(_state, offset, static_cast<uint32_t>(index));
}

- (void)setBufferOffset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    (void)stride;
    if (_state) zenada::za_compute_enc_set_buffer_offset(_state, offset, static_cast<uint32_t>(index));
}

- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger [])offsets withRange:(NSRange)range {
    if (!_state || !buffers || !offsets) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_compute_enc_set_buffer(_state, za_unwrap_buffer(buffers[i]), offsets[i], 0u, static_cast<uint32_t>(range.location + i));
    }
}

- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained [])buffers offsets:(const NSUInteger [])offsets attributeStrides:(const NSUInteger [])strides withRange:(NSRange)range {
    if (!_state || !buffers || !offsets || !strides) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_compute_enc_set_buffer(_state, za_unwrap_buffer(buffers[i]), offsets[i], static_cast<uint32_t>(strides[i]), static_cast<uint32_t>(range.location + i));
    }
}

- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    if (_state) zenada::za_compute_enc_set_bytes(_state, bytes, static_cast<uint32_t>(length), static_cast<uint32_t>(index));
}

- (void)setBytes:(const void *)bytes length:(NSUInteger)length attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    (void)stride;
    if (_state) zenada::za_compute_enc_set_bytes(_state, bytes, static_cast<uint32_t>(length), static_cast<uint32_t>(index));
}

- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (_state) zenada::za_compute_enc_set_texture(_state, za_unwrap_texture(texture), static_cast<uint32_t>(index));
}

- (void)setTextures:(const id<MTLTexture> __unsafe_unretained [])textures withRange:(NSRange)range {
    if (!_state || !textures) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_compute_enc_set_texture(_state, za_unwrap_texture(textures[i]), static_cast<uint32_t>(range.location + i));
    }
}

- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (_state) zenada::za_compute_enc_set_sampler(_state, za_unwrap_sampler(sampler), 0.0f, 1000.0f, static_cast<uint32_t>(index));
}

- (void)setSamplerState:(id<MTLSamplerState>)sampler lodMinClamp:(float)lodMinClamp lodMaxClamp:(float)lodMaxClamp atIndex:(NSUInteger)index {
    if (_state) zenada::za_compute_enc_set_sampler(_state, za_unwrap_sampler(sampler), lodMinClamp, lodMaxClamp, static_cast<uint32_t>(index));
}

- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers withRange:(NSRange)range {
    if (!_state || !samplers) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_compute_enc_set_sampler(_state, za_unwrap_sampler(samplers[i]), 0.0f, 1000.0f, static_cast<uint32_t>(range.location + i));
    }
}

- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])samplers lodMinClamps:(const float [])lodMinClamps lodMaxClamps:(const float [])lodMaxClamps withRange:(NSRange)range {
    if (!_state || !samplers || !lodMinClamps || !lodMaxClamps) return;
    for (NSUInteger i = 0; i < range.length; ++i) {
        zenada::za_compute_enc_set_sampler(_state, za_unwrap_sampler(samplers[i]), lodMinClamps[i], lodMaxClamps[i], static_cast<uint32_t>(range.location + i));
    }
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (_state) zenada::za_compute_enc_set_tg_mem(_state, static_cast<uint32_t>(length), static_cast<uint32_t>(index));
}

- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height { (void)width; (void)height; }
- (void)setStageInRegion:(MTLRegion)region { (void)region; }
- (void)setStageInRegionWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset { (void)indirectBuffer; (void)indirectBufferOffset; }
- (void)setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)visibleFunctionTable atBufferIndex:(NSUInteger)bufferIndex { (void)visibleFunctionTable; (void)bufferIndex; }
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained [])visibleFunctionTables withBufferRange:(NSRange)range { (void)visibleFunctionTables; (void)range; }
- (void)setIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable atBufferIndex:(NSUInteger)bufferIndex { (void)intersectionFunctionTable; (void)bufferIndex; }
- (void)setIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> __unsafe_unretained [])intersectionFunctionTables withBufferRange:(NSRange)range { (void)intersectionFunctionTables; (void)range; }

- (void)setAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure atBufferIndex:(NSUInteger)bufferIndex {
    if (_state) zenada::za_compute_enc_set_buffer(_state, za_unwrap_buffer((id<MTLBuffer>)accelerationStructure), 0u, 0u, static_cast<uint32_t>(bufferIndex));
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (_state) {
        zenada::za_compute_enc_dispatch(
            _state,
            static_cast<uint32_t>(threadgroupsPerGrid.width),
            static_cast<uint32_t>(threadgroupsPerGrid.height),
            static_cast<uint32_t>(threadgroupsPerGrid.depth),
            static_cast<uint32_t>(threadsPerThreadgroup.width),
            static_cast<uint32_t>(threadsPerThreadgroup.height),
            static_cast<uint32_t>(threadsPerThreadgroup.depth),
            false);
    }
}

- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (_state) {
        zenada::za_compute_enc_dispatch_indirect(
            _state,
            za_unwrap_buffer(indirectBuffer),
            indirectBufferOffset,
            static_cast<uint32_t>(threadsPerThreadgroup.width),
            static_cast<uint32_t>(threadsPerThreadgroup.height),
            static_cast<uint32_t>(threadsPerThreadgroup.depth));
    }
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (_state) {
        zenada::za_compute_enc_dispatch(
            _state,
            static_cast<uint32_t>(threadsPerGrid.width),
            static_cast<uint32_t>(threadsPerGrid.height),
            static_cast<uint32_t>(threadsPerGrid.depth),
            static_cast<uint32_t>(threadsPerThreadgroup.width),
            static_cast<uint32_t>(threadsPerThreadgroup.height),
            static_cast<uint32_t>(threadsPerThreadgroup.depth),
            true);
    }
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)executionRange { (void)indirectCommandBuffer; (void)executionRange; }
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandbuffer indirectBuffer:(id<MTLBuffer>)indirectRangeBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset { (void)indirectCommandbuffer; (void)indirectRangeBuffer; (void)indirectBufferOffset; }
- (void)updateFence:(id<MTLFence>)fence { (void)fence; }
- (void)waitForFence:(id<MTLFence>)fence { (void)fence; }
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage { (void)resource; (void)usage; }
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage { (void)resources; (void)count; (void)usage; }
- (void)useHeap:(id<MTLHeap>)heap { (void)heap; }
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained [])heaps count:(NSUInteger)count { (void)heaps; (void)count; }

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    (void)scope;
    if (_state && _state->cb) zenada::za_hazard_flush_barriers(_state->cb);
}

- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count {
    (void)resources; (void)count;
    if (_state && _state->cb) zenada::za_hazard_flush_barriers(_state->cb);
}

- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer atSampleIndex:(NSUInteger)sampleIndex withBarrier:(BOOL)barrier {
    (void)sampleBuffer; (void)sampleIndex; (void)barrier;
}

- (void)setThreadgroupDistributionMode:(NSInteger)mode { (void)mode; }
- (id)newKernelDebugInfo { return nil; }
- (void)setThreadgroupDistributionModeWithClusterGroupIndex:(uint32_t)index { (void)index; }
- (void)setThreadgroupPackingDisabled:(BOOL)disabled { (void)disabled; }
- (void)setToolsDispatchBufferSPI:(uint64_t)addr atIndex:(NSUInteger)index { (void)addr; (void)index; }
- (void)useResidencySet:(id<MTLResidencySet>)residencySet { (void)residencySet; }
- (void)useResidencySets:(const id<MTLResidencySet> __unsafe_unretained [])residencySets count:(NSUInteger)count { (void)residencySets; (void)count; }
- (id)endEncodingAndRetrieveProgramAddressTable { [self endEncoding]; return nil; }
- (void)insertSplit {}

@end

// ============================================================================
// NVMTLBlitCommandEncoder
// ============================================================================

@implementation NVMTLBlitCommandEncoder {
    NVMTLCommandBuffer* _cb;
    NVMTLDevice* _device;
    zenada::ZaBlitEncoderState* _state;
    NSString* _label;
    uint64_t _traceID;
    BOOL _ended;
}

- (instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)cb state:(zenada::ZaBlitEncoderState *)state {
    self = [super init];
    if (self) {
        _cb = cb;
        _device = [cb zaDevice];
        _state = state;
        _traceID = za_next_trace_id(_device, (__bridge void *)self);
        _ended = NO;
    }
    return self;
}

- (void)dealloc {
    if (_state && !_ended && !_state->ended) {
        zenada::za_blit_enc_end(_state);
    }
}

- (id<MTLDevice>)device { return _device; }
- (id<MTLCommandBuffer>)commandBuffer { return _cb; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (unsigned long long)globalTraceObjectID { return _traceID; }

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    if (_state) zenada::za_blit_enc_end(_state);
}

- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages API_AVAILABLE(macos(26.0), ios(26.0)) {
    (void)afterQueueStages;
    (void)beforeStages;
    if (_state && _state->cb) {
        zenada::za_hazard_flush_barriers(_state->cb);
    }
}

- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer sourceOffset:(NSUInteger)sourceOffset toBuffer:(id<MTLBuffer>)destinationBuffer destinationOffset:(NSUInteger)destinationOffset size:(NSUInteger)size {
    if (_state) {
        zenada::za_blit_copy_buffer(
            _state,
            za_unwrap_buffer(sourceBuffer), sourceOffset,
            za_unwrap_buffer(destinationBuffer), destinationOffset,
            size);
    }
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer sourceOffset:(NSUInteger)sourceOffset sourceBytesPerRow:(NSUInteger)sourceBytesPerRow sourceBytesPerImage:(NSUInteger)sourceBytesPerImage sourceSize:(MTLSize)sourceSize toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin {
    if (_state) {
        zenada::za_blit_copy_buffer_to_texture(
            _state,
            za_unwrap_buffer(sourceBuffer), sourceOffset,
            static_cast<uint32_t>(sourceBytesPerRow), static_cast<uint32_t>(sourceBytesPerImage),
            static_cast<uint32_t>(sourceSize.width), static_cast<uint32_t>(sourceSize.height), static_cast<uint32_t>(sourceSize.depth),
            za_unwrap_texture(destinationTexture),
            static_cast<uint32_t>(destinationSlice), static_cast<uint32_t>(destinationLevel),
            static_cast<uint32_t>(destinationOrigin.x), static_cast<uint32_t>(destinationOrigin.y), static_cast<uint32_t>(destinationOrigin.z));
    }
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer sourceOffset:(NSUInteger)sourceOffset sourceBytesPerRow:(NSUInteger)sourceBytesPerRow sourceBytesPerImage:(NSUInteger)sourceBytesPerImage sourceSize:(MTLSize)sourceSize toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin options:(MTLBlitOption)options {
    (void)options;
    [self copyFromBuffer:sourceBuffer sourceOffset:sourceOffset sourceBytesPerRow:sourceBytesPerRow sourceBytesPerImage:sourceBytesPerImage sourceSize:sourceSize toTexture:destinationTexture destinationSlice:destinationSlice destinationLevel:destinationLevel destinationOrigin:destinationOrigin];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toBuffer:(id<MTLBuffer>)destinationBuffer destinationOffset:(NSUInteger)destinationOffset destinationBytesPerRow:(NSUInteger)destinationBytesPerRow destinationBytesPerImage:(NSUInteger)destinationBytesPerImage {
    if (_state) {
        zenada::za_blit_copy_texture_to_buffer(
            _state,
            za_unwrap_texture(sourceTexture),
            static_cast<uint32_t>(sourceSlice), static_cast<uint32_t>(sourceLevel),
            static_cast<uint32_t>(sourceOrigin.x), static_cast<uint32_t>(sourceOrigin.y), static_cast<uint32_t>(sourceOrigin.z),
            static_cast<uint32_t>(sourceSize.width), static_cast<uint32_t>(sourceSize.height), static_cast<uint32_t>(sourceSize.depth),
            za_unwrap_buffer(destinationBuffer), destinationOffset,
            static_cast<uint32_t>(destinationBytesPerRow), static_cast<uint32_t>(destinationBytesPerImage));
    }
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toBuffer:(id<MTLBuffer>)destinationBuffer destinationOffset:(NSUInteger)destinationOffset destinationBytesPerRow:(NSUInteger)destinationBytesPerRow destinationBytesPerImage:(NSUInteger)destinationBytesPerImage options:(MTLBlitOption)options {
    (void)options;
    [self copyFromTexture:sourceTexture sourceSlice:sourceSlice sourceLevel:sourceLevel sourceOrigin:sourceOrigin sourceSize:sourceSize toBuffer:destinationBuffer destinationOffset:destinationOffset destinationBytesPerRow:destinationBytesPerRow destinationBytesPerImage:destinationBytesPerImage];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin {
    if (_state) {
        zenada::za_blit_copy_texture(
            _state,
            za_unwrap_texture(sourceTexture),
            static_cast<uint32_t>(sourceSlice), static_cast<uint32_t>(sourceLevel),
            static_cast<uint32_t>(sourceOrigin.x), static_cast<uint32_t>(sourceOrigin.y), static_cast<uint32_t>(sourceOrigin.z),
            za_unwrap_texture(destinationTexture),
            static_cast<uint32_t>(destinationSlice), static_cast<uint32_t>(destinationLevel),
            static_cast<uint32_t>(destinationOrigin.x), static_cast<uint32_t>(destinationOrigin.y), static_cast<uint32_t>(destinationOrigin.z),
            static_cast<uint32_t>(sourceSize.width), static_cast<uint32_t>(sourceSize.height), static_cast<uint32_t>(sourceSize.depth));
    }
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel sliceCount:(NSUInteger)sliceCount levelCount:(NSUInteger)levelCount {
    if (!_state || !sourceTexture || !destinationTexture) return;
    zenada::ZaTextureState* src = za_unwrap_texture(sourceTexture);
    zenada::ZaTextureState* dst = za_unwrap_texture(destinationTexture);
    if (!src || !dst) return;

    for (NSUInteger l = 0; l < levelCount; ++l) {
        uint32_t sl = static_cast<uint32_t>(sourceLevel + l);
        uint32_t dl = static_cast<uint32_t>(destinationLevel + l);
        uint32_t w = (src->width >> sl) > 0 ? (src->width >> sl) : 1u;
        uint32_t h = (src->height >> sl) > 0 ? (src->height >> sl) : 1u;
        uint32_t d = (src->depth >> sl) > 0 ? (src->depth >> sl) : 1u;
        for (NSUInteger s = 0; s < sliceCount; ++s) {
            zenada::za_blit_copy_texture(
                _state,
                src, static_cast<uint32_t>(sourceSlice + s), sl, 0u, 0u, 0u,
                dst, static_cast<uint32_t>(destinationSlice + s), dl, 0u, 0u, 0u,
                w, h, d);
        }
    }
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture toTexture:(id<MTLTexture>)destinationTexture {
    if (!sourceTexture || !destinationTexture) return;
    NSUInteger sLevel = 0;
    NSUInteger dLevel = 0;
    NSUInteger sw = sourceTexture.width;
    NSUInteger sh = sourceTexture.height;
    NSUInteger dw = destinationTexture.width;
    NSUInteger dh = destinationTexture.height;

    if (sw > dw || sh > dh) {
        for (NSUInteger l = 0; l < sourceTexture.mipmapLevelCount; ++l) {
            NSUInteger lw = (sw >> l) > 0 ? (sw >> l) : 1;
            NSUInteger lh = (sh >> l) > 0 ? (sh >> l) : 1;
            if (lw == dw && lh == dh) {
                sLevel = l;
                break;
            }
        }
    } else if (dw > sw || dh > sh) {
        for (NSUInteger l = 0; l < destinationTexture.mipmapLevelCount; ++l) {
            NSUInteger lw = (dw >> l) > 0 ? (dw >> l) : 1;
            NSUInteger lh = (dh >> l) > 0 ? (dh >> l) : 1;
            if (lw == sw && lh == sh) {
                dLevel = l;
                break;
            }
        }
    }

    NSUInteger sRem = sourceTexture.mipmapLevelCount - sLevel;
    NSUInteger dRem = destinationTexture.mipmapLevelCount - dLevel;
    NSUInteger levelCount = sRem < dRem ? sRem : dRem;
    NSUInteger sliceCount = sourceTexture.arrayLength < destinationTexture.arrayLength
                                ? sourceTexture.arrayLength
                                : destinationTexture.arrayLength;
    if (levelCount > 0 && sliceCount > 0) {
        [self copyFromTexture:sourceTexture sourceSlice:0 sourceLevel:sLevel
                    toTexture:destinationTexture destinationSlice:0 destinationLevel:dLevel
                   sliceCount:sliceCount levelCount:levelCount];
    }
}

- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    if (_state) {
        zenada::za_blit_fill_buffer(_state, za_unwrap_buffer(buffer), range.location, range.length, value);
    }
}

- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {
    if (_state) zenada::za_blit_generate_mipmaps(_state, za_unwrap_texture(texture));
}

- (void)synchronizeResource:(id<MTLResource>)resource {
    if (!_state || !resource) return;
    if ([resource conformsToProtocol:@protocol(MTLTexture)]) {
        zenada::za_blit_synchronize_resource(_state, nullptr, za_unwrap_texture((id<MTLTexture>)resource));
    } else if ([resource conformsToProtocol:@protocol(MTLBuffer)]) {
        zenada::za_blit_synchronize_resource(_state, za_unwrap_buffer((id<MTLBuffer>)resource), nullptr);
    }
}

- (void)synchronizeTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    (void)slice;
    (void)level;
    if (_state) {
        zenada::za_blit_synchronize_resource(_state, nullptr, za_unwrap_texture(texture));
    }
}

- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture { (void)texture; }
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level { (void)texture; (void)slice; (void)level; }
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture { (void)texture; }
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level { (void)texture; (void)slice; (void)level; }
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range { (void)buffer; (void)range; }
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source sourceRange:(NSRange)sourceRange destination:(id<MTLIndirectCommandBuffer>)destination destinationIndex:(NSUInteger)destinationIndex {
    (void)source; (void)sourceRange; (void)destination; (void)destinationIndex;
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)range { (void)indirectCommandBuffer; (void)range; }
- (void)updateFence:(id<MTLFence>)fence { (void)fence; }
- (void)waitForFence:(id<MTLFence>)fence { (void)fence; }
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer atSampleIndex:(NSUInteger)sampleIndex withBarrier:(BOOL)barrier { (void)sampleBuffer; (void)sampleIndex; (void)barrier; }
- (void)resolveCounters:(id<MTLCounterSampleBuffer>)sampleBuffer inRange:(NSRange)range destinationBuffer:(id<MTLBuffer>)destinationBuffer destinationOffset:(NSUInteger)destinationOffset {
    (void)sampleBuffer; (void)range; (void)destinationBuffer; (void)destinationOffset;
}
- (void)copyFromTensor:(id<MTLTensor>)sourceTensor sourceOrigin:(MTLTensorExtents *)sourceOrigin sourceDimensions:(MTLTensorExtents *)sourceDimensions toTensor:(id<MTLTensor>)destinationTensor destinationOrigin:(MTLTensorExtents *)destinationOrigin destinationDimensions:(MTLTensorExtents *)destinationDimensions API_AVAILABLE(macos(26.0), ios(26.0)) {
    (void)sourceTensor; (void)sourceOrigin; (void)sourceDimensions; (void)destinationTensor; (void)destinationOrigin; (void)destinationDimensions;
}

struct ZaTensorSliceSPI { __unsafe_unretained id a; __unsafe_unretained id b; };
- (void)copyFromTensor:(id)sourceTensor sourceSlice:(struct ZaTensorSliceSPI)sourceSlice toTensor:(id)destinationTensor destinationSlice:(struct ZaTensorSliceSPI)destinationSlice {
    (void)sourceTensor; (void)sourceSlice; (void)destinationTensor; (void)destinationSlice;
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin options:(MTLBlitOption)options {
    (void)options;
    [self copyFromTexture:sourceTexture sourceSlice:sourceSlice sourceLevel:sourceLevel sourceOrigin:sourceOrigin sourceSize:sourceSize toTexture:destinationTexture destinationSlice:destinationSlice destinationLevel:destinationLevel destinationOrigin:destinationOrigin];
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range pattern4:(uint32_t)pattern4 {
    if (!buffer || range.length == 0) return;
    void* ptr = [buffer contents];
    if (ptr && (range.location + range.length) <= [buffer length]) {
        uint8_t* dst = (uint8_t*)ptr + range.location;
        NSUInteger i = 0;
        for (; i + 4 <= range.length; i += 4) memcpy(dst + i, &pattern4, 4);
        if (i < range.length) memcpy(dst + i, &pattern4, range.length - i);
        return;
    }
    [self fillBuffer:buffer range:range value:(uint8_t)(pattern4 & 0xFFu)];
}
- (void)fillTexture:(id<MTLTexture>)texture level:(NSUInteger)level slice:(NSUInteger)slice region:(MTLRegion)region bytes:(const void*)bytes length:(NSUInteger)length {
    (void)texture; (void)level; (void)slice; (void)region; (void)bytes; (void)length;
}
- (void)fillTexture:(id<MTLTexture>)texture level:(NSUInteger)level slice:(NSUInteger)slice region:(MTLRegion)region color:(MTLClearColor)color {
    (void)texture; (void)level; (void)slice; (void)region; (void)color;
}
- (void)fillTexture:(id<MTLTexture>)texture level:(NSUInteger)level slice:(NSUInteger)slice region:(MTLRegion)region color:(MTLClearColor)color pixelFormat:(MTLPixelFormat)pixelFormat {
    (void)texture; (void)level; (void)slice; (void)region; (void)color; (void)pixelFormat;
}
- (void)invalidateCompressedTexture:(id<MTLTexture>)texture { (void)texture; }
- (void)invalidateCompressedTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level { (void)texture; (void)slice; (void)level; }
- (void)optimizeContentsForTexture:(id<MTLTexture>)texture readAccessPattern:(NSInteger)pattern readAccessor:(NSInteger)accessor {
    (void)texture; (void)pattern; (void)accessor;
}
- (void)optimizeContentsForTexture:(id<MTLTexture>)texture readAccessPattern:(NSInteger)pattern readAccessor:(NSInteger)accessor slice:(NSUInteger)slice level:(NSUInteger)level {
    (void)texture; (void)pattern; (void)accessor; (void)slice; (void)level;
}
- (id)endEncodingAndRetrieveProgramAddressTable { [self endEncoding]; return nil; }
- (void)insertSplit {}

@end

// ============================================================================
// NVMTLResourceStateCommandEncoder
// ============================================================================

@implementation NVMTLResourceStateCommandEncoder {
    NVMTLCommandBuffer* _cb;
    NVMTLDevice* _device;
    NSString* _label;
    BOOL _ended;
}

- (instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)cb {
    self = [super init];
    if (self) {
        _cb = cb;
        _device = [cb zaDevice];
        _ended = NO;
    }
    return self;
}

- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }

- (void)endEncoding {
    _ended = YES;
}

- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages API_AVAILABLE(macos(26.0), ios(26.0)) {
    (void)afterQueueStages;
    (void)beforeStages;
    if (_cb && [_cb zaState]) {
        zenada::za_hazard_flush_barriers([_cb zaState]);
    }
}

- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)updateFence:(id<MTLFence>)fence { (void)fence; }
- (void)waitForFence:(id<MTLFence>)fence { (void)fence; }

- (void)updateTextureMapping:(id<MTLTexture>)texture mode:(const MTLSparseTextureMappingMode)mode region:(const MTLRegion)region mipLevel:(const NSUInteger)mipLevel slice:(const NSUInteger)slice {
    (void)texture; (void)mode; (void)region; (void)mipLevel; (void)slice;
    if (_device && [_device zaState] && [_device zaState]->vk_engine.vk.nvk_sparse_bind_v1) {
        [_device zaState]->vk_engine.vk.nvk_sparse_bind_v1();
    }
}

- (void)updateTextureMappings:(id<MTLTexture>)texture mode:(const MTLSparseTextureMappingMode)mode regions:(const MTLRegion[])regions mipLevels:(const NSUInteger[])mipLevels slices:(const NSUInteger[])slices numRegions:(NSUInteger)numRegions {
    (void)texture; (void)mode; (void)regions; (void)mipLevels; (void)slices; (void)numRegions;
    if (_device && [_device zaState] && [_device zaState]->vk_engine.vk.nvk_sparse_bind_v1) {
        [_device zaState]->vk_engine.vk.nvk_sparse_bind_v1();
    }
}

- (void)updateTextureMapping:(id<MTLTexture>)texture mode:(const MTLSparseTextureMappingMode)mode indirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    (void)texture; (void)mode; (void)indirectBuffer; (void)indirectBufferOffset;
    if (_device && [_device zaState] && [_device zaState]->vk_engine.vk.nvk_sparse_bind_v1) {
        [_device zaState]->vk_engine.vk.nvk_sparse_bind_v1();
    }
}

- (void)moveTextureMappingsFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin {
    (void)sourceTexture; (void)sourceSlice; (void)sourceLevel; (void)sourceOrigin; (void)sourceSize;
    (void)destinationTexture; (void)destinationSlice; (void)destinationLevel; (void)destinationOrigin;
}

- (id)endEncodingAndRetrieveProgramAddressTable { [self endEncoding]; return nil; }
- (void)insertSplit {}

@end

// ============================================================================
// NVMTLAccelerationStructureCommandEncoder
// ============================================================================

@implementation NVMTLAccelerationStructureCommandEncoder {
    NVMTLCommandBuffer* _cb;
    NVMTLDevice* _device;
    NSString* _label;
    BOOL _ended;
}

- (instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)cb {
    self = [super init];
    if (self) {
        _cb = cb;
        _device = [cb zaDevice];
        _ended = NO;
    }
    return self;
}

- (id<MTLDevice>)device { return _device; }
- (id<MTLCommandBuffer>)commandBuffer { return _cb; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }

- (void)endEncoding {
    _ended = YES;
}

- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages API_AVAILABLE(macos(26.0), ios(26.0)) {
    (void)afterQueueStages;
    (void)beforeStages;
    if (_cb && [_cb zaState]) {
        zenada::za_hazard_flush_barriers([_cb zaState]);
    }
}

- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}

- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure descriptor:(MTLAccelerationStructureDescriptor *)descriptor scratchBuffer:(id<MTLBuffer>)scratchBuffer scratchBufferOffset:(NSUInteger)scratchBufferOffset {
    (void)accelerationStructure; (void)descriptor; (void)scratchBuffer; (void)scratchBufferOffset;
}

- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure descriptor:(MTLAccelerationStructureDescriptor *)descriptor destination:(id<MTLAccelerationStructure>)destinationAccelerationStructure scratchBuffer:(id<MTLBuffer>)scratchBuffer scratchBufferOffset:(NSUInteger)scratchBufferOffset {
    (void)sourceAccelerationStructure; (void)descriptor; (void)destinationAccelerationStructure; (void)scratchBuffer; (void)scratchBufferOffset;
}

- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure descriptor:(MTLAccelerationStructureDescriptor *)descriptor destination:(id<MTLAccelerationStructure>)destinationAccelerationStructure scratchBuffer:(id<MTLBuffer>)scratchBuffer scratchBufferOffset:(NSUInteger)scratchBufferOffset options:(MTLAccelerationStructureRefitOptions)options {
    (void)sourceAccelerationStructure; (void)descriptor; (void)destinationAccelerationStructure; (void)scratchBuffer; (void)scratchBufferOffset; (void)options;
}

- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    (void)sourceAccelerationStructure; (void)destinationAccelerationStructure;
}

- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure toBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset {
    (void)accelerationStructure; (void)buffer; (void)offset;
}

- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure toBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset sizeDataType:(MTLDataType)sizeDataType {
    (void)accelerationStructure; (void)buffer; (void)offset; (void)sizeDataType;
}

- (void)copyAndCompactAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    (void)sourceAccelerationStructure; (void)destinationAccelerationStructure;
}

- (void)updateFence:(id<MTLFence>)fence { (void)fence; }
- (void)waitForFence:(id<MTLFence>)fence { (void)fence; }
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage { (void)resource; (void)usage; }
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])resources count:(NSUInteger)count usage:(MTLResourceUsage)usage { (void)resources; (void)count; (void)usage; }
- (void)useHeap:(id<MTLHeap>)heap { (void)heap; }
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained [])heaps count:(NSUInteger)count { (void)heaps; (void)count; }
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer atSampleIndex:(NSUInteger)sampleIndex withBarrier:(BOOL)barrier { (void)sampleBuffer; (void)sampleIndex; (void)barrier; }

@end
