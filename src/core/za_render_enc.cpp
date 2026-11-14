#include "za_driver_state.hpp"

#ifdef __APPLE__
#include <IOSurface/IOSurface.h>
#endif

namespace zenada {

namespace {

inline VkAttachmentLoadOp mtl_to_vk_load_op(uint32_t mtl_load_action) noexcept {
    // MTLLoadAction: 0 = DontCare, 1 = Load, 2 = Clear
    switch (mtl_load_action) {
        case 1: return VK_ATTACHMENT_LOAD_OP_LOAD;
        case 2: return VK_ATTACHMENT_LOAD_OP_CLEAR;
        case 0:
        default: return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    }
}

inline VkAttachmentStoreOp mtl_to_vk_store_op(uint32_t mtl_store_action) noexcept {
    // MTLStoreAction: 0 = DontCare, 1 = Store, 2 = MultisampleResolve, 3 = StoreAndMultisampleResolve, 4 = Unknown
    switch (mtl_store_action) {
        case 0: return VK_ATTACHMENT_STORE_OP_DONT_CARE;
        case 1:
        case 2:
        case 3:
        case 4:
        default: return VK_ATTACHMENT_STORE_OP_STORE;
    }
}

inline void avx512_nonzero_mask32(const void* const* ptrs, uint32_t* out_mask) noexcept {
    const __m512i z = _mm512_setzero_si512();
    uint32_t m = 0;
    for (uint32_t g = 0; g < 4; ++g) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const uint8_t*>(ptrs) + g * 64);
        const __mmask8 nz = _mm512_cmpneq_epi64_mask(v, z);
        m |= static_cast<uint32_t>(nz) << (g * 8);
    }
    *out_mask = m;
}

inline void avx512_nonzero_mask128(const void* const* ptrs, uint64_t* out_lo, uint64_t* out_hi) noexcept {
    const __m512i z = _mm512_setzero_si512();
    uint64_t lo = 0;
    uint64_t hi = 0;
    for (uint32_t g = 0; g < 8; ++g) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const uint8_t*>(ptrs) + g * 64);
        const __mmask8 nz = _mm512_cmpneq_epi64_mask(v, z);
        lo |= static_cast<uint64_t>(nz) << (g * 8);
    }
    for (uint32_t g = 0; g < 8; ++g) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const uint8_t*>(ptrs) + (8 + g) * 64);
        const __mmask8 nz = _mm512_cmpneq_epi64_mask(v, z);
        hi |= static_cast<uint64_t>(nz) << (g * 8);
    }
    *out_lo = lo;
    *out_hi = hi;
}

inline void avx512_nonzero_mask16(const void* const* ptrs, uint32_t* out_mask) noexcept {
    const __m512i z = _mm512_setzero_si512();
    const __m512i v0 = _mm512_loadu_si512(ptrs);
    const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const uint8_t*>(ptrs) + 64);
    const __mmask8 nz0 = _mm512_cmpneq_epi64_mask(v0, z);
    const __mmask8 nz1 = _mm512_cmpneq_epi64_mask(v1, z);
    *out_mask = static_cast<uint32_t>(nz0) | (static_cast<uint32_t>(nz1) << 8);
}

inline bool avx512_memeq(const void* a, const void* b, size_t bytes) noexcept {
    const uint8_t* pa = static_cast<const uint8_t*>(a);
    const uint8_t* pb = static_cast<const uint8_t*>(b);
    size_t off = 0;
    while (off + 64 <= bytes) {
        if (za_avx512_diff_mask8_u64(
                reinterpret_cast<const uint64_t*>(pa + off),
                reinterpret_cast<const uint64_t*>(pb + off)) != 0) {
            return false;
        }
        off += 64;
    }
    if (off < bytes) {
        return memcmp(pa + off, pb + off, bytes - off) == 0;
    }
    return true;
}

inline void clear_stage_dirty(ZaStageBindings& sb) noexcept {
    sb.buf_dirty_mask = 0;
    sb.samp_dirty_mask = 0;
    sb.tex_dirty_lo = 0;
    sb.tex_dirty_hi = 0;
    sb.bda_table_dirty = 0;
}

void flush_render_stage_descriptors(
    ZaDeviceState* dev,
    ZaCommandBufferState* cb,
    ZaStageBindings& sb,
    VkPipelineLayout layout,
    uint32_t set_index,
    bool is_fragment) noexcept
{
    if (sb.buf_dirty_mask == 0 && sb.tex_dirty_lo == 0 && sb.tex_dirty_hi == 0 &&
        sb.samp_dirty_mask == 0 && sb.bda_table_dirty == 0) {
        return;
    }

    const ZaVkDispatch& vk = dev->vk_engine.vk;
    if (!vk.vkUpdateDescriptorSets || !vk.vkCmdBindDescriptorSets) {
        clear_stage_dirty(sb);
        return;
    }

    VkDescriptorSet dset = za_vk_alloc_stage_set(dev, is_fragment);
    if (dset == VK_NULL_HANDLE) {
        clear_stage_dirty(sb);
        return;
    }

    VkWriteDescriptorSet writes[320];
    VkDescriptorBufferInfo buf_infos[34];
    VkDescriptorImageInfo img_infos[128];
    VkDescriptorImageInfo storage_infos[128];
    VkDescriptorImageInfo samp_infos[16];
    uint32_t write_count = 0;
    uint32_t buf_info_count = 0;
    uint32_t img_info_count = 0;
    uint32_t storage_info_count = 0;
    uint32_t samp_info_count = 0;

    // Probe bound buffers and inline bytes via AVX-512
    uint32_t active_buf_mask = 0;
    uint32_t active_addr_mask = 0;
    avx512_nonzero_mask32(reinterpret_cast<const void* const*>(sb.buffers), &active_buf_mask);
    avx512_nonzero_mask32(reinterpret_cast<const void* const*>(sb.buf_addrs), &active_addr_mask);
    uint32_t buf_mask = (active_buf_mask | active_addr_mask | sb.buf_dirty_mask) & 0x3FFFFFFFu; // slots 0..29

    while (buf_mask != 0) {
        uint32_t i = static_cast<uint32_t>(__builtin_ctz(buf_mask));
        buf_mask &= buf_mask - 1u;

        VkBuffer vk_buf = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        VkDeviceSize range = VK_WHOLE_SIZE;

        if (sb.buffers[i] != nullptr && sb.buffers[i]->vk_buffer != VK_NULL_HANDLE) {
            vk_buf = sb.buffers[i]->vk_buffer;
            offset = sb.buf_offsets[i];
            if (sb.buffers[i]->length > offset) {
                range = sb.buffers[i]->length - offset;
            }
        } else if (sb.buffers[i] == nullptr && sb.buf_addrs[i] != 0 && cb->inline_buf != VK_NULL_HANDLE) {
            vk_buf = cb->inline_buf;
            offset = sb.buf_offsets[i];
            range = sb.buf_strides[i] > 0 ? sb.buf_strides[i] : VK_WHOLE_SIZE;
        }

        if (vk_buf != VK_NULL_HANDLE && buf_info_count < 32 && write_count < 320) {
            buf_infos[buf_info_count] = {vk_buf, offset, range};
            VkWriteDescriptorSet& w = writes[write_count++];
            w = {};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = dset;
            w.dstBinding = ZA_BUFFER_BINDING_BASE + i;
            w.dstArrayElement = 0;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = &buf_infos[buf_info_count++];
        }
    }

    // Probe bound textures via AVX-512 upfront so Binding 640 fits slots 0..31 (BDAs) + 64..191 (sampled slots)
    uint64_t tex_lo = 0, tex_hi = 0;
    avx512_nonzero_mask128(reinterpret_cast<const void* const*>(sb.textures), &tex_lo, &tex_hi);
    tex_lo |= sb.tex_dirty_lo;
    tex_hi |= sb.tex_dirty_hi;

    uint32_t max_tex_idx = 0;
    bool has_tex = (tex_lo | tex_hi) != 0;
    if (tex_hi != 0) {
        max_tex_idx = 64u + (63u - static_cast<uint32_t>(__builtin_clzll(tex_hi)));
    } else if (tex_lo != 0) {
        max_tex_idx = 63u - static_cast<uint32_t>(__builtin_clzll(tex_lo));
    }
    uint32_t table_bytes = has_tex ? ((((64u + max_tex_idx + 1u) * 8u) + 63u) & ~63u) : 256u;

    // Unified Slot 30 BDA table (256B) + Binding 640 synthetic resource table (BDAs + bindless texture slots)
    uint64_t* table_u64 = nullptr;
    uint32_t table_u64_count = 0;
    if ((buf_info_count + 1u) < 34u && (write_count + 1u) < 320u) {
        void* bda_cpu = nullptr;
        uint64_t bda_gpu = za_cmd_buffer_alloc_inline_bytes(cb, nullptr, table_bytes, &bda_cpu);
        if (bda_cpu != nullptr && cb->inline_buf != VK_NULL_HANDLE) {
            za_avx512_copy_blocks(bda_cpu, sb.buf_addrs, 256u);
            if (table_bytes > 256u) {
                __m512i zero_v = _mm512_setzero_si512();
                uint8_t* zptr = static_cast<uint8_t*>(bda_cpu) + 256u;
                for (uint32_t off = 256u; off < table_bytes; off += 64u, zptr += 64u) {
                    _mm512_storeu_si512(zptr, zero_v);
                }
            }
            table_u64 = static_cast<uint64_t*>(bda_cpu);
            table_u64_count = table_bytes / 8u;
            uint64_t table_off = 0;
            if (bda_gpu >= cb->inline_gpu_addr && (bda_gpu - cb->inline_gpu_addr) < cb->inline_capacity) {
                table_off = bda_gpu - cb->inline_gpu_addr;
            } else if (cb->inline_cpu_ptr && reinterpret_cast<uint8_t*>(bda_cpu) >= cb->inline_cpu_ptr) {
                table_off = static_cast<uint64_t>(reinterpret_cast<uint8_t*>(bda_cpu) - cb->inline_cpu_ptr);
            }

            buf_infos[buf_info_count] = {cb->inline_buf, table_off, 256u};
            VkWriteDescriptorSet& w30 = writes[write_count++];
            w30 = {};
            w30.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w30.dstSet = dset;
            w30.dstBinding = ZA_BUFFER_BDA_TABLE_SLOT;
            w30.dstArrayElement = 0;
            w30.descriptorCount = 1;
            w30.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w30.pBufferInfo = &buf_infos[buf_info_count++];

            buf_infos[buf_info_count] = {cb->inline_buf, table_off, table_bytes};
            VkWriteDescriptorSet& w640 = writes[write_count++];
            w640 = {};
            w640.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w640.dstSet = dset;
            w640.dstBinding = ZA_SYNTHETIC_BINDING_BASE;
            w640.dstArrayElement = 0;
            w640.descriptorCount = 1;
            w640.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w640.pBufferInfo = &buf_infos[buf_info_count++];
        }
    }

    for (uint32_t half = 0; half < 2; ++half) {
        uint64_t m = (half == 0) ? tex_lo : tex_hi;
        uint32_t base = half * 64u;
        while (m != 0) {
            uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
            m &= m - 1ULL;
            uint32_t idx = base + bit;
            ZaTextureState* tex = sb.textures[idx];
            if (!tex) continue;

            if (table_u64 != nullptr && (64u + idx) < table_u64_count) {
                table_u64[64u + idx] = static_cast<uint64_t>(tex->bindless_sampled_slot);
            }

            if (tex->vk_image_view != VK_NULL_HANDLE && img_info_count < 128 && write_count < 320) {
                img_infos[img_info_count] = {VK_NULL_HANDLE, tex->vk_image_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                VkWriteDescriptorSet& w = writes[write_count++];
                w = {};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = dset;
                w.dstBinding = ZA_TEXTURE_BINDING_BASE + idx;
                w.dstArrayElement = 0;
                w.descriptorCount = 1;
                w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                w.pImageInfo = &img_infos[img_info_count++];
            }

            if (tex->vk_storage_view != VK_NULL_HANDLE && storage_info_count < 128 && write_count < 320) {
                storage_infos[storage_info_count] = {VK_NULL_HANDLE, tex->vk_storage_view, VK_IMAGE_LAYOUT_GENERAL};
                VkWriteDescriptorSet& w = writes[write_count++];
                w = {};
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = dset;
                w.dstBinding = ZA_STORAGE_TEXTURE_BINDING_BASE + idx;
                w.dstArrayElement = 0;
                w.descriptorCount = 1;
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                w.pImageInfo = &storage_infos[storage_info_count++];
            }
        }
    }

    // Probe bound samplers via AVX-512
    uint32_t samp_mask = 0;
    avx512_nonzero_mask16(reinterpret_cast<const void* const*>(sb.samplers), &samp_mask);
    samp_mask = (samp_mask | sb.samp_dirty_mask) & 0xFFFFu;

    while (samp_mask != 0) {
        uint32_t i = static_cast<uint32_t>(__builtin_ctz(samp_mask));
        samp_mask &= samp_mask - 1u;
        ZaSamplerState* samp = sb.samplers[i];
        if (!samp || samp->vk_sampler == VK_NULL_HANDLE) continue;
        if (samp_info_count < 16 && write_count < 320) {
            samp_infos[samp_info_count] = {samp->vk_sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
            VkWriteDescriptorSet& w = writes[write_count++];
            w = {};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = dset;
            w.dstBinding = ZA_SAMPLER_BINDING_BASE + i;
            w.dstArrayElement = 0;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
            w.pImageInfo = &samp_infos[samp_info_count++];
        }
    }

    if (write_count > 0) {
        vk.vkUpdateDescriptorSets(dev->vk_engine.device, write_count, writes, 0, nullptr);
    }

    if (layout != VK_NULL_HANDLE) {
        vk.vkCmdBindDescriptorSets(
            cb->vk_cmd,
            VK_PIPELINE_BIND_POINT_GRAPHICS,
            layout,
            set_index,
            1,
            &dset,
            0,
            nullptr);
    }

    clear_stage_dirty(sb);
}

inline void mark_texture_if_iosurface(ZaCommandBufferState* cb, ZaTextureState* tex) noexcept {
    if (!tex) return;
    uint32_t surf_id = tex->iosurface_id;
#ifdef __APPLE__
    if (surf_id == 0 && tex->iosurface != nullptr) {
        surf_id = IOSurfaceGetID(tex->iosurface);
    }
#endif
    if (surf_id != 0) {
        za_cmd_buffer_record_written_surface(cb, surf_id, tex->iosurface_plane);
    }
}

} // namespace

// Additional helper functions exposed in namespace zenada for za_encoders_shim.mm
void za_render_enc_set_fill_mode(ZaRenderEncoderState* enc, uint32_t fill_mode) noexcept {
    if (!enc || enc->ended || enc->fill_mode == fill_mode) return;
    enc->fill_mode = fill_mode;
}

void za_render_enc_set_depth_clip_mode(ZaRenderEncoderState* enc, uint32_t depth_clip_mode) noexcept {
    if (!enc || enc->ended || enc->depth_clip_mode == depth_clip_mode) return;
    enc->depth_clip_mode = depth_clip_mode;
}

void za_render_enc_set_depth_bounds(ZaRenderEncoderState* enc, float min_bound, float max_bound) noexcept {
    if (!enc || enc->ended) return;
    if (enc->depth_min_bound == min_bound && enc->depth_max_bound == max_bound) return;
    enc->depth_min_bound = min_bound;
    enc->depth_max_bound = max_bound;
    enc->dirty_flags |= ZA_RDIRTY_DEPTH_BOUND;
}

void za_render_enc_set_line_width(ZaRenderEncoderState* enc, float width) noexcept {
    if (!enc || enc->ended || enc->line_width == width) return;
    enc->line_width = width;
    enc->dirty_flags |= ZA_RDIRTY_LINE_WIDTH;
}

void za_render_enc_set_buffer_offset(ZaRenderEncoderState* enc, uint32_t stage, uint64_t offset, uint32_t stride, uint32_t index) noexcept {
    if (!enc || enc->ended || stage >= 5 || index >= 32) return;
    ZaStageBindings& sb = enc->stages[stage];
    ZaBufferState* buf = sb.buffers[index];
    uint64_t gpu_addr = buf ? (buf->gpu_address + offset) : 0;
    if (sb.buf_offsets[index] == offset && sb.buf_strides[index] == stride && sb.buf_addrs[index] == gpu_addr) {
        return;
    }
    sb.buf_offsets[index] = offset;
    sb.buf_strides[index] = stride;
    sb.buf_addrs[index] = gpu_addr;
    sb.buf_dirty_mask |= (1u << index);
    sb.bda_table_dirty = 1u;
    if (stage == 0) enc->dirty_flags |= ZA_RDIRTY_VERT_BIND;
    else if (stage == 1) enc->dirty_flags |= ZA_RDIRTY_FRAG_BIND;
}

ZaRenderEncoderState* za_render_enc_begin(ZaCommandBufferState* cb, const ZaRenderPassDesc* desc) {
    if (!cb || !desc) return nullptr;
    za_cmd_buffer_ensure_recording(cb);

    ZaRenderEncoderState* enc = &cb->render_enc;
    za_avx512_zero_blocks(enc, sizeof(*enc));

    enc->dev = cb->dev;
    enc->cb = cb;
    enc->cull_mode = VK_CULL_MODE_NONE;
    enc->front_face = VK_FRONT_FACE_CLOCKWISE;
    enc->line_width = 1.0f;
    enc->depth_min_bound = 0.0f;
    enc->depth_max_bound = 1.0f;

    uint32_t rw = desc->render_target_width;
    uint32_t rh = desc->render_target_height;

    VkRenderingAttachmentInfo color_atts[8];
    uint32_t color_count = 0;

    for (uint32_t i = 0; i < 8; ++i) {
        ZaTextureState* tex = desc->colors[i].texture;
        enc->color_targets[i] = tex;
        if (!tex) continue;

        color_count = i + 1;
        if (rw == 0) rw = tex->width;
        if (rh == 0) rh = tex->height;

        mark_texture_if_iosurface(cb, tex);
        za_hazard_track_texture(cb, tex, true, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

        if (desc->colors[i].resolve_texture) {
            mark_texture_if_iosurface(cb, desc->colors[i].resolve_texture);
            za_hazard_track_texture(cb, desc->colors[i].resolve_texture, true, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        }
    }
    enc->color_count = color_count;

    if (desc->depth.texture) {
        enc->depth_target = desc->depth.texture;
        if (rw == 0) rw = desc->depth.texture->width;
        if (rh == 0) rh = desc->depth.texture->height;
        za_hazard_track_texture(cb, desc->depth.texture, true, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    }
    if (desc->stencil.texture) {
        enc->stencil_target = desc->stencil.texture;
        if (rw == 0) rw = desc->stencil.texture->width;
        if (rh == 0) rh = desc->stencil.texture->height;
        if (desc->stencil.texture != desc->depth.texture) {
            za_hazard_track_texture(cb, desc->stencil.texture, true, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        }
    }

    if (rw == 0) rw = 1;
    if (rh == 0) rh = 1;
    enc->render_width = rw;
    enc->render_height = rh;

    enc->viewports[0] = {0.0f, 0.0f, static_cast<float>(rw), static_cast<float>(rh), 0.0f, 1.0f};
    enc->viewport_count = 1;
    enc->scissors[0] = {{0, 0}, {rw, rh}};
    enc->scissor_count = 1;
    enc->dirty_flags = ZA_RDIRTY_VIEWPORT | ZA_RDIRTY_SCISSOR | ZA_RDIRTY_CULL |
                       ZA_RDIRTY_FRONT_FACE | ZA_RDIRTY_DEPTH_BIAS | ZA_RDIRTY_BLEND_COLOR |
                       ZA_RDIRTY_STENCIL_REF | ZA_RDIRTY_DEPTH_BOUND | ZA_RDIRTY_LINE_WIDTH;

    za_hazard_flush_barriers(cb);

    ZaDeviceState* dev = cb->dev;
    if (cb->vk_cmd != VK_NULL_HANDLE && cb->vk_recording && dev &&
        !dev->vk_engine.headless_fallback && dev->vk_engine.vk.vkCmdBeginRendering) {
        for (uint32_t i = 0; i < color_count; ++i) {
            color_atts[i] = {};
            color_atts[i].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            ZaTextureState* tex = desc->colors[i].texture;
            if (tex && tex->vk_image_view != VK_NULL_HANDLE) {
                color_atts[i].imageView = tex->vk_image_view;
                color_atts[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color_atts[i].loadOp = mtl_to_vk_load_op(desc->colors[i].load_action);
                color_atts[i].storeOp = mtl_to_vk_store_op(desc->colors[i].store_action);
                for (int c = 0; c < 4; ++c) {
                    color_atts[i].clearValue.color.float32[c] = static_cast<float>(desc->colors[i].clear_color[c]);
                }
                if (desc->colors[i].resolve_texture && desc->colors[i].resolve_texture->vk_image_view != VK_NULL_HANDLE) {
                    color_atts[i].resolveMode = 1u; // VK_RESOLVE_MODE_AVERAGE_BIT
                    color_atts[i].resolveImageView = desc->colors[i].resolve_texture->vk_image_view;
                    color_atts[i].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                }
            } else {
                color_atts[i].imageView = VK_NULL_HANDLE;
                color_atts[i].imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                color_atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                color_atts[i].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            }
        }

        VkRenderingAttachmentInfo depth_att = {};
        bool has_depth = (desc->depth.texture && desc->depth.texture->vk_image_view != VK_NULL_HANDLE);
        if (has_depth) {
            depth_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            depth_att.imageView = desc->depth.texture->vk_image_view;
            depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            depth_att.loadOp = mtl_to_vk_load_op(desc->depth.load_action);
            depth_att.storeOp = mtl_to_vk_store_op(desc->depth.store_action);
            depth_att.clearValue.depthStencil.depth = static_cast<float>(desc->depth.clear_depth);
            depth_att.clearValue.depthStencil.stencil = desc->stencil.clear_stencil;
        }

        VkRenderingAttachmentInfo stencil_att = {};
        bool has_stencil = (desc->stencil.texture && desc->stencil.texture->vk_image_view != VK_NULL_HANDLE);
        if (has_stencil) {
            stencil_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            stencil_att.imageView = desc->stencil.texture->vk_image_view;
            stencil_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            stencil_att.loadOp = mtl_to_vk_load_op(desc->stencil.load_action);
            stencil_att.storeOp = mtl_to_vk_store_op(desc->stencil.store_action);
            stencil_att.clearValue.depthStencil.depth = static_cast<float>(desc->depth.clear_depth);
            stencil_att.clearValue.depthStencil.stencil = desc->stencil.clear_stencil;
        }

        VkRenderingInfo ri = {};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {rw, rh}};
        ri.layerCount = desc->render_target_array_length > 0 ? desc->render_target_array_length : 1;
        ri.colorAttachmentCount = color_count;
        ri.pColorAttachments = color_count > 0 ? color_atts : nullptr;
        ri.pDepthAttachment = has_depth ? &depth_att : nullptr;
        ri.pStencilAttachment = has_stencil ? &stencil_att : nullptr;

        dev->vk_engine.vk.vkCmdBeginRendering(cb->vk_cmd, &ri);
        enc->in_rendering = true;
    }

    cb->has_active_encoder = true;
    return enc;
}

void za_render_enc_end(ZaRenderEncoderState* enc) {
    if (!enc || enc->ended) return;
    if (enc->in_rendering && enc->cb && enc->cb->vk_cmd != VK_NULL_HANDLE &&
        enc->cb->vk_recording && enc->dev && !enc->dev->vk_engine.headless_fallback &&
        enc->dev->vk_engine.vk.vkCmdEndRendering) {
        enc->dev->vk_engine.vk.vkCmdEndRendering(enc->cb->vk_cmd);
    }
    enc->in_rendering = false;
    enc->ended = true;
    if (enc->cb) {
        enc->cb->has_active_encoder = false;
    }
}

void za_render_enc_set_pso(ZaRenderEncoderState* enc, ZaRenderPipelineState* pso) {
    if (!enc || enc->ended || enc->pso == pso) return;
    enc->pso = pso;
    enc->dirty_flags |= ZA_RDIRTY_PIPELINE;
}

void za_render_enc_set_dss(ZaRenderEncoderState* enc, ZaDepthStencilState* dss) {
    if (!enc || enc->ended || enc->dss == dss) return;
    enc->dss = dss;
    enc->dirty_flags |= ZA_RDIRTY_DSS;
}

void za_render_enc_set_viewports(ZaRenderEncoderState* enc, const VkViewport* vps, uint32_t count) {
    if (!enc || enc->ended || !vps || count == 0) return;
    if (count > 16) count = 16;
    const size_t bytes = static_cast<size_t>(count) * sizeof(VkViewport);
    if (enc->viewport_count == count && avx512_memeq(enc->viewports, vps, bytes)) {
        return;
    }
    za_avx512_copy_blocks(enc->viewports, vps, bytes);
    enc->viewport_count = count;
    enc->dirty_flags |= ZA_RDIRTY_VIEWPORT;
}

void za_render_enc_set_scissors(ZaRenderEncoderState* enc, const VkRect2D* rects, uint32_t count) {
    if (!enc || enc->ended || !rects || count == 0) return;
    if (count > 16) count = 16;
    const size_t bytes = static_cast<size_t>(count) * sizeof(VkRect2D);
    if (enc->scissor_count == count && avx512_memeq(enc->scissors, rects, bytes)) {
        return;
    }
    za_avx512_copy_blocks(enc->scissors, rects, bytes);
    enc->scissor_count = count;
    enc->dirty_flags |= ZA_RDIRTY_SCISSOR;
}

void za_render_enc_set_cull(ZaRenderEncoderState* enc, uint32_t cull_mode) {
    if (!enc || enc->ended || enc->cull_mode == cull_mode) return;
    enc->cull_mode = cull_mode;
    enc->dirty_flags |= ZA_RDIRTY_CULL;
}

void za_render_enc_set_front_face(ZaRenderEncoderState* enc, uint32_t front_face) {
    if (!enc || enc->ended || enc->front_face == front_face) return;
    enc->front_face = front_face;
    enc->dirty_flags |= ZA_RDIRTY_FRONT_FACE;
}

void za_render_enc_set_depth_bias(ZaRenderEncoderState* enc, float bias, float slope, float clamp) {
    if (!enc || enc->ended) return;
    if (enc->depth_bias == bias && enc->depth_bias_slope == slope && enc->depth_bias_clamp == clamp) {
        return;
    }
    enc->depth_bias = bias;
    enc->depth_bias_slope = slope;
    enc->depth_bias_clamp = clamp;
    enc->dirty_flags |= ZA_RDIRTY_DEPTH_BIAS;
}

void za_render_enc_set_blend_color(ZaRenderEncoderState* enc, float r, float g, float b, float a) {
    if (!enc || enc->ended) return;
    if (enc->blend_color[0] == r && enc->blend_color[1] == g &&
        enc->blend_color[2] == b && enc->blend_color[3] == a) {
        return;
    }
    enc->blend_color[0] = r;
    enc->blend_color[1] = g;
    enc->blend_color[2] = b;
    enc->blend_color[3] = a;
    enc->dirty_flags |= ZA_RDIRTY_BLEND_COLOR;
}

void za_render_enc_set_stencil_ref(ZaRenderEncoderState* enc, uint32_t front, uint32_t back) {
    if (!enc || enc->ended) return;
    if (enc->stencil_ref_front == front && enc->stencil_ref_back == back) return;
    enc->stencil_ref_front = front;
    enc->stencil_ref_back = back;
    enc->dirty_flags |= ZA_RDIRTY_STENCIL_REF;
}

void za_render_enc_set_buffer(
    ZaRenderEncoderState* enc,
    uint32_t stage,
    ZaBufferState* buf,
    uint64_t offset,
    uint32_t stride,
    uint32_t index)
{
    if (!enc || enc->ended || stage >= 5 || index >= 32) return;
    ZaStageBindings& sb = enc->stages[stage];
    const uint64_t gpu_addr = buf ? (buf->gpu_address + offset) : 0;
    if (sb.buffers[index] == buf && sb.buf_offsets[index] == offset &&
        sb.buf_strides[index] == stride && sb.buf_addrs[index] == gpu_addr) {
        return;
    }
    sb.buffers[index] = buf;
    sb.buf_offsets[index] = offset;
    sb.buf_strides[index] = stride;
    sb.buf_addrs[index] = gpu_addr;
    sb.buf_dirty_mask |= (1u << index);
    sb.bda_table_dirty = 1u;
    if (stage == 0) enc->dirty_flags |= ZA_RDIRTY_VERT_BIND;
    else if (stage == 1) enc->dirty_flags |= ZA_RDIRTY_FRAG_BIND;
}

void za_render_enc_set_bytes(
    ZaRenderEncoderState* enc,
    uint32_t stage,
    const void* bytes,
    uint32_t len,
    uint32_t stride,
    uint32_t index)
{
    if (!enc || enc->ended || stage >= 5 || index >= 32 || !bytes || len == 0 || !enc->cb) return;

    void* cpu_ptr = nullptr;
    const uint64_t gpu_addr = za_cmd_buffer_alloc_inline_bytes(enc->cb, bytes, len, &cpu_ptr);

    uint64_t inline_off = 0;
    if (gpu_addr >= enc->cb->inline_gpu_addr && (gpu_addr - enc->cb->inline_gpu_addr) < enc->cb->inline_capacity) {
        inline_off = gpu_addr - enc->cb->inline_gpu_addr;
    } else if (cpu_ptr != nullptr && enc->cb->inline_cpu_ptr != nullptr &&
               reinterpret_cast<uint8_t*>(cpu_ptr) >= enc->cb->inline_cpu_ptr) {
        inline_off = static_cast<uint64_t>(reinterpret_cast<uint8_t*>(cpu_ptr) - enc->cb->inline_cpu_ptr);
    }

    ZaStageBindings& sb = enc->stages[stage];
    sb.buffers[index] = nullptr;
    sb.buf_offsets[index] = inline_off;
    sb.buf_strides[index] = stride != 0 ? stride : len;
    sb.buf_addrs[index] = gpu_addr;
    sb.buf_dirty_mask |= (1u << index);
    sb.bda_table_dirty = 1u;
    if (stage == 0) enc->dirty_flags |= ZA_RDIRTY_VERT_BIND;
    else if (stage == 1) enc->dirty_flags |= ZA_RDIRTY_FRAG_BIND;
}

void za_render_enc_set_texture(ZaRenderEncoderState* enc, uint32_t stage, ZaTextureState* tex, uint32_t index) {
    if (!enc || enc->ended || stage >= 5 || index >= 128) return;
    ZaStageBindings& sb = enc->stages[stage];
    const uint64_t tex_id = tex ? tex->gpu_resource_id : 0;
    if (sb.textures[index] == tex && sb.tex_ids[index] == tex_id) return;

    sb.textures[index] = tex;
    sb.tex_ids[index] = tex_id;
    if (index < 64) {
        sb.tex_dirty_lo |= (1ULL << index);
    } else {
        sb.tex_dirty_hi |= (1ULL << (index - 64));
    }
    if (stage == 0) enc->dirty_flags |= ZA_RDIRTY_VERT_BIND;
    else if (stage == 1) enc->dirty_flags |= ZA_RDIRTY_FRAG_BIND;
}

void za_render_enc_set_sampler(
    ZaRenderEncoderState* enc,
    uint32_t stage,
    ZaSamplerState* samp,
    float lod_min,
    float lod_max,
    uint32_t index)
{
    if (!enc || enc->ended || stage >= 5 || index >= 16) return;
    ZaStageBindings& sb = enc->stages[stage];
    const uint64_t samp_id = samp ? samp->gpu_resource_id : 0;
    if (sb.samplers[index] == samp && sb.samp_ids[index] == samp_id &&
        sb.lod_min[index] == lod_min && sb.lod_max[index] == lod_max) {
        return;
    }
    sb.samplers[index] = samp;
    sb.samp_ids[index] = samp_id;
    sb.lod_min[index] = lod_min;
    sb.lod_max[index] = lod_max;
    sb.samp_dirty_mask |= (1u << index);
    if (stage == 0) enc->dirty_flags |= ZA_RDIRTY_VERT_BIND;
    else if (stage == 1) enc->dirty_flags |= ZA_RDIRTY_FRAG_BIND;
}

void za_render_enc_flush_state(ZaRenderEncoderState* enc) {
    if (!enc || enc->ended || enc->dirty_flags == 0) return;

    ZaCommandBufferState* cb = enc->cb;
    ZaDeviceState* dev = enc->dev;
    if (!cb || !dev || cb->vk_cmd == VK_NULL_HANDLE || !cb->vk_recording || dev->vk_engine.headless_fallback) {
        clear_stage_dirty(enc->stages[0]);
        clear_stage_dirty(enc->stages[1]);
        enc->dirty_flags = 0;
        return;
    }

    const ZaVkDispatch& vk = dev->vk_engine.vk;
    const VkCommandBuffer cmd = cb->vk_cmd;
    const uint64_t d = enc->dirty_flags;

    VkPipelineLayout layout = dev->vk_engine.gfx_pipeline_layout;
    if (enc->pso && enc->pso->vk_layout != VK_NULL_HANDLE) {
        layout = enc->pso->vk_layout;
    }

    if ((d & ZA_RDIRTY_PIPELINE) && enc->pso && enc->pso->vk_pipeline != VK_NULL_HANDLE && vk.vkCmdBindPipeline) {
        vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, enc->pso->vk_pipeline);
        if (layout != VK_NULL_HANDLE && dev->vk_engine.bindless_set != VK_NULL_HANDLE && vk.vkCmdBindDescriptorSets) {
            vk.vkCmdBindDescriptorSets(
                cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                ZA_BINDLESS_HEAP_SET, 1, &dev->vk_engine.bindless_set, 0, nullptr);
        }
    }

    if ((d & ZA_RDIRTY_VIEWPORT) && enc->viewport_count > 0 && vk.vkCmdSetViewport) {
        vk.vkCmdSetViewport(cmd, 0, enc->viewport_count, enc->viewports);
    }

    if ((d & ZA_RDIRTY_SCISSOR) && enc->scissor_count > 0 && vk.vkCmdSetScissor) {
        vk.vkCmdSetScissor(cmd, 0, enc->scissor_count, enc->scissors);
    }

    if ((d & ZA_RDIRTY_CULL) && vk.vkCmdSetCullMode) {
        vk.vkCmdSetCullMode(cmd, enc->cull_mode);
    }

    if ((d & ZA_RDIRTY_FRONT_FACE) && vk.vkCmdSetFrontFace) {
        vk.vkCmdSetFrontFace(cmd, static_cast<VkFrontFace>(enc->front_face));
    }

    if ((d & ZA_RDIRTY_DEPTH_BIAS) && vk.vkCmdSetDepthBias) {
        vk.vkCmdSetDepthBias(cmd, enc->depth_bias, enc->depth_bias_clamp, enc->depth_bias_slope);
    }

    if ((d & ZA_RDIRTY_BLEND_COLOR) && vk.vkCmdSetBlendConstants) {
        vk.vkCmdSetBlendConstants(cmd, enc->blend_color);
    }

    if ((d & ZA_RDIRTY_STENCIL_REF) && vk.vkCmdSetStencilReference) {
        if (enc->stencil_ref_front == enc->stencil_ref_back) {
            vk.vkCmdSetStencilReference(cmd, 0x3u, enc->stencil_ref_front);
        } else {
            vk.vkCmdSetStencilReference(cmd, 0x1u, enc->stencil_ref_front);
            vk.vkCmdSetStencilReference(cmd, 0x2u, enc->stencil_ref_back);
        }
    }

    if ((d & ZA_RDIRTY_DEPTH_BOUND) && vk.vkCmdSetDepthBounds) {
        vk.vkCmdSetDepthBounds(cmd, enc->depth_min_bound, enc->depth_max_bound);
    }

    if ((d & ZA_RDIRTY_LINE_WIDTH) && vk.vkCmdSetLineWidth) {
        vk.vkCmdSetLineWidth(cmd, enc->line_width);
    }

    if (d & ZA_RDIRTY_VERT_BIND) {
        flush_render_stage_descriptors(dev, cb, enc->stages[0], layout, ZA_STAGE_VERTEX_COMPUTE_SET, false);
    }

    if (d & ZA_RDIRTY_FRAG_BIND) {
        flush_render_stage_descriptors(dev, cb, enc->stages[1], layout, ZA_STAGE_FRAGMENT_SET, true);
    }

    if (enc->pso && (enc->pso->vertex_inline_bda_count > 0 || enc->pso->frag_inline_bda_count > 0) &&
        (d & (ZA_RDIRTY_PIPELINE | ZA_RDIRTY_VERT_BIND | ZA_RDIRTY_FRAG_BIND)) &&
        layout != VK_NULL_HANDLE && vk.vkCmdPushConstants) {
        auto gather_bdas = [](const ZaStageBindings& sb, uint32_t mask, uint64_t out[4]) {
            uint32_t m = mask & 0xFu;
            uint32_t n = 0;
            while (m != 0 && n < 4u) {
                uint32_t bit = static_cast<uint32_t>(__builtin_ctz(m));
                m &= m - 1u;
                out[n++] = sb.buf_addrs[bit];
            }
            if (n == 0) {
                for (uint32_t i = 0; i < 4u; ++i) out[i] = sb.buf_addrs[i];
            }
        };

        uint64_t v_bdas[4] = {};
        uint64_t f_bdas[4] = {};
        if (enc->pso->vertex_inline_bda_count > 0) {
            gather_bdas(enc->stages[0], enc->pso->vertex_bda_mask, v_bdas);
        }
        if (enc->pso->frag_inline_bda_count > 0) {
            gather_bdas(enc->stages[1], enc->pso->frag_bda_mask, f_bdas);
        }

        uint64_t pc_words[10] = {};
        if (enc->pso->vertex_inline_bda_count > 0 && enc->pso->frag_inline_bda_count == 0) {
            for (uint32_t i = 0; i < 4u; ++i) {
                pc_words[i] = v_bdas[i];
                pc_words[6u + i] = v_bdas[i];
            }
        } else if (enc->pso->frag_inline_bda_count > 0 && enc->pso->vertex_inline_bda_count == 0) {
            for (uint32_t i = 0; i < 4u; ++i) {
                pc_words[i] = f_bdas[i];
                pc_words[6u + i] = f_bdas[i];
            }
        } else {
            for (uint32_t i = 0; i < 4u; ++i) {
                pc_words[i] = v_bdas[i];
                pc_words[6u + i] = f_bdas[i];
            }
        }
        vk.vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_ALL, 0, sizeof(pc_words), pc_words);
    }

    enc->dirty_flags = 0;
}

void za_render_enc_draw(
    ZaRenderEncoderState* enc,
    uint32_t prim_type,
    uint32_t vstart,
    uint32_t vcount,
    uint32_t inst_count,
    uint32_t base_inst)
{
    if (!enc || enc->ended || vcount == 0 || inst_count == 0) return;
    za_render_enc_flush_state(enc);

    ZaCommandBufferState* cb = enc->cb;
    ZaDeviceState* dev = enc->dev;
    if (!cb || !dev || cb->vk_cmd == VK_NULL_HANDLE || !cb->vk_recording || dev->vk_engine.headless_fallback) {
        return;
    }

    const ZaVkDispatch& vk = dev->vk_engine.vk;
    if (vk.vkCmdSetPrimitiveTopology && prim_type <= 4u) {
        vk.vkCmdSetPrimitiveTopology(cb->vk_cmd, static_cast<VkPrimitiveTopology>(prim_type));
    }
    if (vk.vkCmdDraw) {
        vk.vkCmdDraw(cb->vk_cmd, vcount, inst_count, vstart, base_inst);
    }
}

void za_render_enc_draw_indexed(
    ZaRenderEncoderState* enc,
    uint32_t prim_type,
    uint32_t idx_count,
    uint32_t idx_type,
    ZaBufferState* idx_buf,
    uint64_t idx_offset,
    uint32_t inst_count,
    int32_t base_vertex,
    uint32_t base_inst)
{
    if (!enc || enc->ended || idx_count == 0 || inst_count == 0 || !idx_buf) return;
    za_render_enc_flush_state(enc);

    ZaCommandBufferState* cb = enc->cb;
    ZaDeviceState* dev = enc->dev;
    if (!cb || !dev || cb->vk_cmd == VK_NULL_HANDLE || !cb->vk_recording || dev->vk_engine.headless_fallback) {
        return;
    }

    const ZaVkDispatch& vk = dev->vk_engine.vk;
    if (vk.vkCmdSetPrimitiveTopology && prim_type <= 4u) {
        vk.vkCmdSetPrimitiveTopology(cb->vk_cmd, static_cast<VkPrimitiveTopology>(prim_type));
    }
    if (vk.vkCmdBindIndexBuffer && idx_buf->vk_buffer != VK_NULL_HANDLE) {
        vk.vkCmdBindIndexBuffer(cb->vk_cmd, idx_buf->vk_buffer, idx_offset, static_cast<VkIndexType>(idx_type));
    }
    if (vk.vkCmdDrawIndexed) {
        vk.vkCmdDrawIndexed(cb->vk_cmd, idx_count, inst_count, 0, base_vertex, base_inst);
    }
}

void za_render_enc_draw_indirect(
    ZaRenderEncoderState* enc,
    uint32_t prim_type,
    ZaBufferState* ind_buf,
    uint64_t offset)
{
    if (!enc || enc->ended || !ind_buf) return;
    za_render_enc_flush_state(enc);

    ZaCommandBufferState* cb = enc->cb;
    ZaDeviceState* dev = enc->dev;
    if (!cb || !dev || cb->vk_cmd == VK_NULL_HANDLE || !cb->vk_recording || dev->vk_engine.headless_fallback) {
        return;
    }

    const ZaVkDispatch& vk = dev->vk_engine.vk;
    if (vk.vkCmdSetPrimitiveTopology && prim_type <= 4u) {
        vk.vkCmdSetPrimitiveTopology(cb->vk_cmd, static_cast<VkPrimitiveTopology>(prim_type));
    }
    if (vk.vkCmdDrawIndirect && ind_buf->vk_buffer != VK_NULL_HANDLE) {
        vk.vkCmdDrawIndirect(cb->vk_cmd, ind_buf->vk_buffer, offset, 1, 16u);
    }
}

void za_render_enc_draw_indexed_indirect(
    ZaRenderEncoderState* enc,
    uint32_t prim_type,
    uint32_t idx_type,
    ZaBufferState* idx_buf,
    uint64_t idx_off,
    ZaBufferState* ind_buf,
    uint64_t ind_off)
{
    if (!enc || enc->ended || !idx_buf || !ind_buf) return;
    za_render_enc_flush_state(enc);

    ZaCommandBufferState* cb = enc->cb;
    ZaDeviceState* dev = enc->dev;
    if (!cb || !dev || cb->vk_cmd == VK_NULL_HANDLE || !cb->vk_recording || dev->vk_engine.headless_fallback) {
        return;
    }

    const ZaVkDispatch& vk = dev->vk_engine.vk;
    if (vk.vkCmdSetPrimitiveTopology && prim_type <= 4u) {
        vk.vkCmdSetPrimitiveTopology(cb->vk_cmd, static_cast<VkPrimitiveTopology>(prim_type));
    }
    if (vk.vkCmdBindIndexBuffer && idx_buf->vk_buffer != VK_NULL_HANDLE) {
        vk.vkCmdBindIndexBuffer(cb->vk_cmd, idx_buf->vk_buffer, idx_off, static_cast<VkIndexType>(idx_type));
    }
    if (vk.vkCmdDrawIndexedIndirect && ind_buf->vk_buffer != VK_NULL_HANDLE) {
        vk.vkCmdDrawIndexedIndirect(cb->vk_cmd, ind_buf->vk_buffer, ind_off, 1, 20u);
    }
}

} // namespace zenada
