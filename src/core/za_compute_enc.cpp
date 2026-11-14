#include "za_driver_state.hpp"

#ifdef __APPLE__
#include <IOSurface/IOSurface.h>
#endif

namespace zenada {

namespace {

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

inline void clear_compute_stage_dirty(ZaStageBindings& sb) noexcept {
    sb.buf_dirty_mask = 0;
    sb.samp_dirty_mask = 0;
    sb.tex_dirty_lo = 0;
    sb.tex_dirty_hi = 0;
    sb.bda_table_dirty = 0;
}

struct ZaComputePushConstants {
    uint32_t threads_per_grid[3];
    uint32_t thread_base[3];
    uint32_t threadgroup_base[3];
    uint32_t threadgroups_per_grid[3];
    uint64_t root_bdas[ZA_MAX_INLINE_ROOT_BDA];
};
static_assert(sizeof(ZaComputePushConstants) == 80, "ZaComputePushConstants must be 80 bytes");

inline void push_compute_constants(
    ZaComputeEncoderState* enc,
    const uint32_t threads[3],
    const uint32_t groups[3]) noexcept
{
    ZaDeviceState* dev = enc->dev;
    ZaCommandBufferState* cb = enc->cb;
    const ZaVkDispatch& vk = dev->vk_engine.vk;
    if (!vk.vkCmdPushConstants) return;

    VkPipelineLayout layout = dev->vk_engine.compute_pipeline_layout;
    if (enc->pso && enc->pso->vk_layout != VK_NULL_HANDLE) {
        layout = enc->pso->vk_layout;
    }
    if (layout == VK_NULL_HANDLE) return;

    ZaComputePushConstants pc = {};
    pc.threads_per_grid[0] = threads[0];
    pc.threads_per_grid[1] = threads[1];
    pc.threads_per_grid[2] = threads[2];
    pc.threadgroups_per_grid[0] = groups[0];
    pc.threadgroups_per_grid[1] = groups[1];
    pc.threadgroups_per_grid[2] = groups[2];

    uint32_t bda_count = 0;
    if (enc->pso && enc->pso->inline_bda_count > 0) {
        bda_count = enc->pso->inline_bda_count;
        if (bda_count > ZA_MAX_INLINE_ROOT_BDA) bda_count = ZA_MAX_INLINE_ROOT_BDA;
        for (uint32_t i = 0; i < bda_count; ++i) {
            uint32_t slot = enc->pso->inline_bda_slots[i];
            pc.root_bdas[i] = (slot < 32u) ? enc->stage.buf_addrs[slot] : 0ULL;
        }
    }

    const uint32_t push_bytes = 48u + bda_count * static_cast<uint32_t>(sizeof(uint64_t));
    vk.vkCmdPushConstants(cb->vk_cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, &pc);
}

constexpr uint32_t kSpecCacheCap = 128u;

struct SpecPipelineEntry {
    ZaDeviceState* dev;
    ZaComputePipelineState* pso;
    VkPipeline base_pipe;
    VkShaderModule comp_module;
    uint64_t pso_id;
    uint32_t lx;
    uint32_t ly;
    uint32_t lz;
    VkPipeline spec_pipe;
    uint64_t stamp;
};

struct SpecPipelineCache {
    SpinLock lock;
    SpecPipelineEntry entries[kSpecCacheCap];
    uint64_t clock;
};

constinit SpecPipelineCache g_spec_cache{};

constexpr uint32_t kEncBindCacheCap = 64u;

struct alignas(64) EncBoundSlot {
    SpinLock lock;
    ZaComputeEncoderState* enc;
    VkCommandBuffer cmd;
    ZaComputePipelineState* pso;
    uint64_t pso_id;
    uint32_t lx;
    uint32_t ly;
    uint32_t lz;
    VkPipeline bound_pipe;
};

constinit EncBoundSlot g_enc_bound[kEncBindCacheCap]{};

inline EncBoundSlot& enc_bound_slot(ZaComputeEncoderState* enc) noexcept {
    const uintptr_t idx = (reinterpret_cast<uintptr_t>(enc) >> 6) & (kEncBindCacheCap - 1u);
    return g_enc_bound[idx];
}

inline void clear_enc_bound_slot(ZaComputeEncoderState* enc) noexcept {
    if (!enc) return;
    EncBoundSlot& slot = enc_bound_slot(enc);
    SpinGuard g(slot.lock);
    if (slot.enc == enc) {
        slot.enc = nullptr;
        slot.cmd = VK_NULL_HANDLE;
        slot.pso = nullptr;
        slot.pso_id = 0;
        slot.lx = 0;
        slot.ly = 0;
        slot.lz = 0;
        slot.bound_pipe = VK_NULL_HANDLE;
    }
}

VkPipeline get_or_create_spec_compute_pipeline(
    ZaDeviceState* dev,
    ZaComputePipelineState* pso,
    uint32_t lx,
    uint32_t ly,
    uint32_t lz) noexcept
{
    if (!dev || !pso || pso->has_sass) return VK_NULL_HANDLE;
    if (lx == pso->workgroup_size[0] && ly == pso->workgroup_size[1] && lz == pso->workgroup_size[2]) {
        return pso->vk_pipeline;
    }
    if (!dev->vk_engine.vulkan_ready || dev->vk_engine.headless_fallback ||
        dev->vk_engine.device == VK_NULL_HANDLE || pso->comp_module == VK_NULL_HANDLE ||
        !dev->vk_engine.vk.vkCreateComputePipelines) {
        return pso->vk_pipeline;
    }

    const uint64_t pso_id = pso->gpu_resource_id;
    {
        SpinGuard g(g_spec_cache.lock);
        for (uint32_t i = 0; i < kSpecCacheCap; ++i) {
            SpecPipelineEntry& e = g_spec_cache.entries[i];
            if (e.spec_pipe != VK_NULL_HANDLE && e.dev == dev && e.pso == pso &&
                e.base_pipe == pso->vk_pipeline && e.comp_module == pso->comp_module &&
                e.pso_id == pso_id && e.lx == lx && e.ly == ly && e.lz == lz) {
                e.stamp = ++g_spec_cache.clock;
                return e.spec_pipe;
            }
        }
    }

    VkPipelineLayout layout = dev->vk_engine.compute_pipeline_layout;
    if (pso->vk_layout != VK_NULL_HANDLE) layout = pso->vk_layout;
    if (layout == VK_NULL_HANDLE) return pso->vk_pipeline;

    const VkSpecializationMapEntry spec_entries[3] = {
        {0u, 0u, sizeof(uint32_t)},
        {1u, 4u, sizeof(uint32_t)},
        {2u, 8u, sizeof(uint32_t)},
    };
    const uint32_t spec_data[3] = {lx, ly, lz};
    VkSpecializationInfo spec_info = {};
    spec_info.mapEntryCount = 3u;
    spec_info.pMapEntries = spec_entries;
    spec_info.dataSize = sizeof(spec_data);
    spec_info.pData = spec_data;

    VkComputePipelineCreateInfo cpci = {};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = pso->comp_module;
    cpci.stage.pName = "main";
    cpci.stage.pSpecializationInfo = &spec_info;
    cpci.layout = layout;

    VkPipeline new_pipe = VK_NULL_HANDLE;
    const VkResult res = dev->vk_engine.vk.vkCreateComputePipelines(
        dev->vk_engine.device, VK_NULL_HANDLE, 1u, &cpci, nullptr, &new_pipe);
    if (res != VK_SUCCESS || new_pipe == VK_NULL_HANDLE) {
        return pso->vk_pipeline;
    }

    VkPipeline victim_pipe = VK_NULL_HANDLE;
    ZaDeviceState* victim_dev = nullptr;
    {
        SpinGuard g(g_spec_cache.lock);
        uint32_t target_idx = 0;
        uint64_t best_stamp = UINT64_MAX;
        for (uint32_t i = 0; i < kSpecCacheCap; ++i) {
            SpecPipelineEntry& e = g_spec_cache.entries[i];
            if (e.spec_pipe != VK_NULL_HANDLE && e.dev == dev && e.pso == pso &&
                e.base_pipe == pso->vk_pipeline && e.comp_module == pso->comp_module &&
                e.pso_id == pso_id && e.lx == lx && e.ly == ly && e.lz == lz) {
                // Another thread compiled it concurrently; discard duplicate cleanly
                victim_pipe = new_pipe;
                victim_dev = dev;
                new_pipe = e.spec_pipe;
                e.stamp = ++g_spec_cache.clock;
                goto unlock_done;
            }
            if (e.spec_pipe == VK_NULL_HANDLE) {
                target_idx = i;
                best_stamp = 0;
                break;
            }
            if (e.stamp < best_stamp) {
                best_stamp = e.stamp;
                target_idx = i;
            }
        }
        if (g_spec_cache.entries[target_idx].spec_pipe != VK_NULL_HANDLE) {
            victim_pipe = g_spec_cache.entries[target_idx].spec_pipe;
            victim_dev = g_spec_cache.entries[target_idx].dev;
        }
        g_spec_cache.entries[target_idx] = {
            dev, pso, pso->vk_pipeline, pso->comp_module, pso_id,
            lx, ly, lz, new_pipe, ++g_spec_cache.clock};
    unlock_done:;
    }

    if (victim_pipe != VK_NULL_HANDLE && victim_dev == dev && dev->vk_engine.vk.vkDestroyPipeline) {
        dev->vk_engine.vk.vkDestroyPipeline(dev->vk_engine.device, victim_pipe, nullptr);
    }
    return new_pipe;
}

inline void mark_compute_storage_iosurfaces(ZaComputeEncoderState* enc) noexcept {
    ZaStageBindings& sb = enc->stage;
    uint64_t tex_lo = 0, tex_hi = 0;
    avx512_nonzero_mask128(reinterpret_cast<const void* const*>(sb.textures), &tex_lo, &tex_hi);
    for (uint32_t half = 0; half < 2; ++half) {
        uint64_t m = (half == 0) ? tex_lo : tex_hi;
        uint32_t base = half * 64u;
        while (m != 0) {
            uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(m));
            m &= m - 1ULL;
            ZaTextureState* tex = sb.textures[base + bit];
            if (!tex) continue;
            // MTLTextureUsageShaderWrite = 0x0004
            if ((tex->usage & 0x0004u) != 0 || tex->vk_storage_view != VK_NULL_HANDLE) {
                uint32_t surf_id = tex->iosurface_id;
#ifdef __APPLE__
                if (surf_id == 0 && tex->iosurface != nullptr) {
                    surf_id = IOSurfaceGetID(tex->iosurface);
                }
#endif
                if (surf_id != 0) {
                    za_cmd_buffer_record_written_surface(enc->cb, surf_id, tex->iosurface_plane);
                }
            }
        }
    }
}

} // namespace

void za_compute_enc_set_buffer_offset(ZaComputeEncoderState* enc, uint64_t offset, uint32_t index) noexcept {
    if (!enc || enc->ended || index >= 32) return;
    ZaStageBindings& sb = enc->stage;
    ZaBufferState* buf = sb.buffers[index];
    const uint64_t gpu_addr = buf ? (buf->gpu_address + offset) : 0;
    if (sb.buf_offsets[index] == offset && sb.buf_addrs[index] == gpu_addr) return;
    sb.buf_offsets[index] = offset;
    sb.buf_addrs[index] = gpu_addr;
    sb.buf_dirty_mask |= (1u << index);
    sb.bda_table_dirty = 1u;
    enc->dirty_flags |= ZA_CDIRTY_BINDINGS;
}

ZaComputeEncoderState* za_compute_enc_begin(ZaCommandBufferState* cb, uint32_t dispatch_type) {
    if (!cb) return nullptr;
    za_cmd_buffer_ensure_recording(cb);

    ZaComputeEncoderState* enc = &cb->compute_enc;
    clear_enc_bound_slot(enc);
    za_avx512_zero_blocks(enc, sizeof(*enc));
    enc->dev = cb->dev;
    enc->cb = cb;
    enc->dispatch_type = dispatch_type;
    enc->ended = false;
    cb->has_active_encoder = true;
    return enc;
}

void za_compute_enc_end(ZaComputeEncoderState* enc) {
    if (!enc || enc->ended) return;
    clear_enc_bound_slot(enc);
    enc->ended = true;
    if (enc->cb) {
        enc->cb->has_active_encoder = false;
    }
}

void za_compute_enc_set_pso(ZaComputeEncoderState* enc, ZaComputePipelineState* pso) {
    if (!enc || enc->ended || enc->pso == pso) return;
    enc->pso = pso;
    enc->dirty_flags |= ZA_CDIRTY_PIPELINE;
}

void za_compute_enc_set_buffer(
    ZaComputeEncoderState* enc,
    ZaBufferState* buf,
    uint64_t offset,
    uint32_t stride,
    uint32_t index)
{
    if (!enc || enc->ended || index >= 32) return;
    ZaStageBindings& sb = enc->stage;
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
    enc->dirty_flags |= ZA_CDIRTY_BINDINGS;
}

void za_compute_enc_set_bytes(
    ZaComputeEncoderState* enc,
    const void* bytes,
    uint32_t len,
    uint32_t index)
{
    if (!enc || enc->ended || index >= 32 || !bytes || len == 0 || !enc->cb) return;

    void* cpu_ptr = nullptr;
    const uint64_t gpu_addr = za_cmd_buffer_alloc_inline_bytes(enc->cb, bytes, len, &cpu_ptr);

    uint64_t inline_off = 0;
    if (gpu_addr >= enc->cb->inline_gpu_addr && (gpu_addr - enc->cb->inline_gpu_addr) < enc->cb->inline_capacity) {
        inline_off = gpu_addr - enc->cb->inline_gpu_addr;
    } else if (cpu_ptr != nullptr && enc->cb->inline_cpu_ptr != nullptr &&
               reinterpret_cast<uint8_t*>(cpu_ptr) >= enc->cb->inline_cpu_ptr) {
        inline_off = static_cast<uint64_t>(reinterpret_cast<uint8_t*>(cpu_ptr) - enc->cb->inline_cpu_ptr);
    }

    ZaStageBindings& sb = enc->stage;
    sb.buffers[index] = nullptr;
    sb.buf_offsets[index] = inline_off;
    sb.buf_strides[index] = len;
    sb.buf_addrs[index] = gpu_addr;
    sb.buf_dirty_mask |= (1u << index);
    sb.bda_table_dirty = 1u;
    enc->dirty_flags |= ZA_CDIRTY_BINDINGS;
}

void za_compute_enc_set_texture(ZaComputeEncoderState* enc, ZaTextureState* tex, uint32_t index) {
    if (!enc || enc->ended || index >= 128) return;
    ZaStageBindings& sb = enc->stage;
    const uint64_t tex_id = tex ? tex->gpu_resource_id : 0;
    if (sb.textures[index] == tex && sb.tex_ids[index] == tex_id) return;

    sb.textures[index] = tex;
    sb.tex_ids[index] = tex_id;
    if (index < 64) {
        sb.tex_dirty_lo |= (1ULL << index);
    } else {
        sb.tex_dirty_hi |= (1ULL << (index - 64));
    }
    enc->dirty_flags |= ZA_CDIRTY_BINDINGS;
}

void za_compute_enc_set_sampler(
    ZaComputeEncoderState* enc,
    ZaSamplerState* samp,
    float lod_min,
    float lod_max,
    uint32_t index)
{
    if (!enc || enc->ended || index >= 16) return;
    ZaStageBindings& sb = enc->stage;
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
    enc->dirty_flags |= ZA_CDIRTY_BINDINGS;
}

void za_compute_enc_set_tg_mem(ZaComputeEncoderState* enc, uint32_t length, uint32_t index) {
    if (!enc || enc->ended || index >= 32) return;
    if (enc->tg_mem_lengths[index] == length) return;
    enc->tg_mem_lengths[index] = length;
    enc->tg_mem_dirty_mask |= (1u << index);
    enc->dirty_flags |= ZA_CDIRTY_TG_MEM;
}

static void flush_compute_state_with_local_size(
    ZaComputeEncoderState* enc,
    uint32_t lx,
    uint32_t ly,
    uint32_t lz) noexcept
{
    if (!enc || enc->ended) return;

    ZaCommandBufferState* cb = enc->cb;
    ZaDeviceState* dev = enc->dev;
    if (!cb || !dev || cb->vk_cmd == VK_NULL_HANDLE || !cb->vk_recording || dev->vk_engine.headless_fallback) {
        clear_compute_stage_dirty(enc->stage);
        enc->tg_mem_dirty_mask = 0;
        enc->dirty_flags = 0;
        return;
    }

    if (enc->pso && enc->pso->has_sass) {
        clear_compute_stage_dirty(enc->stage);
        enc->tg_mem_dirty_mask = 0;
        enc->dirty_flags = 0;
        return;
    }

    const ZaVkDispatch& vk = dev->vk_engine.vk;
    const VkCommandBuffer cmd = cb->vk_cmd;
    VkPipelineLayout layout = dev->vk_engine.compute_pipeline_layout;
    if (enc->pso && enc->pso->vk_layout != VK_NULL_HANDLE) {
        layout = enc->pso->vk_layout;
    }

    if (enc->pso && enc->pso->vk_pipeline != VK_NULL_HANDLE && vk.vkCmdBindPipeline) {
        const uint64_t pso_id = enc->pso->gpu_resource_id;
        bool need_bind = (enc->dirty_flags & ZA_CDIRTY_PIPELINE) != 0;
        VkPipeline bound_pipe = VK_NULL_HANDLE;
        bool need_bindless = need_bind;

        {
            EncBoundSlot& bslot = enc_bound_slot(enc);
            SpinGuard g(bslot.lock);
            if (bslot.enc == enc && bslot.cmd == cmd && bslot.pso == enc->pso &&
                bslot.pso_id == pso_id && bslot.lx == lx && bslot.ly == ly && bslot.lz == lz &&
                bslot.bound_pipe != VK_NULL_HANDLE) {
                bound_pipe = bslot.bound_pipe;
            } else {
                need_bind = true;
                if (bslot.enc != enc || bslot.cmd != cmd) {
                    need_bindless = true;
                }
            }
        }

        if (need_bind) {
            if (bound_pipe == VK_NULL_HANDLE) {
                bound_pipe = get_or_create_spec_compute_pipeline(dev, enc->pso, lx, ly, lz);
            }
            if (bound_pipe != VK_NULL_HANDLE) {
                vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bound_pipe);
                if (need_bindless && layout != VK_NULL_HANDLE &&
                    dev->vk_engine.bindless_set != VK_NULL_HANDLE && vk.vkCmdBindDescriptorSets) {
                    vk.vkCmdBindDescriptorSets(
                        cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                        ZA_BINDLESS_HEAP_SET, 1, &dev->vk_engine.bindless_set, 0, nullptr);
                }
                EncBoundSlot& bslot = enc_bound_slot(enc);
                SpinGuard g(bslot.lock);
                bslot.enc = enc;
                bslot.cmd = cmd;
                bslot.pso = enc->pso;
                bslot.pso_id = pso_id;
                bslot.lx = lx;
                bslot.ly = ly;
                bslot.lz = lz;
                bslot.bound_pipe = bound_pipe;
            }
        }
    }

    if (enc->dirty_flags == 0) {
        return;
    }

    if (enc->dirty_flags & ZA_CDIRTY_BINDINGS) {
        ZaStageBindings& sb = enc->stage;
        if (vk.vkUpdateDescriptorSets && vk.vkCmdBindDescriptorSets) {
            VkDescriptorSet dset = za_vk_alloc_stage_set(dev, false);
            if (dset != VK_NULL_HANDLE) {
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

                uint32_t active_buf_mask = 0;
                uint32_t active_addr_mask = 0;
                avx512_nonzero_mask32(reinterpret_cast<const void* const*>(sb.buffers), &active_buf_mask);
                avx512_nonzero_mask32(reinterpret_cast<const void* const*>(sb.buf_addrs), &active_addr_mask);
                uint32_t buf_mask = (active_buf_mask | active_addr_mask | sb.buf_dirty_mask) & 0x3FFFFFFFu;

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
                        cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                        ZA_STAGE_VERTEX_COMPUTE_SET, 1, &dset, 0, nullptr);
                }
            }
        }
        clear_compute_stage_dirty(sb);
    }

    enc->tg_mem_dirty_mask = 0;
    enc->dirty_flags = 0;
}

void za_compute_enc_flush_state(ZaComputeEncoderState* enc) {
    if (!enc || enc->ended) return;
    const uint32_t lx = (enc->pso && enc->pso->workgroup_size[0] > 0) ? enc->pso->workgroup_size[0] : 1u;
    const uint32_t ly = (enc->pso && enc->pso->workgroup_size[1] > 0) ? enc->pso->workgroup_size[1] : 1u;
    const uint32_t lz = (enc->pso && enc->pso->workgroup_size[2] > 0) ? enc->pso->workgroup_size[2] : 1u;
    flush_compute_state_with_local_size(enc, lx, ly, lz);
}

void za_compute_enc_dispatch(
    ZaComputeEncoderState* enc,
    uint32_t gx,
    uint32_t gy,
    uint32_t gz,
    uint32_t lx,
    uint32_t ly,
    uint32_t lz,
    bool threads_mode)
{
    if (!enc || enc->ended || gx == 0 || gy == 0 || gz == 0) return;

    uint32_t l[3] = {lx, ly, lz};
    if (l[0] == 0) l[0] = (enc->pso && enc->pso->workgroup_size[0] > 0) ? enc->pso->workgroup_size[0] : 1u;
    if (l[1] == 0) l[1] = (enc->pso && enc->pso->workgroup_size[1] > 0) ? enc->pso->workgroup_size[1] : 1u;
    if (l[2] == 0) l[2] = (enc->pso && enc->pso->workgroup_size[2] > 0) ? enc->pso->workgroup_size[2] : 1u;

    uint32_t groups[3];
    uint32_t threads[3];
    if (threads_mode) {
        threads[0] = gx;
        threads[1] = gy;
        threads[2] = gz;
        groups[0] = (gx + l[0] - 1u) / l[0];
        groups[1] = (gy + l[1] - 1u) / l[1];
        groups[2] = (gz + l[2] - 1u) / l[2];
    } else {
        groups[0] = gx;
        groups[1] = gy;
        groups[2] = gz;
        threads[0] = gx * l[0];
        threads[1] = gy * l[1];
        threads[2] = gz * l[2];
    }

    mark_compute_storage_iosurfaces(enc);
    flush_compute_state_with_local_size(enc, l[0], l[1], l[2]);

    ZaCommandBufferState* cb = enc->cb;
    ZaDeviceState* dev = enc->dev;
    if (!cb || !dev || cb->vk_cmd == VK_NULL_HANDLE || !cb->vk_recording || dev->vk_engine.headless_fallback) {
        return;
    }

    const ZaVkDispatch& vk = dev->vk_engine.vk;

    if (enc->pso && enc->pso->has_sass && enc->pso->sass_code != nullptr && vk.nvk_dispatch_sass_v3) {
        uint64_t cbuf0_addrs[32];
        za_avx512_copy_blocks(cbuf0_addrs, enc->stage.buf_addrs, sizeof(cbuf0_addrs));

        uint32_t shared_bytes = enc->pso->sass_shared_bytes;
        uint32_t dynamic_tg_sum = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            dynamic_tg_sum += enc->tg_mem_lengths[i];
        }
        if (dynamic_tg_sum > shared_bytes) {
            shared_bytes = dynamic_tg_sum;
        }

        nvmtl_sass_launch_extra_v1 extra = {};
        extra.abi_version = 1u;

        vk.nvk_dispatch_sass_v3(
            cb->vk_cmd,
            enc->pso->sass_code,
            enc->pso->sass_code_size,
            shared_bytes,
            enc->pso->sass_gprs,
            enc->pso->sass_barriers,
            cbuf0_addrs,
            32u,
            groups,
            l,
            &extra);
        return;
    }

    push_compute_constants(enc, threads, groups);
    if (vk.vkCmdDispatch) {
        vk.vkCmdDispatch(cb->vk_cmd, groups[0], groups[1], groups[2]);
    }
}

void za_compute_enc_dispatch_indirect(
    ZaComputeEncoderState* enc,
    ZaBufferState* ind_buf,
    uint64_t offset,
    uint32_t lx,
    uint32_t ly,
    uint32_t lz)
{
    if (!enc || enc->ended || !ind_buf) return;

    uint32_t l[3] = {lx, ly, lz};
    if (l[0] == 0) l[0] = (enc->pso && enc->pso->workgroup_size[0] > 0) ? enc->pso->workgroup_size[0] : 1u;
    if (l[1] == 0) l[1] = (enc->pso && enc->pso->workgroup_size[1] > 0) ? enc->pso->workgroup_size[1] : 1u;
    if (l[2] == 0) l[2] = (enc->pso && enc->pso->workgroup_size[2] > 0) ? enc->pso->workgroup_size[2] : 1u;

    mark_compute_storage_iosurfaces(enc);
    flush_compute_state_with_local_size(enc, l[0], l[1], l[2]);

    ZaCommandBufferState* cb = enc->cb;
    ZaDeviceState* dev = enc->dev;
    if (!cb || !dev || cb->vk_cmd == VK_NULL_HANDLE || !cb->vk_recording || dev->vk_engine.headless_fallback) {
        return;
    }

    const uint32_t zero3[3] = {0, 0, 0};
    push_compute_constants(enc, zero3, zero3);
    if (dev->vk_engine.vk.vkCmdDispatchIndirect && ind_buf->vk_buffer != VK_NULL_HANDLE) {
        dev->vk_engine.vk.vkCmdDispatchIndirect(cb->vk_cmd, ind_buf->vk_buffer, offset);
    }
}

} // namespace zenada
