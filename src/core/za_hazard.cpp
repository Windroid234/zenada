#include "za_driver_state.hpp"

namespace zenada {

namespace {

constexpr uint64_t kHazardExtMagic = 0x5A41485A45585431ULL; // 'ZAHZEXT1'
constexpr uint32_t kMaxTrackedRes = 64u;
constexpr uint32_t kMaxPendingBarriers = 32u;
constexpr uint32_t kMaxFallbackCbs = 16u;

struct alignas(64) ZaCbHazardState {
    SpinLock lock;
    ZaCommandBufferState* owner_cb;
    VkCommandBuffer epoch_vk_cmd;

    ZaBufferState* bufs[kMaxTrackedRes];
    uint32_t buf_count;
    uint64_t buf_access_mask;
    uint64_t buf_write_mask;

    ZaTextureState* texs[kMaxTrackedRes];
    uint32_t tex_count;
    uint64_t tex_access_mask;
    uint64_t tex_write_mask;

    VkBufferMemoryBarrier2 buf_barriers[kMaxPendingBarriers];
    uint32_t buf_barrier_count;
    VkImageMemoryBarrier2 img_barriers[kMaxPendingBarriers];
    uint32_t img_barrier_count;
    VkMemoryBarrier2 mem_barrier;
    bool has_mem_barrier;

    inline void reset(ZaCommandBufferState* cb) noexcept {
        owner_cb = cb;
        epoch_vk_cmd = cb ? cb->vk_cmd : VK_NULL_HANDLE;
        buf_count = 0;
        buf_access_mask = 0;
        buf_write_mask = 0;
        tex_count = 0;
        tex_access_mask = 0;
        tex_write_mask = 0;
        buf_barrier_count = 0;
        img_barrier_count = 0;
        has_mem_barrier = false;
        memset(&mem_barrier, 0, sizeof(mem_barrier));
    }
};

struct alignas(64) ZaHazardTrackerExt {
    ZaHazardTracker base;
    uint64_t magic;
    ZaCbHazardState slab_states[256];
    ZaCbHazardState fallback_states[kMaxFallbackCbs];
    SpinLock fallback_lock;
};

static_assert(offsetof(ZaHazardTrackerExt, base) == 0, "base must be at offset 0");

inline ZaHazardTrackerExt* get_hazard_ext(ZaHazardTracker* ht) noexcept {
    if (!ht) return nullptr;
    ZaHazardTrackerExt* ext = reinterpret_cast<ZaHazardTrackerExt*>(ht);
    return (ext->magic == kHazardExtMagic) ? ext : nullptr;
}

inline ZaCbHazardState* acquire_cb_hazard_state(ZaDeviceState* dev, ZaCommandBufferState* cb, bool create) noexcept {
    if (!dev || !cb) return nullptr;
    if (!dev->hazard_tracker) {
        if (!create || !za_hazard_init(dev)) return nullptr;
    }
    ZaHazardTrackerExt* ext = get_hazard_ext(dev->hazard_tracker);
    if (!ext) return nullptr;

    if (dev->cb_slab.owns(cb)) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(dev->cb_slab.slots);
        const uintptr_t ptr = reinterpret_cast<uintptr_t>(cb);
        const size_t idx = (ptr - base) / sizeof(FixedSlab<ZaCommandBufferState, 256>::Slot);
        if (idx < 256u) {
            ZaCbHazardState* st = &ext->slab_states[idx];
            if (st->owner_cb != cb || (cb->vk_cmd != VK_NULL_HANDLE && st->epoch_vk_cmd != cb->vk_cmd && cb->status == 0)) {
                SpinGuard g(st->lock);
                if (st->owner_cb != cb || (cb->vk_cmd != VK_NULL_HANDLE && st->epoch_vk_cmd != cb->vk_cmd && cb->status == 0)) {
                    st->reset(cb);
                }
            }
            return st;
        }
    }

    SpinGuard g(ext->fallback_lock);
    ZaCbHazardState* free_slot = nullptr;
    for (uint32_t i = 0; i < kMaxFallbackCbs; ++i) {
        if (ext->fallback_states[i].owner_cb == cb) {
            return &ext->fallback_states[i];
        }
        if (!free_slot && ext->fallback_states[i].owner_cb == nullptr) {
            free_slot = &ext->fallback_states[i];
        }
    }
    if (create && free_slot) {
        free_slot->reset(cb);
        return free_slot;
    }
    return nullptr;
}

inline void reset_cb_hazard_state(ZaDeviceState* dev, ZaCommandBufferState* cb) noexcept {
    if (!dev || !dev->hazard_tracker || !cb) return;
    ZaHazardTrackerExt* ext = get_hazard_ext(dev->hazard_tracker);
    if (!ext) return;

    if (dev->cb_slab.owns(cb)) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(dev->cb_slab.slots);
        const uintptr_t ptr = reinterpret_cast<uintptr_t>(cb);
        const size_t idx = (ptr - base) / sizeof(FixedSlab<ZaCommandBufferState, 256>::Slot);
        if (idx < 256u) {
            SpinGuard g(ext->slab_states[idx].lock);
            ext->slab_states[idx].reset(nullptr);
            return;
        }
    }

    SpinGuard g(ext->fallback_lock);
    for (uint32_t i = 0; i < kMaxFallbackCbs; ++i) {
        if (ext->fallback_states[i].owner_cb == cb) {
            SpinGuard sg(ext->fallback_states[i].lock);
            ext->fallback_states[i].reset(nullptr);
            return;
        }
    }
}

inline uint32_t aspect_mask_for_vk_format(VkFormat fmt) noexcept {
    switch (fmt) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D32_SFLOAT:
            return VK_IMAGE_ASPECT_DEPTH_BIT;
        case VK_FORMAT_S8_UINT:
            return VK_IMAGE_ASPECT_STENCIL_BIT;
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        default:
            return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

inline void emit_barriers_unlocked(ZaCommandBufferState* cb, ZaCbHazardState* st) noexcept {
    const uint32_t mem_cnt = st->has_mem_barrier ? 1u : 0u;
    const uint32_t buf_cnt = st->buf_barrier_count;
    const uint32_t img_cnt = st->img_barrier_count;
    if (mem_cnt == 0 && buf_cnt == 0 && img_cnt == 0) return;

    if (cb->vk_recording &&
        cb->vk_cmd != VK_NULL_HANDLE &&
        cb->dev &&
        cb->dev->vk_engine.vk.vkCmdPipelineBarrier2 != nullptr) {
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.pNext = nullptr;
        dep.dependencyFlags = 0;
        dep.memoryBarrierCount = mem_cnt;
        dep.pMemoryBarriers = mem_cnt ? &st->mem_barrier : nullptr;
        dep.bufferMemoryBarrierCount = buf_cnt;
        dep.pBufferMemoryBarriers = buf_cnt ? st->buf_barriers : nullptr;
        dep.imageMemoryBarrierCount = img_cnt;
        dep.pImageMemoryBarriers = img_cnt ? st->img_barriers : nullptr;
        cb->dev->vk_engine.vk.vkCmdPipelineBarrier2(cb->vk_cmd, &dep);
    }

    st->buf_barrier_count = 0;
    st->img_barrier_count = 0;
    st->has_mem_barrier = false;
    memset(&st->mem_barrier, 0, sizeof(st->mem_barrier));
}

inline void add_global_mem_barrier(ZaCbHazardState* st, VkFlags64 src_access, VkFlags64 dst_access) noexcept {
    if (!st->has_mem_barrier) {
        st->mem_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        st->mem_barrier.pNext = nullptr;
        st->mem_barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        st->mem_barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        st->mem_barrier.srcAccessMask = src_access;
        st->mem_barrier.dstAccessMask = dst_access;
        st->has_mem_barrier = true;
    } else {
        st->mem_barrier.srcAccessMask |= src_access;
        st->mem_barrier.dstAccessMask |= dst_access;
    }
}

} // namespace

bool za_hazard_init(ZaDeviceState* dev) {
    if (!dev) return false;
    if (dev->hazard_tracker && dev->hazard_tracker->initialized) {
        return true;
    }

    ZaHazardTrackerExt* ext = static_cast<ZaHazardTrackerExt*>(
        za_zalloc_aligned(sizeof(ZaHazardTrackerExt), ZA_CACHE_LINE));
    if (!ext) return false;

    ext->magic = kHazardExtMagic;
    ext->base.lock.init();
    ext->fallback_lock.init();
    for (uint32_t i = 0; i < 256u; ++i) {
        ext->slab_states[i].lock.init();
    }
    for (uint32_t i = 0; i < kMaxFallbackCbs; ++i) {
        ext->fallback_states[i].lock.init();
    }
    ext->base.initialized = true;
    dev->hazard_tracker = &ext->base;
    return true;
}

void za_hazard_destroy(ZaDeviceState* dev) {
    if (!dev || !dev->hazard_tracker) return;
    ZaHazardTracker* ht = dev->hazard_tracker;
    {
        SpinGuard g(ht->lock);
        ht->initialized = false;
        memset(ht->writers, 0, sizeof(ht->writers));
        memset(ht->writer_surface_ids, 0, sizeof(ht->writer_surface_ids));
    }
    dev->hazard_tracker = nullptr;
    za_free_aligned(ht);
}

void za_surface_writer_register(ZaDeviceState* dev, uint32_t surface_id, ZaCommandBufferState* cb) {
    if (!dev || !cb || surface_id == 0) return;
    if (!dev->hazard_tracker && !za_hazard_init(dev)) return;
    ZaHazardTracker* ht = dev->hazard_tracker;
    if (!ht->initialized) return;

    SpinGuard g(ht->lock);

    uint32_t free_idx = UINT32_MAX;
    for (uint32_t base = 0; base < ZA_MAX_WRITER_SLOTS; base += 16u) {
        // Check if (surface_id, cb) is already registered
        uint16_t dup_mask = za_avx512_probe16_u32(&ht->writer_surface_ids[base], surface_id);
        while (dup_mask) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(dup_mask));
            dup_mask &= static_cast<uint16_t>(dup_mask - 1u);
            const uint32_t idx = base + bit;
            if (ht->writers[idx].active && ht->writers[idx].cb == cb) {
                cb->registered_in_writer_table = true;
                return;
            }
        }
        // Record first empty slot (0)
        if (free_idx == UINT32_MAX) {
            const uint16_t empty_mask = za_avx512_probe16_u32(&ht->writer_surface_ids[base], 0u);
            if (empty_mask != 0) {
                free_idx = base + static_cast<uint32_t>(__builtin_ctz(empty_mask));
            }
        }
    }

    // Reclaim a completed/stale slot if all 256 slots are full
    if (free_idx == UINT32_MAX) {
        const uint64_t completed_tl = za_vk_query_timeline(dev);
        for (uint32_t i = 0; i < ZA_MAX_WRITER_SLOTS; ++i) {
            ZaCommandBufferState* old_cb = ht->writers[i].cb;
            if (!ht->writers[i].active || !old_cb || old_cb->status >= 4u ||
                (old_cb->submit_timeline_val != 0 && old_cb->submit_timeline_val <= completed_tl)) {
                free_idx = i;
                break;
            }
        }
    }

    if (free_idx == UINT32_MAX) {
        return;
    }

    ht->writers[free_idx].surface_id = surface_id;
    ht->writers[free_idx].active = 1u;
    ht->writers[free_idx].cb = cb;
    ht->writer_surface_ids[free_idx] = surface_id;
    cb->registered_in_writer_table = true;
}

void za_surface_writer_unregister(ZaDeviceState* dev, ZaCommandBufferState* cb) {
    if (!dev || !cb) return;
    reset_cb_hazard_state(dev, cb);

    ZaHazardTracker* ht = dev->hazard_tracker;
    if (!ht || !ht->initialized || !cb->registered_in_writer_table) {
        cb->registered_in_writer_table = false;
        return;
    }

    SpinGuard g(ht->lock);
    for (uint32_t i = 0; i < ZA_MAX_WRITER_SLOTS; ++i) {
        if (ht->writers[i].active && ht->writers[i].cb == cb) {
            ht->writers[i].active = 0;
            ht->writers[i].surface_id = 0;
            ht->writers[i].cb = nullptr;
            ht->writer_surface_ids[i] = 0;
        }
    }
    cb->registered_in_writer_table = false;
}

bool za_surface_has_pending_write(ZaDeviceState* dev, uint32_t surface_id) {
    if (!dev || !dev->hazard_tracker || surface_id == 0) return false;
    ZaHazardTracker* ht = dev->hazard_tracker;
    if (!ht->initialized) return false;

    SpinGuard g(ht->lock);
    bool queried_tl = false;
    uint64_t completed_tl = 0;

    for (uint32_t base = 0; base < ZA_MAX_WRITER_SLOTS; base += 16u) {
        uint16_t mask = za_avx512_probe16_u32(&ht->writer_surface_ids[base], surface_id);
        while (mask != 0) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(mask));
            mask &= static_cast<uint16_t>(mask - 1u);
            const uint32_t idx = base + bit;
            ZaWriterSlot& slot = ht->writers[idx];
            if (!slot.active || slot.surface_id != surface_id) continue;

            ZaCommandBufferState* cb = slot.cb;
            if (!cb || cb->status >= 4u) {
                slot.active = 0;
                slot.surface_id = 0;
                slot.cb = nullptr;
                ht->writer_surface_ids[idx] = 0;
                continue;
            }
            if (cb->submit_timeline_val != 0) {
                if (!queried_tl) {
                    completed_tl = za_vk_query_timeline(dev);
                    queried_tl = true;
                }
                if (cb->submit_timeline_val <= completed_tl) {
                    slot.active = 0;
                    slot.surface_id = 0;
                    slot.cb = nullptr;
                    ht->writer_surface_ids[idx] = 0;
                    continue;
                }
            }
            return true;
        }
    }
    return false;
}

void za_hazard_track_buffer(ZaCommandBufferState* cb, ZaBufferState* buf, bool is_write) {
    if (!cb || !cb->dev || !buf) return;
    ZaCbHazardState* st = acquire_cb_hazard_state(cb->dev, cb, true);
    if (!st) return;

    SpinGuard g(st->lock);
    uint32_t slot = UINT32_MAX;
    for (uint32_t i = 0; i < st->buf_count; ++i) {
        if (st->bufs[i] == buf) {
            slot = i;
            break;
        }
    }

    if (slot == UINT32_MAX) {
        if (st->buf_count < kMaxTrackedRes) {
            slot = st->buf_count++;
            st->bufs[slot] = buf;
            const uint64_t bit = 1ULL << slot;
            st->buf_access_mask |= bit;
            if (is_write) {
                st->buf_write_mask |= bit;
            } else {
                st->buf_write_mask &= ~bit;
            }
        } else {
            // Overflow: emit a conservative global memory barrier for subsequent writes/reads
            add_global_mem_barrier(
                st,
                VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                    VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        }
        return;
    }

    const uint64_t bit = 1ULL << slot;
    const bool had_access = (st->buf_access_mask & bit) != 0;
    const bool was_written = (st->buf_write_mask & bit) != 0;

    if (was_written || (had_access && is_write)) {
        const VkFlags64 src_acc = was_written
            ? (VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)
            : (VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT);
        const VkFlags64 dst_acc = is_write
            ? (VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT |
               VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT)
            : (VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT);

        if (buf->vk_buffer != VK_NULL_HANDLE) {
            if (st->buf_barrier_count >= kMaxPendingBarriers) {
                emit_barriers_unlocked(cb, st);
            }
            VkBufferMemoryBarrier2& b = st->buf_barriers[st->buf_barrier_count++];
            b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
            b.pNext = nullptr;
            b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.srcAccessMask = src_acc;
            b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.dstAccessMask = dst_acc;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.buffer = buf->vk_buffer;
            b.offset = 0;
            b.size = VK_WHOLE_SIZE;
        } else {
            add_global_mem_barrier(st, src_acc, dst_acc);
        }
    }

    st->buf_access_mask |= bit;
    if (is_write) {
        st->buf_write_mask |= bit;
    } else {
        st->buf_write_mask &= ~bit;
    }
}

void za_hazard_track_texture(ZaCommandBufferState* cb, ZaTextureState* tex, bool is_write, VkImageLayout target_layout) {
    if (!cb || !cb->dev || !tex) return;
    ZaCbHazardState* st = acquire_cb_hazard_state(cb->dev, cb, true);
    if (!st) return;

    SpinGuard g(st->lock);
    uint32_t slot = UINT32_MAX;
    for (uint32_t i = 0; i < st->tex_count; ++i) {
        if (st->texs[i] == tex) {
            slot = i;
            break;
        }
    }

    bool had_access = false;
    bool was_written = false;
    if (slot == UINT32_MAX) {
        if (st->tex_count < kMaxTrackedRes) {
            slot = st->tex_count++;
            st->texs[slot] = tex;
        }
    } else {
        const uint64_t bit = 1ULL << slot;
        had_access = (st->tex_access_mask & bit) != 0;
        was_written = (st->tex_write_mask & bit) != 0;
    }

    const bool layout_changed = (tex->current_layout != target_layout);
    const bool rw_hazard = was_written || (had_access && is_write);

    if (layout_changed || rw_hazard) {
        const bool from_undef = (tex->current_layout == VK_IMAGE_LAYOUT_UNDEFINED);
        const VkFlags64 src_stage = from_undef
            ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT
            : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        const VkFlags64 src_acc = from_undef
            ? VK_ACCESS_2_NONE
            : (was_written
                ? (VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                   VK_ACCESS_2_MEMORY_WRITE_BIT)
                : (VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                   VK_ACCESS_2_MEMORY_READ_BIT));
        const VkFlags64 dst_acc = is_write
            ? (VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
               VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
               VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT |
               VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT)
            : (VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
               VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
               VK_ACCESS_2_MEMORY_READ_BIT);

        if (tex->vk_image != VK_NULL_HANDLE) {
            if (st->img_barrier_count >= kMaxPendingBarriers) {
                emit_barriers_unlocked(cb, st);
            }
            VkImageMemoryBarrier2& b = st->img_barriers[st->img_barrier_count++];
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            b.pNext = nullptr;
            b.srcStageMask = src_stage;
            b.srcAccessMask = src_acc;
            b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.dstAccessMask = dst_acc;
            b.oldLayout = tex->current_layout;
            b.newLayout = target_layout;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = tex->vk_image;
            b.subresourceRange.aspectMask = aspect_mask_for_vk_format(tex->vk_format);
            b.subresourceRange.baseMipLevel = 0;
            b.subresourceRange.levelCount = tex->mip_levels ? tex->mip_levels : 1u;
            b.subresourceRange.baseArrayLayer = 0;
            b.subresourceRange.layerCount = tex->array_length ? tex->array_length : 1u;
        } else {
            add_global_mem_barrier(st, src_acc, dst_acc);
        }

        tex->current_layout = target_layout;
    }

    if (slot != UINT32_MAX) {
        const uint64_t bit = 1ULL << slot;
        st->tex_access_mask |= bit;
        if (is_write) {
            st->tex_write_mask |= bit;
        } else {
            st->tex_write_mask &= ~bit;
        }
    }
}

void za_hazard_flush_barriers(ZaCommandBufferState* cb) {
    if (!cb || !cb->dev) return;
    ZaCbHazardState* st = acquire_cb_hazard_state(cb->dev, cb, false);
    if (!st) return;

    SpinGuard g(st->lock);
    emit_barriers_unlocked(cb, st);
}

} // namespace zenada
