#include "za_driver_state.hpp"

#ifdef __APPLE__
#include <Block.h>
#include <CoreFoundation/CoreFoundation.h>
#include <IOSurface/IOSurfaceRef.h>
#endif

namespace zenada {

namespace {

// ============================================================================
// Pixel Format, Depth/Stencil, & YUV 4:2:2 Helpers
// ============================================================================

inline uint32_t decode_cpu_cache_mode(uint32_t options) noexcept {
    return options & 0xFu;
}

inline uint32_t decode_storage_mode(uint32_t options) noexcept {
    return (options >> 4) & 0xFu;
}

inline uint32_t decode_hazard_mode(uint32_t options) noexcept {
    return (options >> 8) & 0x3u;
}

inline bool is_depth_vk_format(VkFormat fmt) noexcept {
    return fmt == VK_FORMAT_D16_UNORM ||
           fmt == VK_FORMAT_D32_SFLOAT ||
           fmt == VK_FORMAT_D24_UNORM_S8_UINT ||
           fmt == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

inline bool is_stencil_vk_format(VkFormat fmt) noexcept {
    return fmt == VK_FORMAT_S8_UINT ||
           fmt == VK_FORMAT_D24_UNORM_S8_UINT ||
           fmt == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

inline VkFlags aspect_mask_for_vk_format(VkFormat fmt) noexcept {
    VkFlags mask = 0;
    if (is_depth_vk_format(fmt)) mask |= VK_IMAGE_ASPECT_DEPTH_BIT;
    if (is_stencil_vk_format(fmt)) mask |= VK_IMAGE_ASPECT_STENCIL_BIT;
    if (mask == 0) mask = VK_IMAGE_ASPECT_COLOR_BIT;
    return mask;
}

inline bool is_bc_vk_format(VkFormat fmt, uint32_t* out_block_bytes) noexcept {
    switch (fmt) {
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
    case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
    case VK_FORMAT_BC4_UNORM_BLOCK:
    case VK_FORMAT_BC4_SNORM_BLOCK:
        if (out_block_bytes) *out_block_bytes = 8u;
        return true;
    case VK_FORMAT_BC2_UNORM_BLOCK:
    case VK_FORMAT_BC2_SRGB_BLOCK:
    case VK_FORMAT_BC3_UNORM_BLOCK:
    case VK_FORMAT_BC3_SRGB_BLOCK:
    case VK_FORMAT_BC5_UNORM_BLOCK:
    case VK_FORMAT_BC5_SNORM_BLOCK:
    case VK_FORMAT_BC6H_UFLOAT_BLOCK:
    case VK_FORMAT_BC6H_SFLOAT_BLOCK:
    case VK_FORMAT_BC7_UNORM_BLOCK:
    case VK_FORMAT_BC7_SRGB_BLOCK:
        if (out_block_bytes) *out_block_bytes = 16u;
        return true;
    default:
        return false;
    }
}

inline uint8_t clamp_u8(int32_t v) noexcept {
    if (v < 0) return 0u;
    if (v > 255) return 255u;
    return static_cast<uint8_t>(v);
}

inline void yuv_to_rgba8(int32_t y, int32_t u, int32_t v, uint8_t* out_rgba) noexcept {
    const int32_t c = y - 16;
    const int32_t d = u - 128;
    const int32_t e = v - 128;
    out_rgba[0] = clamp_u8((298 * c + 409 * e + 128) >> 8);
    out_rgba[1] = clamp_u8((298 * c - 100 * d - 208 * e + 128) >> 8);
    out_rgba[2] = clamp_u8((298 * c + 516 * d + 128) >> 8);
    out_rgba[3] = 255u;
}

inline void rgba8_to_yuv(const uint8_t* rgba, int32_t* out_y, int32_t* out_u, int32_t* out_v) noexcept {
    const int32_t r = rgba[0];
    const int32_t g = rgba[1];
    const int32_t b = rgba[2];
    *out_y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
    *out_u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
    *out_v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
}

// Expands YUV 4:2:2 ('2vuy' MTLPixelFormatBGRG422=241 or 'yuvs' MTLPixelFormatGBGR422=240)
// into full-width RGBA8 with horizontal linear chroma reconstruction.
void expand_yuv422_to_rgba8(uint8_t* dst_rgba,
                            size_t dst_pitch,
                            const uint8_t* src_422,
                            size_t src_pitch,
                            uint32_t width,
                            uint32_t height,
                            bool is_bgrg422) noexcept {
    for (uint32_t row = 0; row < height; ++row) {
        const uint8_t* s = src_422 + row * src_pitch;
        uint8_t* d = dst_rgba + row * dst_pitch;
        for (uint32_t x = 0; x < width; x += 2) {
            const uint32_t pair_off = (x >> 1) * 4u;
            int32_t y0, y1, u0, v0;
            if (is_bgrg422) {
                // '2vuy' (UYVY): [U, Y0, V, Y1]
                u0 = s[pair_off + 0];
                y0 = s[pair_off + 1];
                v0 = s[pair_off + 2];
                y1 = s[pair_off + 3];
            } else {
                // 'yuvs' (YUYV): [Y0, U, Y1, V]
                y0 = s[pair_off + 0];
                u0 = s[pair_off + 1];
                y1 = s[pair_off + 2];
                v0 = s[pair_off + 3];
            }

            yuv_to_rgba8(y0, u0, v0, d + x * 4u);
            if (x + 1 < width) {
                int32_t u1 = u0;
                int32_t v1 = v0;
                if (x + 2 < width) {
                    const uint32_t next_off = pair_off + 4u;
                    const int32_t nu = is_bgrg422 ? s[next_off + 0] : s[next_off + 1];
                    const int32_t nv = is_bgrg422 ? s[next_off + 2] : s[next_off + 3];
                    u1 = (u0 + nu + 1) >> 1;
                    v1 = (v0 + nv + 1) >> 1;
                }
                yuv_to_rgba8(y1, u1, v1, d + (x + 1) * 4u);
            }
        }
    }
}

void pack_rgba8_to_yuv422(uint8_t* dst_422,
                          size_t dst_pitch,
                          const uint8_t* src_rgba,
                          size_t src_pitch,
                          uint32_t width,
                          uint32_t height,
                          bool is_bgrg422) noexcept {
    for (uint32_t row = 0; row < height; ++row) {
        const uint8_t* s = src_rgba + row * src_pitch;
        uint8_t* d = dst_422 + row * dst_pitch;
        for (uint32_t x = 0; x < width; x += 2) {
            int32_t y0, u0, v0;
            rgba8_to_yuv(s + x * 4u, &y0, &u0, &v0);
            int32_t y1 = y0, u1 = u0, v1 = v0;
            if (x + 1 < width) {
                rgba8_to_yuv(s + (x + 1) * 4u, &y1, &u1, &v1);
            }
            const uint8_t u_avg = clamp_u8((u0 + u1) >> 1);
            const uint8_t v_avg = clamp_u8((v0 + v1) >> 1);
            const uint32_t pair_off = (x >> 1) * 4u;
            if (is_bgrg422) {
                d[pair_off + 0] = u_avg;
                d[pair_off + 1] = clamp_u8(y0);
                d[pair_off + 2] = v_avg;
                d[pair_off + 3] = clamp_u8(y1);
            } else {
                d[pair_off + 0] = clamp_u8(y0);
                d[pair_off + 1] = u_avg;
                d[pair_off + 2] = clamp_u8(y1);
                d[pair_off + 3] = v_avg;
            }
        }
    }
}

inline VkImageViewType mtl_tex_type_to_vk_view_type(uint32_t tex_type) noexcept {
    switch (tex_type) {
    case 0: return VK_IMAGE_VIEW_TYPE_1D;
    case 1: return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case 2:
    case 4:
    case 8: return VK_IMAGE_VIEW_TYPE_2D;
    case 3: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case 5: return VK_IMAGE_VIEW_TYPE_CUBE;
    case 6: return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    case 7: return VK_IMAGE_VIEW_TYPE_3D;
    default: return VK_IMAGE_VIEW_TYPE_2D;
    }
}

inline void transition_image_sync(ZaDeviceState* dev,
                                  VkCommandBuffer cmd,
                                  VkImage image,
                                  VkFlags aspect_mask,
                                  uint32_t base_mip,
                                  uint32_t level_count,
                                  uint32_t base_layer,
                                  uint32_t layer_count,
                                  VkImageLayout old_layout,
                                  VkImageLayout new_layout) noexcept {
    if (!dev || !dev->vk_engine.vk.vkCmdPipelineBarrier2 || old_layout == new_layout) return;

    VkImageMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = aspect_mask;
    barrier.subresourceRange.baseMipLevel = base_mip;
    barrier.subresourceRange.levelCount = level_count;
    barrier.subresourceRange.baseArrayLayer = base_layer;
    barrier.subresourceRange.layerCount = layer_count;

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    dev->vk_engine.vk.vkCmdPipelineBarrier2(cmd, &dep);
}

inline void copy_strided_3d(uint8_t* dst,
                            uint64_t dst_row_pitch,
                            uint64_t dst_img_pitch,
                            const uint8_t* src,
                            uint64_t src_row_pitch,
                            uint64_t src_img_pitch,
                            uint64_t copy_row_bytes,
                            uint32_t row_count,
                            uint32_t depth) noexcept {
    for (uint32_t z = 0; z < depth; ++z) {
        const uint8_t* sz = src + z * src_img_pitch;
        uint8_t* dz = dst + z * dst_img_pitch;
        for (uint32_t y = 0; y < row_count; ++y) {
            const uint8_t* sy = sz + y * src_row_pitch;
            uint8_t* dy = dz + y * dst_row_pitch;
            if (copy_row_bytes >= 64u) {
                za_avx512_copy_blocks(dy, sy, static_cast<size_t>(copy_row_bytes));
            } else {
                memcpy(dy, sy, static_cast<size_t>(copy_row_bytes));
            }
        }
    }
}

} // namespace

// ============================================================================
// Buffers
// ============================================================================

ZaBufferState* za_buffer_create(ZaDeviceState* dev,
                                uint64_t length,
                                const void* init_bytes,
                                uint32_t options,
                                bool no_copy,
                                void* dealloc_block,
                                IOSurfaceRef iosurface) {
    if (!dev) return nullptr;

    ZaBufferState* buf = dev->buf_slab.alloc();
    if (!buf) {
        buf = za_new<ZaBufferState>();
        if (!buf) return nullptr;
    }

    uint64_t eff_len = length;
#ifdef __APPLE__
    if (iosurface) {
        CFRetain(iosurface);
        if (eff_len == 0) {
            eff_len = static_cast<uint64_t>(IOSurfaceGetAllocSize(iosurface));
        }
    }
#endif

    const uint32_t cpu_cache = decode_cpu_cache_mode(options);
    const uint32_t storage = decode_storage_mode(options);
    const uint32_t hazard = decode_hazard_mode(options);
    const bool is_private = (storage == 2u || storage == 3u);

    buf->dev = dev;
    buf->vk_buffer = VK_NULL_HANDLE;
    buf->alloc = {};
    buf->length = eff_len;
    buf->gpu_address = 0;
    buf->contents = nullptr;
    buf->deallocator_block = dealloc_block;
    buf->iosurface = iosurface;
    buf->heap = nullptr;
    buf->heap_offset = 0;
    buf->storage_mode = storage;
    buf->cpu_cache_mode = cpu_cache;
    buf->hazard_mode = hazard;
    buf->resource_options = options;
    buf->purgeable_state = 2u; // MTLPurgeableStateNonVolatile
    buf->aliasable = false;
    buf->owns_vk_buffer = false;
    buf->no_copy = no_copy;

    const uint64_t vk_size = eff_len > 0 ? eff_len : 64u;
    const uint32_t vk_usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                              VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
                              VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
                              VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                              VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                              VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                              VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                              VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    const uint32_t mem_props = is_private
                                   ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                                   : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    const bool host_map = !is_private;

    const bool vk_ok = za_vk_create_buffer(dev, vk_size, vk_usage, mem_props, host_map, buf);
    if (vk_ok) {
        buf->owns_vk_buffer = true;
    }

#ifdef __APPLE__
    if (iosurface) {
        buf->contents = IOSurfaceGetBaseAddress(iosurface);
        buf->no_copy = true;
    } else
#endif
    if (no_copy && init_bytes != nullptr) {
        buf->contents = const_cast<void*>(init_bytes);
        if (buf->alloc.mapped_ptr != nullptr && eff_len > 0) {
            za_avx512_copy_blocks(buf->alloc.mapped_ptr, init_bytes, static_cast<size_t>(eff_len));
        }
    } else if (host_map) {
        if (buf->alloc.mapped_ptr != nullptr) {
            buf->contents = buf->alloc.mapped_ptr;
        } else {
            buf->contents = za_zalloc_aligned(static_cast<size_t>(vk_size), 64);
        }
        if (init_bytes && eff_len > 0 && buf->contents) {
            za_avx512_copy_blocks(buf->contents, init_bytes, static_cast<size_t>(eff_len));
        }
    } else if (init_bytes && eff_len > 0) {
        // Private buffer initialized with bytes: stage via temporary host-visible buffer if Vulkan ready.
        if (dev->vk_engine.vulkan_ready && !dev->vk_engine.headless_fallback &&
            buf->vk_buffer != VK_NULL_HANDLE && dev->vk_engine.vk.vkCmdCopyBuffer) {
            ZaBufferState stg{};
            if (za_vk_create_buffer(dev,
                                    eff_len,
                                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                    true,
                                    &stg)) {
                if (stg.contents) {
                    za_avx512_copy_blocks(stg.contents, init_bytes, static_cast<size_t>(eff_len));
                }
                VkCommandBuffer cmd = za_vk_acquire_cmd_buffer(dev);
                if (cmd != VK_NULL_HANDLE && dev->vk_engine.vk.vkBeginCommandBuffer && dev->vk_engine.vk.vkEndCommandBuffer) {
                    VkCommandBufferBeginInfo bi{};
                    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    dev->vk_engine.vk.vkBeginCommandBuffer(cmd, &bi);
                    VkBufferCopy cp{0, 0, eff_len};
                    dev->vk_engine.vk.vkCmdCopyBuffer(cmd, stg.vk_buffer, buf->vk_buffer, 1, &cp);
                    dev->vk_engine.vk.vkEndCommandBuffer(cmd);
                    uint64_t tv = za_vk_submit_cmd_buffer(dev, cmd, nullptr, nullptr, 0, nullptr, nullptr, 0);
                    if (tv > 0) za_vk_wait_timeline(dev, tv, 2000000000ULL);
                    za_vk_recycle_cmd_buffer(dev, cmd);
                }
                za_vk_destroy_buffer(dev, &stg);
            }
        }
    }

    if (buf->gpu_address == 0) {
        buf->gpu_address = buf->contents
                               ? reinterpret_cast<uint64_t>(buf->contents)
                               : reinterpret_cast<uint64_t>(buf);
    }

    dev->current_allocated_bytes.fetch_add(eff_len, std::memory_order_relaxed);
    return buf;
}

void za_buffer_destroy(ZaBufferState* buf) {
    if (!buf) return;
    ZaDeviceState* dev = buf->dev;

    if (dev) {
        dev->current_allocated_bytes.fetch_sub(buf->length, std::memory_order_relaxed);
    }

    const bool free_headless_contents = (!buf->no_copy &&
                                         !buf->iosurface &&
                                         buf->alloc.mapped_ptr == nullptr &&
                                         buf->contents != nullptr &&
                                         buf->heap == nullptr);

    if (buf->owns_vk_buffer && dev) {
        za_vk_destroy_buffer(dev, buf);
        buf->owns_vk_buffer = false;
    }

    if (free_headless_contents) {
        za_free_aligned(buf->contents);
    }
    buf->contents = nullptr;

#ifdef __APPLE__
    if (buf->iosurface) {
        CFRelease(buf->iosurface);
        buf->iosurface = nullptr;
    }
    if (buf->deallocator_block) {
        _Block_release(buf->deallocator_block);
        buf->deallocator_block = nullptr;
    }
#endif

    if (dev && dev->buf_slab.owns(buf)) {
        dev->buf_slab.free_ptr(buf);
    } else {
        za_delete(buf);
    }
}

void za_buffer_did_modify_range(ZaBufferState* buf, uint64_t offset, uint64_t length) {
    if (!buf || !buf->dev) return;

    if (buf->no_copy && buf->alloc.mapped_ptr != nullptr && buf->contents != nullptr &&
        buf->alloc.mapped_ptr != buf->contents && offset < buf->length) {
        uint64_t copy_len = length;
        if (offset + copy_len > buf->length) {
            copy_len = buf->length - offset;
        }
        if (copy_len > 0) {
            za_avx512_copy_blocks(static_cast<uint8_t*>(buf->alloc.mapped_ptr) + offset,
                                  static_cast<const uint8_t*>(buf->contents) + offset,
                                  static_cast<size_t>(copy_len));
        }
    }

    if (buf->alloc.memory != VK_NULL_HANDLE &&
        buf->dev->vk_engine.vulkan_ready &&
        !buf->dev->vk_engine.headless_fallback &&
        buf->dev->vk_engine.vk.vkFlushMappedMemoryRanges) {
        const uint64_t atom = 64u;
        const uint64_t base = buf->alloc.offset + offset;
        const uint64_t aligned_start = base & ~(atom - 1u);
        const uint64_t max_end = buf->alloc.offset + buf->alloc.size;
        uint64_t aligned_end = (length == VK_WHOLE_SIZE) ? max_end : za_align_up(base + length, atom);
        if (aligned_end > max_end) aligned_end = max_end;

        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = buf->alloc.memory;
        range.offset = aligned_start;
        range.size = (aligned_end > aligned_start) ? (aligned_end - aligned_start) : VK_WHOLE_SIZE;
        buf->dev->vk_engine.vk.vkFlushMappedMemoryRanges(buf->dev->vk_engine.device, 1, &range);
    }
}

// ============================================================================
// Textures
// ============================================================================

ZaTextureState* za_texture_create(ZaDeviceState* dev,
                                  uint32_t tex_type,
                                  uint32_t pixel_format,
                                  uint32_t w,
                                  uint32_t h,
                                  uint32_t d,
                                  uint32_t mips,
                                  uint32_t samples,
                                  uint32_t array_len,
                                  uint32_t usage,
                                  uint32_t options,
                                  ZaHeapState* heap,
                                  uint64_t heap_offset) {
    if (!dev) return nullptr;

    ZaTextureState* tex = dev->tex_slab.alloc();
    if (!tex) {
        tex = za_new<ZaTextureState>();
        if (!tex) return nullptr;
    }

    const uint32_t eff_w = w ? w : 1u;
    const uint32_t eff_h = h ? h : 1u;
    const uint32_t eff_d = d ? d : 1u;
    const uint32_t eff_mips = mips ? mips : 1u;
    const uint32_t eff_samples = samples ? samples : 1u;
    const uint32_t eff_arr = array_len ? array_len : 1u;

    const VkFormat vk_fmt = za_mtl_to_vk_format(pixel_format);
    if (vk_fmt == VK_FORMAT_UNDEFINED ||
        vk_fmt == VK_FORMAT_R8G8_SRGB ||
        vk_fmt == VK_FORMAT_R4G4B4A4_UNORM_PACK16) {
        if (dev->tex_slab.owns(tex)) {
            dev->tex_slab.free_ptr(tex);
        } else {
            za_delete(tex);
        }
        return nullptr;
    }
    uint32_t bpp = za_vk_format_bytes_per_pixel(vk_fmt);
    if (bpp == 0) bpp = 4u;

    const uint32_t storage = decode_storage_mode(options);
    const uint32_t cpu_cache = decode_cpu_cache_mode(options);
    const uint32_t hazard = decode_hazard_mode(options);

    tex->dev = dev;
    tex->vk_image = VK_NULL_HANDLE;
    tex->vk_image_view = VK_NULL_HANDLE;
    tex->vk_storage_view = VK_NULL_HANDLE;
    tex->alloc = {};
    tex->bindless_sampled_slot = 0;
    tex->bindless_storage_slot = 0;
    tex->gpu_resource_id = 0;
    tex->iosurface = nullptr;
    tex->iosurface_id = 0;
    tex->iosurface_plane = 0;
    tex->cache_entry = nullptr;
    tex->backing_buffer = nullptr;
    tex->buffer_offset = 0;
    tex->buffer_bytes_per_row = 0;
    tex->parent_texture = nullptr;
    tex->parent_rel_level = 0;
    tex->parent_rel_slice = 0;
    tex->heap = heap;
    tex->heap_offset = heap_offset;
    tex->texture_type = tex_type;
    tex->pixel_format = pixel_format;
    tex->vk_format = vk_fmt;
    tex->width = eff_w;
    tex->height = eff_h;
    tex->depth = eff_d;
    tex->mip_levels = eff_mips;
    tex->sample_count = eff_samples;
    tex->array_length = eff_arr;
    tex->usage = usage;
    tex->storage_mode = storage;
    tex->cpu_cache_mode = cpu_cache;
    tex->hazard_mode = hazard;
    tex->resource_options = options;
    tex->purgeable_state = 2u;
    tex->current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    tex->framebuffer_only = (usage == 0x4u);
    tex->shareable = false;
    tex->is_sparse = false;
    tex->aliasable = false;
    tex->owns_vk_image = false;
    tex->is_yuv422 = (pixel_format == 240u || pixel_format == 241u);

    const uint32_t vk_layers = (tex_type == 5u || tex_type == 6u) ? (eff_arr * 6u) : eff_arr;
    const uint64_t approx_bytes = static_cast<uint64_t>(eff_w) * eff_h * eff_d * vk_layers * eff_samples * bpp;
    tex->allocated_size = za_align_up(approx_bytes, 4096u);

    if (storage != 3u /* !Memoryless */) {
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        if (tex_type == 0u || tex_type == 1u) {
            ci.imageType = VK_IMAGE_TYPE_1D;
        } else if (tex_type == 7u) {
            ci.imageType = VK_IMAGE_TYPE_3D;
        } else {
            ci.imageType = VK_IMAGE_TYPE_2D;
        }
        if (tex_type == 5u || tex_type == 6u) {
            ci.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        }
        if (usage & 0x10u /* MTLTextureUsagePixelFormatView */) {
            ci.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        }
        ci.format = vk_fmt;
        ci.extent = VkExtent3D{eff_w, eff_h, eff_d};
        ci.mipLevels = eff_mips;
        ci.arrayLayers = vk_layers;
        ci.samples = eff_samples;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (usage == 0u || (usage & 0x1u)) {
            ci.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        }
        if (usage & 0x2u) {
            ci.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        }
        if (usage & 0x4u) {
            if (is_depth_vk_format(vk_fmt) || is_stencil_vk_format(vk_fmt)) {
                ci.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            } else {
                ci.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            }
        }
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        if (za_vk_create_image(dev, &ci, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, tex)) {
            tex->owns_vk_image = true;
            if (tex->vk_image_view != VK_NULL_HANDLE && tex->bindless_sampled_slot == 0) {
                tex->bindless_sampled_slot = za_vk_alloc_bindless_sampled(dev, tex->vk_image_view);
            }
            if ((usage & 0x2u) && tex->vk_storage_view != VK_NULL_HANDLE && tex->bindless_storage_slot == 0) {
                tex->bindless_storage_slot = za_vk_alloc_bindless_storage(dev, tex->vk_storage_view);
            }
        } else if (dev->vk_engine.headless_fallback || !dev->vk_engine.vulkan_ready) {
            tex->alloc.mapped_ptr = za_zalloc_aligned(static_cast<size_t>(tex->allocated_size), 64);
        }
    }

    tex->gpu_resource_id = (static_cast<uint64_t>(tex->bindless_storage_slot) << 32) |
                           static_cast<uint64_t>(tex->bindless_sampled_slot);
    dev->current_allocated_bytes.fetch_add(tex->allocated_size, std::memory_order_relaxed);
    return tex;
}

ZaTextureState* za_texture_create_iosurface(ZaDeviceState* dev,
                                            uint32_t tex_type,
                                            uint32_t pixel_format,
                                            uint32_t w,
                                            uint32_t h,
                                            uint32_t usage,
                                            IOSurfaceRef iosurface,
                                            uint32_t plane) {
    if (!dev || !iosurface) return nullptr;

    uint32_t sid = 0;
    uint32_t eff_w = w ? w : 1u;
    uint32_t eff_h = h ? h : 1u;
    uint32_t pitch = 0;
    uint64_t alloc_size = 0;

#ifdef __APPLE__
    sid = IOSurfaceGetID(iosurface);
    if (w == 0) {
        size_t pw = IOSurfaceGetWidthOfPlane(iosurface, plane);
        eff_w = pw ? static_cast<uint32_t>(pw) : static_cast<uint32_t>(IOSurfaceGetWidth(iosurface));
    }
    if (h == 0) {
        size_t ph = IOSurfaceGetHeightOfPlane(iosurface, plane);
        eff_h = ph ? static_cast<uint32_t>(ph) : static_cast<uint32_t>(IOSurfaceGetHeight(iosurface));
    }
    size_t pr = IOSurfaceGetBytesPerRowOfPlane(iosurface, plane);
    pitch = pr ? static_cast<uint32_t>(pr) : static_cast<uint32_t>(IOSurfaceGetBytesPerRow(iosurface));
    alloc_size = static_cast<uint64_t>(IOSurfaceGetAllocSize(iosurface));
    CFRetain(iosurface);
#endif

    if (eff_w == 0) eff_w = 1u;
    if (eff_h == 0) eff_h = 1u;
    if (alloc_size == 0) alloc_size = static_cast<uint64_t>(eff_w) * eff_h * 4u;

    bool cache_hit = false;
    ZaSurfaceCacheEntry* entry = za_surface_cache_lookup_or_insert(
        dev, sid, plane, eff_w, eff_h, pitch, alloc_size, pixel_format, usage, &cache_hit);

    ZaTextureState* tex = dev->tex_slab.alloc();
    if (!tex) {
        tex = za_new<ZaTextureState>();
        if (!tex) {
            if (entry) za_surface_cache_release_entry(dev, entry);
#ifdef __APPLE__
            CFRelease(iosurface);
#endif
            return nullptr;
        }
    }

    tex->dev = dev;
    tex->vk_image = entry ? entry->vk_image : VK_NULL_HANDLE;
    tex->vk_image_view = entry ? entry->vk_image_view : VK_NULL_HANDLE;
    tex->vk_storage_view = VK_NULL_HANDLE;
    tex->alloc = {};
    tex->bindless_sampled_slot = entry ? entry->bindless_sampled_slot : 0u;
    tex->bindless_storage_slot = entry ? entry->bindless_storage_slot : 0u;
    tex->gpu_resource_id = (static_cast<uint64_t>(tex->bindless_storage_slot) << 32) |
                           static_cast<uint64_t>(tex->bindless_sampled_slot);
    tex->iosurface = iosurface;
    tex->iosurface_id = sid;
    tex->iosurface_plane = plane;
    tex->cache_entry = entry;
    tex->backing_buffer = nullptr;
    tex->buffer_offset = 0;
    tex->buffer_bytes_per_row = pitch;
    tex->parent_texture = nullptr;
    tex->parent_rel_level = 0;
    tex->parent_rel_slice = 0;
    tex->heap = nullptr;
    tex->heap_offset = 0;
    tex->allocated_size = alloc_size;
    tex->texture_type = tex_type;
    tex->pixel_format = pixel_format;
    tex->vk_format = za_mtl_to_vk_format(pixel_format);
    tex->width = eff_w;
    tex->height = eff_h;
    tex->depth = 1u;
    tex->mip_levels = 1u;
    tex->sample_count = 1u;
    tex->array_length = 1u;
    tex->usage = usage;
    tex->storage_mode = 0u; // MTLStorageModeShared
    tex->cpu_cache_mode = 0u;
    tex->hazard_mode = 0u;
    tex->resource_options = 0u;
    tex->purgeable_state = 2u;
    tex->current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    tex->framebuffer_only = (usage == 0x4u);
    tex->shareable = true;
    tex->is_sparse = false;
    tex->aliasable = false;
    tex->owns_vk_image = false;
    tex->is_yuv422 = (pixel_format == 240u || pixel_format == 241u);

    dev->current_allocated_bytes.fetch_add(tex->allocated_size, std::memory_order_relaxed);
    return tex;
}

ZaTextureState* za_texture_create_view(ZaTextureState* parent,
                                       uint32_t pixel_format,
                                       uint32_t tex_type,
                                       uint32_t base_mip,
                                       uint32_t mip_count,
                                       uint32_t base_slice,
                                       uint32_t slice_count) {
    if (!parent || !parent->dev) return nullptr;
    ZaDeviceState* dev = parent->dev;

    ZaTextureState* tex = dev->tex_slab.alloc();
    if (!tex) {
        tex = za_new<ZaTextureState>();
        if (!tex) return nullptr;
    }

    const uint32_t eff_fmt = pixel_format ? pixel_format : parent->pixel_format;
    const VkFormat vk_fmt = za_mtl_to_vk_format(eff_fmt);
    const uint32_t eff_mips = mip_count ? mip_count : 1u;
    const uint32_t eff_slices = slice_count ? slice_count : 1u;

    uint32_t vw = parent->width >> base_mip;
    uint32_t vh = parent->height >> base_mip;
    uint32_t vd = parent->depth >> base_mip;
    if (vw == 0) vw = 1u;
    if (vh == 0) vh = 1u;
    if (vd == 0) vd = 1u;

    tex->dev = dev;
    tex->vk_image = parent->vk_image;
    tex->vk_image_view = VK_NULL_HANDLE;
    tex->vk_storage_view = VK_NULL_HANDLE;
    tex->alloc = {};
    tex->bindless_sampled_slot = 0;
    tex->bindless_storage_slot = 0;
    tex->gpu_resource_id = 0;
    tex->iosurface = parent->iosurface;
#ifdef __APPLE__
    if (tex->iosurface) CFRetain(tex->iosurface);
#endif
    tex->iosurface_id = parent->iosurface_id;
    tex->iosurface_plane = parent->iosurface_plane;
    tex->cache_entry = nullptr;
    tex->backing_buffer = parent->backing_buffer;
    tex->buffer_offset = parent->buffer_offset;
    tex->buffer_bytes_per_row = parent->buffer_bytes_per_row;
    tex->parent_texture = parent;
    tex->parent_rel_level = base_mip;
    tex->parent_rel_slice = base_slice;
    tex->heap = parent->heap;
    tex->heap_offset = parent->heap_offset;
    tex->allocated_size = 0;
    tex->texture_type = tex_type;
    tex->pixel_format = eff_fmt;
    tex->vk_format = vk_fmt;
    tex->width = vw;
    tex->height = vh;
    tex->depth = vd;
    tex->mip_levels = eff_mips;
    tex->sample_count = parent->sample_count;
    tex->array_length = (tex_type == 6u) ? (eff_slices / 6u ? eff_slices / 6u : 1u) : eff_slices;
    tex->usage = parent->usage;
    tex->storage_mode = parent->storage_mode;
    tex->cpu_cache_mode = parent->cpu_cache_mode;
    tex->hazard_mode = parent->hazard_mode;
    tex->resource_options = parent->resource_options;
    tex->purgeable_state = parent->purgeable_state;
    tex->current_layout = parent->current_layout;
    tex->framebuffer_only = parent->framebuffer_only;
    tex->shareable = parent->shareable;
    tex->is_sparse = parent->is_sparse;
    tex->aliasable = parent->aliasable;
    tex->owns_vk_image = false;
    tex->is_yuv422 = (eff_fmt == 240u || eff_fmt == 241u);

    if (parent->vk_image != VK_NULL_HANDLE &&
        dev->vk_engine.vulkan_ready &&
        !dev->vk_engine.headless_fallback &&
        dev->vk_engine.vk.vkCreateImageView) {
        VkImageViewCreateInfo vci{};
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = parent->vk_image;
        vci.viewType = mtl_tex_type_to_vk_view_type(tex_type);
        vci.format = vk_fmt;
        vci.components = {VK_COMPONENT_SWIZZLE_IDENTITY,
                          VK_COMPONENT_SWIZZLE_IDENTITY,
                          VK_COMPONENT_SWIZZLE_IDENTITY,
                          VK_COMPONENT_SWIZZLE_IDENTITY};
        vci.subresourceRange.aspectMask = aspect_mask_for_vk_format(vk_fmt);
        vci.subresourceRange.baseMipLevel = base_mip;
        vci.subresourceRange.levelCount = eff_mips;
        vci.subresourceRange.baseArrayLayer = base_slice;
        vci.subresourceRange.layerCount = eff_slices;

        if (dev->vk_engine.vk.vkCreateImageView(dev->vk_engine.device, &vci, nullptr, &tex->vk_image_view) == VK_SUCCESS &&
            tex->vk_image_view != VK_NULL_HANDLE) {
            tex->bindless_sampled_slot = za_vk_alloc_bindless_sampled(dev, tex->vk_image_view);
            if (tex->usage & 0x2u) {
                tex->bindless_storage_slot = za_vk_alloc_bindless_storage(dev, tex->vk_image_view);
            }
        }
    }

    tex->gpu_resource_id = (static_cast<uint64_t>(tex->bindless_storage_slot) << 32) |
                           static_cast<uint64_t>(tex->bindless_sampled_slot);
    return tex;
}

ZaTextureState* za_texture_create_from_buffer(ZaBufferState* buf,
                                              uint32_t tex_type,
                                              uint32_t pixel_format,
                                              uint32_t w,
                                              uint32_t h,
                                              uint64_t offset,
                                              uint64_t bytes_per_row) {
    if (!buf || !buf->dev) return nullptr;
    ZaDeviceState* dev = buf->dev;

    ZaTextureState* tex = za_texture_create(
        dev, tex_type, pixel_format, w, h, 1u, 1u, 1u, 1u,
        0x3u /* Read | Write */, buf->resource_options, buf->heap, buf->heap_offset);
    if (!tex) return nullptr;

    tex->backing_buffer = buf;
    tex->buffer_offset = offset;
    tex->buffer_bytes_per_row = bytes_per_row;

    // If buffer already contains CPU-written pixels, sync initial contents to the GPU image
    // (never write back to buf->contents, which may be a read-only NoCopy mapping).
    if (buf->contents && bytes_per_row > 0 && h > 0) {
        uint32_t bc_blk = 0;
        const bool is_bc = is_bc_vk_format(tex->vk_format, &bc_blk);
        uint32_t bpp = za_vk_format_bytes_per_pixel(tex->vk_format);
        if (bpp == 0) bpp = 4u;
        const uint32_t eff_w = w ? w : 1u;
        const uint32_t rows = is_bc ? ((h + 3u) / 4u) : h;
        const uint64_t min_row_bytes = tex->is_yuv422
                                           ? (static_cast<uint64_t>(eff_w) * 2u)
                                           : (is_bc ? (static_cast<uint64_t>((eff_w + 3u) / 4u) * bc_blk)
                                                    : (static_cast<uint64_t>(eff_w) * bpp));
        const uint64_t needed = (rows > 0)
                                    ? (offset + bytes_per_row * (rows - 1u) + min_row_bytes)
                                    : offset;
        if (needed <= buf->length) {
            za_texture_replace_region(tex, 0, 0, 0, eff_w, h, 1u, 0, 0,
                                      static_cast<const uint8_t*>(buf->contents) + offset,
                                      bytes_per_row, bytes_per_row * rows);
        }
    }
    return tex;
}

void za_texture_destroy(ZaTextureState* tex) {
    if (!tex) return;
    ZaDeviceState* dev = tex->dev;

    if (dev) {
        dev->current_allocated_bytes.fetch_sub(tex->allocated_size, std::memory_order_relaxed);
    }

    if (tex->cache_entry) {
        if (dev) {
            za_surface_cache_release_entry(dev, static_cast<ZaSurfaceCacheEntry*>(tex->cache_entry));
        }
        tex->cache_entry = nullptr;
        tex->vk_image = VK_NULL_HANDLE;
        tex->vk_image_view = VK_NULL_HANDLE;
        tex->bindless_sampled_slot = 0;
        tex->bindless_storage_slot = 0;
    } else if (tex->owns_vk_image) {
        if (dev) {
            if (tex->bindless_sampled_slot != 0) {
                za_vk_free_bindless_sampled(dev, tex->bindless_sampled_slot);
                tex->bindless_sampled_slot = 0;
            }
            if (tex->bindless_storage_slot != 0) {
                za_vk_free_bindless_storage(dev, tex->bindless_storage_slot);
                tex->bindless_storage_slot = 0;
            }
            za_vk_destroy_image(dev, tex);
        }
        tex->owns_vk_image = false;
    } else if (tex->parent_texture != nullptr) {
        if (dev) {
            if (tex->bindless_sampled_slot != 0) {
                za_vk_free_bindless_sampled(dev, tex->bindless_sampled_slot);
                tex->bindless_sampled_slot = 0;
            }
            if (tex->bindless_storage_slot != 0) {
                za_vk_free_bindless_storage(dev, tex->bindless_storage_slot);
                tex->bindless_storage_slot = 0;
            }
            if (tex->vk_image_view != VK_NULL_HANDLE && dev->vk_engine.vk.vkDestroyImageView) {
                dev->vk_engine.vk.vkDestroyImageView(dev->vk_engine.device, tex->vk_image_view, nullptr);
            }
            if (tex->vk_storage_view != VK_NULL_HANDLE && dev->vk_engine.vk.vkDestroyImageView) {
                dev->vk_engine.vk.vkDestroyImageView(dev->vk_engine.device, tex->vk_storage_view, nullptr);
            }
        }
        tex->vk_image_view = VK_NULL_HANDLE;
        tex->vk_storage_view = VK_NULL_HANDLE;
    }

    if (tex->alloc.memory == VK_NULL_HANDLE && tex->alloc.mapped_ptr != nullptr) {
        za_free_aligned(tex->alloc.mapped_ptr);
        tex->alloc.mapped_ptr = nullptr;
    }

#ifdef __APPLE__
    if (tex->iosurface) {
        CFRelease(tex->iosurface);
        tex->iosurface = nullptr;
    }
#endif

    if (dev && dev->tex_slab.owns(tex)) {
        dev->tex_slab.free_ptr(tex);
    } else {
        za_delete(tex);
    }
}

void za_texture_replace_region(ZaTextureState* tex,
                               uint32_t x,
                               uint32_t y,
                               uint32_t z,
                               uint32_t w,
                               uint32_t h,
                               uint32_t d,
                               uint32_t level,
                               uint32_t slice,
                               const void* bytes,
                               uint64_t bytes_per_row,
                               uint64_t bytes_per_image) {
    if (!tex || !tex->dev || !bytes || w == 0 || h == 0 || d == 0) return;
    ZaDeviceState* dev = tex->dev;

    uint32_t bc_block_bytes = 0;
    const bool is_bc = is_bc_vk_format(tex->vk_format, &bc_block_bytes);
    uint32_t bpp = za_vk_format_bytes_per_pixel(tex->vk_format);
    if (bpp == 0) bpp = 4u;

    const uint32_t copy_rows = is_bc ? ((h + 3u) / 4u) : h;
    const uint64_t src_row_bytes = tex->is_yuv422
                                       ? (static_cast<uint64_t>(w) * 2u)
                                       : (is_bc ? (static_cast<uint64_t>((w + 3u) / 4u) * bc_block_bytes)
                                                : (static_cast<uint64_t>(w) * bpp));
    const uint64_t eff_src_bpr = bytes_per_row ? bytes_per_row : src_row_bytes;
    const uint64_t eff_src_bpi = bytes_per_image ? bytes_per_image : (eff_src_bpr * copy_rows);
    const uint8_t* src_u8 = static_cast<const uint8_t*>(bytes);

    // 1. Update backing buffer CPU pointer if buffer-backed (skip self-copy / read-only NoCopy alias).
    if (tex->backing_buffer && tex->backing_buffer->contents && !tex->is_yuv422) {
        const uint64_t dst_bpr = tex->buffer_bytes_per_row ? tex->buffer_bytes_per_row : eff_src_bpr;
        const uint64_t dst_y = is_bc ? (y / 4u) : y;
        const uint64_t dst_x_bytes = is_bc ? (static_cast<uint64_t>(x / 4u) * bc_block_bytes)
                                           : (static_cast<uint64_t>(x) * bpp);
        uint8_t* buf_u8 = static_cast<uint8_t*>(tex->backing_buffer->contents);
        uint8_t* dst_base = buf_u8 + tex->buffer_offset + dst_y * dst_bpr + dst_x_bytes;
        const uint64_t dst_rel = static_cast<uint64_t>(dst_base - buf_u8);
        const uint64_t need_end = (copy_rows > 0)
                                      ? (dst_rel + dst_bpr * (copy_rows - 1u) + src_row_bytes)
                                      : dst_rel;
        if (dst_base != src_u8 && !tex->backing_buffer->no_copy && need_end <= tex->backing_buffer->length) {
            copy_strided_3d(dst_base, dst_bpr, dst_bpr * tex->height,
                            src_u8, eff_src_bpr, eff_src_bpi,
                            src_row_bytes, copy_rows, d);
        }
    }

    // 2. Update IOSurface CPU backing if IOSurface-backed.
#ifdef __APPLE__
    if (tex->iosurface) {
        if (IOSurfaceLock(tex->iosurface, 0, nullptr) == kIOReturnSuccess) {
            uint8_t* surf_base = static_cast<uint8_t*>(IOSurfaceGetBaseAddressOfPlane(tex->iosurface, tex->iosurface_plane));
            if (!surf_base) {
                surf_base = static_cast<uint8_t*>(IOSurfaceGetBaseAddress(tex->iosurface));
            }
            size_t surf_bpr = IOSurfaceGetBytesPerRowOfPlane(tex->iosurface, tex->iosurface_plane);
            if (surf_bpr == 0) surf_bpr = IOSurfaceGetBytesPerRow(tex->iosurface);
            if (surf_base && surf_bpr > 0) {
                const uint64_t px_byte = tex->is_yuv422 ? 2u : bpp;
                const uint64_t dst_y = is_bc ? (y / 4u) : y;
                uint8_t* dst = surf_base + dst_y * surf_bpr + static_cast<uint64_t>(x) * px_byte;
                copy_strided_3d(dst, surf_bpr, surf_bpr * tex->height,
                                src_u8, eff_src_bpr, eff_src_bpi,
                                src_row_bytes, copy_rows, 1u);
            }
            IOSurfaceUnlock(tex->iosurface, 0, nullptr);
        }
    }
#endif

    // 3. Upload into Vulkan image if active; otherwise update headless CPU shadow buffer.
    if (tex->vk_image != VK_NULL_HANDLE &&
        dev->vk_engine.vulkan_ready &&
        !dev->vk_engine.headless_fallback &&
        dev->vk_engine.vk.vkCmdCopyBufferToImage) {
        const uint64_t dst_row_bytes = tex->is_yuv422
                                           ? (static_cast<uint64_t>(w) * 4u)
                                           : src_row_bytes;
        const uint64_t stg_size = dst_row_bytes * copy_rows * d;
        ZaBufferState stg{};
        if (za_vk_create_buffer(dev,
                                stg_size > 0 ? stg_size : 64u,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                true,
                                &stg)) {
            if (stg.contents) {
                uint8_t* stg_u8 = static_cast<uint8_t*>(stg.contents);
                if (tex->is_yuv422) {
                    const bool is_bgrg422 = (tex->pixel_format == 241u);
                    for (uint32_t sz = 0; sz < d; ++sz) {
                        expand_yuv422_to_rgba8(stg_u8 + sz * dst_row_bytes * h,
                                               dst_row_bytes,
                                               src_u8 + sz * eff_src_bpi,
                                               eff_src_bpr,
                                               w, h, is_bgrg422);
                    }
                } else {
                    copy_strided_3d(stg_u8, dst_row_bytes, dst_row_bytes * copy_rows,
                                    src_u8, eff_src_bpr, eff_src_bpi,
                                    src_row_bytes, copy_rows, d);
                }
            }

            VkCommandBuffer cmd = za_vk_acquire_cmd_buffer(dev);
            if (cmd != VK_NULL_HANDLE &&
                dev->vk_engine.vk.vkBeginCommandBuffer &&
                dev->vk_engine.vk.vkEndCommandBuffer) {
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                dev->vk_engine.vk.vkBeginCommandBuffer(cmd, &bi);

                const VkFlags aspect = aspect_mask_for_vk_format(tex->vk_format);
                const uint32_t eff_mip = tex->parent_rel_level + level;
                const uint32_t eff_slice = tex->parent_rel_slice + slice;

                transition_image_sync(dev, cmd, tex->vk_image, aspect,
                                      eff_mip, 1u, eff_slice, 1u,
                                      tex->current_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

                VkBufferImageCopy region{};
                region.bufferOffset = 0;
                region.bufferRowLength = 0;
                region.bufferImageHeight = 0;
                region.imageSubresource.aspectMask = aspect;
                region.imageSubresource.mipLevel = eff_mip;
                region.imageSubresource.baseArrayLayer = eff_slice;
                region.imageSubresource.layerCount = 1u;
                region.imageOffset = VkOffset3D{static_cast<int32_t>(x), static_cast<int32_t>(y), static_cast<int32_t>(z)};
                region.imageExtent = VkExtent3D{w, h, d};

                dev->vk_engine.vk.vkCmdCopyBufferToImage(
                    cmd, stg.vk_buffer, tex->vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);

                transition_image_sync(dev, cmd, tex->vk_image, aspect,
                                      eff_mip, 1u, eff_slice, 1u,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                tex->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                dev->vk_engine.vk.vkEndCommandBuffer(cmd);
                uint64_t tv = za_vk_submit_cmd_buffer(dev, cmd, nullptr, nullptr, 0, nullptr, nullptr, 0);
                if (tv > 0) za_vk_wait_timeline(dev, tv, 2000000000ULL);
                za_vk_recycle_cmd_buffer(dev, cmd);
            }
            za_vk_destroy_buffer(dev, &stg);
        }
    } else if (tex->alloc.memory == VK_NULL_HANDLE && tex->alloc.mapped_ptr != nullptr) {
        uint8_t* shadow = static_cast<uint8_t*>(tex->alloc.mapped_ptr);
        const uint32_t mw = (tex->width >> level) ? (tex->width >> level) : 1u;
        const uint32_t mh = (tex->height >> level) ? (tex->height >> level) : 1u;
        if (tex->is_yuv422) {
            const uint64_t dst_bpr = static_cast<uint64_t>(mw) * 4u;
            const bool is_bgrg422 = (tex->pixel_format == 241u);
            for (uint32_t sz = 0; sz < d; ++sz) {
                uint8_t* dst_slice = shadow + (z + sz) * dst_bpr * mh + y * dst_bpr + x * 4u;
                expand_yuv422_to_rgba8(dst_slice, dst_bpr,
                                       src_u8 + sz * eff_src_bpi, eff_src_bpr,
                                       w, h, is_bgrg422);
            }
        } else {
            const uint32_t shadow_rows = is_bc ? ((mh + 3u) / 4u) : mh;
            const uint64_t dst_bpr = is_bc ? (static_cast<uint64_t>((mw + 3u) / 4u) * bc_block_bytes)
                                           : (static_cast<uint64_t>(mw) * bpp);
            const uint64_t dst_y = is_bc ? (y / 4u) : y;
            const uint64_t dst_x_bytes = is_bc ? (static_cast<uint64_t>(x / 4u) * bc_block_bytes)
                                               : (static_cast<uint64_t>(x) * bpp);
            const uint64_t slice_bytes = dst_bpr * shadow_rows;
            uint8_t* dst = shadow + (slice * tex->depth + z) * slice_bytes + dst_y * dst_bpr + dst_x_bytes;
            if (static_cast<uint64_t>(dst - shadow) + slice_bytes <= tex->allocated_size) {
                copy_strided_3d(dst, dst_bpr, slice_bytes,
                                src_u8, eff_src_bpr, eff_src_bpi,
                                src_row_bytes, copy_rows, d);
            }
        }
    }

    if (tex->iosurface_id != 0) {
        za_vk_mark_surface_dirty(dev, tex->iosurface_id, tex->iosurface_plane | ZA_NVRM_SS_PLANE_GPU_MARK);
    }
}

void za_texture_get_bytes(ZaTextureState* tex,
                          void* out_bytes,
                          uint64_t bytes_per_row,
                          uint64_t bytes_per_image,
                          uint32_t x,
                          uint32_t y,
                          uint32_t z,
                          uint32_t w,
                          uint32_t h,
                          uint32_t d,
                          uint32_t level,
                          uint32_t slice) {
    if (!tex || !tex->dev || !out_bytes || w == 0 || h == 0 || d == 0) return;
    ZaDeviceState* dev = tex->dev;

    uint32_t bc_block_bytes = 0;
    const bool is_bc = is_bc_vk_format(tex->vk_format, &bc_block_bytes);
    uint32_t bpp = za_vk_format_bytes_per_pixel(tex->vk_format);
    if (bpp == 0) bpp = 4u;

    const uint32_t copy_rows = is_bc ? ((h + 3u) / 4u) : h;
    const uint64_t dst_row_bytes = tex->is_yuv422
                                       ? (static_cast<uint64_t>(w) * 2u)
                                       : (is_bc ? (static_cast<uint64_t>((w + 3u) / 4u) * bc_block_bytes)
                                                : (static_cast<uint64_t>(w) * bpp));
    const uint64_t eff_dst_bpr = bytes_per_row ? bytes_per_row : dst_row_bytes;
    const uint64_t eff_dst_bpi = bytes_per_image ? bytes_per_image : (eff_dst_bpr * copy_rows);
    uint8_t* dst_u8 = static_cast<uint8_t*>(out_bytes);

    if (tex->vk_image != VK_NULL_HANDLE &&
        dev->vk_engine.vulkan_ready &&
        !dev->vk_engine.headless_fallback &&
        dev->vk_engine.vk.vkCmdCopyImageToBuffer) {
        const uint64_t src_row_bytes = tex->is_yuv422
                                           ? (static_cast<uint64_t>(w) * 4u)
                                           : dst_row_bytes;
        const uint64_t stg_size = src_row_bytes * copy_rows * d;
        ZaBufferState stg{};
        if (za_vk_create_buffer(dev,
                                stg_size > 0 ? stg_size : 64u,
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                true,
                                &stg)) {
            VkCommandBuffer cmd = za_vk_acquire_cmd_buffer(dev);
            if (cmd != VK_NULL_HANDLE &&
                dev->vk_engine.vk.vkBeginCommandBuffer &&
                dev->vk_engine.vk.vkEndCommandBuffer) {
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                dev->vk_engine.vk.vkBeginCommandBuffer(cmd, &bi);

                const VkFlags aspect = aspect_mask_for_vk_format(tex->vk_format);
                const uint32_t eff_mip = tex->parent_rel_level + level;
                const uint32_t eff_slice = tex->parent_rel_slice + slice;
                const VkImageLayout orig_layout = tex->current_layout == VK_IMAGE_LAYOUT_UNDEFINED
                                                      ? VK_IMAGE_LAYOUT_GENERAL
                                                      : tex->current_layout;

                transition_image_sync(dev, cmd, tex->vk_image, aspect,
                                      eff_mip, 1u, eff_slice, 1u,
                                      tex->current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

                VkBufferImageCopy region{};
                region.bufferOffset = 0;
                region.bufferRowLength = 0;
                region.bufferImageHeight = 0;
                region.imageSubresource.aspectMask = aspect;
                region.imageSubresource.mipLevel = eff_mip;
                region.imageSubresource.baseArrayLayer = eff_slice;
                region.imageSubresource.layerCount = 1u;
                region.imageOffset = VkOffset3D{static_cast<int32_t>(x), static_cast<int32_t>(y), static_cast<int32_t>(z)};
                region.imageExtent = VkExtent3D{w, h, d};

                dev->vk_engine.vk.vkCmdCopyImageToBuffer(
                    cmd, tex->vk_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg.vk_buffer, 1u, &region);

                transition_image_sync(dev, cmd, tex->vk_image, aspect,
                                      eff_mip, 1u, eff_slice, 1u,
                                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, orig_layout);
                tex->current_layout = orig_layout;

                dev->vk_engine.vk.vkEndCommandBuffer(cmd);
                uint64_t tv = za_vk_submit_cmd_buffer(dev, cmd, nullptr, nullptr, 0, nullptr, nullptr, 0);
                if (tv > 0) za_vk_wait_timeline(dev, tv, 2000000000ULL);
                za_vk_recycle_cmd_buffer(dev, cmd);
            }

            if (stg.contents) {
                const uint8_t* stg_u8 = static_cast<const uint8_t*>(stg.contents);
                if (tex->is_yuv422) {
                    const bool is_bgrg422 = (tex->pixel_format == 241u);
                    for (uint32_t sz = 0; sz < d; ++sz) {
                        pack_rgba8_to_yuv422(dst_u8 + sz * eff_dst_bpi,
                                             eff_dst_bpr,
                                             stg_u8 + sz * src_row_bytes * h,
                                             src_row_bytes,
                                             w, h, is_bgrg422);
                    }
                } else {
                    copy_strided_3d(dst_u8, eff_dst_bpr, eff_dst_bpi,
                                    stg_u8, src_row_bytes, src_row_bytes * copy_rows,
                                    dst_row_bytes, copy_rows, d);
                }
            }
            za_vk_destroy_buffer(dev, &stg);
            return;
        }
    }

#ifdef __APPLE__
    if (tex->iosurface) {
        if (IOSurfaceLock(tex->iosurface, kIOSurfaceLockReadOnly, nullptr) == kIOReturnSuccess) {
            const uint8_t* surf_base = static_cast<const uint8_t*>(
                IOSurfaceGetBaseAddressOfPlane(tex->iosurface, tex->iosurface_plane));
            if (!surf_base) {
                surf_base = static_cast<const uint8_t*>(IOSurfaceGetBaseAddress(tex->iosurface));
            }
            size_t surf_bpr = IOSurfaceGetBytesPerRowOfPlane(tex->iosurface, tex->iosurface_plane);
            if (surf_bpr == 0) surf_bpr = IOSurfaceGetBytesPerRow(tex->iosurface);
            if (surf_base && surf_bpr > 0) {
                const uint64_t px_byte = tex->is_yuv422 ? 2u : bpp;
                const uint64_t src_y = is_bc ? (y / 4u) : y;
                const uint8_t* src = surf_base + src_y * surf_bpr + static_cast<uint64_t>(x) * px_byte;
                copy_strided_3d(dst_u8, eff_dst_bpr, eff_dst_bpi,
                                src, surf_bpr, surf_bpr * tex->height,
                                dst_row_bytes, copy_rows, 1u);
            }
            IOSurfaceUnlock(tex->iosurface, kIOSurfaceLockReadOnly, nullptr);
            return;
        }
    }
#endif

    if (tex->backing_buffer && tex->backing_buffer->contents && !tex->is_yuv422) {
        const uint64_t src_bpr = tex->buffer_bytes_per_row ? tex->buffer_bytes_per_row : eff_dst_bpr;
        const uint8_t* src = static_cast<const uint8_t*>(tex->backing_buffer->contents) +
                             tex->buffer_offset + y * src_bpr + static_cast<uint64_t>(x) * bpp;
        copy_strided_3d(dst_u8, eff_dst_bpr, eff_dst_bpi,
                        src, src_bpr, src_bpr * tex->height,
                        dst_row_bytes, copy_rows, d);
        return;
    }

    if (tex->alloc.memory == VK_NULL_HANDLE && tex->alloc.mapped_ptr != nullptr) {
        const uint8_t* shadow = static_cast<const uint8_t*>(tex->alloc.mapped_ptr);
        const uint32_t mw = (tex->width >> level) ? (tex->width >> level) : 1u;
        const uint32_t mh = (tex->height >> level) ? (tex->height >> level) : 1u;
        if (tex->is_yuv422) {
            const uint64_t src_bpr = static_cast<uint64_t>(mw) * 4u;
            const bool is_bgrg422 = (tex->pixel_format == 241u);
            for (uint32_t sz = 0; sz < d; ++sz) {
                const uint8_t* src_slice = shadow + (z + sz) * src_bpr * mh + y * src_bpr + x * 4u;
                pack_rgba8_to_yuv422(dst_u8 + sz * eff_dst_bpi, eff_dst_bpr,
                                     src_slice, src_bpr, w, h, is_bgrg422);
            }
        } else {
            const uint32_t shadow_rows = is_bc ? ((mh + 3u) / 4u) : mh;
            const uint64_t src_bpr = is_bc ? (static_cast<uint64_t>((mw + 3u) / 4u) * bc_block_bytes)
                                           : (static_cast<uint64_t>(mw) * bpp);
            const uint64_t src_y = is_bc ? (y / 4u) : y;
            const uint64_t src_x_bytes = is_bc ? (static_cast<uint64_t>(x / 4u) * bc_block_bytes)
                                               : (static_cast<uint64_t>(x) * bpp);
            const uint64_t slice_bytes = src_bpr * shadow_rows;
            const uint8_t* src = shadow + (slice * tex->depth + z) * slice_bytes + src_y * src_bpr + src_x_bytes;
            if (static_cast<uint64_t>(src - shadow) + slice_bytes <= tex->allocated_size) {
                copy_strided_3d(dst_u8, eff_dst_bpr, eff_dst_bpi,
                                src, src_bpr, slice_bytes,
                                dst_row_bytes, copy_rows, d);
            }
        }
    }
}

// ============================================================================
// Heaps, Samplers, & Depth-Stencil States
// ============================================================================

ZaHeapState* za_heap_create(ZaDeviceState* dev, uint64_t size, uint32_t type, uint32_t options) {
    if (!dev) return nullptr;
    ZaHeapState* heap = za_new<ZaHeapState>();
    if (!heap) return nullptr;

    const uint64_t aligned_size = za_align_up(size ? size : 65536u, 65536u);
    heap->dev = dev;
    heap->alloc = {};
    heap->size = aligned_size;
    heap->used_size = 0;
    heap->type = type;
    heap->cpu_cache_mode = decode_cpu_cache_mode(options);
    heap->storage_mode = decode_storage_mode(options);
    heap->hazard_mode = decode_hazard_mode(options);
    heap->resource_options = options;
    heap->purgeable_state = 2u;
    heap->lock.init();

    if (dev->vk_engine.vulkan_ready && !dev->vk_engine.headless_fallback) {
        VkMemoryRequirements reqs{};
        reqs.size = aligned_size;
        reqs.alignment = 65536u;
        reqs.memoryTypeBits = 0xFFFFFFFFu;
        const bool is_private = (heap->storage_mode == 2u);
        const uint32_t props = is_private
                                   ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                                   : (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        za_vk_alloc_memory(dev, &reqs, props, true, !is_private, &heap->alloc);
    }

    dev->current_allocated_bytes.fetch_add(aligned_size, std::memory_order_relaxed);
    return heap;
}

void za_heap_destroy(ZaHeapState* heap) {
    if (!heap) return;
    ZaDeviceState* dev = heap->dev;
    if (dev) {
        dev->current_allocated_bytes.fetch_sub(heap->size, std::memory_order_relaxed);
        if (heap->alloc.memory != VK_NULL_HANDLE) {
            za_vk_free_memory(dev, &heap->alloc);
        }
    }
    za_delete(heap);
}

ZaSamplerState* za_sampler_create(ZaDeviceState* dev, const VkSamplerCreateInfo* ci) {
    if (!dev) return nullptr;
    ZaSamplerState* samp = za_new<ZaSamplerState>();
    if (!samp) return nullptr;

    samp->dev = dev;
    samp->vk_sampler = VK_NULL_HANDLE;
    samp->bindless_slot = 0;
    samp->gpu_resource_id = 0;

    if (ci && dev->vk_engine.vulkan_ready && !dev->vk_engine.headless_fallback &&
        dev->vk_engine.vk.vkCreateSampler) {
        if (dev->vk_engine.vk.vkCreateSampler(dev->vk_engine.device, ci, nullptr, &samp->vk_sampler) == VK_SUCCESS &&
            samp->vk_sampler != VK_NULL_HANDLE) {
            samp->bindless_slot = za_vk_alloc_bindless_sampler(dev, samp->vk_sampler);
        }
    }

    samp->gpu_resource_id = samp->bindless_slot;
    return samp;
}

void za_sampler_destroy(ZaSamplerState* samp) {
    if (!samp) return;
    ZaDeviceState* dev = samp->dev;
    if (dev) {
        if (samp->bindless_slot != 0) {
            za_vk_free_bindless_sampler(dev, samp->bindless_slot);
            samp->bindless_slot = 0;
        }
        if (samp->vk_sampler != VK_NULL_HANDLE && dev->vk_engine.vk.vkDestroySampler) {
            dev->vk_engine.vk.vkDestroySampler(dev->vk_engine.device, samp->vk_sampler, nullptr);
            samp->vk_sampler = VK_NULL_HANDLE;
        }
    }
    za_delete(samp);
}

ZaDepthStencilState* za_dss_create(ZaDeviceState* dev, const ZaDepthStencilState* tmpl) {
    if (!dev) return nullptr;
    ZaDepthStencilState* dss = za_new<ZaDepthStencilState>();
    if (!dss) return nullptr;
    if (tmpl) {
        *dss = *tmpl;
    } else {
        *dss = {};
    }
    dss->dev = dev;
    return dss;
}

void za_dss_destroy(ZaDepthStencilState* dss) {
    if (!dss) return;
    za_delete(dss);
}

} // namespace zenada
