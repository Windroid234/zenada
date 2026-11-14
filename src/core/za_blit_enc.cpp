#include "za_driver_state.hpp"

#ifdef __APPLE__
#include <IOSurface/IOSurface.h>
#endif

namespace zenada {

namespace {

inline VkFlags aspect_mask_for_format(VkFormat fmt) noexcept {
    switch (fmt) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D32_SFLOAT:
            return 0x00000002u; // VK_IMAGE_ASPECT_DEPTH_BIT
        case VK_FORMAT_S8_UINT:
            return 0x00000004u; // VK_IMAGE_ASPECT_STENCIL_BIT
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return 0x00000002u | 0x00000004u;
        default:
            return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

inline bool is_bc_format(VkFormat fmt, uint32_t* out_block_bytes) noexcept {
    switch (fmt) {
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
        case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        case VK_FORMAT_BC4_UNORM_BLOCK:
        case VK_FORMAT_BC4_SNORM_BLOCK:
            *out_block_bytes = 8u;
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
            *out_block_bytes = 16u;
            return true;
        default:
            *out_block_bytes = 0;
            return false;
    }
}

inline void compute_buffer_image_pitch(
    VkFormat fmt,
    uint32_t row_pitch,
    uint32_t img_pitch,
    uint32_t* out_row_length,
    uint32_t* out_img_height) noexcept
{
    uint32_t block_bytes = 0;
    if (is_bc_format(fmt, &block_bytes)) {
        *out_row_length = (row_pitch > 0 && block_bytes > 0) ? ((row_pitch / block_bytes) * 4u) : 0u;
        *out_img_height = (img_pitch > 0 && row_pitch > 0) ? ((img_pitch / row_pitch) * 4u) : 0u;
    } else {
        uint32_t bpp = za_vk_format_bytes_per_pixel(fmt);
        if (bpp == 0) bpp = 4u;
        *out_row_length = (row_pitch > 0) ? (row_pitch / bpp) : 0u;
        *out_img_height = (img_pitch > 0 && row_pitch > 0) ? (img_pitch / row_pitch) : 0u;
    }
}

inline void record_written_texture_if_iosurface(ZaCommandBufferState* cb, ZaTextureState* tex) noexcept {
    if (!cb || !tex) return;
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

inline void record_written_buffer_if_iosurface(ZaCommandBufferState* cb, ZaBufferState* buf) noexcept {
    if (!cb || !buf) return;
#ifdef __APPLE__
    if (buf->iosurface != nullptr) {
        uint32_t surf_id = IOSurfaceGetID(buf->iosurface);
        if (surf_id != 0) {
            za_cmd_buffer_record_written_surface(cb, surf_id, 0);
        }
    }
#else
    (void)cb;
    (void)buf;
#endif
}

} // namespace

ZaBlitEncoderState* za_blit_enc_begin(ZaCommandBufferState* cb) {
    if (!cb) return nullptr;
    za_cmd_buffer_ensure_recording(cb);
    ZaBlitEncoderState* enc = &cb->blit_enc;
    enc->dev = cb->dev;
    enc->cb = cb;
    enc->ended = false;
    cb->has_active_encoder = true;
    return enc;
}

void za_blit_enc_end(ZaBlitEncoderState* enc) {
    if (!enc || enc->ended) return;
    enc->ended = true;
    if (enc->cb) {
        enc->cb->has_active_encoder = false;
    }
}

void za_blit_copy_buffer(
    ZaBlitEncoderState* enc,
    ZaBufferState* src,
    uint64_t src_off,
    ZaBufferState* dst,
    uint64_t dst_off,
    uint64_t size)
{
    if (!enc || enc->ended || !src || !dst || size == 0 || !enc->cb || !enc->dev) return;

    za_hazard_track_buffer(enc->cb, src, false);
    za_hazard_track_buffer(enc->cb, dst, true);
    za_hazard_flush_barriers(enc->cb);
    record_written_buffer_if_iosurface(enc->cb, dst);

    if (enc->cb->vk_cmd != VK_NULL_HANDLE && enc->cb->vk_recording &&
        !enc->dev->vk_engine.headless_fallback && enc->dev->vk_engine.vk.vkCmdCopyBuffer &&
        src->vk_buffer != VK_NULL_HANDLE && dst->vk_buffer != VK_NULL_HANDLE) {
        VkBufferCopy region = {};
        region.srcOffset = src_off;
        region.dstOffset = dst_off;
        region.size = size;
        enc->dev->vk_engine.vk.vkCmdCopyBuffer(
            enc->cb->vk_cmd, src->vk_buffer, dst->vk_buffer, 1, &region);
    }
}

void za_blit_fill_buffer(
    ZaBlitEncoderState* enc,
    ZaBufferState* dst,
    uint64_t offset,
    uint64_t size,
    uint8_t value)
{
    if (!enc || enc->ended || !dst || size == 0 || !enc->cb || !enc->dev) return;

    za_hazard_track_buffer(enc->cb, dst, true);
    za_hazard_flush_barriers(enc->cb);
    record_written_buffer_if_iosurface(enc->cb, dst);

    const uint32_t fill32 = static_cast<uint32_t>(value) * 0x01010101u;
    const bool vk_active = (enc->cb->vk_cmd != VK_NULL_HANDLE && enc->cb->vk_recording &&
                            !enc->dev->vk_engine.headless_fallback &&
                            enc->dev->vk_engine.vk.vkCmdFillBuffer &&
                            dst->vk_buffer != VK_NULL_HANDLE);

    if (vk_active && (offset & 3ULL) == 0 && (size & 3ULL) == 0) {
        enc->dev->vk_engine.vk.vkCmdFillBuffer(enc->cb->vk_cmd, dst->vk_buffer, offset, size, fill32);
        return;
    }

    if (vk_active && size >= 4) {
        uint64_t aligned_start = (offset + 3ULL) & ~3ULL;
        uint64_t aligned_end = (offset + size) & ~3ULL;
        if (aligned_end > aligned_start) {
            enc->dev->vk_engine.vk.vkCmdFillBuffer(
                enc->cb->vk_cmd, dst->vk_buffer, aligned_start, aligned_end - aligned_start, fill32);
        }
        if (dst->contents != nullptr && offset + size <= dst->length) {
            uint8_t* base = static_cast<uint8_t*>(dst->contents);
            if (aligned_start > offset) {
                memset(base + offset, value, static_cast<size_t>(aligned_start - offset));
            }
            if (offset + size > aligned_end) {
                memset(base + aligned_end, value, static_cast<size_t>((offset + size) - aligned_end));
            }
        }
        return;
    }

    if (dst->contents != nullptr && offset + size <= dst->length) {
        memset(static_cast<uint8_t*>(dst->contents) + offset, value, static_cast<size_t>(size));
    }
}

void za_blit_copy_buffer_to_texture(
    ZaBlitEncoderState* enc,
    ZaBufferState* src,
    uint64_t src_off,
    uint32_t row_pitch,
    uint32_t img_pitch,
    uint32_t w,
    uint32_t h,
    uint32_t d,
    ZaTextureState* dst,
    uint32_t slice,
    uint32_t level,
    uint32_t ox,
    uint32_t oy,
    uint32_t oz)
{
    if (!enc || enc->ended || !src || !dst || w == 0 || h == 0 || d == 0 || !enc->cb || !enc->dev) return;

    za_hazard_track_buffer(enc->cb, src, false);
    za_hazard_track_texture(enc->cb, dst, true, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    za_hazard_flush_barriers(enc->cb);
    record_written_texture_if_iosurface(enc->cb, dst);

    if (enc->cb->vk_cmd != VK_NULL_HANDLE && enc->cb->vk_recording &&
        !enc->dev->vk_engine.headless_fallback && enc->dev->vk_engine.vk.vkCmdCopyBufferToImage &&
        src->vk_buffer != VK_NULL_HANDLE && dst->vk_image != VK_NULL_HANDLE) {
        uint32_t row_len = 0;
        uint32_t img_h = 0;
        compute_buffer_image_pitch(dst->vk_format, row_pitch, img_pitch, &row_len, &img_h);

        VkBufferImageCopy region = {};
        region.bufferOffset = src_off;
        region.bufferRowLength = row_len;
        region.bufferImageHeight = img_h;
        region.imageSubresource.aspectMask = aspect_mask_for_format(dst->vk_format);
        region.imageSubresource.mipLevel = level;
        region.imageSubresource.baseArrayLayer = slice;
        region.imageSubresource.layerCount = 1u;
        region.imageOffset = {static_cast<int32_t>(ox), static_cast<int32_t>(oy), static_cast<int32_t>(oz)};
        region.imageExtent = {w, h, d};

        enc->dev->vk_engine.vk.vkCmdCopyBufferToImage(
            enc->cb->vk_cmd,
            src->vk_buffer,
            dst->vk_image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &region);
    }
}

void za_blit_copy_texture_to_buffer(
    ZaBlitEncoderState* enc,
    ZaTextureState* src,
    uint32_t slice,
    uint32_t level,
    uint32_t ox,
    uint32_t oy,
    uint32_t oz,
    uint32_t w,
    uint32_t h,
    uint32_t d,
    ZaBufferState* dst,
    uint64_t dst_off,
    uint32_t row_pitch,
    uint32_t img_pitch)
{
    if (!enc || enc->ended || !src || !dst || w == 0 || h == 0 || d == 0 || !enc->cb || !enc->dev) return;

    za_hazard_track_texture(enc->cb, src, false, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    za_hazard_track_buffer(enc->cb, dst, true);
    za_hazard_flush_barriers(enc->cb);
    record_written_buffer_if_iosurface(enc->cb, dst);

    if (enc->cb->vk_cmd != VK_NULL_HANDLE && enc->cb->vk_recording &&
        !enc->dev->vk_engine.headless_fallback && enc->dev->vk_engine.vk.vkCmdCopyImageToBuffer &&
        src->vk_image != VK_NULL_HANDLE && dst->vk_buffer != VK_NULL_HANDLE) {
        uint32_t row_len = 0;
        uint32_t img_h = 0;
        compute_buffer_image_pitch(src->vk_format, row_pitch, img_pitch, &row_len, &img_h);

        VkBufferImageCopy region = {};
        region.bufferOffset = dst_off;
        region.bufferRowLength = row_len;
        region.bufferImageHeight = img_h;
        region.imageSubresource.aspectMask = aspect_mask_for_format(src->vk_format);
        region.imageSubresource.mipLevel = level;
        region.imageSubresource.baseArrayLayer = slice;
        region.imageSubresource.layerCount = 1u;
        region.imageOffset = {static_cast<int32_t>(ox), static_cast<int32_t>(oy), static_cast<int32_t>(oz)};
        region.imageExtent = {w, h, d};

        enc->dev->vk_engine.vk.vkCmdCopyImageToBuffer(
            enc->cb->vk_cmd,
            src->vk_image,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            dst->vk_buffer,
            1,
            &region);
    }
}

void za_blit_copy_texture(
    ZaBlitEncoderState* enc,
    ZaTextureState* src,
    uint32_t s_slice,
    uint32_t s_level,
    uint32_t sx,
    uint32_t sy,
    uint32_t sz,
    ZaTextureState* dst,
    uint32_t d_slice,
    uint32_t d_level,
    uint32_t dx,
    uint32_t dy,
    uint32_t dz,
    uint32_t w,
    uint32_t h,
    uint32_t d)
{
    if (!enc || enc->ended || !src || !dst || w == 0 || h == 0 || d == 0 || !enc->cb || !enc->dev) return;

    za_hazard_track_texture(enc->cb, src, false, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    za_hazard_track_texture(enc->cb, dst, true, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    za_hazard_flush_barriers(enc->cb);
    record_written_texture_if_iosurface(enc->cb, dst);

    if (enc->cb->vk_cmd != VK_NULL_HANDLE && enc->cb->vk_recording &&
        !enc->dev->vk_engine.headless_fallback && enc->dev->vk_engine.vk.vkCmdCopyImage &&
        src->vk_image != VK_NULL_HANDLE && dst->vk_image != VK_NULL_HANDLE) {
        VkImageCopy region = {};
        region.srcSubresource.aspectMask = aspect_mask_for_format(src->vk_format);
        region.srcSubresource.mipLevel = s_level;
        region.srcSubresource.baseArrayLayer = s_slice;
        region.srcSubresource.layerCount = 1u;
        region.srcOffset = {static_cast<int32_t>(sx), static_cast<int32_t>(sy), static_cast<int32_t>(sz)};
        region.dstSubresource.aspectMask = aspect_mask_for_format(dst->vk_format);
        region.dstSubresource.mipLevel = d_level;
        region.dstSubresource.baseArrayLayer = d_slice;
        region.dstSubresource.layerCount = 1u;
        region.dstOffset = {static_cast<int32_t>(dx), static_cast<int32_t>(dy), static_cast<int32_t>(dz)};
        region.extent = {w, h, d};

        enc->dev->vk_engine.vk.vkCmdCopyImage(
            enc->cb->vk_cmd,
            src->vk_image,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            dst->vk_image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &region);
    }
}

void za_blit_generate_mipmaps(ZaBlitEncoderState* enc, ZaTextureState* tex) {
    if (!enc || enc->ended || !tex || tex->mip_levels <= 1 || !enc->cb || !enc->dev) return;

    record_written_texture_if_iosurface(enc->cb, tex);

    ZaDeviceState* dev = enc->dev;
    ZaCommandBufferState* cb = enc->cb;
    const ZaVkDispatch& vk = dev->vk_engine.vk;

    if (cb->vk_cmd == VK_NULL_HANDLE || !cb->vk_recording || dev->vk_engine.headless_fallback ||
        tex->vk_image == VK_NULL_HANDLE || !vk.vkCmdPipelineBarrier2 || !vk.vkCmdBlitImage) {
        return;
    }

    const uint32_t layers = tex->array_length > 0 ? tex->array_length : 1u;
    const VkFlags aspect = aspect_mask_for_format(tex->vk_format);
    int32_t mip_w = static_cast<int32_t>(tex->width > 0 ? tex->width : 1u);
    int32_t mip_h = static_cast<int32_t>(tex->height > 0 ? tex->height : 1u);
    int32_t mip_d = static_cast<int32_t>(tex->depth > 0 ? tex->depth : 1u);

    VkImageLayout cur_layout = tex->current_layout != VK_IMAGE_LAYOUT_UNDEFINED
                                   ? tex->current_layout
                                   : VK_IMAGE_LAYOUT_GENERAL;

    for (uint32_t level = 1; level < tex->mip_levels; ++level) {
        VkImageMemoryBarrier2 pre[2] = {};
        pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        pre[0].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        pre[0].srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        pre[0].dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        pre[0].dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        pre[0].oldLayout = (level == 1) ? cur_layout : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        pre[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre[0].image = tex->vk_image;
        pre[0].subresourceRange = {aspect, level - 1u, 1u, 0u, layers};

        pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        pre[1].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        pre[1].srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        pre[1].dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        pre[1].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        pre[1].oldLayout = cur_layout;
        pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        pre[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        pre[1].image = tex->vk_image;
        pre[1].subresourceRange = {aspect, level, 1u, 0u, layers};

        VkDependencyInfo dep = {};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.imageMemoryBarrierCount = 2;
        dep.pImageMemoryBarriers = pre;
        vk.vkCmdPipelineBarrier2(cb->vk_cmd, &dep);

        int32_t next_w = mip_w > 1 ? (mip_w >> 1) : 1;
        int32_t next_h = mip_h > 1 ? (mip_h >> 1) : 1;
        int32_t next_d = mip_d > 1 ? (mip_d >> 1) : 1;

        VkImageBlit blit = {};
        blit.srcSubresource = {aspect, level - 1u, 0u, layers};
        blit.srcOffsets[0] = {0, 0, 0};
        blit.srcOffsets[1] = {mip_w, mip_h, mip_d};
        blit.dstSubresource = {aspect, level, 0u, layers};
        blit.dstOffsets[0] = {0, 0, 0};
        blit.dstOffsets[1] = {next_w, next_h, next_d};

        vk.vkCmdBlitImage(
            cb->vk_cmd,
            tex->vk_image,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            tex->vk_image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            1,
            &blit,
            VK_FILTER_LINEAR);

        mip_w = next_w;
        mip_h = next_h;
        mip_d = next_d;
    }

    tex->current_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
}

void za_blit_synchronize_resource(ZaBlitEncoderState* enc, ZaBufferState* buf, ZaTextureState* tex) {
    if (!enc || enc->ended || !enc->cb) return;
    if (buf) {
        za_hazard_track_buffer(enc->cb, buf, true);
        record_written_buffer_if_iosurface(enc->cb, buf);
    }
    if (tex) {
        VkImageLayout target = tex->current_layout != VK_IMAGE_LAYOUT_UNDEFINED
                                   ? tex->current_layout
                                   : VK_IMAGE_LAYOUT_GENERAL;
        za_hazard_track_texture(enc->cb, tex, true, target);
        record_written_texture_if_iosurface(enc->cb, tex);
    }
    za_hazard_flush_barriers(enc->cb);
}

} // namespace zenada
