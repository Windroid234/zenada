#include "za_driver_state.hpp"

#include <dlfcn.h>

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <mach/mach_init.h>
#endif

namespace zenada {

namespace {

// ============================================================================
// Internal Constants & POD Helpers (Zero-STL, Zero-TLS, Zero-libc++)
// ============================================================================

constexpr uint64_t ZA_SLAB_BLOCK_BYTES = 64ULL * 1024ULL * 1024ULL;      // 64 MiB
constexpr uint64_t ZA_SLAB_MAX_SUBALLOC_BYTES = 32ULL * 1024ULL * 1024ULL; // 32 MiB
constexpr uint32_t ZA_MAX_AUX_ENGINES = 8u;
constexpr uint32_t ZA_MAX_SLAB_FREE_RANGES = 64u;
constexpr uint32_t ZA_BINDLESS_FREE_CAP = 4096u;
constexpr uint32_t ZA_VK_VENDOR_NVIDIA = 0x10DEu;
constexpr uint32_t ZA_VK_DEVICE_AD107M = 0x28E1u;
constexpr uint32_t ZA_VK_PHYSICAL_DEVICE_TYPE_DISCRETE = 2u;

struct VkExtensionPropertiesLocal {
    char extensionName[256];
    uint32_t specVersion;
};

struct ZaSlabFreeRange {
    VkDeviceSize offset;
    VkDeviceSize size;
};

struct ZaSlabTracker {
    uint32_t live_allocs;
    uint32_t free_count;
    ZaSlabFreeRange free_ranges[ZA_MAX_SLAB_FREE_RANGES];
};

struct ZaBindlessFreeStack {
    uint32_t slots[ZA_BINDLESS_FREE_CAP];
    uint32_t count;
};

struct ZaEngineAux {
    ZaVkEngine* owner;
    bool in_use;
    ZaSlabTracker vram_track[ZA_MAX_SLAB_BLOCKS];
    ZaSlabTracker host_track[ZA_MAX_SLAB_BLOCKS];
    ZaBindlessFreeStack sampled_free;
    ZaBindlessFreeStack storage_free;
    ZaBindlessFreeStack sampler_free;
    VkImage dummy_3d_image;
    VkDeviceMemory dummy_2d_mem;
    VkDeviceMemory dummy_3d_mem;
    VkImageView dummy_typed_views[5]; // [0]=2D, [1]=2DArray, [2]=3D, [3]=Cube, [4]=CubeArray
};

static SpinLock g_aux_lock;
static ZaEngineAux g_aux_table[ZA_MAX_AUX_ENGINES];

inline uint64_t u64_max(uint64_t a, uint64_t b) noexcept {
    return a > b ? a : b;
}

inline uint32_t u32_min(uint32_t a, uint32_t b) noexcept {
    return a < b ? a : b;
}

ZaEngineAux* get_or_alloc_aux(ZaVkEngine* eng, bool create) noexcept {
    if (!eng) return nullptr;
    SpinGuard g(g_aux_lock);
    for (uint32_t i = 0; i < ZA_MAX_AUX_ENGINES; ++i) {
        if (g_aux_table[i].in_use && g_aux_table[i].owner == eng) {
            return &g_aux_table[i];
        }
    }
    if (!create) return nullptr;
    for (uint32_t i = 0; i < ZA_MAX_AUX_ENGINES; ++i) {
        if (!g_aux_table[i].in_use) {
            memset(&g_aux_table[i], 0, sizeof(ZaEngineAux));
            g_aux_table[i].owner = eng;
            g_aux_table[i].in_use = true;
            return &g_aux_table[i];
        }
    }
    return nullptr;
}

void release_aux(ZaVkEngine* eng) noexcept {
    if (!eng) return;
    SpinGuard g(g_aux_lock);
    for (uint32_t i = 0; i < ZA_MAX_AUX_ENGINES; ++i) {
        if (g_aux_table[i].in_use && g_aux_table[i].owner == eng) {
            memset(&g_aux_table[i], 0, sizeof(ZaEngineAux));
            return;
        }
    }
}

uint32_t select_memory_type(const ZaVkEngine* eng, uint32_t type_bits, uint32_t req_flags, bool host_map) noexcept {
    const uint32_t count = u32_min(eng->mem_props.memoryTypeCount, VK_MAX_MEMORY_TYPES);
    if (count == 0) return 0;

    if (host_map) {
        req_flags |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    }

    // 1. Exact match with HOST_COHERENT when host_map is requested
    if (host_map) {
        const uint32_t want = req_flags | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < count; ++i) {
            if ((type_bits & (1u << i)) == 0) continue;
            const uint32_t f = eng->mem_props.memoryTypes[i].propertyFlags;
            if ((f & want) == want) return i;
        }
        // Fallback: HOST_VISIBLE | HOST_COHERENT
        const uint32_t hv_hc = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < count; ++i) {
            if ((type_bits & (1u << i)) == 0) continue;
            const uint32_t f = eng->mem_props.memoryTypes[i].propertyFlags;
            if ((f & hv_hc) == hv_hc) return i;
        }
        // Fallback: any HOST_VISIBLE
        for (uint32_t i = 0; i < count; ++i) {
            if ((type_bits & (1u << i)) == 0) continue;
            const uint32_t f = eng->mem_props.memoryTypes[i].propertyFlags;
            if ((f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) return i;
        }
    } else if ((req_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
        // Prefer pure DEVICE_LOCAL (non-host-visible) first for VRAM
        for (uint32_t i = 0; i < count; ++i) {
            if ((type_bits & (1u << i)) == 0) continue;
            const uint32_t f = eng->mem_props.memoryTypes[i].propertyFlags;
            if ((f & req_flags) == req_flags && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
                return i;
            }
        }
    }

    // 2. Any match for req_flags
    for (uint32_t i = 0; i < count; ++i) {
        if ((type_bits & (1u << i)) == 0) continue;
        const uint32_t f = eng->mem_props.memoryTypes[i].propertyFlags;
        if ((f & req_flags) == req_flags) return i;
    }

    // 3. Any valid type bit
    for (uint32_t i = 0; i < count; ++i) {
        if ((type_bits & (1u << i)) != 0) return i;
    }
    return 0;
}

bool is_device_local_type(const ZaVkEngine* eng, uint32_t mem_type, uint32_t prop_flags) noexcept {
    if (eng->vulkan_ready && mem_type < eng->mem_props.memoryTypeCount) {
        return (eng->mem_props.memoryTypes[mem_type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    }
    return (prop_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
}

uint64_t get_vram_budget(const ZaDeviceState* dev) noexcept {
    if (dev && dev->vram_total_bytes > 0 && dev->vram_total_bytes <= ZA_GPU_VRAM_BYTES) {
        return dev->vram_total_bytes;
    }
    return ZA_GPU_VRAM_BYTES;
}

bool try_reserve_vram(ZaDeviceState* dev, uint64_t bytes) noexcept {
    const uint64_t budget = get_vram_budget(dev);
    ZaVkEngine* eng = &dev->vk_engine;
    uint64_t cur = eng->vram_allocated_bytes.load(std::memory_order_relaxed);
    for (;;) {
        if (bytes > budget || cur > budget - bytes) {
            return false;
        }
        if (eng->vram_allocated_bytes.compare_exchange_weak(
                cur, cur + bytes, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return true;
        }
    }
}

void release_vram(ZaVkEngine* eng, uint64_t bytes) noexcept {
    if (!eng || bytes == 0) return;
    uint64_t cur = eng->vram_allocated_bytes.load(std::memory_order_relaxed);
    for (;;) {
        uint64_t next = (cur >= bytes) ? (cur - bytes) : 0ULL;
        if (eng->vram_allocated_bytes.compare_exchange_weak(
                cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return;
        }
    }
}

PFN_vkVoidFunction resolve_dev_proc(const ZaVkDispatch* vk, VkInstance inst, VkDevice dev, const char* primary, const char* fallback = nullptr) noexcept {
    PFN_vkVoidFunction fn = nullptr;
    if (vk->vkGetDeviceProcAddr && dev) {
        fn = vk->vkGetDeviceProcAddr(dev, primary);
        if (!fn && fallback) fn = vk->vkGetDeviceProcAddr(dev, fallback);
    }
    if (!fn && vk->vkGetInstanceProcAddr && inst) {
        fn = vk->vkGetInstanceProcAddr(inst, primary);
        if (!fn && fallback) fn = vk->vkGetInstanceProcAddr(inst, fallback);
    }
    return fn;
}

#define ZA_LOAD_INST_FN(vk_ptr, inst, name) \
    (vk_ptr)->name = reinterpret_cast<PFN_##name>((vk_ptr)->vkGetInstanceProcAddr((inst), #name))

#define ZA_LOAD_DEV_FN(vk_ptr, inst, dev, name) \
    (vk_ptr)->name = reinterpret_cast<PFN_##name>(resolve_dev_proc((vk_ptr), (inst), (dev), #name))

#define ZA_LOAD_DEV_FN_ALT(vk_ptr, inst, dev, name, alt) \
    (vk_ptr)->name = reinterpret_cast<PFN_##name>(resolve_dev_proc((vk_ptr), (inst), (dev), #name, (alt)))

bool resolve_vulkan_device_procs(ZaVkEngine* eng) noexcept {
    ZaVkDispatch* vk = &eng->vk;
    VkInstance inst = eng->instance;
    VkDevice dev = eng->device;

    ZA_LOAD_DEV_FN(vk, inst, dev, vkDestroyDevice);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkGetDeviceQueue);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkDeviceWaitIdle);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkQueueWaitIdle);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkQueueSubmit);
    ZA_LOAD_DEV_FN_ALT(vk, inst, dev, vkQueueSubmit2, "vkQueueSubmit2KHR");

    ZA_LOAD_DEV_FN(vk, inst, dev, vkAllocateMemory);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkFreeMemory);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkMapMemory);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkUnmapMemory);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkFlushMappedMemoryRanges);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkInvalidateMappedMemoryRanges);

    ZA_LOAD_DEV_FN(vk, inst, dev, vkCreateBuffer);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkDestroyBuffer);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkGetBufferMemoryRequirements);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkBindBufferMemory);
    ZA_LOAD_DEV_FN_ALT(vk, inst, dev, vkGetBufferDeviceAddress, "vkGetBufferDeviceAddressKHR");
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCreateBufferView);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkDestroyBufferView);

    ZA_LOAD_DEV_FN(vk, inst, dev, vkCreateImage);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkDestroyImage);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkGetImageMemoryRequirements);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkBindImageMemory);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCreateImageView);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkDestroyImageView);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCreateSampler);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkDestroySampler);

    ZA_LOAD_DEV_FN(vk, inst, dev, vkCreateDescriptorSetLayout);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkDestroyDescriptorSetLayout);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCreateDescriptorPool);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkDestroyDescriptorPool);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkResetDescriptorPool);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkAllocateDescriptorSets);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkFreeDescriptorSets);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkUpdateDescriptorSets);

    ZA_LOAD_DEV_FN(vk, inst, dev, vkCreatePipelineLayout);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkDestroyPipelineLayout);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCreateShaderModule);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkDestroyShaderModule);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCreateGraphicsPipelines);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCreateComputePipelines);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkDestroyPipeline);

    ZA_LOAD_DEV_FN(vk, inst, dev, vkCreateSemaphore);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkDestroySemaphore);
    ZA_LOAD_DEV_FN_ALT(vk, inst, dev, vkGetSemaphoreCounterValue, "vkGetSemaphoreCounterValueKHR");
    ZA_LOAD_DEV_FN_ALT(vk, inst, dev, vkWaitSemaphores, "vkWaitSemaphoresKHR");
    ZA_LOAD_DEV_FN_ALT(vk, inst, dev, vkSignalSemaphore, "vkSignalSemaphoreKHR");

    ZA_LOAD_DEV_FN(vk, inst, dev, vkCreateFence);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkDestroyFence);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkResetFences);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkWaitForFences);

    ZA_LOAD_DEV_FN(vk, inst, dev, vkCreateCommandPool);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkDestroyCommandPool);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkResetCommandPool);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkAllocateCommandBuffers);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkFreeCommandBuffers);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkBeginCommandBuffer);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkEndCommandBuffer);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkResetCommandBuffer);

    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdBindPipeline);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdSetViewport);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdSetScissor);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdSetLineWidth);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdSetDepthBias);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdSetBlendConstants);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdSetDepthBounds);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdSetStencilReference);
    ZA_LOAD_DEV_FN_ALT(vk, inst, dev, vkCmdSetCullMode, "vkCmdSetCullModeEXT");
    ZA_LOAD_DEV_FN_ALT(vk, inst, dev, vkCmdSetFrontFace, "vkCmdSetFrontFaceEXT");
    ZA_LOAD_DEV_FN_ALT(vk, inst, dev, vkCmdSetPrimitiveTopology, "vkCmdSetPrimitiveTopologyEXT");
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdBindDescriptorSets);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdBindIndexBuffer);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdBindVertexBuffers);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdPushConstants);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdDraw);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdDrawIndexed);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdDrawIndirect);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdDrawIndexedIndirect);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdDispatch);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdDispatchIndirect);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdCopyBuffer);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdCopyImage);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdBlitImage);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdCopyBufferToImage);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdCopyImageToBuffer);
    ZA_LOAD_DEV_FN(vk, inst, dev, vkCmdFillBuffer);
    ZA_LOAD_DEV_FN_ALT(vk, inst, dev, vkCmdPipelineBarrier2, "vkCmdPipelineBarrier2KHR");
    ZA_LOAD_DEV_FN_ALT(vk, inst, dev, vkCmdBeginRendering, "vkCmdBeginRenderingKHR");
    ZA_LOAD_DEV_FN_ALT(vk, inst, dev, vkCmdEndRendering, "vkCmdEndRenderingKHR");
    ZA_LOAD_DEV_FN(vk, inst, dev, vkGetCalibratedTimestampsEXT);

    return vk->vkDestroyDevice && vk->vkGetDeviceQueue && vk->vkAllocateMemory &&
           vk->vkFreeMemory && vk->vkCreateBuffer && vk->vkDestroyBuffer &&
           vk->vkCreateImage && vk->vkDestroyImage && vk->vkCreateDescriptorSetLayout &&
           vk->vkCreateDescriptorPool && vk->vkCreatePipelineLayout &&
           vk->vkCreateCommandPool && vk->vkAllocateCommandBuffers &&
           vk->vkCreateSemaphore;
}

bool create_stage_descriptor_layout(ZaVkEngine* eng, uint32_t stage_flags, bool include_frag_ib, VkDescriptorSetLayout* out_layout) noexcept {
    // Max bindings:
    //  0..31   (32)  STORAGE_BUFFER
    // 32..159  (128) SAMPLED_IMAGE
    // 160..191 (32)  SAMPLER
    // 200..223 (24)  STORAGE_IMAGE (compute/tile imageblocks)
    // 224..479 (256) STORAGE_IMAGE (fragment imageblocks, optional)
    // 480..607 (128) STORAGE_IMAGE
    // 640..671 (32)  STORAGE_BUFFER (synthetic)
    constexpr uint32_t kMaxStageBindings = 32u + 128u + 32u + 24u + 256u + 128u + 32u;
    VkDescriptorSetLayoutBinding bindings[kMaxStageBindings];
    VkFlags flags[kMaxStageBindings];
    uint32_t n = 0;

    auto push_range = [&](uint32_t base, uint32_t count, VkDescriptorType type) {
        for (uint32_t i = 0; i < count; ++i) {
            bindings[n].binding = base + i;
            bindings[n].descriptorType = type;
            bindings[n].descriptorCount = 1;
            bindings[n].stageFlags = stage_flags;
            bindings[n].pImmutableSamplers = nullptr;
            flags[n] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
            ++n;
        }
    };

    push_range(ZA_BUFFER_BINDING_BASE, 32u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    push_range(ZA_TEXTURE_BINDING_BASE, 128u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
    push_range(ZA_SAMPLER_BINDING_BASE, 32u, VK_DESCRIPTOR_TYPE_SAMPLER);
    if (!include_frag_ib) {
        push_range(ZA_IMAGEBLOCK_BINDING_BASE, 24u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    } else {
        push_range(ZA_FRAGMENT_IMAGEBLOCK_BINDING_BASE, 256u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    }
    push_range(ZA_STORAGE_TEXTURE_BINDING_BASE, 128u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
    push_range(ZA_SYNTHETIC_BINDING_BASE, 32u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

    VkDescriptorSetLayoutBindingFlagsCreateInfo bf = {};
    bf.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    bf.bindingCount = n;
    bf.pBindingFlags = flags;

    VkDescriptorSetLayoutCreateInfo dlci = {};
    dlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dlci.pNext = &bf;
    dlci.bindingCount = n;
    dlci.pBindings = bindings;

    return eng->vk.vkCreateDescriptorSetLayout(eng->device, &dlci, nullptr, out_layout) == VK_SUCCESS;
}

bool create_descriptor_and_pipeline_layouts(ZaVkEngine* eng) noexcept {
    // Set 0: Vertex / Compute stage
    if (!create_stage_descriptor_layout(
            eng,
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
            false,
            &eng->set0_layout)) {
        return false;
    }

    // Set 1: Fragment stage
    if (!create_stage_descriptor_layout(
            eng,
            VK_SHADER_STAGE_FRAGMENT_BIT,
            true,
            &eng->set1_layout)) {
        return false;
    }

    // Set 2: Global Bindless Heap (UPDATE_AFTER_BIND | PARTIALLY_BOUND)
    VkDescriptorSetLayoutBinding b2[5] = {};
    b2[0].binding = ZA_BINDLESS_HEAP_BINDING;
    b2[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    b2[0].descriptorCount = ZA_BINDLESS_SAMPLED_CAP;
    b2[0].stageFlags = VK_SHADER_STAGE_ALL;

    b2[1].binding = ZA_BINDLESS_SAMPLER_BINDING;
    b2[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    b2[1].descriptorCount = ZA_BINDLESS_SAMPLER_CAP;
    b2[1].stageFlags = VK_SHADER_STAGE_ALL;

    b2[2].binding = ZA_BINDLESS_STORAGE_BINDING;
    b2[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    b2[2].descriptorCount = ZA_BINDLESS_STORAGE_CAP;
    b2[2].stageFlags = VK_SHADER_STAGE_ALL;

    b2[3].binding = ZA_BINDLESS_UTEXEL_BINDING;
    b2[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    b2[3].descriptorCount = ZA_BINDLESS_UTEXEL_CAP;
    b2[3].stageFlags = VK_SHADER_STAGE_ALL;

    b2[4].binding = ZA_BINDLESS_STEXEL_BINDING;
    b2[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
    b2[4].descriptorCount = ZA_BINDLESS_STEXEL_CAP;
    b2[4].stageFlags = VK_SHADER_STAGE_ALL;

    const VkFlags b2_flags[5] = {
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
    };

    VkDescriptorSetLayoutBindingFlagsCreateInfo bf2 = {};
    bf2.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    bf2.bindingCount = 5;
    bf2.pBindingFlags = b2_flags;

    VkDescriptorSetLayoutCreateInfo dlci2 = {};
    dlci2.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dlci2.pNext = &bf2;
    dlci2.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    dlci2.bindingCount = 5;
    dlci2.pBindings = b2;

    if (eng->vk.vkCreateDescriptorSetLayout(eng->device, &dlci2, nullptr, &eng->set2_layout) != VK_SUCCESS) {
        return false;
    }

    // Set 3: Input Attachments (192..199)
    VkDescriptorSetLayoutBinding b3[8] = {};
    VkFlags b3_flags[8] = {};
    for (uint32_t i = 0; i < 8; ++i) {
        b3[i].binding = ZA_COLOR_INPUT_BINDING_BASE + i;
        b3[i].descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
        b3[i].descriptorCount = 1;
        b3[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        b3_flags[i] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
    }

    VkDescriptorSetLayoutBindingFlagsCreateInfo bf3 = {};
    bf3.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    bf3.bindingCount = 8;
    bf3.pBindingFlags = b3_flags;

    VkDescriptorSetLayoutCreateInfo dlci3 = {};
    dlci3.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dlci3.pNext = &bf3;
    dlci3.bindingCount = 8;
    dlci3.pBindings = b3;

    if (eng->vk.vkCreateDescriptorSetLayout(eng->device, &dlci3, nullptr, &eng->set3_layout) != VK_SUCCESS) {
        return false;
    }

    // Pipeline Layouts (gfx + compute, 48 + 32 = 80B push constant range)
    const VkDescriptorSetLayout set_layouts[4] = {
        eng->set0_layout,
        eng->set1_layout,
        eng->set2_layout,
        eng->set3_layout,
    };

    VkPushConstantRange pc_range = {};
    pc_range.stageFlags = VK_SHADER_STAGE_ALL;
    pc_range.offset = 0;
    pc_range.size = 80u;

    VkPipelineLayoutCreateInfo plci = {};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 4;
    plci.pSetLayouts = set_layouts;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pc_range;

    if (eng->vk.vkCreatePipelineLayout(eng->device, &plci, nullptr, &eng->gfx_pipeline_layout) != VK_SUCCESS) {
        return false;
    }

    if (eng->vk.vkCreatePipelineLayout(eng->device, &plci, nullptr, &eng->compute_pipeline_layout) != VK_SUCCESS) {
        return false;
    }

    return true;
}

bool create_descriptor_pools_and_sets(ZaVkEngine* eng) noexcept {
    // Bindless Descriptor Pool & Set
    const VkDescriptorPoolSize bp_sizes[5] = {
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, ZA_BINDLESS_SAMPLED_CAP},
        {VK_DESCRIPTOR_TYPE_SAMPLER, ZA_BINDLESS_SAMPLER_CAP},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, ZA_BINDLESS_STORAGE_CAP},
        {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, ZA_BINDLESS_UTEXEL_CAP},
        {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, ZA_BINDLESS_STEXEL_CAP},
    };

    VkDescriptorPoolCreateInfo bpci = {};
    bpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    bpci.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    bpci.maxSets = 1;
    bpci.poolSizeCount = 5;
    bpci.pPoolSizes = bp_sizes;

    if (eng->vk.vkCreateDescriptorPool(eng->device, &bpci, nullptr, &eng->bindless_pool) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetAllocateInfo bsai = {};
    bsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    bsai.descriptorPool = eng->bindless_pool;
    bsai.descriptorSetCount = 1;
    bsai.pSetLayouts = &eng->set2_layout;

    if (eng->vk.vkAllocateDescriptorSets(eng->device, &bsai, &eng->bindless_set) != VK_SUCCESS) {
        return false;
    }

    // Stage Descriptor Pool & Pre-allocated Ring Sets (Set 0 & Set 1 x 256)
    const VkDescriptorPoolSize sp_sizes[4] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64u * ZA_MAX_STAGE_DESC_SETS * 2u},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 128u * ZA_MAX_STAGE_DESC_SETS * 2u},
        {VK_DESCRIPTOR_TYPE_SAMPLER, 32u * ZA_MAX_STAGE_DESC_SETS * 2u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, (152u + 384u) * ZA_MAX_STAGE_DESC_SETS},
    };

    VkDescriptorPoolCreateInfo spci = {};
    spci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    spci.maxSets = ZA_MAX_STAGE_DESC_SETS * 2u;
    spci.poolSizeCount = 4;
    spci.pPoolSizes = sp_sizes;

    if (eng->vk.vkCreateDescriptorPool(eng->device, &spci, nullptr, &eng->stage_pool) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetLayout layouts_batch[64];
    for (uint32_t off = 0; off < ZA_MAX_STAGE_DESC_SETS; off += 64u) {
        const uint32_t batch = u32_min(64u, ZA_MAX_STAGE_DESC_SETS - off);
        for (uint32_t i = 0; i < batch; ++i) layouts_batch[i] = eng->set0_layout;
        VkDescriptorSetAllocateInfo ai0 = {};
        ai0.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai0.descriptorPool = eng->stage_pool;
        ai0.descriptorSetCount = batch;
        ai0.pSetLayouts = layouts_batch;
        if (eng->vk.vkAllocateDescriptorSets(eng->device, &ai0, &eng->stage_set0_ring[off]) != VK_SUCCESS) {
            return false;
        }

        for (uint32_t i = 0; i < batch; ++i) layouts_batch[i] = eng->set1_layout;
        VkDescriptorSetAllocateInfo ai1 = {};
        ai1.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai1.descriptorPool = eng->stage_pool;
        ai1.descriptorSetCount = batch;
        ai1.pSetLayouts = layouts_batch;
        if (eng->vk.vkAllocateDescriptorSets(eng->device, &ai1, &eng->stage_set1_ring[off]) != VK_SUCCESS) {
            return false;
        }
    }

    eng->stage_set0_cursor = 0;
    eng->stage_set1_cursor = 0;
    return true;
}

bool create_dummy_bindless_fallbacks(ZaVkEngine* eng, ZaEngineAux* aux) noexcept {
    // Create 1x1x1 (6 layers, cube compatible) 2D dummy image
    VkImageCreateInfo ici2 = {};
    ici2.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici2.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    ici2.imageType = VK_IMAGE_TYPE_2D;
    ici2.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici2.extent = {1u, 1u, 1u};
    ici2.mipLevels = 1u;
    ici2.arrayLayers = 6u;
    ici2.samples = VK_SAMPLE_COUNT_1_BIT;
    ici2.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici2.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici2.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici2.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (eng->vk.vkCreateImage(eng->device, &ici2, nullptr, &eng->dummy_image) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req2 = {};
    eng->vk.vkGetImageMemoryRequirements(eng->device, eng->dummy_image, &req2);

    VkMemoryAllocateInfo mai2 = {};
    mai2.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai2.allocationSize = req2.size;
    mai2.memoryTypeIndex = select_memory_type(eng, req2.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);

    if (eng->vk.vkAllocateMemory(eng->device, &mai2, nullptr, &aux->dummy_2d_mem) != VK_SUCCESS) {
        return false;
    }
    if (eng->vk.vkBindImageMemory(eng->device, eng->dummy_image, aux->dummy_2d_mem, 0) != VK_SUCCESS) {
        return false;
    }

    // Create 1x1x1 3D dummy image for slot 3 (typed 3D fallback)
    VkImageCreateInfo ici3 = {};
    ici3.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici3.imageType = VK_IMAGE_TYPE_3D;
    ici3.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici3.extent = {1u, 1u, 1u};
    ici3.mipLevels = 1u;
    ici3.arrayLayers = 1u;
    ici3.samples = VK_SAMPLE_COUNT_1_BIT;
    ici3.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici3.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici3.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici3.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (eng->vk.vkCreateImage(eng->device, &ici3, nullptr, &aux->dummy_3d_image) == VK_SUCCESS) {
        VkMemoryRequirements req3 = {};
        eng->vk.vkGetImageMemoryRequirements(eng->device, aux->dummy_3d_image, &req3);
        VkMemoryAllocateInfo mai3 = {};
        mai3.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai3.allocationSize = req3.size;
        mai3.memoryTypeIndex = select_memory_type(eng, req3.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
        if (eng->vk.vkAllocateMemory(eng->device, &mai3, nullptr, &aux->dummy_3d_mem) == VK_SUCCESS) {
            eng->vk.vkBindImageMemory(eng->device, aux->dummy_3d_image, aux->dummy_3d_mem, 0);
        }
    }

    // Create views: 2D (slot 0 & 1), 2DArray (slot 2), 3D (slot 3), Cube (slot 4), CubeArray (slot 5)
    auto make_view = [&](VkImage img, VkImageViewType vt, uint32_t layers, VkImageView* out_v) -> bool {
        VkImageViewCreateInfo vci = {};
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = img;
        vci.viewType = vt;
        vci.format = VK_FORMAT_R8G8B8A8_UNORM;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, layers};
        return eng->vk.vkCreateImageView(eng->device, &vci, nullptr, out_v) == VK_SUCCESS;
    };

    if (!make_view(eng->dummy_image, VK_IMAGE_VIEW_TYPE_2D, 1u, &eng->dummy_view)) {
        return false;
    }
    aux->dummy_typed_views[0] = eng->dummy_view;
    if (!make_view(eng->dummy_image, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1u, &aux->dummy_typed_views[1])) {
        aux->dummy_typed_views[1] = eng->dummy_view;
    }
    if (!aux->dummy_3d_image || !make_view(aux->dummy_3d_image, VK_IMAGE_VIEW_TYPE_3D, 1u, &aux->dummy_typed_views[2])) {
        aux->dummy_typed_views[2] = eng->dummy_view;
    }
    if (!make_view(eng->dummy_image, VK_IMAGE_VIEW_TYPE_CUBE, 6u, &aux->dummy_typed_views[3])) {
        aux->dummy_typed_views[3] = eng->dummy_view;
    }
    if (!make_view(eng->dummy_image, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 6u, &aux->dummy_typed_views[4])) {
        aux->dummy_typed_views[4] = eng->dummy_view;
    }

    // Default dummy sampler (slot 0)
    VkSamplerCreateInfo sci = {};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 1.0f;

    if (eng->vk.vkCreateSampler(eng->device, &sci, nullptr, &eng->dummy_sampler) != VK_SUCCESS) {
        return false;
    }

    // Transition dummy images to GENERAL so they are valid for sampled & storage descriptors
    if (eng->vk.vkBeginCommandBuffer && eng->vk.vkEndCommandBuffer && eng->vk.vkCmdPipelineBarrier2 && eng->cmd_ring_count > 0) {
        VkCommandBuffer init_cmd = eng->cmd_ring[0];
        VkCommandBufferBeginInfo bi = {};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (eng->vk.vkBeginCommandBuffer(init_cmd, &bi) == VK_SUCCESS) {
            VkImageMemoryBarrier2 barriers[2] = {};
            uint32_t bc = 1;
            barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            barriers[0].srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            barriers[0].srcAccessMask = VK_ACCESS_2_NONE;
            barriers[0].dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            barriers[0].dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
            barriers[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            barriers[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[0].image = eng->dummy_image;
            barriers[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 6u};

            if (aux->dummy_3d_image) {
                barriers[1] = barriers[0];
                barriers[1].image = aux->dummy_3d_image;
                barriers[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                bc = 2;
            }

            VkDependencyInfo dep = {};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = bc;
            dep.pImageMemoryBarriers = barriers;
            eng->vk.vkCmdPipelineBarrier2(init_cmd, &dep);
            eng->vk.vkEndCommandBuffer(init_cmd);

            if (eng->vk.vkQueueSubmit2) {
                VkCommandBufferSubmitInfo cbsi = {};
                cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
                cbsi.commandBuffer = init_cmd;
                VkSubmitInfo2 si2 = {};
                si2.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
                si2.commandBufferInfoCount = 1;
                si2.pCommandBufferInfos = &cbsi;
                eng->vk.vkQueueSubmit2(eng->gfx_queue, 1, &si2, VK_NULL_HANDLE);
            } else if (eng->vk.vkQueueSubmit) {
                VkSubmitInfo si = {};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &init_cmd;
                eng->vk.vkQueueSubmit(eng->gfx_queue, 1, &si, VK_NULL_HANDLE);
            }
            if (eng->vk.vkQueueWaitIdle) eng->vk.vkQueueWaitIdle(eng->gfx_queue);
            if (eng->vk.vkResetCommandBuffer) eng->vk.vkResetCommandBuffer(init_cmd, 0);
        }
    }

    // Populate Set 2 slots 0..5 (sampled), slot 0 (sampler), slot 0 (storage)
    VkDescriptorImageInfo sampled_infos[6] = {};
    sampled_infos[0] = {VK_NULL_HANDLE, eng->dummy_view, VK_IMAGE_LAYOUT_GENERAL};
    sampled_infos[1] = {VK_NULL_HANDLE, aux->dummy_typed_views[0], VK_IMAGE_LAYOUT_GENERAL};
    sampled_infos[2] = {VK_NULL_HANDLE, aux->dummy_typed_views[1], VK_IMAGE_LAYOUT_GENERAL};
    sampled_infos[3] = {VK_NULL_HANDLE, aux->dummy_typed_views[2], VK_IMAGE_LAYOUT_GENERAL};
    sampled_infos[4] = {VK_NULL_HANDLE, aux->dummy_typed_views[3], VK_IMAGE_LAYOUT_GENERAL};
    sampled_infos[5] = {VK_NULL_HANDLE, aux->dummy_typed_views[4], VK_IMAGE_LAYOUT_GENERAL};

    VkDescriptorImageInfo sampler_info = {eng->dummy_sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkDescriptorImageInfo storage_info = {VK_NULL_HANDLE, eng->dummy_view, VK_IMAGE_LAYOUT_GENERAL};

    VkWriteDescriptorSet writes[3] = {};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = eng->bindless_set;
    writes[0].dstBinding = ZA_BINDLESS_HEAP_BINDING;
    writes[0].dstArrayElement = 0u;
    writes[0].descriptorCount = 6u;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[0].pImageInfo = sampled_infos;

    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = eng->bindless_set;
    writes[1].dstBinding = ZA_BINDLESS_SAMPLER_BINDING;
    writes[1].dstArrayElement = 0u;
    writes[1].descriptorCount = 1u;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    writes[1].pImageInfo = &sampler_info;

    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = eng->bindless_set;
    writes[2].dstBinding = ZA_BINDLESS_STORAGE_BINDING;
    writes[2].dstArrayElement = 0u;
    writes[2].descriptorCount = 1u;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[2].pImageInfo = &storage_info;

    eng->vk.vkUpdateDescriptorSets(eng->device, 3u, writes, 0u, nullptr);
    return true;
}

uint32_t format_aspect_mask(VkFormat fmt) noexcept {
    switch (fmt) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D32_SFLOAT:
            return VK_IMAGE_ASPECT_DEPTH_BIT;
        case VK_FORMAT_S8_UINT:
            return VK_IMAGE_ASPECT_STENCIL_BIT;
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return VK_IMAGE_ASPECT_DEPTH_BIT;
        default:
            return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

VkImageViewType image_view_type_from_ci(const VkImageCreateInfo* ci) noexcept {
    switch (ci->imageType) {
        case VK_IMAGE_TYPE_1D:
            return ci->arrayLayers > 1u ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
        case VK_IMAGE_TYPE_3D:
            return VK_IMAGE_VIEW_TYPE_3D;
        case VK_IMAGE_TYPE_2D:
        default:
            if ((ci->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0 && ci->arrayLayers >= 6u) {
                return ci->arrayLayers > 6u ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE;
            }
            return ci->arrayLayers > 1u ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    }
}

bool create_texture_views(ZaVkEngine* eng, const VkImageCreateInfo* ci, ZaTextureState* tex) noexcept {
    if (!eng->vulkan_ready || !tex->vk_image) return true;

    const VkImageViewType vt = image_view_type_from_ci(ci);
    uint32_t aspect = format_aspect_mask(ci->format);

    // If depth+stencil image is ONLY used as depth/stencil attachment (not sampled), allow both aspects
    if ((ci->format == VK_FORMAT_D24_UNORM_S8_UINT || ci->format == VK_FORMAT_D32_SFLOAT_S8_UINT) &&
        (ci->usage & VK_IMAGE_USAGE_SAMPLED_BIT) == 0 &&
        (ci->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0) {
        aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    }

    if (tex->vk_image_view == VK_NULL_HANDLE) {
        VkImageViewCreateInfo vci = {};
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = tex->vk_image;
        vci.viewType = vt;
        vci.format = ci->format;
        vci.subresourceRange = {aspect, 0u, ci->mipLevels, 0u, ci->arrayLayers};
        if (eng->vk.vkCreateImageView(eng->device, &vci, nullptr, &tex->vk_image_view) != VK_SUCCESS) {
            tex->vk_image_view = VK_NULL_HANDLE;
            return false;
        }
    }

    if ((ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0 && tex->vk_storage_view == VK_NULL_HANDLE) {
        VkImageViewCreateInfo svci = {};
        svci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        svci.image = tex->vk_image;
        svci.viewType = vt;
        svci.format = ci->format;
        svci.subresourceRange = {aspect, 0u, 1u, 0u, ci->arrayLayers};
        if (eng->vk.vkCreateImageView(eng->device, &svci, nullptr, &tex->vk_storage_view) != VK_SUCCESS) {
            tex->vk_storage_view = VK_NULL_HANDLE;
        }
    }
    return true;
}

bool suballoc_from_slab(ZaVkSlabBlock* slab, ZaSlabTracker* tracker, VkDeviceSize size, VkDeviceSize align, VkDeviceSize* out_offset) noexcept {
    // 1. Check coalesced free ranges first
    for (uint32_t i = 0; i < tracker->free_count; ++i) {
        const VkDeviceSize r_off = tracker->free_ranges[i].offset;
        const VkDeviceSize r_end = r_off + tracker->free_ranges[i].size;
        const VkDeviceSize aligned = za_align_up(r_off, align);
        if (aligned <= r_end && (r_end - aligned) >= size) {
            const VkDeviceSize prefix = aligned - r_off;
            const VkDeviceSize suffix = r_end - (aligned + size);
            if (prefix == 0 && suffix == 0) {
                tracker->free_ranges[i] = tracker->free_ranges[--tracker->free_count];
            } else if (prefix > 0 && suffix == 0) {
                tracker->free_ranges[i].size = prefix;
            } else if (prefix == 0 && suffix > 0) {
                tracker->free_ranges[i].offset = aligned + size;
                tracker->free_ranges[i].size = suffix;
            } else {
                tracker->free_ranges[i].size = prefix;
                if (tracker->free_count < ZA_MAX_SLAB_FREE_RANGES) {
                    tracker->free_ranges[tracker->free_count++] = {aligned + size, suffix};
                }
            }
            ++tracker->live_allocs;
            *out_offset = aligned;
            return true;
        }
    }

    // 2. Bump-allocate from slab tail
    const VkDeviceSize aligned = za_align_up(slab->offset, align);
    if (aligned <= slab->size && (slab->size - aligned) >= size) {
        slab->offset = aligned + size;
        ++tracker->live_allocs;
        *out_offset = aligned;
        return true;
    }
    return false;
}

void return_to_slab(ZaVkSlabBlock* slab, ZaSlabTracker* tracker, VkDeviceSize offset, VkDeviceSize size) noexcept {
    if (tracker->live_allocs > 0) {
        --tracker->live_allocs;
    }
    if (tracker->live_allocs == 0) {
        slab->offset = 0;
        tracker->free_count = 0;
        return;
    }
    // Attempt coalesce with existing range
    for (uint32_t i = 0; i < tracker->free_count; ++i) {
        ZaSlabFreeRange& r = tracker->free_ranges[i];
        if (r.offset + r.size == offset) {
            r.size += size;
            return;
        }
        if (offset + size == r.offset) {
            r.offset = offset;
            r.size += size;
            return;
        }
    }
    if (tracker->free_count < ZA_MAX_SLAB_FREE_RANGES) {
        tracker->free_ranges[tracker->free_count++] = {offset, size};
    }
}

void open_nvrm_services(ZaVkEngine* eng) noexcept {
#ifdef __APPLE__
    CFMutableDictionaryRef match = IOServiceMatching("NVRM");
    if (!match) return;
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, match);
    if (svc == IO_OBJECT_NULL) return;

    io_connect_t ctl = IO_OBJECT_NULL;
    if (IOServiceOpen(svc, mach_task_self(), ZA_NVRM_CONNECT_CTL, &ctl) == KERN_SUCCESS) {
        eng->nvrm_ctl = ctl;
    }
    io_connect_t dev_conn = IO_OBJECT_NULL;
    if (IOServiceOpen(svc, mach_task_self(), ZA_NVRM_CONNECT_DEV, &dev_conn) == KERN_SUCCESS) {
        eng->nvrm_dev = dev_conn;
    }
    IOObjectRelease(svc);
#else
    (void)eng;
#endif
}

bool nvrm_call_surf_esc(ZaVkEngine* eng, uint32_t cmd_id, NVRMSurfShareEsc* esc) noexcept {
#ifdef __APPLE__
    io_connect_t conn = eng->nvrm_ctl ? eng->nvrm_ctl : eng->nvrm_dev;
    if (!conn || !esc) return false;
    uint64_t scalar_in = static_cast<uint64_t>(cmd_id);
    size_t out_sz = sizeof(NVRMSurfShareEsc);
    kern_return_t kr = IOConnectCallMethod(
        conn,
        ZA_NVRM_SEL_ESC,
        &scalar_in, 1u,
        esc, sizeof(NVRMSurfShareEsc),
        nullptr, nullptr,
        esc, &out_sz);
    return kr == KERN_SUCCESS;
#else
    (void)eng;
    (void)cmd_id;
    (void)esc;
    return false;
#endif
}

} // namespace

// ============================================================================
// Engine Lifecycle (Init / Destroy)
// ============================================================================

bool za_vk_engine_init(ZaDeviceState* dev) {
    if (!dev) return false;

    ZaVkEngine* eng = &dev->vk_engine;
    memset(&eng->vk, 0, sizeof(eng->vk));
    eng->instance = VK_NULL_HANDLE;
    eng->phys_dev = VK_NULL_HANDLE;
    eng->device = VK_NULL_HANDLE;
    eng->gfx_queue = VK_NULL_HANDLE;
    eng->compute_queue = VK_NULL_HANDLE;
    eng->transfer_queue = VK_NULL_HANDLE;
    eng->gfx_family = 0;
    eng->compute_family = 0;
    eng->transfer_family = 0;
    memset(&eng->phys_props, 0, sizeof(eng->phys_props));
    memset(&eng->mem_props, 0, sizeof(eng->mem_props));
    eng->device_local_mem_type = 0;
    eng->host_visible_mem_type = 0;
    eng->host_cached_mem_type = 0;
    eng->nvrm_ctl = 0;
    eng->nvrm_dev = 0;
    eng->cmd_pool = VK_NULL_HANDLE;
    memset(eng->cmd_ring, 0, sizeof(eng->cmd_ring));
    eng->cmd_ring_head = 0;
    eng->cmd_ring_count = 0;
    eng->timeline_sem = VK_NULL_HANDLE;
    eng->timeline_next.store(1ULL, std::memory_order_relaxed);
    eng->timeline_completed.store(0ULL, std::memory_order_relaxed);
    eng->set0_layout = VK_NULL_HANDLE;
    eng->set1_layout = VK_NULL_HANDLE;
    eng->set2_layout = VK_NULL_HANDLE;
    eng->set3_layout = VK_NULL_HANDLE;
    eng->gfx_pipeline_layout = VK_NULL_HANDLE;
    eng->compute_pipeline_layout = VK_NULL_HANDLE;
    eng->bindless_pool = VK_NULL_HANDLE;
    eng->bindless_set = VK_NULL_HANDLE;
    eng->stage_pool = VK_NULL_HANDLE;
    memset(eng->stage_set0_ring, 0, sizeof(eng->stage_set0_ring));
    memset(eng->stage_set1_ring, 0, sizeof(eng->stage_set1_ring));
    eng->stage_set0_cursor = 0;
    eng->stage_set1_cursor = 0;
    eng->dummy_image = VK_NULL_HANDLE;
    eng->dummy_view = VK_NULL_HANDLE;
    eng->dummy_sampler = VK_NULL_HANDLE;
    eng->next_sampled_slot.store(6u, std::memory_order_relaxed);
    eng->next_storage_slot.store(1u, std::memory_order_relaxed);
    eng->next_sampler_slot.store(1u, std::memory_order_relaxed);
    eng->vram_allocated_bytes.store(0ULL, std::memory_order_relaxed);
    memset(eng->vram_slabs, 0, sizeof(eng->vram_slabs));
    memset(eng->host_slabs, 0, sizeof(eng->host_slabs));
    eng->submit_lock.init();
    eng->mem_lock.init();
    eng->desc_lock.init();
    eng->vulkan_ready = false;
    eng->headless_fallback = false;

    if (dev->vram_total_bytes == 0) {
        dev->vram_total_bytes = ZA_GPU_VRAM_BYTES;
    }

    ZaEngineAux* aux = get_or_alloc_aux(eng, true);
    if (!aux) {
        eng->headless_fallback = true;
        return true;
    }

    // 1. Open IOKit NVRM control and device userclients (graceful if absent)
    open_nvrm_services(eng);

    // 2. Runtime dlopen Mesa NVK ICD
    void* icd = dlopen("/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!icd) {
        eng->headless_fallback = true;
        return true;
    }
    eng->vk.icd_handle = icd;

    // 3. Resolve ICD entry points & custom NVK hooks
    eng->vk.vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(icd, "vkGetInstanceProcAddr"));
    if (!eng->vk.vkGetInstanceProcAddr) {
        eng->vk.vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(icd, "vk_icdGetInstanceProcAddr"));
    }

    eng->vk.nvk_stage_import = reinterpret_cast<PFN_nvmtl_nvk_stage_import>(dlsym(icd, "nvmtl_nvk_stage_import"));
    eng->vk.nvk_surface_dirty = reinterpret_cast<PFN_nvmtl_nvk_surface_dirty>(dlsym(icd, "nvmtl_nvk_surface_dirty"));
    eng->vk.nvk_sample_depth_contract_v1 = reinterpret_cast<PFN_nvmtl_nvk_sample_depth_contract_v1>(dlsym(icd, "nvmtl_nvk_sample_depth_contract_v1"));
    eng->vk.nvk_sample_depth_image_v1 = reinterpret_cast<PFN_nvmtl_nvk_sample_depth_image_v1>(dlsym(icd, "nvmtl_nvk_sample_depth_image_v1"));
    eng->vk.nvk_sparse_bind_v1 = reinterpret_cast<PFN_nvmtl_nvk_sparse_bind_v1>(dlsym(icd, "nvmtl_nvk_sparse_bind_v1"));
    eng->vk.nvk_tsg_reprioritise_v1 = reinterpret_cast<PFN_nvmtl_nvk_tsg_reprioritise_v1>(dlsym(icd, "nvmtl_nvk_tsg_reprioritise_v1"));
    eng->vk.nvk_pool_mappings_v1 = reinterpret_cast<PFN_nvmtl_nvk_pool_mappings_v1>(dlsym(icd, "nvmtl_nvk_pool_mappings_v1"));
    eng->vk.pool_cost_icd_sha256_v1 = reinterpret_cast<PFN_nvmtl_pool_cost_icd_sha256_v1>(dlsym(icd, "nvmtl_pool_cost_icd_sha256_v1"));
    eng->vk.nvkmd_gsub_stats = reinterpret_cast<PFN_nvkmd_nvrm_gsub_stats>(dlsym(icd, "nvkmd_nvrm_gsub_stats"));
    eng->vk.nvk_dispatch_sass_v1 = reinterpret_cast<PFN_nvmtl_nvk_dispatch_sass_v1>(dlsym(icd, "nvmtl_nvk_dispatch_sass_v1"));
    eng->vk.nvk_dispatch_sass_v2 = reinterpret_cast<PFN_nvmtl_nvk_dispatch_sass_v2>(dlsym(icd, "nvmtl_nvk_dispatch_sass_v2"));
    eng->vk.nvk_dispatch_sass_v3 = reinterpret_cast<PFN_nvmtl_nvk_dispatch_sass_v3>(dlsym(icd, "nvmtl_nvk_dispatch_sass_v3"));
    eng->vk.nvk_sass_image_handle_v1 = reinterpret_cast<PFN_nvmtl_nvk_sass_image_handle_v1>(dlsym(icd, "nvmtl_nvk_sass_image_handle_v1"));
    eng->vk.nvk_sass_sampler_handle_v1 = reinterpret_cast<PFN_nvmtl_nvk_sass_sampler_handle_v1>(dlsym(icd, "nvmtl_nvk_sass_sampler_handle_v1"));
    eng->vk.nvk_sass_combined_handle_v1 = reinterpret_cast<PFN_nvmtl_nvk_sass_combined_handle_v1>(dlsym(icd, "nvmtl_nvk_sass_combined_handle_v1"));

    if (!eng->vk.vkGetInstanceProcAddr) {
        za_vk_engine_destroy(dev);
        open_nvrm_services(eng);
        eng->headless_fallback = true;
        return true;
    }

    ZA_LOAD_INST_FN(&eng->vk, VK_NULL_HANDLE, vkCreateInstance);
    if (!eng->vk.vkCreateInstance) {
        za_vk_engine_destroy(dev);
        open_nvrm_services(eng);
        eng->headless_fallback = true;
        return true;
    }

    // 4. Create VkInstance
    VkApplicationInfo app_info = {};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "ZenAda";
    app_info.applicationVersion = 1u;
    app_info.pEngineName = "ZenAda";
    app_info.engineVersion = 1u;
    app_info.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici = {};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app_info;

    if (eng->vk.vkCreateInstance(&ici, nullptr, &eng->instance) != VK_SUCCESS || !eng->instance) {
        za_vk_engine_destroy(dev);
        open_nvrm_services(eng);
        eng->headless_fallback = true;
        return true;
    }

    ZA_LOAD_INST_FN(&eng->vk, eng->instance, vkDestroyInstance);
    ZA_LOAD_INST_FN(&eng->vk, eng->instance, vkEnumeratePhysicalDevices);
    ZA_LOAD_INST_FN(&eng->vk, eng->instance, vkGetPhysicalDeviceProperties);
    ZA_LOAD_INST_FN(&eng->vk, eng->instance, vkGetPhysicalDeviceMemoryProperties);
    ZA_LOAD_INST_FN(&eng->vk, eng->instance, vkGetPhysicalDeviceQueueFamilyProperties);
    ZA_LOAD_INST_FN(&eng->vk, eng->instance, vkCreateDevice);
    ZA_LOAD_INST_FN(&eng->vk, eng->instance, vkGetDeviceProcAddr);

    if (!eng->vk.vkEnumeratePhysicalDevices || !eng->vk.vkGetPhysicalDeviceProperties ||
        !eng->vk.vkGetPhysicalDeviceMemoryProperties || !eng->vk.vkGetPhysicalDeviceQueueFamilyProperties ||
        !eng->vk.vkCreateDevice) {
        za_vk_engine_destroy(dev);
        open_nvrm_services(eng);
        eng->headless_fallback = true;
        return true;
    }

    // 5. Pick NVIDIA PhysicalDevice (0x10de:0x28e1 preferred, then any 0x10de, then discrete GPU)
    uint32_t pd_count = 0;
    if (eng->vk.vkEnumeratePhysicalDevices(eng->instance, &pd_count, nullptr) != VK_SUCCESS || pd_count == 0) {
        za_vk_engine_destroy(dev);
        open_nvrm_services(eng);
        eng->headless_fallback = true;
        return true;
    }

    VkPhysicalDevice pds[16] = {};
    if (pd_count > 16u) pd_count = 16u;
    if (eng->vk.vkEnumeratePhysicalDevices(eng->instance, &pd_count, pds) != VK_SUCCESS || pd_count == 0) {
        za_vk_engine_destroy(dev);
        open_nvrm_services(eng);
        eng->headless_fallback = true;
        return true;
    }

    int32_t best_score = -1;
    uint32_t best_idx = 0;
    for (uint32_t i = 0; i < pd_count; ++i) {
        VkPhysicalDeviceProperties props = {};
        eng->vk.vkGetPhysicalDeviceProperties(pds[i], &props);
        int32_t score = 0;
        if (props.vendorID == ZA_VK_VENDOR_NVIDIA && props.deviceID == ZA_VK_DEVICE_AD107M) {
            score = 100;
        } else if (props.vendorID == ZA_VK_VENDOR_NVIDIA) {
            score = 80;
        } else if (props.deviceType == ZA_VK_PHYSICAL_DEVICE_TYPE_DISCRETE) {
            score = 50;
        } else {
            score = 10;
        }
        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }

    eng->phys_dev = pds[best_idx];
    eng->vk.vkGetPhysicalDeviceProperties(eng->phys_dev, &eng->phys_props);
    eng->vk.vkGetPhysicalDeviceMemoryProperties(eng->phys_dev, &eng->mem_props);

    eng->device_local_mem_type = select_memory_type(eng, 0xFFFFFFFFu, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
    eng->host_visible_mem_type = select_memory_type(eng, 0xFFFFFFFFu, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    eng->host_cached_mem_type = select_memory_type(eng, 0xFFFFFFFFu, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);

    if (dev->vendor_id == 0) dev->vendor_id = eng->phys_props.vendorID;
    if (dev->device_id == 0) dev->device_id = eng->phys_props.deviceID;
    if (dev->device_name[0] == '\0') {
        size_t len = strnlen(eng->phys_props.deviceName, sizeof(dev->device_name) - 1u);
        memcpy(dev->device_name, eng->phys_props.deviceName, len);
        dev->device_name[len] = '\0';
    }

    // 6. Select queue family supporting Graphics + Compute
    uint32_t qf_count = 0;
    eng->vk.vkGetPhysicalDeviceQueueFamilyProperties(eng->phys_dev, &qf_count, nullptr);
    VkQueueFamilyProperties qfs[16] = {};
    if (qf_count > 16u) qf_count = 16u;
    if (qf_count > 0) {
        eng->vk.vkGetPhysicalDeviceQueueFamilyProperties(eng->phys_dev, &qf_count, qfs);
    }

    uint32_t chosen_qf = 0;
    bool found_qf = false;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            chosen_qf = i;
            found_qf = true;
            break;
        }
    }
    if (!found_qf) {
        for (uint32_t i = 0; i < qf_count; ++i) {
            if ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0) {
                chosen_qf = i;
                break;
            }
        }
    }
    eng->gfx_family = chosen_qf;
    eng->compute_family = chosen_qf;
    eng->transfer_family = chosen_qf;

    // 7. Query supported device extensions & core features
    typedef VkResult (*PFN_vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionPropertiesLocal*);
    typedef void (*PFN_vkGetPhysicalDeviceFeatures)(VkPhysicalDevice, VkPhysicalDeviceFeatures*);

    auto pfn_enum_ext = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        eng->vk.vkGetInstanceProcAddr(eng->instance, "vkEnumerateDeviceExtensionProperties"));
    auto pfn_get_feat = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures>(
        eng->vk.vkGetInstanceProcAddr(eng->instance, "vkGetPhysicalDeviceFeatures"));

    const char* desired_exts[] = {
        "VK_KHR_external_memory",
        "VK_KHR_external_memory_fd",
        "VK_EXT_external_memory_dma_buf",
        "VK_EXT_extended_dynamic_state",
        "VK_EXT_calibrated_timestamps",
        "VK_KHR_timeline_semaphore",
        "VK_KHR_buffer_device_address",
        "VK_EXT_descriptor_indexing",
        "VK_KHR_dynamic_rendering",
        "VK_KHR_synchronization2",
    };
    const char* enabled_exts[10] = {};
    uint32_t enabled_ext_count = 0;

    if (pfn_enum_ext) {
        uint32_t ext_total = 0;
        if (pfn_enum_ext(eng->phys_dev, nullptr, &ext_total, nullptr) == VK_SUCCESS && ext_total > 0) {
            if (ext_total > 256u) ext_total = 256u;
            VkExtensionPropertiesLocal* avail = static_cast<VkExtensionPropertiesLocal*>(
                za_zalloc_aligned(sizeof(VkExtensionPropertiesLocal) * ext_total, ZA_CACHE_LINE));
            if (avail) {
                if (pfn_enum_ext(eng->phys_dev, nullptr, &ext_total, avail) == VK_SUCCESS) {
                    for (uint32_t d = 0; d < sizeof(desired_exts) / sizeof(desired_exts[0]); ++d) {
                        for (uint32_t a = 0; a < ext_total; ++a) {
                            if (strncmp(avail[a].extensionName, desired_exts[d], 256) == 0) {
                                enabled_exts[enabled_ext_count++] = desired_exts[d];
                                break;
                            }
                        }
                    }
                }
                za_free_aligned(avail);
            }
        }
    }

    VkPhysicalDeviceFeatures supported_feat = {};
    if (pfn_get_feat) {
        pfn_get_feat(eng->phys_dev, &supported_feat);
    }

    VkPhysicalDeviceFeatures core_feat = {};
    core_feat.imageCubeArray = supported_feat.imageCubeArray;
    core_feat.independentBlend = supported_feat.independentBlend;
    core_feat.sampleRateShading = supported_feat.sampleRateShading;
    core_feat.dualSrcBlend = supported_feat.dualSrcBlend;
    core_feat.multiDrawIndirect = supported_feat.multiDrawIndirect;
    core_feat.drawIndirectFirstInstance = supported_feat.drawIndirectFirstInstance;
    core_feat.depthClamp = supported_feat.depthClamp;
    core_feat.depthBiasClamp = supported_feat.depthBiasClamp;
    core_feat.fillModeNonSolid = supported_feat.fillModeNonSolid;
    core_feat.depthBounds = supported_feat.depthBounds;
    core_feat.wideLines = supported_feat.wideLines;
    core_feat.multiViewport = supported_feat.multiViewport;
    core_feat.samplerAnisotropy = supported_feat.samplerAnisotropy;
    core_feat.textureCompressionBC = supported_feat.textureCompressionBC;
    core_feat.vertexPipelineStoresAndAtomics = supported_feat.vertexPipelineStoresAndAtomics;
    core_feat.fragmentStoresAndAtomics = supported_feat.fragmentStoresAndAtomics;
    core_feat.shaderStorageImageExtendedFormats = supported_feat.shaderStorageImageExtendedFormats;
    core_feat.shaderStorageImageReadWithoutFormat = supported_feat.shaderStorageImageReadWithoutFormat;
    core_feat.shaderStorageImageWriteWithoutFormat = supported_feat.shaderStorageImageWriteWithoutFormat;
    core_feat.shaderUniformBufferArrayDynamicIndexing = supported_feat.shaderUniformBufferArrayDynamicIndexing;
    core_feat.shaderSampledImageArrayDynamicIndexing = supported_feat.shaderSampledImageArrayDynamicIndexing;
    core_feat.shaderStorageBufferArrayDynamicIndexing = supported_feat.shaderStorageBufferArrayDynamicIndexing;
    core_feat.shaderStorageImageArrayDynamicIndexing = supported_feat.shaderStorageImageArrayDynamicIndexing;
    core_feat.shaderFloat64 = supported_feat.shaderFloat64;
    core_feat.shaderInt64 = supported_feat.shaderInt64;
    core_feat.shaderInt16 = supported_feat.shaderInt16;

    // 8. Feature chain for VkDeviceCreateInfo
    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT ext_dyn = {};
    ext_dyn.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT;
    ext_dyn.extendedDynamicState = VK_TRUE;

    VkPhysicalDeviceSynchronization2Features sync2 = {};
    sync2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;
    sync2.pNext = &ext_dyn;
    sync2.synchronization2 = VK_TRUE;

    VkPhysicalDeviceDynamicRenderingFeatures dyn_ren = {};
    dyn_ren.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
    dyn_ren.pNext = &sync2;
    dyn_ren.dynamicRendering = VK_TRUE;

    VkPhysicalDeviceDescriptorIndexingFeatures desc_idx = {};
    desc_idx.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
    desc_idx.pNext = &dyn_ren;
    desc_idx.shaderUniformBufferArrayNonUniformIndexing = VK_TRUE;
    desc_idx.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    desc_idx.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
    desc_idx.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
    desc_idx.shaderUniformTexelBufferArrayNonUniformIndexing = VK_TRUE;
    desc_idx.shaderStorageTexelBufferArrayNonUniformIndexing = VK_TRUE;
    desc_idx.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    desc_idx.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
    desc_idx.descriptorBindingUniformTexelBufferUpdateAfterBind = VK_TRUE;
    desc_idx.descriptorBindingStorageTexelBufferUpdateAfterBind = VK_TRUE;
    desc_idx.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
    desc_idx.descriptorBindingPartiallyBound = VK_TRUE;
    desc_idx.runtimeDescriptorArray = VK_TRUE;

    VkPhysicalDeviceBufferDeviceAddressFeatures bda = {};
    bda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    bda.pNext = &desc_idx;
    bda.bufferDeviceAddress = VK_TRUE;

    VkPhysicalDeviceTimelineSemaphoreFeatures timeline = {};
    timeline.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
    timeline.pNext = &bda;
    timeline.timelineSemaphore = VK_TRUE;

    const float q_prio = 1.0f;
    VkDeviceQueueCreateInfo dqci = {};
    dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    dqci.queueFamilyIndex = eng->gfx_family;
    dqci.queueCount = 1u;
    dqci.pQueuePriorities = &q_prio;

    VkDeviceCreateInfo dci = {};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &timeline;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &dqci;
    dci.enabledExtensionCount = enabled_ext_count;
    dci.ppEnabledExtensionNames = enabled_ext_count ? enabled_exts : nullptr;
    dci.pEnabledFeatures = pfn_get_feat ? &core_feat : nullptr;

    if (eng->vk.vkCreateDevice(eng->phys_dev, &dci, nullptr, &eng->device) != VK_SUCCESS || !eng->device) {
        za_vk_engine_destroy(dev);
        open_nvrm_services(eng);
        eng->headless_fallback = true;
        return true;
    }

    if (!resolve_vulkan_device_procs(eng)) {
        za_vk_engine_destroy(dev);
        open_nvrm_services(eng);
        eng->headless_fallback = true;
        return true;
    }

    eng->vk.vkGetDeviceQueue(eng->device, eng->gfx_family, 0u, &eng->gfx_queue);
    eng->compute_queue = eng->gfx_queue;
    eng->transfer_queue = eng->gfx_queue;

    // 9. Command Pool + Pre-allocated 64-entry VkCommandBuffer ring
    VkCommandPoolCreateInfo cpci = {};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    cpci.queueFamilyIndex = eng->gfx_family;

    if (eng->vk.vkCreateCommandPool(eng->device, &cpci, nullptr, &eng->cmd_pool) != VK_SUCCESS) {
        za_vk_engine_destroy(dev);
        open_nvrm_services(eng);
        eng->headless_fallback = true;
        return true;
    }

    VkCommandBufferAllocateInfo cbai = {};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = eng->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 64u;

    if (eng->vk.vkAllocateCommandBuffers(eng->device, &cbai, eng->cmd_ring) != VK_SUCCESS) {
        za_vk_engine_destroy(dev);
        open_nvrm_services(eng);
        eng->headless_fallback = true;
        return true;
    }
    eng->cmd_ring_head = 0u;
    eng->cmd_ring_count = 64u;

    // 10. Timeline Semaphore
    VkSemaphoreTypeCreateInfo stci = {};
    stci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    stci.initialValue = 0ULL;

    VkSemaphoreCreateInfo tsci = {};
    tsci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    tsci.pNext = &stci;

    if (eng->vk.vkCreateSemaphore(eng->device, &tsci, nullptr, &eng->timeline_sem) != VK_SUCCESS) {
        za_vk_engine_destroy(dev);
        open_nvrm_services(eng);
        eng->headless_fallback = true;
        return true;
    }

    // 11. Descriptor Set Layouts, Pipeline Layouts, Pools, Stage Sets, Dummy Fallbacks
    if (!create_descriptor_and_pipeline_layouts(eng) ||
        !create_descriptor_pools_and_sets(eng) ||
        !create_dummy_bindless_fallbacks(eng, aux)) {
        za_vk_engine_destroy(dev);
        open_nvrm_services(eng);
        eng->headless_fallback = true;
        return true;
    }

    eng->vulkan_ready = true;
    eng->headless_fallback = false;
    return true;
}

void za_vk_engine_destroy(ZaDeviceState* dev) {
    if (!dev) return;
    ZaVkEngine* eng = &dev->vk_engine;
    ZaEngineAux* aux = get_or_alloc_aux(eng, false);

    if (eng->device && eng->vk.vkDeviceWaitIdle) {
        eng->vk.vkDeviceWaitIdle(eng->device);
    }

    if (eng->device) {
        if (eng->dummy_sampler && eng->vk.vkDestroySampler) {
            eng->vk.vkDestroySampler(eng->device, eng->dummy_sampler, nullptr);
            eng->dummy_sampler = VK_NULL_HANDLE;
        }
        if (aux) {
            for (uint32_t i = 1; i < 5; ++i) {
                if (aux->dummy_typed_views[i] && aux->dummy_typed_views[i] != eng->dummy_view && eng->vk.vkDestroyImageView) {
                    eng->vk.vkDestroyImageView(eng->device, aux->dummy_typed_views[i], nullptr);
                }
                aux->dummy_typed_views[i] = VK_NULL_HANDLE;
            }
            aux->dummy_typed_views[0] = VK_NULL_HANDLE;
        }
        if (eng->dummy_view && eng->vk.vkDestroyImageView) {
            eng->vk.vkDestroyImageView(eng->device, eng->dummy_view, nullptr);
            eng->dummy_view = VK_NULL_HANDLE;
        }
        if (eng->dummy_image && eng->vk.vkDestroyImage) {
            eng->vk.vkDestroyImage(eng->device, eng->dummy_image, nullptr);
            eng->dummy_image = VK_NULL_HANDLE;
        }
        if (aux) {
            if (aux->dummy_3d_image && eng->vk.vkDestroyImage) {
                eng->vk.vkDestroyImage(eng->device, aux->dummy_3d_image, nullptr);
                aux->dummy_3d_image = VK_NULL_HANDLE;
            }
            if (aux->dummy_2d_mem && eng->vk.vkFreeMemory) {
                eng->vk.vkFreeMemory(eng->device, aux->dummy_2d_mem, nullptr);
                aux->dummy_2d_mem = VK_NULL_HANDLE;
            }
            if (aux->dummy_3d_mem && eng->vk.vkFreeMemory) {
                eng->vk.vkFreeMemory(eng->device, aux->dummy_3d_mem, nullptr);
                aux->dummy_3d_mem = VK_NULL_HANDLE;
            }
        }

        if (eng->stage_pool && eng->vk.vkDestroyDescriptorPool) {
            eng->vk.vkDestroyDescriptorPool(eng->device, eng->stage_pool, nullptr);
            eng->stage_pool = VK_NULL_HANDLE;
        }
        if (eng->bindless_pool && eng->vk.vkDestroyDescriptorPool) {
            eng->vk.vkDestroyDescriptorPool(eng->device, eng->bindless_pool, nullptr);
            eng->bindless_pool = VK_NULL_HANDLE;
        }
        eng->bindless_set = VK_NULL_HANDLE;

        if (eng->compute_pipeline_layout && eng->vk.vkDestroyPipelineLayout) {
            eng->vk.vkDestroyPipelineLayout(eng->device, eng->compute_pipeline_layout, nullptr);
            eng->compute_pipeline_layout = VK_NULL_HANDLE;
        }
        if (eng->gfx_pipeline_layout && eng->vk.vkDestroyPipelineLayout) {
            eng->vk.vkDestroyPipelineLayout(eng->device, eng->gfx_pipeline_layout, nullptr);
            eng->gfx_pipeline_layout = VK_NULL_HANDLE;
        }

        if (eng->set3_layout && eng->vk.vkDestroyDescriptorSetLayout) {
            eng->vk.vkDestroyDescriptorSetLayout(eng->device, eng->set3_layout, nullptr);
            eng->set3_layout = VK_NULL_HANDLE;
        }
        if (eng->set2_layout && eng->vk.vkDestroyDescriptorSetLayout) {
            eng->vk.vkDestroyDescriptorSetLayout(eng->device, eng->set2_layout, nullptr);
            eng->set2_layout = VK_NULL_HANDLE;
        }
        if (eng->set1_layout && eng->vk.vkDestroyDescriptorSetLayout) {
            eng->vk.vkDestroyDescriptorSetLayout(eng->device, eng->set1_layout, nullptr);
            eng->set1_layout = VK_NULL_HANDLE;
        }
        if (eng->set0_layout && eng->vk.vkDestroyDescriptorSetLayout) {
            eng->vk.vkDestroyDescriptorSetLayout(eng->device, eng->set0_layout, nullptr);
            eng->set0_layout = VK_NULL_HANDLE;
        }

        if (eng->timeline_sem && eng->vk.vkDestroySemaphore) {
            eng->vk.vkDestroySemaphore(eng->device, eng->timeline_sem, nullptr);
            eng->timeline_sem = VK_NULL_HANDLE;
        }
        if (eng->cmd_pool && eng->vk.vkDestroyCommandPool) {
            eng->vk.vkDestroyCommandPool(eng->device, eng->cmd_pool, nullptr);
            eng->cmd_pool = VK_NULL_HANDLE;
        }

        for (uint32_t i = 0; i < ZA_MAX_SLAB_BLOCKS; ++i) {
            if (eng->vram_slabs[i].in_use && eng->vram_slabs[i].memory) {
                if (eng->vram_slabs[i].mapped_ptr && eng->vk.vkUnmapMemory) {
                    eng->vk.vkUnmapMemory(eng->device, eng->vram_slabs[i].memory);
                }
                if (eng->vk.vkFreeMemory) {
                    eng->vk.vkFreeMemory(eng->device, eng->vram_slabs[i].memory, nullptr);
                }
            }
            memset(&eng->vram_slabs[i], 0, sizeof(ZaVkSlabBlock));

            if (eng->host_slabs[i].in_use && eng->host_slabs[i].memory) {
                if (eng->host_slabs[i].mapped_ptr && eng->vk.vkUnmapMemory) {
                    eng->vk.vkUnmapMemory(eng->device, eng->host_slabs[i].memory);
                }
                if (eng->vk.vkFreeMemory) {
                    eng->vk.vkFreeMemory(eng->device, eng->host_slabs[i].memory, nullptr);
                }
            }
            memset(&eng->host_slabs[i], 0, sizeof(ZaVkSlabBlock));
        }

        if (eng->vk.vkDestroyDevice) {
            eng->vk.vkDestroyDevice(eng->device, nullptr);
        }
        eng->device = VK_NULL_HANDLE;
    }

    if (eng->instance && eng->vk.vkDestroyInstance) {
        eng->vk.vkDestroyInstance(eng->instance, nullptr);
        eng->instance = VK_NULL_HANDLE;
    }

    if (eng->vk.icd_handle) {
        dlclose(eng->vk.icd_handle);
        eng->vk.icd_handle = nullptr;
    }

#ifdef __APPLE__
    if (eng->nvrm_dev) {
        IOServiceClose(eng->nvrm_dev);
        eng->nvrm_dev = 0;
    }
    if (eng->nvrm_ctl) {
        IOServiceClose(eng->nvrm_ctl);
        eng->nvrm_ctl = 0;
    }
#endif

    release_aux(eng);
    eng->vram_allocated_bytes.store(0ULL, std::memory_order_relaxed);
    eng->vulkan_ready = false;
    eng->headless_fallback = false;
}

// ============================================================================
// Memory Allocator (Slab + Dedicated + Strict 6 GiB VRAM Budget)
// ============================================================================

bool za_vk_alloc_memory(ZaDeviceState* dev, const VkMemoryRequirements* reqs, uint32_t prop_flags, bool need_bda, bool host_map, ZaMemAlloc* out) {
    if (!dev || !reqs || !out) return false;
    memset(out, 0, sizeof(ZaMemAlloc));
    out->slab_id = UINT32_MAX;

    ZaVkEngine* eng = &dev->vk_engine;
    const VkDeviceSize size = reqs->size > 0 ? reqs->size : 256ULL;
    VkDeviceSize align = reqs->alignment > 0 ? reqs->alignment : 256ULL;
    if (need_bda && align < 256ULL) align = 256ULL;
    if (align < ZA_CACHE_LINE) align = ZA_CACHE_LINE;

    if (eng->headless_fallback || !eng->vulkan_ready) {
        const bool is_vram = (prop_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 && !host_map;
        if (is_vram && !try_reserve_vram(dev, size)) {
            return false;
        }
        void* ptr = nullptr;
        if (host_map) {
            ptr = za_zalloc_aligned(static_cast<size_t>(size), static_cast<size_t>(align));
            if (!ptr) {
                if (is_vram) release_vram(eng, size);
                return false;
            }
        }
        out->memory = VK_NULL_HANDLE;
        out->offset = 0;
        out->size = size;
        out->mapped_ptr = ptr;
        out->memory_type = is_vram ? 1u : 0u;
        out->host_visible = host_map;
        out->dedicated = true;
        out->slab_id = UINT32_MAX;
        return true;
    }

    const uint32_t mem_type = select_memory_type(eng, reqs->memoryTypeBits, prop_flags, host_map);
    const bool is_vram = is_device_local_type(eng, mem_type, prop_flags);
    const bool actual_host_visible = (mem_type < eng->mem_props.memoryTypeCount) &&
        ((eng->mem_props.memoryTypes[mem_type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0);

    // Ensure alignment respects bufferImageGranularity when sub-allocating
    const VkDeviceSize gran = eng->phys_props.limits.bufferImageGranularity;
    if (gran > align && gran <= 65536ULL && (gran & (gran - 1)) == 0) {
        align = gran;
    }

    ZaEngineAux* aux = get_or_alloc_aux(eng, false);

    // Attempt slab sub-allocation for regular allocations <= 32 MiB
    if (aux && size <= ZA_SLAB_MAX_SUBALLOC_BYTES) {
        SpinGuard g(eng->mem_lock);
        ZaVkSlabBlock* slabs = host_map ? eng->host_slabs : eng->vram_slabs;
        ZaSlabTracker* trackers = host_map ? aux->host_track : aux->vram_track;
        const uint32_t slab_base_id = host_map ? ZA_MAX_SLAB_BLOCKS : 0u;

        // 1. Try existing matching slab
        for (uint32_t i = 0; i < ZA_MAX_SLAB_BLOCKS; ++i) {
            if (!slabs[i].in_use) continue;
            if (slabs[i].memory_type != mem_type) continue;
            if ((reqs->memoryTypeBits & (1u << slabs[i].memory_type)) == 0) continue;

            VkDeviceSize sub_off = 0;
            if (suballoc_from_slab(&slabs[i], &trackers[i], size, align, &sub_off)) {
                out->memory = slabs[i].memory;
                out->offset = sub_off;
                out->size = size;
                out->mapped_ptr = (host_map && slabs[i].mapped_ptr)
                    ? (static_cast<uint8_t*>(slabs[i].mapped_ptr) + sub_off)
                    : nullptr;
                out->memory_type = mem_type;
                out->host_visible = actual_host_visible;
                out->dedicated = false;
                out->slab_id = slab_base_id + i;
                return true;
            }
        }

        // 2. Allocate a new slab block (shrinking to remaining budget if near 6 GiB limit)
        for (uint32_t i = 0; i < ZA_MAX_SLAB_BLOCKS; ++i) {
            if (slabs[i].in_use) continue;

            VkDeviceSize slab_sz = u64_max(ZA_SLAB_BLOCK_BYTES, za_align_up(size, align));
            if (is_vram) {
                const uint64_t budget = get_vram_budget(dev);
                const uint64_t used = eng->vram_allocated_bytes.load(std::memory_order_relaxed);
                const uint64_t avail = (budget > used) ? (budget - used) : 0ULL;
                if (avail < size) {
                    return false;
                }
                if (slab_sz > avail) {
                    slab_sz = za_align_up(size, 4096ULL);
                    if (slab_sz > avail) slab_sz = avail;
                }
                if (!try_reserve_vram(dev, slab_sz)) {
                    return false;
                }
            }

            VkMemoryAllocateFlagsInfo mafi = {};
            mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
            mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

            VkMemoryAllocateInfo mai = {};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.pNext = &mafi;
            mai.allocationSize = slab_sz;
            mai.memoryTypeIndex = mem_type;

            VkDeviceMemory mem = VK_NULL_HANDLE;
            if (eng->vk.vkAllocateMemory(eng->device, &mai, nullptr, &mem) != VK_SUCCESS || !mem) {
                if (is_vram) release_vram(eng, slab_sz);
                break; // Fall through to dedicated path
            }

            void* mapped = nullptr;
            if (host_map && actual_host_visible && eng->vk.vkMapMemory) {
                if (eng->vk.vkMapMemory(eng->device, mem, 0, slab_sz, 0, &mapped) != VK_SUCCESS) {
                    eng->vk.vkFreeMemory(eng->device, mem, nullptr);
                    if (is_vram) release_vram(eng, slab_sz);
                    return false;
                }
            }

            slabs[i].memory = mem;
            slabs[i].size = slab_sz;
            slabs[i].offset = 0;
            slabs[i].mapped_ptr = mapped;
            slabs[i].memory_type = mem_type;
            slabs[i].in_use = true;
            memset(&trackers[i], 0, sizeof(ZaSlabTracker));

            VkDeviceSize sub_off = 0;
            if (suballoc_from_slab(&slabs[i], &trackers[i], size, align, &sub_off)) {
                out->memory = mem;
                out->offset = sub_off;
                out->size = size;
                out->mapped_ptr = (host_map && mapped) ? (static_cast<uint8_t*>(mapped) + sub_off) : nullptr;
                out->memory_type = mem_type;
                out->host_visible = actual_host_visible;
                out->dedicated = false;
                out->slab_id = slab_base_id + i;
                return true;
            }
            break;
        }
    }

    // Dedicated allocation path
    if (is_vram && !try_reserve_vram(dev, size)) {
        return false;
    }

    VkMemoryAllocateFlagsInfo mafi = {};
    mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai = {};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = need_bda ? &mafi : nullptr;
    mai.allocationSize = size;
    mai.memoryTypeIndex = mem_type;

    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (eng->vk.vkAllocateMemory(eng->device, &mai, nullptr, &mem) != VK_SUCCESS || !mem) {
        if (is_vram) release_vram(eng, size);
        return false;
    }

    void* mapped = nullptr;
    if (host_map && actual_host_visible && eng->vk.vkMapMemory) {
        if (eng->vk.vkMapMemory(eng->device, mem, 0, size, 0, &mapped) != VK_SUCCESS) {
            eng->vk.vkFreeMemory(eng->device, mem, nullptr);
            if (is_vram) release_vram(eng, size);
            return false;
        }
    }

    out->memory = mem;
    out->offset = 0;
    out->size = size;
    out->mapped_ptr = mapped;
    out->memory_type = mem_type;
    out->host_visible = actual_host_visible;
    out->dedicated = true;
    out->slab_id = UINT32_MAX;
    return true;
}

void za_vk_free_memory(ZaDeviceState* dev, ZaMemAlloc* alloc) {
    if (!dev || !alloc) return;
    ZaVkEngine* eng = &dev->vk_engine;

    if (eng->headless_fallback || !eng->vulkan_ready) {
        const bool is_vram = (alloc->memory_type == 1u) && alloc->size > 0;
        if (alloc->host_visible && alloc->mapped_ptr) {
            za_free_aligned(alloc->mapped_ptr);
        }
        if (is_vram) {
            release_vram(eng, alloc->size);
        }
        memset(alloc, 0, sizeof(ZaMemAlloc));
        alloc->slab_id = UINT32_MAX;
        return;
    }

    if (!alloc->dedicated && alloc->slab_id < (ZA_MAX_SLAB_BLOCKS * 2u)) {
        ZaEngineAux* aux = get_or_alloc_aux(eng, false);
        if (aux) {
            SpinGuard g(eng->mem_lock);
            const bool is_host_slab = alloc->slab_id >= ZA_MAX_SLAB_BLOCKS;
            const uint32_t idx = is_host_slab ? (alloc->slab_id - ZA_MAX_SLAB_BLOCKS) : alloc->slab_id;
            ZaVkSlabBlock* slab = is_host_slab ? &eng->host_slabs[idx] : &eng->vram_slabs[idx];
            ZaSlabTracker* tracker = is_host_slab ? &aux->host_track[idx] : &aux->vram_track[idx];

            if (slab->in_use && slab->memory == alloc->memory) {
                return_to_slab(slab, tracker, alloc->offset, alloc->size);
                if (tracker->live_allocs == 0) {
                    const bool is_vram = is_device_local_type(eng, slab->memory_type, 0);
                    if (slab->mapped_ptr && eng->vk.vkUnmapMemory) {
                        eng->vk.vkUnmapMemory(eng->device, slab->memory);
                    }
                    if (eng->vk.vkFreeMemory) {
                        eng->vk.vkFreeMemory(eng->device, slab->memory, nullptr);
                    }
                    if (is_vram) {
                        release_vram(eng, slab->size);
                    }
                    memset(slab, 0, sizeof(ZaVkSlabBlock));
                    memset(tracker, 0, sizeof(ZaSlabTracker));
                }
            }
        }
    } else if (alloc->memory != VK_NULL_HANDLE) {
        const bool is_vram = is_device_local_type(eng, alloc->memory_type, 0);
        if (alloc->mapped_ptr && eng->vk.vkUnmapMemory) {
            eng->vk.vkUnmapMemory(eng->device, alloc->memory);
        }
        if (eng->vk.vkFreeMemory) {
            eng->vk.vkFreeMemory(eng->device, alloc->memory, nullptr);
        }
        if (is_vram) {
            release_vram(eng, alloc->size);
        }
    }

    memset(alloc, 0, sizeof(ZaMemAlloc));
    alloc->slab_id = UINT32_MAX;
}

// ============================================================================
// Buffer & Image Creation / Destruction
// ============================================================================

bool za_vk_create_buffer(ZaDeviceState* dev, uint64_t size, uint32_t vk_usage, uint32_t mem_props, bool host_map, ZaBufferState* out) {
    if (!dev || !out) return false;
    ZaVkEngine* eng = &dev->vk_engine;

    const uint64_t vk_size = size > 0 ? size : 16ULL;
    const uint32_t final_usage = (vk_usage ? vk_usage : (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) |
                                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    out->dev = dev;
    out->length = size;
    out->vk_buffer = VK_NULL_HANDLE;
    out->gpu_address = 0;
    out->contents = nullptr;
    out->owns_vk_buffer = false;

    if (eng->headless_fallback || !eng->vulkan_ready) {
        VkMemoryRequirements reqs = {vk_size, 256ULL, 0xFFFFFFFFu};
        if (!za_vk_alloc_memory(dev, &reqs, mem_props, true, host_map, &out->alloc)) {
            return false;
        }
        out->contents = out->alloc.mapped_ptr;
        out->gpu_address = out->contents
            ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out->contents))
            : (0x100000000ULL + (dev->next_trace_id.fetch_add(1u, std::memory_order_relaxed) * 256ULL));
        out->owns_vk_buffer = false;
        return true;
    }

    VkBufferCreateInfo bci = {};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = vk_size;
    bci.usage = final_usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (eng->vk.vkCreateBuffer(eng->device, &bci, nullptr, &out->vk_buffer) != VK_SUCCESS || !out->vk_buffer) {
        out->vk_buffer = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryRequirements reqs = {};
    eng->vk.vkGetBufferMemoryRequirements(eng->device, out->vk_buffer, &reqs);

    if (!za_vk_alloc_memory(dev, &reqs, mem_props, true, host_map, &out->alloc)) {
        eng->vk.vkDestroyBuffer(eng->device, out->vk_buffer, nullptr);
        out->vk_buffer = VK_NULL_HANDLE;
        return false;
    }

    if (eng->vk.vkBindBufferMemory(eng->device, out->vk_buffer, out->alloc.memory, out->alloc.offset) != VK_SUCCESS) {
        za_vk_free_memory(dev, &out->alloc);
        eng->vk.vkDestroyBuffer(eng->device, out->vk_buffer, nullptr);
        out->vk_buffer = VK_NULL_HANDLE;
        return false;
    }

    if (eng->vk.vkGetBufferDeviceAddress) {
        VkBufferDeviceAddressInfo bdai = {};
        bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = out->vk_buffer;
        out->gpu_address = eng->vk.vkGetBufferDeviceAddress(eng->device, &bdai);
    }

    out->contents = out->alloc.mapped_ptr;
    out->owns_vk_buffer = true;
    return true;
}

void za_vk_destroy_buffer(ZaDeviceState* dev, ZaBufferState* buf) {
    if (!dev || !buf) return;
    ZaVkEngine* eng = &dev->vk_engine;

    if (buf->owns_vk_buffer && buf->vk_buffer != VK_NULL_HANDLE && eng->vulkan_ready && eng->vk.vkDestroyBuffer) {
        eng->vk.vkDestroyBuffer(eng->device, buf->vk_buffer, nullptr);
    }
    buf->vk_buffer = VK_NULL_HANDLE;
    buf->owns_vk_buffer = false;
    buf->contents = nullptr;
    buf->gpu_address = 0;
    za_vk_free_memory(dev, &buf->alloc);
}

bool za_vk_create_image(ZaDeviceState* dev, const VkImageCreateInfo* ci, uint32_t mem_props, ZaTextureState* out) {
    if (!dev || !ci || !out) return false;
    ZaVkEngine* eng = &dev->vk_engine;

    out->dev = dev;
    out->vk_image = VK_NULL_HANDLE;
    out->vk_image_view = VK_NULL_HANDLE;
    out->vk_storage_view = VK_NULL_HANDLE;
    out->vk_format = ci->format;
    out->current_layout = ci->initialLayout;
    out->owns_vk_image = false;

    // Guard against formats that panic inside NVK/NIL nil_format() instead of returning a Vulkan error.
    if (ci->format == VK_FORMAT_UNDEFINED ||
        ci->format == VK_FORMAT_R8G8_SRGB ||
        ci->format == VK_FORMAT_R4G4B4A4_UNORM_PACK16) {
        return false;
    }

    if (eng->headless_fallback || !eng->vulkan_ready) {
        const uint32_t bpp = za_vk_format_bytes_per_pixel(ci->format);
        const uint64_t w = ci->extent.width > 0 ? ci->extent.width : 1u;
        const uint64_t h = ci->extent.height > 0 ? ci->extent.height : 1u;
        const uint64_t d = ci->extent.depth > 0 ? ci->extent.depth : 1u;
        const uint64_t layers = ci->arrayLayers > 0 ? ci->arrayLayers : 1u;
        const uint64_t approx = za_align_up(w * h * d * layers * bpp, 4096ULL);
        VkMemoryRequirements reqs = {approx, 65536ULL, 0xFFFFFFFFu};
        if (!za_vk_alloc_memory(dev, &reqs, mem_props, false, false, &out->alloc)) {
            return false;
        }
        out->allocated_size = out->alloc.size;
        return true;
    }

    if (eng->vk.vkCreateImage(eng->device, ci, nullptr, &out->vk_image) != VK_SUCCESS || !out->vk_image) {
        out->vk_image = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryRequirements reqs = {};
    eng->vk.vkGetImageMemoryRequirements(eng->device, out->vk_image, &reqs);

    if (!za_vk_alloc_memory(dev, &reqs, mem_props, false, false, &out->alloc)) {
        eng->vk.vkDestroyImage(eng->device, out->vk_image, nullptr);
        out->vk_image = VK_NULL_HANDLE;
        return false;
    }

    if (eng->vk.vkBindImageMemory(eng->device, out->vk_image, out->alloc.memory, out->alloc.offset) != VK_SUCCESS) {
        za_vk_free_memory(dev, &out->alloc);
        eng->vk.vkDestroyImage(eng->device, out->vk_image, nullptr);
        out->vk_image = VK_NULL_HANDLE;
        return false;
    }

    out->allocated_size = out->alloc.size;
    out->owns_vk_image = true;
    create_texture_views(eng, ci, out);
    return true;
}

void za_vk_destroy_image(ZaDeviceState* dev, ZaTextureState* tex) {
    if (!dev || !tex) return;
    ZaVkEngine* eng = &dev->vk_engine;

    if (tex->bindless_sampled_slot >= 6u) {
        za_vk_free_bindless_sampled(dev, tex->bindless_sampled_slot);
        tex->bindless_sampled_slot = 0;
    }
    if (tex->bindless_storage_slot >= 1u) {
        za_vk_free_bindless_storage(dev, tex->bindless_storage_slot);
        tex->bindless_storage_slot = 0;
    }

    if (eng->vulkan_ready && eng->device) {
        if (tex->vk_storage_view != VK_NULL_HANDLE && eng->vk.vkDestroyImageView) {
            eng->vk.vkDestroyImageView(eng->device, tex->vk_storage_view, nullptr);
        }
        if (tex->vk_image_view != VK_NULL_HANDLE && eng->vk.vkDestroyImageView) {
            eng->vk.vkDestroyImageView(eng->device, tex->vk_image_view, nullptr);
        }
        if (tex->owns_vk_image && tex->vk_image != VK_NULL_HANDLE && eng->vk.vkDestroyImage) {
            eng->vk.vkDestroyImage(eng->device, tex->vk_image, nullptr);
        }
    }

    tex->vk_storage_view = VK_NULL_HANDLE;
    tex->vk_image_view = VK_NULL_HANDLE;
    tex->vk_image = VK_NULL_HANDLE;

    if (tex->owns_vk_image) {
        za_vk_free_memory(dev, &tex->alloc);
        tex->owns_vk_image = false;
    }
}

// ============================================================================
// IOSurface Zero-Copy VRAM Import (0xE2) & Dirty Notification (0xE3)
// ============================================================================

namespace {

inline void assign_iosurface_bindless_slots(ZaDeviceState* dev, uint32_t mtl_usage, ZaTextureState* out) noexcept {
    ZaVkEngine* eng = &dev->vk_engine;
    if (out->bindless_sampled_slot == 0u && (out->vk_image_view != VK_NULL_HANDLE || eng->headless_fallback)) {
        out->bindless_sampled_slot = za_vk_alloc_bindless_sampled(dev, out->vk_image_view);
    }
    if (out->bindless_storage_slot == 0u && ((mtl_usage & 0x2u) != 0u) &&
        (out->vk_storage_view != VK_NULL_HANDLE || eng->headless_fallback)) {
        out->bindless_storage_slot = za_vk_alloc_bindless_storage(dev, out->vk_storage_view);
    }
    out->gpu_resource_id = (static_cast<uint64_t>(out->bindless_storage_slot) << 32) |
                           static_cast<uint64_t>(out->bindless_sampled_slot);
}

} // namespace

bool za_vk_import_iosurface(
    ZaDeviceState* dev,
    uint32_t surface_id,
    uint32_t plane,
    uint32_t width,
    uint32_t height,
    uint32_t pitch,
    uint64_t alloc_size,
    uint32_t mtl_pixel_format,
    uint32_t mtl_usage,
    ZaTextureState* out) {
    if (!dev || !out) return false;
    ZaVkEngine* eng = &dev->vk_engine;

    VkFormat fmt = za_mtl_to_vk_format(mtl_pixel_format);
    if (fmt == VK_FORMAT_UNDEFINED) {
        fmt = VK_FORMAT_B8G8R8A8_UNORM;
    }
    const bool is_yuv422 = (mtl_pixel_format == 240u || mtl_pixel_format == 241u);
    const uint32_t w = width > 0 ? width : 1u;
    const uint32_t h = height > 0 ? height : 1u;

    const bool is_depth = (fmt == VK_FORMAT_D16_UNORM || fmt == VK_FORMAT_D32_SFLOAT ||
                           fmt == VK_FORMAT_S8_UINT || fmt == VK_FORMAT_D24_UNORM_S8_UINT ||
                           fmt == VK_FORMAT_D32_SFLOAT_S8_UINT);

    uint32_t vk_usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if ((mtl_usage & 0x2u) != 0 && !is_depth) {
        vk_usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
    if ((mtl_usage & 0x4u) != 0 || mtl_usage == 0u) {
        vk_usage |= is_depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }

    VkImageCreateInfo ci = {};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1u};
    ci.mipLevels = 1u;
    ci.arrayLayers = 1u;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = vk_usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    out->dev = dev;
    out->iosurface_id = surface_id;
    out->iosurface_plane = plane;
    out->width = w;
    out->height = h;
    out->depth = 1u;
    out->mip_levels = 1u;
    out->sample_count = 1u;
    out->array_length = 1u;
    out->pixel_format = mtl_pixel_format;
    out->vk_format = fmt;
    out->usage = mtl_usage;
    out->shareable = true;
    out->is_yuv422 = is_yuv422;

    if (eng->headless_fallback || !eng->vulkan_ready) {
        out->allocated_size = alloc_size > 0
            ? alloc_size
            : static_cast<uint64_t>(pitch > 0 ? pitch : w * za_vk_format_bytes_per_pixel(fmt)) * h;
        assign_iosurface_bindless_slots(dev, mtl_usage, out);
        return true;
    }

    // Attempt NVRM 0xE2 (NVRMSurfShareEsc version=2) zero-copy VRAM import
    if ((eng->nvrm_ctl != 0 || eng->nvrm_dev != 0) && eng->vk.nvk_stage_import != nullptr) {
        NVRMSurfShareEsc esc = {};
        esc.version = ZA_NVRM_SURFSHARE_VERSION;
        esc.surfaceID = surface_id;
        esc.status = 0u;
        esc.pitch = pitch;
        esc.plane = plane;
        esc.size = za_align_up(alloc_size > 0 ? alloc_size : 4096ULL, 4096ULL);

        if (nvrm_call_surf_esc(eng, ZA_NVRM_ESC_SURF_VRAM, &esc) &&
            esc.status == ZA_NVRM_SS_OK && esc.hMemory != 0u) {
            VkExternalMemoryImageCreateInfo ext_ci = {};
            ext_ci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
            ext_ci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            ci.pNext = &ext_ci;

            VkImage img = VK_NULL_HANDLE;
            if (eng->vk.vkCreateImage(eng->device, &ci, nullptr, &img) == VK_SUCCESS && img != VK_NULL_HANDLE) {
                VkMemoryRequirements reqs = {};
                eng->vk.vkGetImageMemoryRequirements(eng->device, img, &reqs);

                const uint64_t import_size = u64_max(esc.size, reqs.size);
                nvmtl_nvk_share share = {};
                share.surfaceID = surface_id;
                share.hClient = esc.hClient;
                share.hDevice = esc.hDevice;
                share.hMemory = esc.hMemory;
                share.pitch = esc.pitch > 0 ? esc.pitch : pitch;
                share.pad = 0u;
                share.size = import_size;

                VkImportMemoryFdInfoKHR import_fd = {};
                import_fd.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
                import_fd.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
                import_fd.fd = -1;

                VkMemoryAllocateInfo mai = {};
                mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                mai.pNext = &import_fd;
                mai.allocationSize = import_size;
                mai.memoryTypeIndex = select_memory_type(eng, reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);

                // Stage thread-local share immediately prior to vkAllocateMemory
                eng->vk.nvk_stage_import(&share);

                VkDeviceMemory mem = VK_NULL_HANDLE;
                if (eng->vk.vkAllocateMemory(eng->device, &mai, nullptr, &mem) == VK_SUCCESS && mem != VK_NULL_HANDLE) {
                    if (eng->vk.vkBindImageMemory(eng->device, img, mem, 0) == VK_SUCCESS) {
                        out->vk_image = img;
                        memset(&out->alloc, 0, sizeof(ZaMemAlloc));
                        out->alloc.memory = mem;
                        out->alloc.offset = 0;
                        out->alloc.size = import_size;
                        out->alloc.memory_type = mai.memoryTypeIndex;
                        out->alloc.dedicated = true;
                        out->alloc.slab_id = UINT32_MAX;
                        out->allocated_size = import_size;
                        out->current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                        out->owns_vk_image = true;
                        create_texture_views(eng, &ci, out);
                        assign_iosurface_bindless_slots(dev, mtl_usage, out);
                        return true;
                    }
                    eng->vk.vkFreeMemory(eng->device, mem, nullptr);
                }
                eng->vk.vkDestroyImage(eng->device, img, nullptr);
            }
            ci.pNext = nullptr;
        }
    }

    // Fallback: normal VkImage allocation when 0xE2 returns non-zero (e.g. non-NVRM surface)
    if (!za_vk_create_image(dev, &ci, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, out)) {
        return false;
    }
    assign_iosurface_bindless_slots(dev, mtl_usage, out);
    return true;
}

uint32_t za_vk_mark_surface_dirty(ZaDeviceState* dev, uint32_t surface_id, uint32_t plane_flags) {
    if (!dev || surface_id == 0u) return ZA_NVRM_SS_NO_SURFACE;
    ZaVkEngine* eng = &dev->vk_engine;

    uint32_t status = ZA_NVRM_SS_OK;

    if (eng->vulkan_ready && eng->device && eng->vk.nvk_surface_dirty) {
        status = eng->vk.nvk_surface_dirty(eng->device, surface_id, plane_flags);
    }

    if (eng->nvrm_ctl != 0 || eng->nvrm_dev != 0) {
        NVRMSurfShareEsc esc = {};
        esc.version = ZA_NVRM_SURFSHARE_VERSION;
        esc.surfaceID = surface_id;
        esc.plane = plane_flags;
        if (nvrm_call_surf_esc(eng, ZA_NVRM_ESC_SURF_DIRTY, &esc)) {
            if (esc.status != ZA_NVRM_SS_OK) {
                status = esc.status;
            }
        }
    }

    return status;
}

// ============================================================================
// Bindless Descriptor Slot Alloc / Free (Set 2)
// ============================================================================

uint32_t za_vk_alloc_bindless_sampled(ZaDeviceState* dev, VkImageView view) {
    if (!dev) return 0u;
    ZaVkEngine* eng = &dev->vk_engine;
    ZaEngineAux* aux = get_or_alloc_aux(eng, false);

    uint32_t slot = 0u;
    {
        SpinGuard g(eng->desc_lock);
        if (aux && aux->sampled_free.count > 0u) {
            slot = aux->sampled_free.slots[--aux->sampled_free.count];
        } else {
            uint32_t next = eng->next_sampled_slot.load(std::memory_order_relaxed);
            if (next < ZA_BINDLESS_SAMPLED_CAP) {
                slot = next;
                eng->next_sampled_slot.store(next + 1u, std::memory_order_relaxed);
            } else {
                return 0u;
            }
        }
    }

    if (eng->vulkan_ready && eng->bindless_set && view != VK_NULL_HANDLE && eng->vk.vkUpdateDescriptorSets) {
        VkDescriptorImageInfo info = {VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w = {};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = eng->bindless_set;
        w.dstBinding = ZA_BINDLESS_HEAP_BINDING;
        w.dstArrayElement = slot;
        w.descriptorCount = 1u;
        w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        w.pImageInfo = &info;
        eng->vk.vkUpdateDescriptorSets(eng->device, 1u, &w, 0u, nullptr);
    }

    return slot;
}

void za_vk_free_bindless_sampled(ZaDeviceState* dev, uint32_t slot) {
    if (!dev || slot < 6u || slot >= ZA_BINDLESS_SAMPLED_CAP) return;
    ZaVkEngine* eng = &dev->vk_engine;
    ZaEngineAux* aux = get_or_alloc_aux(eng, false);

    if (eng->vulkan_ready && eng->bindless_set && eng->dummy_view != VK_NULL_HANDLE && eng->vk.vkUpdateDescriptorSets) {
        VkDescriptorImageInfo info = {VK_NULL_HANDLE, eng->dummy_view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w = {};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = eng->bindless_set;
        w.dstBinding = ZA_BINDLESS_HEAP_BINDING;
        w.dstArrayElement = slot;
        w.descriptorCount = 1u;
        w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        w.pImageInfo = &info;
        eng->vk.vkUpdateDescriptorSets(eng->device, 1u, &w, 0u, nullptr);
    }

    if (aux) {
        SpinGuard g(eng->desc_lock);
        if (aux->sampled_free.count < ZA_BINDLESS_FREE_CAP) {
            aux->sampled_free.slots[aux->sampled_free.count++] = slot;
        }
    }
}

uint32_t za_vk_alloc_bindless_storage(ZaDeviceState* dev, VkImageView view) {
    if (!dev) return 0u;
    ZaVkEngine* eng = &dev->vk_engine;
    ZaEngineAux* aux = get_or_alloc_aux(eng, false);

    uint32_t slot = 0u;
    {
        SpinGuard g(eng->desc_lock);
        if (aux && aux->storage_free.count > 0u) {
            slot = aux->storage_free.slots[--aux->storage_free.count];
        } else {
            uint32_t next = eng->next_storage_slot.load(std::memory_order_relaxed);
            if (next < ZA_BINDLESS_STORAGE_CAP) {
                slot = next;
                eng->next_storage_slot.store(next + 1u, std::memory_order_relaxed);
            } else {
                return 0u;
            }
        }
    }

    if (eng->vulkan_ready && eng->bindless_set && view != VK_NULL_HANDLE && eng->vk.vkUpdateDescriptorSets) {
        VkDescriptorImageInfo info = {VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w = {};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = eng->bindless_set;
        w.dstBinding = ZA_BINDLESS_STORAGE_BINDING;
        w.dstArrayElement = slot;
        w.descriptorCount = 1u;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w.pImageInfo = &info;
        eng->vk.vkUpdateDescriptorSets(eng->device, 1u, &w, 0u, nullptr);
    }

    return slot;
}

void za_vk_free_bindless_storage(ZaDeviceState* dev, uint32_t slot) {
    if (!dev || slot < 1u || slot >= ZA_BINDLESS_STORAGE_CAP) return;
    ZaVkEngine* eng = &dev->vk_engine;
    ZaEngineAux* aux = get_or_alloc_aux(eng, false);

    if (eng->vulkan_ready && eng->bindless_set && eng->dummy_view != VK_NULL_HANDLE && eng->vk.vkUpdateDescriptorSets) {
        VkDescriptorImageInfo info = {VK_NULL_HANDLE, eng->dummy_view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w = {};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = eng->bindless_set;
        w.dstBinding = ZA_BINDLESS_STORAGE_BINDING;
        w.dstArrayElement = slot;
        w.descriptorCount = 1u;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w.pImageInfo = &info;
        eng->vk.vkUpdateDescriptorSets(eng->device, 1u, &w, 0u, nullptr);
    }

    if (aux) {
        SpinGuard g(eng->desc_lock);
        if (aux->storage_free.count < ZA_BINDLESS_FREE_CAP) {
            aux->storage_free.slots[aux->storage_free.count++] = slot;
        }
    }
}

uint32_t za_vk_alloc_bindless_sampler(ZaDeviceState* dev, VkSampler sampler) {
    if (!dev) return 0u;
    ZaVkEngine* eng = &dev->vk_engine;
    ZaEngineAux* aux = get_or_alloc_aux(eng, false);

    uint32_t slot = 0u;
    {
        SpinGuard g(eng->desc_lock);
        if (aux && aux->sampler_free.count > 0u) {
            slot = aux->sampler_free.slots[--aux->sampler_free.count];
        } else {
            uint32_t next = eng->next_sampler_slot.load(std::memory_order_relaxed);
            if (next < ZA_BINDLESS_SAMPLER_CAP) {
                slot = next;
                eng->next_sampler_slot.store(next + 1u, std::memory_order_relaxed);
            } else {
                return 0u;
            }
        }
    }

    if (eng->vulkan_ready && eng->bindless_set && sampler != VK_NULL_HANDLE && eng->vk.vkUpdateDescriptorSets) {
        VkDescriptorImageInfo info = {sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        VkWriteDescriptorSet w = {};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = eng->bindless_set;
        w.dstBinding = ZA_BINDLESS_SAMPLER_BINDING;
        w.dstArrayElement = slot;
        w.descriptorCount = 1u;
        w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        w.pImageInfo = &info;
        eng->vk.vkUpdateDescriptorSets(eng->device, 1u, &w, 0u, nullptr);
    }

    return slot;
}

void za_vk_free_bindless_sampler(ZaDeviceState* dev, uint32_t slot) {
    if (!dev || slot < 1u || slot >= ZA_BINDLESS_SAMPLER_CAP) return;
    ZaVkEngine* eng = &dev->vk_engine;
    ZaEngineAux* aux = get_or_alloc_aux(eng, false);

    if (eng->vulkan_ready && eng->bindless_set && eng->dummy_sampler != VK_NULL_HANDLE && eng->vk.vkUpdateDescriptorSets) {
        VkDescriptorImageInfo info = {eng->dummy_sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        VkWriteDescriptorSet w = {};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = eng->bindless_set;
        w.dstBinding = ZA_BINDLESS_SAMPLER_BINDING;
        w.dstArrayElement = slot;
        w.descriptorCount = 1u;
        w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        w.pImageInfo = &info;
        eng->vk.vkUpdateDescriptorSets(eng->device, 1u, &w, 0u, nullptr);
    }

    if (aux) {
        SpinGuard g(eng->desc_lock);
        if (aux->sampler_free.count < ZA_BINDLESS_FREE_CAP) {
            aux->sampler_free.slots[aux->sampler_free.count++] = slot;
        }
    }
}

// ============================================================================
// Command Buffer Ring, Submission & Timeline Semaphore
// ============================================================================

VkCommandBuffer za_vk_acquire_cmd_buffer(ZaDeviceState* dev) {
    if (!dev) return VK_NULL_HANDLE;
    ZaVkEngine* eng = &dev->vk_engine;
    if (eng->headless_fallback || !eng->vulkan_ready || !eng->cmd_pool) {
        return VK_NULL_HANDLE;
    }

    {
        SpinGuard g(eng->submit_lock);
        if (eng->cmd_ring_count > 0u) {
            VkCommandBuffer cmd = eng->cmd_ring[eng->cmd_ring_head];
            eng->cmd_ring[eng->cmd_ring_head] = VK_NULL_HANDLE;
            eng->cmd_ring_head = (eng->cmd_ring_head + 1u) & 63u;
            --eng->cmd_ring_count;
            return cmd;
        }
    }

    VkCommandBufferAllocateInfo cbai = {};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = eng->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    SpinGuard g(eng->submit_lock);
    if (eng->vk.vkAllocateCommandBuffers(eng->device, &cbai, &cmd) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return cmd;
}

void za_vk_recycle_cmd_buffer(ZaDeviceState* dev, VkCommandBuffer cmd) {
    if (!dev || !cmd) return;
    ZaVkEngine* eng = &dev->vk_engine;
    if (!eng->vulkan_ready || !eng->device) return;

    if (eng->vk.vkResetCommandBuffer) {
        eng->vk.vkResetCommandBuffer(cmd, 0u);
    }

    SpinGuard g(eng->submit_lock);
    if (eng->cmd_ring_count < 64u) {
        const uint32_t tail = (eng->cmd_ring_head + eng->cmd_ring_count) & 63u;
        eng->cmd_ring[tail] = cmd;
        ++eng->cmd_ring_count;
    } else if (eng->vk.vkFreeCommandBuffers && eng->cmd_pool) {
        eng->vk.vkFreeCommandBuffers(eng->device, eng->cmd_pool, 1u, &cmd);
    }
}

uint64_t za_vk_submit_cmd_buffer(
    ZaDeviceState* dev,
    VkCommandBuffer cmd,
    const VkSemaphore* wait_sems,
    const uint64_t* wait_vals,
    uint32_t wait_count,
    const VkSemaphore* sig_sems,
    const uint64_t* sig_vals,
    uint32_t sig_count) {
    if (!dev) return 0ULL;
    ZaVkEngine* eng = &dev->vk_engine;

    const uint64_t sig_val = eng->timeline_next.fetch_add(1ULL, std::memory_order_acq_rel);

    if (eng->headless_fallback || !eng->vulkan_ready || !eng->gfx_queue) {
        uint64_t prev = eng->timeline_completed.load(std::memory_order_relaxed);
        while (prev < sig_val && !eng->timeline_completed.compare_exchange_weak(
                                      prev, sig_val, std::memory_order_release, std::memory_order_relaxed)) {}
        return sig_val;
    }

    const uint32_t wc = (wait_sems && wait_count > 0u) ? u32_min(wait_count, 32u) : 0u;
    const uint32_t sc = (sig_sems && sig_count > 0u) ? u32_min(sig_count, 32u) : 0u;

    if (eng->vk.vkQueueSubmit2) {
        VkSemaphoreSubmitInfo wait_infos[32] = {};
        for (uint32_t i = 0; i < wc; ++i) {
            wait_infos[i].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            wait_infos[i].semaphore = wait_sems[i];
            wait_infos[i].value = wait_vals ? wait_vals[i] : 0ULL;
            wait_infos[i].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        }

        VkSemaphoreSubmitInfo sig_infos[33] = {};
        for (uint32_t i = 0; i < sc; ++i) {
            sig_infos[i].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            sig_infos[i].semaphore = sig_sems[i];
            sig_infos[i].value = sig_vals ? sig_vals[i] : 0ULL;
            sig_infos[i].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        }
        uint32_t total_sig = sc;
        if (eng->timeline_sem != VK_NULL_HANDLE) {
            sig_infos[total_sig].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            sig_infos[total_sig].semaphore = eng->timeline_sem;
            sig_infos[total_sig].value = sig_val;
            sig_infos[total_sig].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            ++total_sig;
        }

        VkCommandBufferSubmitInfo cbsi = {};
        cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cbsi.commandBuffer = cmd;

        VkSubmitInfo2 si2 = {};
        si2.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        si2.waitSemaphoreInfoCount = wc;
        si2.pWaitSemaphoreInfos = wc ? wait_infos : nullptr;
        si2.commandBufferInfoCount = (cmd != VK_NULL_HANDLE) ? 1u : 0u;
        si2.pCommandBufferInfos = (cmd != VK_NULL_HANDLE) ? &cbsi : nullptr;
        si2.signalSemaphoreInfoCount = total_sig;
        si2.pSignalSemaphoreInfos = total_sig ? sig_infos : nullptr;

        SpinGuard g(eng->submit_lock);
        if (eng->vk.vkQueueSubmit2(eng->gfx_queue, 1u, &si2, VK_NULL_HANDLE) != VK_SUCCESS) {
            return 0ULL;
        }
        return sig_val;
    }

    if (eng->vk.vkQueueSubmit) {
        VkFlags wait_stages[32];
        uint64_t wait_v[32];
        for (uint32_t i = 0; i < wc; ++i) {
            wait_stages[i] = 0x00010000u; // VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
            wait_v[i] = wait_vals ? wait_vals[i] : 0ULL;
        }

        VkSemaphore sig_list[33] = {};
        uint64_t sig_v[33] = {};
        for (uint32_t i = 0; i < sc; ++i) {
            sig_list[i] = sig_sems[i];
            sig_v[i] = sig_vals ? sig_vals[i] : 0ULL;
        }
        uint32_t total_sig = sc;
        if (eng->timeline_sem != VK_NULL_HANDLE) {
            sig_list[total_sig] = eng->timeline_sem;
            sig_v[total_sig] = sig_val;
            ++total_sig;
        }

        VkTimelineSemaphoreSubmitInfo tssi = {};
        tssi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tssi.waitSemaphoreValueCount = wc;
        tssi.pWaitSemaphoreValues = wc ? wait_v : nullptr;
        tssi.signalSemaphoreValueCount = total_sig;
        tssi.pSignalSemaphoreValues = total_sig ? sig_v : nullptr;

        VkSubmitInfo si = {};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.pNext = &tssi;
        si.waitSemaphoreCount = wc;
        si.pWaitSemaphores = wc ? wait_sems : nullptr;
        si.pWaitDstStageMask = wc ? wait_stages : nullptr;
        si.commandBufferCount = (cmd != VK_NULL_HANDLE) ? 1u : 0u;
        si.pCommandBuffers = (cmd != VK_NULL_HANDLE) ? &cmd : nullptr;
        si.signalSemaphoreCount = total_sig;
        si.pSignalSemaphores = total_sig ? sig_list : nullptr;

        SpinGuard g(eng->submit_lock);
        if (eng->vk.vkQueueSubmit(eng->gfx_queue, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) {
            return 0ULL;
        }
        return sig_val;
    }

    return 0ULL;
}

bool za_vk_wait_timeline(ZaDeviceState* dev, uint64_t value, uint64_t timeout_ns) {
    if (!dev) return false;
    if (value == 0ULL) return true;
    ZaVkEngine* eng = &dev->vk_engine;

    if (eng->timeline_completed.load(std::memory_order_acquire) >= value) {
        return true;
    }
    if (eng->headless_fallback || !eng->vulkan_ready || !eng->timeline_sem || !eng->vk.vkWaitSemaphores) {
        return eng->timeline_completed.load(std::memory_order_acquire) >= value;
    }

    if (za_vk_query_timeline(dev) >= value) {
        return true;
    }

    VkSemaphoreWaitInfo wi = {};
    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wi.semaphoreCount = 1u;
    wi.pSemaphores = &eng->timeline_sem;
    wi.pValues = &value;

    if (eng->vk.vkWaitSemaphores(eng->device, &wi, timeout_ns) == VK_SUCCESS) {
        uint64_t prev = eng->timeline_completed.load(std::memory_order_relaxed);
        while (prev < value && !eng->timeline_completed.compare_exchange_weak(
                                    prev, value, std::memory_order_release, std::memory_order_relaxed)) {}
        return true;
    }
    return false;
}

uint64_t za_vk_query_timeline(ZaDeviceState* dev) {
    if (!dev) return 0ULL;
    ZaVkEngine* eng = &dev->vk_engine;
    if (eng->headless_fallback || !eng->vulkan_ready || !eng->timeline_sem || !eng->vk.vkGetSemaphoreCounterValue) {
        return eng->timeline_completed.load(std::memory_order_acquire);
    }

    uint64_t val = 0ULL;
    if (eng->vk.vkGetSemaphoreCounterValue(eng->device, eng->timeline_sem, &val) == VK_SUCCESS) {
        uint64_t prev = eng->timeline_completed.load(std::memory_order_relaxed);
        while (prev < val && !eng->timeline_completed.compare_exchange_weak(
                                  prev, val, std::memory_order_release, std::memory_order_relaxed)) {}
        return val;
    }
    return eng->timeline_completed.load(std::memory_order_acquire);
}

// ============================================================================
// Stage Descriptor Set Ring
// ============================================================================

VkDescriptorSet za_vk_alloc_stage_set(ZaDeviceState* dev, bool is_fragment) {
    if (!dev) return VK_NULL_HANDLE;
    ZaVkEngine* eng = &dev->vk_engine;
    if (eng->headless_fallback || !eng->vulkan_ready) {
        return VK_NULL_HANDLE;
    }

    SpinGuard g(eng->desc_lock);
    if (is_fragment) {
        const uint32_t idx = eng->stage_set1_cursor % ZA_MAX_STAGE_DESC_SETS;
        ++eng->stage_set1_cursor;
        return eng->stage_set1_ring[idx];
    } else {
        const uint32_t idx = eng->stage_set0_cursor % ZA_MAX_STAGE_DESC_SETS;
        ++eng->stage_set0_cursor;
        return eng->stage_set0_ring[idx];
    }
}

void za_vk_reset_stage_pool(ZaDeviceState* dev) {
    if (!dev) return;
    ZaVkEngine* eng = &dev->vk_engine;
    SpinGuard g(eng->desc_lock);
    eng->stage_set0_cursor = 0u;
    eng->stage_set1_cursor = 0u;
}

// ============================================================================
// Metal <-> Vulkan Pixel Format & Byte-Per-Pixel Mapping
// ============================================================================

VkFormat za_mtl_to_vk_format(uint32_t mtl_pixel_format) {
    switch (mtl_pixel_format) {
        case 1u:   return VK_FORMAT_R8_UNORM;                 // MTLPixelFormatA8Unorm
        case 10u:  return VK_FORMAT_R8_UNORM;                 // MTLPixelFormatR8Unorm
        case 11u:  return VK_FORMAT_R8_SRGB;                  // MTLPixelFormatR8Unorm_sRGB
        case 12u:  return VK_FORMAT_R8_SNORM;                 // MTLPixelFormatR8Snorm
        case 13u:  return VK_FORMAT_R8_UINT;                  // MTLPixelFormatR8Uint
        case 14u:  return VK_FORMAT_R8_SINT;                  // MTLPixelFormatR8Sint

        case 20u:  return VK_FORMAT_R16_UNORM;                // MTLPixelFormatR16Unorm
        case 22u:  return VK_FORMAT_R16_SNORM;                // MTLPixelFormatR16Snorm
        case 23u:  return VK_FORMAT_R16_UINT;                 // MTLPixelFormatR16Uint
        case 24u:  return VK_FORMAT_R16_SINT;                 // MTLPixelFormatR16Sint
        case 25u:  return VK_FORMAT_R16_SFLOAT;               // MTLPixelFormatR16Float

        case 30u:  return VK_FORMAT_R8G8_UNORM;               // MTLPixelFormatRG8Unorm
        case 31u:  return VK_FORMAT_R8G8_SRGB;                // MTLPixelFormatRG8Unorm_sRGB
        case 32u:  return VK_FORMAT_R8G8_SNORM;               // MTLPixelFormatRG8Snorm
        case 33u:  return VK_FORMAT_R8G8_UINT;                // MTLPixelFormatRG8Uint
        case 34u:  return VK_FORMAT_R8G8_SINT;                // MTLPixelFormatRG8Sint

        case 40u:  return VK_FORMAT_B5G6R5_UNORM_PACK16;      // MTLPixelFormatB5G6R5Unorm
        case 41u:  return VK_FORMAT_A1R5G5B5_UNORM_PACK16;    // MTLPixelFormatA1BGR5Unorm
        case 42u:  return VK_FORMAT_R4G4B4A4_UNORM_PACK16;    // MTLPixelFormatABGR4Unorm
        case 43u:  return VK_FORMAT_A1R5G5B5_UNORM_PACK16;    // MTLPixelFormatBGR5A1Unorm

        case 53u:  return VK_FORMAT_R32_UINT;                 // MTLPixelFormatR32Uint
        case 54u:  return VK_FORMAT_R32_SINT;                 // MTLPixelFormatR32Sint
        case 55u:  return VK_FORMAT_R32_SFLOAT;               // MTLPixelFormatR32Float

        case 60u:  return VK_FORMAT_R16G16_UNORM;             // MTLPixelFormatRG16Unorm
        case 62u:  return VK_FORMAT_R16G16_SNORM;             // MTLPixelFormatRG16Snorm
        case 63u:  return VK_FORMAT_R16G16_UINT;              // MTLPixelFormatRG16Uint
        case 64u:  return VK_FORMAT_R16G16_SINT;              // MTLPixelFormatRG16Sint
        case 65u:  return VK_FORMAT_R16G16_SFLOAT;            // MTLPixelFormatRG16Float

        case 70u:  return VK_FORMAT_R8G8B8A8_UNORM;           // MTLPixelFormatRGBA8Unorm
        case 71u:  return VK_FORMAT_R8G8B8A8_SRGB;            // MTLPixelFormatRGBA8Unorm_sRGB
        case 72u:  return VK_FORMAT_R8G8B8A8_SNORM;           // MTLPixelFormatRGBA8Snorm
        case 73u:  return VK_FORMAT_R8G8B8A8_UINT;            // MTLPixelFormatRGBA8Uint
        case 74u:  return VK_FORMAT_R8G8B8A8_SINT;            // MTLPixelFormatRGBA8Sint

        case 80u:  return VK_FORMAT_B8G8R8A8_UNORM;           // MTLPixelFormatBGRA8Unorm
        case 81u:  return VK_FORMAT_B8G8R8A8_SRGB;            // MTLPixelFormatBGRA8Unorm_sRGB

        case 90u:  return VK_FORMAT_A2B10G10R10_UNORM_PACK32; // MTLPixelFormatRGB10A2Unorm
        case 91u:  return VK_FORMAT_A2B10G10R10_UINT_PACK32;  // MTLPixelFormatRGB10A2Uint
        case 92u:  return VK_FORMAT_B10G11R11_UFLOAT_PACK32;  // MTLPixelFormatRG11B10Float
        case 93u:  return VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;   // MTLPixelFormatRGB9E5Float
        case 94u:  return VK_FORMAT_A2R10G10B10_UNORM_PACK32; // MTLPixelFormatBGR10A2Unorm

        case 103u: return VK_FORMAT_R32G32_UINT;              // MTLPixelFormatRG32Uint
        case 104u: return VK_FORMAT_R32G32_SINT;              // MTLPixelFormatRG32Sint
        case 105u: return VK_FORMAT_R32G32_SFLOAT;            // MTLPixelFormatRG32Float

        case 110u: return VK_FORMAT_R16G16B16A16_UNORM;       // MTLPixelFormatRGBA16Unorm
        case 112u: return VK_FORMAT_R16G16B16A16_SNORM;       // MTLPixelFormatRGBA16Snorm
        case 113u: return VK_FORMAT_R16G16B16A16_UINT;        // MTLPixelFormatRGBA16Uint
        case 114u: return VK_FORMAT_R16G16B16A16_SINT;        // MTLPixelFormatRGBA16Sint
        case 115u: return VK_FORMAT_R16G16B16A16_SFLOAT;      // MTLPixelFormatRGBA16Float

        case 123u: return VK_FORMAT_R32G32B32A32_UINT;        // MTLPixelFormatRGBA32Uint
        case 124u: return VK_FORMAT_R32G32B32A32_SINT;        // MTLPixelFormatRGBA32Sint
        case 125u: return VK_FORMAT_R32G32B32A32_SFLOAT;      // MTLPixelFormatRGBA32Float

        case 130u: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;     // MTLPixelFormatBC1_RGBA
        case 131u: return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;      // MTLPixelFormatBC1_RGBA_sRGB
        case 132u: return VK_FORMAT_BC2_UNORM_BLOCK;          // MTLPixelFormatBC2_RGBA
        case 133u: return VK_FORMAT_BC2_SRGB_BLOCK;           // MTLPixelFormatBC2_RGBA_sRGB
        case 134u: return VK_FORMAT_BC3_UNORM_BLOCK;          // MTLPixelFormatBC3_RGBA
        case 135u: return VK_FORMAT_BC3_SRGB_BLOCK;           // MTLPixelFormatBC3_RGBA_sRGB
        case 140u: return VK_FORMAT_BC4_UNORM_BLOCK;          // MTLPixelFormatBC4_RUnorm
        case 141u: return VK_FORMAT_BC4_SNORM_BLOCK;          // MTLPixelFormatBC4_RSnorm
        case 142u: return VK_FORMAT_BC5_UNORM_BLOCK;          // MTLPixelFormatBC5_RGUnorm
        case 143u: return VK_FORMAT_BC5_SNORM_BLOCK;          // MTLPixelFormatBC5_RGSnorm
        case 150u: return VK_FORMAT_BC6H_SFLOAT_BLOCK;        // MTLPixelFormatBC6H_RGBFloat
        case 151u: return VK_FORMAT_BC6H_UFLOAT_BLOCK;        // MTLPixelFormatBC6H_RGBUfloat
        case 152u: return VK_FORMAT_BC7_UNORM_BLOCK;          // MTLPixelFormatBC7_RGBAUnorm
        case 153u: return VK_FORMAT_BC7_SRGB_BLOCK;           // MTLPixelFormatBC7_RGBAUnorm_sRGB

        case 240u: return VK_FORMAT_R8G8B8A8_UNORM;           // MTLPixelFormatGBGR422 (expanded)
        case 241u: return VK_FORMAT_R8G8B8A8_UNORM;           // MTLPixelFormatBGRG422 (expanded)

        case 250u: return VK_FORMAT_D16_UNORM;                // MTLPixelFormatDepth16Unorm
        case 252u: return VK_FORMAT_D32_SFLOAT;               // MTLPixelFormatDepth32Float
        case 253u: return VK_FORMAT_S8_UINT;                  // MTLPixelFormatStencil8
        case 255u: return VK_FORMAT_D24_UNORM_S8_UINT;        // MTLPixelFormatDepth24Unorm_Stencil8
        case 260u: return VK_FORMAT_D32_SFLOAT_S8_UINT;       // MTLPixelFormatDepth32Float_Stencil8
        case 261u: return VK_FORMAT_D32_SFLOAT_S8_UINT;       // MTLPixelFormatX32_Stencil8
        case 262u: return VK_FORMAT_D24_UNORM_S8_UINT;        // MTLPixelFormatX24_Stencil8

        case 552u: return VK_FORMAT_R16G16B16A16_SFLOAT;      // MTLPixelFormatBGRA10_XR
        case 553u: return VK_FORMAT_R16G16B16A16_SFLOAT;      // MTLPixelFormatBGRA10_XR_sRGB
        case 554u: return VK_FORMAT_A2R10G10B10_UNORM_PACK32; // MTLPixelFormatBGR10_XR
        case 555u: return VK_FORMAT_A2R10G10B10_UNORM_PACK32; // MTLPixelFormatBGR10_XR_sRGB

        default:   return VK_FORMAT_UNDEFINED;
    }
}

uint32_t za_vk_format_bytes_per_pixel(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8_SNORM:
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8_SRGB:
        case VK_FORMAT_S8_UINT:
            return 1u;

        case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
        case VK_FORMAT_B5G6R5_UNORM_PACK16:
        case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R8G8_SNORM:
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8_SRGB:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_SNORM:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_D16_UNORM:
            return 2u;

        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SNORM:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
        case VK_FORMAT_R16G16_UNORM:
        case VK_FORMAT_R16G16_SNORM:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
            return 4u;

        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
        case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        case VK_FORMAT_BC4_UNORM_BLOCK:
        case VK_FORMAT_BC4_SNORM_BLOCK:
            return 8u;

        case VK_FORMAT_R32G32B32_UINT:
        case VK_FORMAT_R32G32B32_SINT:
        case VK_FORMAT_R32G32B32_SFLOAT:
            return 12u;

        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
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
            return 16u;

        default:
            return 4u;
    }
}

} // namespace zenada
