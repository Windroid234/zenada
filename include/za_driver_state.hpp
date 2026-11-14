#pragma once

#include "za_core.hpp"
#include "za_vk_abi.hpp"

#ifdef __APPLE__
#include <IOKit/IOKitLib.h>
#include <IOSurface/IOSurfaceRef.h>
#endif

namespace zenada {

struct ZaDeviceState;
struct ZaCommandQueueState;
struct ZaCommandBufferState;
struct ZaRenderEncoderState;
struct ZaComputeEncoderState;
struct ZaBlitEncoderState;
struct ZaBufferState;
struct ZaTextureState;
struct ZaHeapState;
struct ZaSamplerState;
struct ZaDepthStencilState;
struct ZaLibraryState;
struct ZaFunctionState;
struct ZaRenderPipelineState;
struct ZaComputePipelineState;
struct ZaSurfaceCache;
struct ZaHazardTracker;
struct ZaEventState;
struct ZaSharedEventState;
struct ZaFenceState;
struct ZaResidencySetState;

// ============================================================================
// Memory & Resource State Structs
// ============================================================================

struct ZaMemAlloc {
    VkDeviceMemory memory;
    VkDeviceSize offset;
    VkDeviceSize size;
    void* mapped_ptr;
    uint32_t memory_type;
    bool host_visible;
    bool dedicated;
    uint32_t slab_id;
};

struct alignas(64) ZaBufferState {
    ZaDeviceState* dev;
    VkBuffer vk_buffer;
    ZaMemAlloc alloc;
    uint64_t length;
    uint64_t gpu_address;
    void* contents;
    void* deallocator_block; // retained ObjC block pointer or null
    IOSurfaceRef iosurface;
    ZaHeapState* heap;
    uint64_t heap_offset;
    uint32_t storage_mode;
    uint32_t cpu_cache_mode;
    uint32_t hazard_mode;
    uint32_t resource_options;
    uint32_t purgeable_state;
    bool aliasable;
    bool owns_vk_buffer;
    bool no_copy;
};

struct alignas(64) ZaTextureState {
    ZaDeviceState* dev;
    VkImage vk_image;
    VkImageView vk_image_view;
    VkImageView vk_storage_view;
    ZaMemAlloc alloc;
    uint32_t bindless_sampled_slot;
    uint32_t bindless_storage_slot;
    uint64_t gpu_resource_id;
    IOSurfaceRef iosurface;
    uint32_t iosurface_id;
    uint32_t iosurface_plane;
    void* cache_entry; // ZaSurfaceCacheEntry*
    ZaBufferState* backing_buffer;
    uint64_t buffer_offset;
    uint64_t buffer_bytes_per_row;
    ZaTextureState* parent_texture;
    uint32_t parent_rel_level;
    uint32_t parent_rel_slice;
    ZaHeapState* heap;
    uint64_t heap_offset;
    uint64_t allocated_size;
    uint32_t texture_type;
    uint32_t pixel_format;
    VkFormat vk_format;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t mip_levels;
    uint32_t sample_count;
    uint32_t array_length;
    uint32_t usage;
    uint32_t storage_mode;
    uint32_t cpu_cache_mode;
    uint32_t hazard_mode;
    uint32_t resource_options;
    uint32_t purgeable_state;
    VkImageLayout current_layout;
    bool framebuffer_only;
    bool shareable;
    bool is_sparse;
    bool aliasable;
    bool owns_vk_image;
    bool is_yuv422;
};

struct alignas(64) ZaHeapState {
    ZaDeviceState* dev;
    ZaMemAlloc alloc;
    uint64_t size;
    uint64_t used_size;
    uint32_t type;
    uint32_t storage_mode;
    uint32_t cpu_cache_mode;
    uint32_t hazard_mode;
    uint32_t resource_options;
    uint32_t purgeable_state;
    SpinLock lock;
};

struct alignas(64) ZaSamplerState {
    ZaDeviceState* dev;
    VkSampler vk_sampler;
    uint32_t bindless_slot;
    uint64_t gpu_resource_id;
};

struct alignas(64) ZaDepthStencilState {
    ZaDeviceState* dev;
    VkBool32 depth_test_enable;
    VkBool32 depth_write_enable;
    VkCompareOp depth_compare_op;
    VkBool32 stencil_test_enable;
    VkStencilOpState front_stencil;
    VkStencilOpState back_stencil;
    bool reads_depth;
    bool writes_depth;
    bool reads_stencil;
    bool writes_stencil;
};

// ============================================================================
// Pipeline, Library & Shader Translator State
// ============================================================================

#define ZA_MAX_FUNC_CONSTANTS 64u
#define ZA_MAX_INLINE_ROOT_BDA 4u

struct alignas(64) ZaLibraryState {
    ZaDeviceState* dev;
    uint8_t* raw_data;
    size_t raw_len;
    uint32_t library_type;
    bool is_metallib;
    uint8_t sha256[32];
    char install_name[256];
};

struct ZaFuncEntry {
    char name[256];
    uint32_t func_type; // MTLFunctionType
    uint8_t sha256[32];
    uint64_t bitcode_offset;
    uint64_t bitcode_size;
    uint64_t public_md_offset;
    uint64_t private_md_offset;
};

struct alignas(64) ZaFunctionState {
    ZaDeviceState* dev;
    ZaLibraryState* lib;
    char name[256];
    uint32_t func_type;
    uint8_t bitcode_hash[32];
    uint8_t* bitcode_ptr;
    size_t bitcode_len;
    char* llvm_ir_text;
    size_t llvm_ir_len;
    uint32_t workgroup_size[3];
    bool has_fc_values;
    uint32_t fc_count;
    uint32_t fc_indices[ZA_MAX_FUNC_CONSTANTS];
    uint32_t fc_sizes[ZA_MAX_FUNC_CONSTANTS];
    uint8_t fc_payloads[ZA_MAX_FUNC_CONSTANTS][16];
};

struct alignas(64) ZaRenderPipelineState {
    ZaDeviceState* dev;
    VkPipeline vk_pipeline;
    VkPipelineLayout vk_layout;
    VkShaderModule vert_module;
    VkShaderModule frag_module;
    uint64_t gpu_resource_id;
    uint32_t color_formats[8];
    uint32_t color_count;
    uint32_t depth_format;
    uint32_t stencil_format;
    uint32_t sample_count;
    uint32_t vertex_bda_mask;
    uint32_t frag_bda_mask;
    uint32_t vertex_inline_bda_count;
    uint32_t frag_inline_bda_count;
    bool support_icb;
    bool valid;
};

struct alignas(64) ZaComputePipelineState {
    ZaDeviceState* dev;
    VkPipeline vk_pipeline;
    VkPipelineLayout vk_layout;
    VkShaderModule comp_module;
    uint64_t gpu_resource_id;
    uint32_t workgroup_size[3];
    uint32_t static_tg_mem_len;
    uint32_t bda_lowered_mask;
    uint32_t inline_bda_count;
    uint32_t inline_bda_slots[ZA_MAX_INLINE_ROOT_BDA];
    // Pre-compiled SASS fast path
    bool has_sass;
    void* sass_code;
    uint32_t sass_code_size;
    uint32_t sass_shared_bytes;
    uint32_t sass_gprs;
    uint32_t sass_barriers;
    bool support_icb;
    bool valid;
};

// ============================================================================
// Encoder State (AVX-512 64-bit Dirty Bitmasks)
// ============================================================================

struct alignas(64) ZaStageBindings {
    uint64_t buf_addrs[32];    // 256 bytes (4 x 64B AVX-512 lines)
    uint64_t tex_ids[128];     // 1024 bytes (16 x 64B AVX-512 lines)
    uint64_t samp_ids[16];     // 128 bytes (2 x 64B AVX-512 lines)
    ZaBufferState* buffers[32];
    uint64_t buf_offsets[32];
    uint32_t buf_strides[32];
    ZaTextureState* textures[128];
    ZaSamplerState* samplers[16];
    float lod_min[16];
    float lod_max[16];
    uint32_t buf_dirty_mask;
    uint32_t samp_dirty_mask;
    uint64_t tex_dirty_lo;
    uint64_t tex_dirty_hi;
    uint32_t bda_table_dirty;
};

struct ZaRenderPassAttachmentDesc {
    ZaTextureState* texture;
    ZaTextureState* resolve_texture;
    uint32_t load_action;
    uint32_t store_action;
    double clear_color[4];
    double clear_depth;
    uint32_t clear_stencil;
};

struct ZaRenderPassDesc {
    ZaRenderPassAttachmentDesc colors[8];
    ZaRenderPassAttachmentDesc depth;
    ZaRenderPassAttachmentDesc stencil;
    uint32_t render_target_width;
    uint32_t render_target_height;
    uint32_t render_target_array_length;
    uint32_t sample_count;
};

enum ZaRenderDirtyBits : uint64_t {
    ZA_RDIRTY_PIPELINE    = 1ULL << 0,
    ZA_RDIRTY_VIEWPORT    = 1ULL << 1,
    ZA_RDIRTY_SCISSOR     = 1ULL << 2,
    ZA_RDIRTY_CULL        = 1ULL << 3,
    ZA_RDIRTY_FRONT_FACE  = 1ULL << 4,
    ZA_RDIRTY_DEPTH_BIAS  = 1ULL << 5,
    ZA_RDIRTY_BLEND_COLOR = 1ULL << 6,
    ZA_RDIRTY_STENCIL_REF = 1ULL << 7,
    ZA_RDIRTY_DEPTH_BOUND = 1ULL << 8,
    ZA_RDIRTY_LINE_WIDTH  = 1ULL << 9,
    ZA_RDIRTY_DSS         = 1ULL << 10,
    ZA_RDIRTY_VERT_BIND   = 1ULL << 11,
    ZA_RDIRTY_FRAG_BIND   = 1ULL << 12,
};

struct alignas(64) ZaRenderEncoderState {
    ZaDeviceState* dev;
    ZaCommandBufferState* cb;
    ZaRenderPipelineState* pso;
    ZaDepthStencilState* dss;
    uint64_t dirty_flags;
    VkViewport viewports[16];
    VkRect2D scissors[16];
    uint32_t viewport_count;
    uint32_t scissor_count;
    uint32_t cull_mode;
    uint32_t front_face;
    uint32_t fill_mode;
    uint32_t depth_clip_mode;
    float depth_bias;
    float depth_bias_slope;
    float depth_bias_clamp;
    float line_width;
    float depth_min_bound;
    float depth_max_bound;
    float blend_color[4];
    uint32_t stencil_ref_front;
    uint32_t stencil_ref_back;
    ZaStageBindings stages[5]; // 0=Vertex, 1=Fragment, 2=Tile, 3=Object, 4=Mesh
    ZaTextureState* color_targets[8];
    uint32_t color_count;
    ZaTextureState* depth_target;
    ZaTextureState* stencil_target;
    uint32_t render_width;
    uint32_t render_height;
    bool in_rendering;
    bool ended;
};

enum ZaComputeDirtyBits : uint64_t {
    ZA_CDIRTY_PIPELINE = 1ULL << 0,
    ZA_CDIRTY_BINDINGS = 1ULL << 1,
    ZA_CDIRTY_TG_MEM   = 1ULL << 2,
};

struct alignas(64) ZaComputeEncoderState {
    ZaDeviceState* dev;
    ZaCommandBufferState* cb;
    ZaComputePipelineState* pso;
    uint64_t dirty_flags;
    ZaStageBindings stage;
    uint32_t tg_mem_lengths[32];
    uint32_t tg_mem_dirty_mask;
    uint32_t dispatch_type;
    bool ended;
};

struct alignas(64) ZaBlitEncoderState {
    ZaDeviceState* dev;
    ZaCommandBufferState* cb;
    bool ended;
};

// ============================================================================
// Command Queue & Command Buffer State
// ============================================================================

#define ZA_MAX_CB_CALLBACKS 16u
#define ZA_MAX_CB_WRITTEN_SURFACES 32u
#define ZA_MAX_CB_SYNC_OPS 16u
#define ZA_CB_INLINE_ARENA_BYTES (256u * 1024u)

typedef void (*ZaCbHandlerFn)(void* block_or_ctx);

struct ZaCbSyncOp {
    ZaSharedEventState* shared_event;
    ZaEventState* event;
    uint64_t value;
    bool is_signal;
};

struct alignas(64) ZaCommandBufferState {
    ZaDeviceState* dev;
    ZaCommandQueueState* queue;
    VkCommandBuffer vk_cmd;
    bool vk_recording;
    uint32_t status; // MTLCommandBufferStatus 0..5
    uint64_t submit_timeline_val;
    uint64_t kernel_start_ns;
    uint64_t kernel_end_ns;
    uint64_t gpu_start_ns;
    uint64_t gpu_end_ns;
    bool retained_references;
    uint64_t error_options;
    uint64_t protection_options;

    // Ephemeral surface writer registration
    uint32_t written_surface_ids[ZA_MAX_CB_WRITTEN_SURFACES];
    uint32_t written_surface_planes[ZA_MAX_CB_WRITTEN_SURFACES];
    uint32_t written_surface_count;
    bool registered_in_writer_table;

    // Inline constant bytes staging buffer (HOST_VISIBLE BAR1)
    VkBuffer inline_buf;
    ZaMemAlloc inline_alloc;
    uint64_t inline_gpu_addr;
    uint8_t* inline_cpu_ptr;
    uint32_t inline_offset;
    uint32_t inline_capacity;

    // Sync ops
    ZaCbSyncOp sync_ops[ZA_MAX_CB_SYNC_OPS];
    uint32_t sync_op_count;

    // Scheduled / Completed handlers
    ZaCbHandlerFn scheduled_fns[ZA_MAX_CB_CALLBACKS];
    void* scheduled_ctx[ZA_MAX_CB_CALLBACKS];
    uint32_t scheduled_count;

    ZaCbHandlerFn completed_fns[ZA_MAX_CB_CALLBACKS];
    void* completed_ctx[ZA_MAX_CB_CALLBACKS];
    uint32_t completed_count;

    // Embedded active encoders (zero malloc)
    ZaRenderEncoderState render_enc;
    ZaComputeEncoderState compute_enc;
    ZaBlitEncoderState blit_enc;
    bool has_active_encoder;
};

struct alignas(64) ZaCommandQueueState {
    ZaDeviceState* dev;
    uint32_t max_command_buffers;
    uint32_t gpu_priority;
    uint32_t bg_gpu_priority;
    void* completion_queue;
    void* submission_queue;
    SpinLock lock;
};

// ============================================================================
// AVX-512 IOSurface Cache & Hazard Tracker
// ============================================================================

#define ZA_SCACHE_CAP 1024u
#define ZA_SCACHE_BUCKETS 128u // 128 * 8 = 1024 ways

struct alignas(64) ZaSurfaceCacheEntry {
    uint64_t key; // (uint64_t(surface_id) << 32) | plane
    uint32_t surface_id;
    uint32_t plane;
    uint32_t width;
    uint32_t height;
    uint32_t pitch;
    uint32_t pixel_format;
    uint64_t alloc_size;
    VkImage vk_image;
    VkImageView vk_image_view;
    VkDeviceMemory vk_memory;
    uint32_t bindless_sampled_slot;
    uint32_t bindless_storage_slot;
    uint64_t last_used_ns;
    uint32_t lru_prev;
    uint32_t lru_next;
    uint32_t ref_count;
    bool zero_copy;
    bool valid;
};

struct alignas(64) ZaSurfaceCacheBucket {
    uint64_t keys[8];
    uint32_t entry_indices[8];
    uint32_t pad[8];
};
static_assert(sizeof(ZaSurfaceCacheBucket) == 128, "Bucket must be 2 cache lines");

struct alignas(64) ZaSurfaceCache {
    ZaSurfaceCacheBucket buckets[ZA_SCACHE_BUCKETS];
    ZaSurfaceCacheEntry entries[ZA_SCACHE_CAP];
    uint32_t lru_head;
    uint32_t lru_tail;
    uint32_t active_count;
    SpinLock lock;
    bool initialized;
};

#define ZA_MAX_WRITER_SLOTS 256u

struct alignas(64) ZaWriterSlot {
    uint32_t surface_id;
    uint32_t active;
    ZaCommandBufferState* cb;
};

struct alignas(64) ZaHazardTracker {
    ZaWriterSlot writers[ZA_MAX_WRITER_SLOTS];
    uint32_t writer_surface_ids[ZA_MAX_WRITER_SLOTS]; // packed for AVX-512 16-way probe
    SpinLock lock;
    bool initialized;
};

// ============================================================================
// Events, Fences & Residency Sets
// ============================================================================

#define ZA_MAX_EVENT_WAITERS 32u

struct ZaEventWaiter {
    uint64_t value;
    void (*callback)(void*, uint64_t);
    void* ctx;
    bool active;
};

struct alignas(64) ZaEventState {
    ZaDeviceState* dev;
    std::atomic<uint64_t> signaled_value;
    VkSemaphore vk_semaphore;
};

struct alignas(64) ZaSharedEventState {
    ZaDeviceState* dev;
    std::atomic<uint64_t> signaled_value;
    VkSemaphore vk_semaphore;
    uint64_t global_id;
    SpinLock waiter_lock;
    ZaEventWaiter waiters[ZA_MAX_EVENT_WAITERS];
};

struct alignas(64) ZaFenceState {
    ZaDeviceState* dev;
    std::atomic<uint64_t> generation;
};

struct alignas(64) ZaResidencySetState {
    ZaDeviceState* dev;
    uintptr_t* allocations;
    uint32_t count;
    uint32_t capacity;
    uint64_t total_bytes;
    bool committed;
    bool resident;
    SpinLock lock;
};

// ============================================================================
// Vulkan Engine & Root Device State
// ============================================================================

#define ZA_MAX_SLAB_BLOCKS 64u
#define ZA_MAX_STAGE_DESC_SETS 256u

struct ZaVkSlabBlock {
    VkDeviceMemory memory;
    VkDeviceSize size;
    VkDeviceSize offset;
    void* mapped_ptr;
    uint32_t memory_type;
    bool in_use;
};

struct alignas(64) ZaVkEngine {
    ZaVkDispatch vk;
    VkInstance instance;
    VkPhysicalDevice phys_dev;
    VkDevice device;
    VkQueue gfx_queue;
    VkQueue compute_queue;
    VkQueue transfer_queue;
    uint32_t gfx_family;
    uint32_t compute_family;
    uint32_t transfer_family;

    VkPhysicalDeviceProperties phys_props;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t device_local_mem_type;
    uint32_t host_visible_mem_type;
    uint32_t host_cached_mem_type;

#ifdef __APPLE__
    io_connect_t nvrm_ctl;
    io_connect_t nvrm_dev;
#else
    uint32_t nvrm_ctl;
    uint32_t nvrm_dev;
#endif

    VkCommandPool cmd_pool;
    VkCommandBuffer cmd_ring[64];
    uint32_t cmd_ring_head;
    uint32_t cmd_ring_count;

    VkSemaphore timeline_sem;
    std::atomic<uint64_t> timeline_next;
    std::atomic<uint64_t> timeline_completed;

    VkDescriptorSetLayout set0_layout;
    VkDescriptorSetLayout set1_layout;
    VkDescriptorSetLayout set2_layout;
    VkDescriptorSetLayout set3_layout;
    VkPipelineLayout gfx_pipeline_layout;
    VkPipelineLayout compute_pipeline_layout;

    VkDescriptorPool bindless_pool;
    VkDescriptorSet bindless_set;
    VkDescriptorPool stage_pool;
    VkDescriptorSet stage_set0_ring[ZA_MAX_STAGE_DESC_SETS];
    VkDescriptorSet stage_set1_ring[ZA_MAX_STAGE_DESC_SETS];
    uint32_t stage_set0_cursor;
    uint32_t stage_set1_cursor;

    VkImage dummy_image;
    VkImageView dummy_view;
    VkSampler dummy_sampler;

    std::atomic<uint32_t> next_sampled_slot;
    std::atomic<uint32_t> next_storage_slot;
    std::atomic<uint32_t> next_sampler_slot;
    std::atomic<uint64_t> vram_allocated_bytes;

    ZaVkSlabBlock vram_slabs[ZA_MAX_SLAB_BLOCKS];
    ZaVkSlabBlock host_slabs[ZA_MAX_SLAB_BLOCKS];

    SpinLock submit_lock;
    SpinLock mem_lock;
    SpinLock desc_lock;
    bool vulkan_ready;
    bool headless_fallback;
};

struct alignas(64) ZaDeviceState {
    uint64_t registry_id;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t revision_id;
    uint32_t sm_count;
    uint64_t vram_total_bytes;
    uint64_t bar1_mb;
    char device_name[128];
    char arch_name[32];
    bool metal_assertions;
    bool maximize_concurrent_compilation;
    std::atomic<uint64_t> current_allocated_bytes;
    std::atomic<uint64_t> next_trace_id;

    ZaVkEngine vk_engine;
    ZaTranslateDispatch translate;
    ZaSurfaceCache* surface_cache;
    ZaHazardTracker* hazard_tracker;

    // Slab pools for hot objects
    FixedSlab<ZaCommandBufferState, 256> cb_slab;
    FixedSlab<ZaBufferState, 1024> buf_slab;
    FixedSlab<ZaTextureState, 1024> tex_slab;
    SpinLock translate_lock;
};

// ============================================================================
// Cross-Module Function Contracts (Implemented by Bees 1..5)
// ============================================================================

// --- Bee 1: src/vulkan/za_vk_engine.cpp ---
bool za_vk_engine_init(ZaDeviceState* dev);
void za_vk_engine_destroy(ZaDeviceState* dev);
bool za_vk_alloc_memory(ZaDeviceState* dev, const VkMemoryRequirements* reqs, uint32_t prop_flags, bool need_bda, bool host_map, ZaMemAlloc* out);
void za_vk_free_memory(ZaDeviceState* dev, ZaMemAlloc* alloc);
bool za_vk_create_buffer(ZaDeviceState* dev, uint64_t size, uint32_t vk_usage, uint32_t mem_props, bool host_map, ZaBufferState* out);
void za_vk_destroy_buffer(ZaDeviceState* dev, ZaBufferState* buf);
bool za_vk_create_image(ZaDeviceState* dev, const VkImageCreateInfo* ci, uint32_t mem_props, ZaTextureState* out);
void za_vk_destroy_image(ZaDeviceState* dev, ZaTextureState* tex);
bool za_vk_import_iosurface(ZaDeviceState* dev, uint32_t surface_id, uint32_t plane, uint32_t width, uint32_t height, uint32_t pitch, uint64_t alloc_size, uint32_t mtl_pixel_format, uint32_t mtl_usage, ZaTextureState* out);
uint32_t za_vk_mark_surface_dirty(ZaDeviceState* dev, uint32_t surface_id, uint32_t plane_flags);
uint32_t za_vk_alloc_bindless_sampled(ZaDeviceState* dev, VkImageView view);
void za_vk_free_bindless_sampled(ZaDeviceState* dev, uint32_t slot);
uint32_t za_vk_alloc_bindless_storage(ZaDeviceState* dev, VkImageView view);
void za_vk_free_bindless_storage(ZaDeviceState* dev, uint32_t slot);
uint32_t za_vk_alloc_bindless_sampler(ZaDeviceState* dev, VkSampler sampler);
void za_vk_free_bindless_sampler(ZaDeviceState* dev, uint32_t slot);
VkCommandBuffer za_vk_acquire_cmd_buffer(ZaDeviceState* dev);
void za_vk_recycle_cmd_buffer(ZaDeviceState* dev, VkCommandBuffer cmd);
uint64_t za_vk_submit_cmd_buffer(ZaDeviceState* dev, VkCommandBuffer cmd, const VkSemaphore* wait_sems, const uint64_t* wait_vals, uint32_t wait_count, const VkSemaphore* sig_sems, const uint64_t* sig_vals, uint32_t sig_count);
bool za_vk_wait_timeline(ZaDeviceState* dev, uint64_t value, uint64_t timeout_ns);
uint64_t za_vk_query_timeline(ZaDeviceState* dev);
VkDescriptorSet za_vk_alloc_stage_set(ZaDeviceState* dev, bool is_fragment);
void za_vk_reset_stage_pool(ZaDeviceState* dev);
VkFormat za_mtl_to_vk_format(uint32_t mtl_pixel_format);
uint32_t za_vk_format_bytes_per_pixel(VkFormat fmt);

// --- Bee 2: src/core/za_surface_cache.cpp, za_hazard.cpp, za_event_sync.cpp ---
bool za_surface_cache_init(ZaDeviceState* dev);
void za_surface_cache_destroy(ZaDeviceState* dev);
ZaSurfaceCacheEntry* za_surface_cache_lookup_or_insert(
    ZaDeviceState* dev, uint32_t surface_id, uint32_t plane,
    uint32_t width, uint32_t height, uint32_t pitch, uint64_t alloc_size,
    uint32_t mtl_pixel_format, uint32_t mtl_usage, bool* out_cache_hit);
void za_surface_cache_release_entry(ZaDeviceState* dev, ZaSurfaceCacheEntry* entry);
void za_surface_cache_evict(ZaDeviceState* dev, uint32_t surface_id);
void za_surface_write_busy_tag(void* iosurface_ref, uint32_t plane, uint64_t ready_ns, uint32_t flags);
bool za_surface_read_busy_tag(void* iosurface_ref, uint32_t plane, ZaBusyTag* out_tag);

bool za_hazard_init(ZaDeviceState* dev);
void za_hazard_destroy(ZaDeviceState* dev);
void za_surface_writer_register(ZaDeviceState* dev, uint32_t surface_id, ZaCommandBufferState* cb);
void za_surface_writer_unregister(ZaDeviceState* dev, ZaCommandBufferState* cb);
bool za_surface_has_pending_write(ZaDeviceState* dev, uint32_t surface_id);
void za_hazard_track_buffer(ZaCommandBufferState* cb, ZaBufferState* buf, bool is_write);
void za_hazard_track_texture(ZaCommandBufferState* cb, ZaTextureState* tex, bool is_write, VkImageLayout target_layout);
void za_hazard_flush_barriers(ZaCommandBufferState* cb);

ZaEventState* za_event_create(ZaDeviceState* dev);
void za_event_destroy(ZaDeviceState* dev, ZaEventState* ev);
ZaSharedEventState* za_shared_event_create(ZaDeviceState* dev, uint64_t initial_val);
void za_shared_event_destroy(ZaDeviceState* dev, ZaSharedEventState* ev);
void za_shared_event_signal(ZaSharedEventState* ev, uint64_t value);
bool za_shared_event_wait(ZaSharedEventState* ev, uint64_t value, uint64_t timeout_ms);
void za_shared_event_add_waiter(ZaSharedEventState* ev, uint64_t value, void (*cb)(void*, uint64_t), void* ctx);
ZaFenceState* za_fence_create(ZaDeviceState* dev);
void za_fence_destroy(ZaDeviceState* dev, ZaFenceState* f);
ZaResidencySetState* za_residency_set_create(ZaDeviceState* dev, uint32_t initial_cap);
void za_residency_set_destroy(ZaDeviceState* dev, ZaResidencySetState* rs);
bool za_residency_set_add(ZaResidencySetState* rs, uintptr_t obj);
void za_residency_set_remove(ZaResidencySetState* rs, uintptr_t obj);
void za_residency_set_clear(ZaResidencySetState* rs);
bool za_residency_set_contains(const ZaResidencySetState* rs, uintptr_t obj);

// --- Bee 3: src/core/za_render_enc.cpp, za_compute_enc.cpp, za_blit_enc.cpp ---
ZaRenderEncoderState* za_render_enc_begin(ZaCommandBufferState* cb, const ZaRenderPassDesc* desc);
void za_render_enc_end(ZaRenderEncoderState* enc);
void za_render_enc_set_pso(ZaRenderEncoderState* enc, ZaRenderPipelineState* pso);
void za_render_enc_set_dss(ZaRenderEncoderState* enc, ZaDepthStencilState* dss);
void za_render_enc_set_viewports(ZaRenderEncoderState* enc, const VkViewport* vps, uint32_t count);
void za_render_enc_set_scissors(ZaRenderEncoderState* enc, const VkRect2D* rects, uint32_t count);
void za_render_enc_set_cull(ZaRenderEncoderState* enc, uint32_t cull_mode);
void za_render_enc_set_front_face(ZaRenderEncoderState* enc, uint32_t front_face);
void za_render_enc_set_depth_bias(ZaRenderEncoderState* enc, float bias, float slope, float clamp);
void za_render_enc_set_blend_color(ZaRenderEncoderState* enc, float r, float g, float b, float a);
void za_render_enc_set_stencil_ref(ZaRenderEncoderState* enc, uint32_t front, uint32_t back);
void za_render_enc_set_buffer(ZaRenderEncoderState* enc, uint32_t stage, ZaBufferState* buf, uint64_t offset, uint32_t stride, uint32_t index);
void za_render_enc_set_bytes(ZaRenderEncoderState* enc, uint32_t stage, const void* bytes, uint32_t len, uint32_t stride, uint32_t index);
void za_render_enc_set_texture(ZaRenderEncoderState* enc, uint32_t stage, ZaTextureState* tex, uint32_t index);
void za_render_enc_set_sampler(ZaRenderEncoderState* enc, uint32_t stage, ZaSamplerState* samp, float lod_min, float lod_max, uint32_t index);
void za_render_enc_draw(ZaRenderEncoderState* enc, uint32_t prim_type, uint32_t vstart, uint32_t vcount, uint32_t inst_count, uint32_t base_inst);
void za_render_enc_draw_indexed(ZaRenderEncoderState* enc, uint32_t prim_type, uint32_t idx_count, uint32_t idx_type, ZaBufferState* idx_buf, uint64_t idx_offset, uint32_t inst_count, int32_t base_vertex, uint32_t base_inst);
void za_render_enc_draw_indirect(ZaRenderEncoderState* enc, uint32_t prim_type, ZaBufferState* ind_buf, uint64_t offset);
void za_render_enc_draw_indexed_indirect(ZaRenderEncoderState* enc, uint32_t prim_type, uint32_t idx_type, ZaBufferState* idx_buf, uint64_t idx_off, ZaBufferState* ind_buf, uint64_t ind_off);
void za_render_enc_flush_state(ZaRenderEncoderState* enc);

ZaComputeEncoderState* za_compute_enc_begin(ZaCommandBufferState* cb, uint32_t dispatch_type);
void za_compute_enc_end(ZaComputeEncoderState* enc);
void za_compute_enc_set_pso(ZaComputeEncoderState* enc, ZaComputePipelineState* pso);
void za_compute_enc_set_buffer(ZaComputeEncoderState* enc, ZaBufferState* buf, uint64_t offset, uint32_t stride, uint32_t index);
void za_compute_enc_set_bytes(ZaComputeEncoderState* enc, const void* bytes, uint32_t len, uint32_t index);
void za_compute_enc_set_texture(ZaComputeEncoderState* enc, ZaTextureState* tex, uint32_t index);
void za_compute_enc_set_sampler(ZaComputeEncoderState* enc, ZaSamplerState* samp, float lod_min, float lod_max, uint32_t index);
void za_compute_enc_set_tg_mem(ZaComputeEncoderState* enc, uint32_t length, uint32_t index);
void za_compute_enc_dispatch(ZaComputeEncoderState* enc, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t lx, uint32_t ly, uint32_t lz, bool threads_mode);
void za_compute_enc_dispatch_indirect(ZaComputeEncoderState* enc, ZaBufferState* ind_buf, uint64_t offset, uint32_t lx, uint32_t ly, uint32_t lz);
void za_compute_enc_flush_state(ZaComputeEncoderState* enc);

ZaBlitEncoderState* za_blit_enc_begin(ZaCommandBufferState* cb);
void za_blit_enc_end(ZaBlitEncoderState* enc);
void za_blit_copy_buffer(ZaBlitEncoderState* enc, ZaBufferState* src, uint64_t src_off, ZaBufferState* dst, uint64_t dst_off, uint64_t size);
void za_blit_fill_buffer(ZaBlitEncoderState* enc, ZaBufferState* dst, uint64_t offset, uint64_t size, uint8_t value);
void za_blit_copy_buffer_to_texture(ZaBlitEncoderState* enc, ZaBufferState* src, uint64_t src_off, uint32_t row_pitch, uint32_t img_pitch, uint32_t w, uint32_t h, uint32_t d, ZaTextureState* dst, uint32_t slice, uint32_t level, uint32_t ox, uint32_t oy, uint32_t oz);
void za_blit_copy_texture_to_buffer(ZaBlitEncoderState* enc, ZaTextureState* src, uint32_t slice, uint32_t level, uint32_t ox, uint32_t oy, uint32_t oz, uint32_t w, uint32_t h, uint32_t d, ZaBufferState* dst, uint64_t dst_off, uint32_t row_pitch, uint32_t img_pitch);
void za_blit_copy_texture(ZaBlitEncoderState* enc, ZaTextureState* src, uint32_t s_slice, uint32_t s_level, uint32_t sx, uint32_t sy, uint32_t sz, ZaTextureState* dst, uint32_t d_slice, uint32_t d_level, uint32_t dx, uint32_t dy, uint32_t dz, uint32_t w, uint32_t h, uint32_t d);

// --- Bee 4: src/core/za_resources.cpp, za_cmd_queue.cpp ---
ZaCommandQueueState* za_cmd_queue_create(ZaDeviceState* dev, uint32_t max_cb);
void za_cmd_queue_destroy(ZaDeviceState* dev, ZaCommandQueueState* q);
ZaCommandBufferState* za_cmd_buffer_create(ZaCommandQueueState* q, bool retained_refs, uint64_t error_opts);
void za_cmd_buffer_destroy(ZaCommandBufferState* cb);
void za_cmd_buffer_ensure_recording(ZaCommandBufferState* cb);
void za_cmd_buffer_enqueue(ZaCommandBufferState* cb);
void za_cmd_buffer_commit(ZaCommandBufferState* cb);
void za_cmd_buffer_wait_scheduled(ZaCommandBufferState* cb);
void za_cmd_buffer_wait_completed(ZaCommandBufferState* cb);
void za_cmd_buffer_add_scheduled_handler(ZaCommandBufferState* cb, ZaCbHandlerFn fn, void* ctx);
void za_cmd_buffer_add_completed_handler(ZaCommandBufferState* cb, ZaCbHandlerFn fn, void* ctx);
void za_cmd_buffer_record_written_surface(ZaCommandBufferState* cb, uint32_t surface_id, uint32_t plane);
uint64_t za_cmd_buffer_alloc_inline_bytes(ZaCommandBufferState* cb, const void* bytes, uint32_t len, void** out_cpu_ptr);
void za_cmd_buffer_encode_signal(ZaCommandBufferState* cb, ZaSharedEventState* ev, uint64_t value);
void za_cmd_buffer_encode_wait(ZaCommandBufferState* cb, ZaSharedEventState* ev, uint64_t value);
void za_cmd_buffer_present_surface(ZaCommandBufferState* cb, uint32_t surface_id, uint32_t plane);

ZaBufferState* za_buffer_create(ZaDeviceState* dev, uint64_t length, const void* init_bytes, uint32_t options, bool no_copy, void* dealloc_block, IOSurfaceRef iosurface);
void za_buffer_destroy(ZaBufferState* buf);
void za_buffer_did_modify_range(ZaBufferState* buf, uint64_t offset, uint64_t length);

ZaTextureState* za_texture_create(ZaDeviceState* dev, uint32_t tex_type, uint32_t pixel_format, uint32_t w, uint32_t h, uint32_t d, uint32_t mips, uint32_t samples, uint32_t array_len, uint32_t usage, uint32_t options, ZaHeapState* heap, uint64_t heap_offset);
ZaTextureState* za_texture_create_iosurface(ZaDeviceState* dev, uint32_t tex_type, uint32_t pixel_format, uint32_t w, uint32_t h, uint32_t usage, IOSurfaceRef iosurface, uint32_t plane);
ZaTextureState* za_texture_create_view(ZaTextureState* parent, uint32_t pixel_format, uint32_t tex_type, uint32_t base_mip, uint32_t mip_count, uint32_t base_slice, uint32_t slice_count);
ZaTextureState* za_texture_create_from_buffer(ZaBufferState* buf, uint32_t tex_type, uint32_t pixel_format, uint32_t w, uint32_t h, uint64_t offset, uint64_t bytes_per_row);
void za_texture_destroy(ZaTextureState* tex);
void za_texture_replace_region(ZaTextureState* tex, uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint32_t h, uint32_t d, uint32_t level, uint32_t slice, const void* bytes, uint64_t bytes_per_row, uint64_t bytes_per_image);
void za_texture_get_bytes(ZaTextureState* tex, void* out_bytes, uint64_t bytes_per_row, uint64_t bytes_per_image, uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint32_t h, uint32_t d, uint32_t level, uint32_t slice);

ZaHeapState* za_heap_create(ZaDeviceState* dev, uint64_t size, uint32_t type, uint32_t options);
void za_heap_destroy(ZaHeapState* heap);
ZaSamplerState* za_sampler_create(ZaDeviceState* dev, const VkSamplerCreateInfo* ci);
void za_sampler_destroy(ZaSamplerState* samp);
ZaDepthStencilState* za_dss_create(ZaDeviceState* dev, const ZaDepthStencilState* tmpl);
void za_dss_destroy(ZaDepthStencilState* dss);

// --- Bee 5: src/core/za_device.cpp, za_pipeline.cpp ---
ZaDeviceState* za_device_create(uint64_t registry_id);
void za_device_destroy(ZaDeviceState* dev);
bool za_translate_init(ZaDeviceState* dev);
void za_translate_destroy(ZaDeviceState* dev);
bool za_validate_air_bitcode(const void* data, size_t len);
ZaLibraryState* za_library_create_from_data(ZaDeviceState* dev, const void* data, size_t len, char* err_buf, size_t err_len);
void za_library_destroy(ZaLibraryState* lib);
uint32_t za_library_list_functions(ZaLibraryState* lib, ZaFuncEntry* out_entries, uint32_t max_entries);
ZaFunctionState* za_library_create_function(ZaLibraryState* lib, const char* name, const uint32_t* fc_indices, const uint32_t* fc_sizes, const uint8_t* const* fc_payloads, uint32_t fc_count, char* err_buf, size_t err_len);
void za_function_destroy(ZaFunctionState* fn);
ZaComputePipelineState* za_compute_pso_create(ZaDeviceState* dev, ZaFunctionState* fn, char* err_buf, size_t err_len);
void za_compute_pso_destroy(ZaComputePipelineState* pso);
ZaRenderPipelineState* za_render_pso_create(ZaDeviceState* dev, ZaFunctionState* vert_fn, ZaFunctionState* frag_fn, const uint32_t* color_formats, uint32_t color_count, uint32_t depth_format, uint32_t stencil_format, uint32_t sample_count, char* err_buf, size_t err_len);
void za_render_pso_destroy(ZaRenderPipelineState* pso);

} // namespace zenada

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>

@interface MTLIOAccelDevice : NSObject
- (instancetype)initWithAcceleratorPort:(mach_port_t)port;
- (id<MTLLibrary>)newLibraryWithSource:(NSString *)source
                               options:(MTLCompileOptions *)options
                                 error:(NSError **)error;
- (void)newLibraryWithSource:(NSString *)source
                     options:(MTLCompileOptions *)options
           completionHandler:(MTLNewLibraryCompletionHandler)completionHandler;
@end

__attribute__((visibility("default")))
@interface NVMTLDevice : MTLIOAccelDevice <MTLDevice>
- (zenada::ZaDeviceState *)zaState;
@end

@interface NVMTLCommandQueue : NSObject <MTLCommandQueue>
- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaCommandQueueState *)state;
- (zenada::ZaCommandQueueState *)zaState;
@end

@interface NVMTLCommandBuffer : NSObject <MTLCommandBuffer>
- (instancetype)initWithQueue:(NVMTLCommandQueue *)queue state:(zenada::ZaCommandBufferState *)state;
- (zenada::ZaCommandBufferState *)zaState;
- (NVMTLDevice *)zaDevice;
@end

@interface NVMTLBuffer : NSObject <MTLBuffer>
- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaBufferState *)state;
- (zenada::ZaBufferState *)zaState;
@end

@interface NVMTLTexture : NSObject <MTLTexture>
- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaTextureState *)state;
- (zenada::ZaTextureState *)zaState;
@end

@interface NVMTLHeap : NSObject <MTLHeap>
- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaHeapState *)state;
- (zenada::ZaHeapState *)zaState;
@end

@interface NVMTLSamplerState : NSObject <MTLSamplerState>
- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaSamplerState *)state label:(NSString *)label;
- (zenada::ZaSamplerState *)zaState;
@end

@interface NVMTLDepthStencilState : NSObject <MTLDepthStencilState>
- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaDepthStencilState *)state label:(NSString *)label;
- (zenada::ZaDepthStencilState *)zaState;
@end

@interface NVMTLEvent : NSObject <MTLEvent>
- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaEventState *)state;
- (zenada::ZaEventState *)zaState;
@end

@interface NVMTLSharedEvent : NSObject <MTLSharedEvent>
- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaSharedEventState *)state;
- (zenada::ZaSharedEventState *)zaState;
@end

@interface NVMTLFence : NSObject <MTLFence>
- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaFenceState *)state;
- (zenada::ZaFenceState *)zaState;
@end

API_AVAILABLE(macos(15.0))
@interface NVMTLResidencySet : NSObject <MTLResidencySet>
- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaResidencySetState *)state label:(NSString *)label;
- (zenada::ZaResidencySetState *)zaState;
@end

@interface NVMTLRenderCommandEncoder : NSObject <MTLRenderCommandEncoder>
- (instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)cb state:(zenada::ZaRenderEncoderState *)state;
@end

@interface NVMTLParallelRenderCommandEncoder : NSObject <MTLParallelRenderCommandEncoder>
- (instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)cb descriptor:(MTLRenderPassDescriptor *)descriptor;
@end

@interface NVMTLComputeCommandEncoder : NSObject <MTLComputeCommandEncoder>
- (instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)cb state:(zenada::ZaComputeEncoderState *)state;
@end

@interface NVMTLBlitCommandEncoder : NSObject <MTLBlitCommandEncoder>
- (instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)cb state:(zenada::ZaBlitEncoderState *)state;
@end

@interface NVMTLResourceStateCommandEncoder : NSObject <MTLResourceStateCommandEncoder>
- (instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)cb;
@end

@interface NVMTLAccelerationStructureCommandEncoder : NSObject <MTLAccelerationStructureCommandEncoder>
- (instancetype)initWithCommandBuffer:(NVMTLCommandBuffer *)cb;
@end

@interface NVMTLLibrary : NSObject <MTLLibrary>
- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaLibraryState *)state label:(NSString *)label;
- (zenada::ZaLibraryState *)zaState;
@end

@interface NVMTLFunction : NSObject <MTLFunction>
- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaFunctionState *)state;
- (zenada::ZaFunctionState *)zaState;
@end

@interface NVMTLFunctionHandle : NSObject <MTLFunctionHandle>
- (instancetype)initWithDevice:(NVMTLDevice *)device name:(NSString *)name functionType:(MTLFunctionType)type gpuResourceID:(MTLResourceID)rid;
@end

@interface NVMTLRenderPipelineState : NSObject <MTLRenderPipelineState>
- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaRenderPipelineState *)state label:(NSString *)label;
- (zenada::ZaRenderPipelineState *)zaState;
@end

@interface NVMTLComputePipelineState : NSObject <MTLComputePipelineState>
- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaComputePipelineState *)state label:(NSString *)label;
- (zenada::ZaComputePipelineState *)zaState;
@end

@interface NVMTLArgumentEncoder : NSObject <MTLArgumentEncoder>
- (instancetype)initWithDevice:(NVMTLDevice *)device arguments:(NSArray<MTLArgumentDescriptor *> *)arguments;
@end

@interface NVMTLIndirectCommandBuffer : NSObject <MTLIndirectCommandBuffer>
- (instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLIndirectCommandBufferDescriptor *)descriptor maxCommandCount:(NSUInteger)maxCount options:(MTLResourceOptions)options;
@end

@interface NVMTLAccelerationStructure : NVMTLBuffer <MTLAccelerationStructure>
- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaBufferState *)state size:(NSUInteger)size;
@end

@interface NVMTLVisibleFunctionTable : NSObject <MTLVisibleFunctionTable>
- (instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLVisibleFunctionTableDescriptor *)descriptor;
@end

@interface NVMTLIntersectionFunctionTable : NSObject <MTLIntersectionFunctionTable>
- (instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLIntersectionFunctionTableDescriptor *)descriptor;
@end

@interface NVMTLBinaryArchive : NSObject <MTLBinaryArchive>
- (instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLBinaryArchiveDescriptor *)descriptor;
@end

@interface NVMTLDynamicLibrary : NSObject <MTLDynamicLibrary>
- (instancetype)initWithDevice:(NVMTLDevice *)device library:(id<MTLLibrary>)library installName:(NSString *)installName;
@end

@interface NVMTLCounter : NSObject <MTLCounter>
- (instancetype)initWithName:(NSString *)name;
@end

@interface NVMTLCounterSet : NSObject <MTLCounterSet>
- (instancetype)initWithName:(NSString *)name counters:(NSArray<id<MTLCounter>> *)counters;
@end

@interface NVMTLCounterSampleBuffer : NSObject <MTLCounterSampleBuffer>
- (instancetype)initWithDevice:(NVMTLDevice *)device descriptor:(MTLCounterSampleBufferDescriptor *)descriptor;
@end

#endif

