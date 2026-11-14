#include "za_driver_state.hpp"

#include <stdio.h>
#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <IOSurface/IOSurfaceRef.h>
#endif

namespace zenada {

namespace {

constexpr uint64_t kBucketEmpty = UINT64_MAX;
constexpr uint64_t kBucketTombstone = UINT64_MAX - 1ULL;
constexpr uint64_t kCacheExtMagic = 0x5A41534345585431ULL; // 'ZASCEXT1'

struct alignas(64) ZaSurfaceCacheExt {
    ZaSurfaceCache base;
    uint64_t magic;
    ZaMemAlloc allocs[ZA_SCACHE_CAP];
    VkImageView storage_views[ZA_SCACHE_CAP];
    uint32_t free_next[ZA_SCACHE_CAP];
    uint32_t free_head;
    uint32_t tombstone_count;
};

static_assert(offsetof(ZaSurfaceCacheExt, base) == 0, "base must be at offset 0");

inline ZaSurfaceCacheExt* get_cache_ext(ZaSurfaceCache* c) noexcept {
    if (!c) return nullptr;
    ZaSurfaceCacheExt* ext = reinterpret_cast<ZaSurfaceCacheExt*>(c);
    return (ext->magic == kCacheExtMagic) ? ext : nullptr;
}

inline void fill_buckets_empty(ZaSurfaceCache* cache) noexcept {
    const __m512i empty_keys = _mm512_set1_epi64(static_cast<long long>(kBucketEmpty));
    const __m512i empty_idx = _mm512_set1_epi32(-1);
    for (uint32_t b = 0; b < ZA_SCACHE_BUCKETS; ++b) {
        _mm512_storeu_si512(cache->buckets[b].keys, empty_keys);
        _mm512_storeu_si512(cache->buckets[b].entry_indices, empty_idx);
    }
}

inline void lru_remove(ZaSurfaceCache* cache, uint32_t idx) noexcept {
    ZaSurfaceCacheEntry& e = cache->entries[idx];
    const uint32_t p = e.lru_prev;
    const uint32_t n = e.lru_next;
    if (p != UINT32_MAX) {
        cache->entries[p].lru_next = n;
    } else if (cache->lru_head == idx) {
        cache->lru_head = n;
    }
    if (n != UINT32_MAX) {
        cache->entries[n].lru_prev = p;
    } else if (cache->lru_tail == idx) {
        cache->lru_tail = p;
    }
    e.lru_prev = UINT32_MAX;
    e.lru_next = UINT32_MAX;
}

inline void lru_push_front(ZaSurfaceCache* cache, uint32_t idx) noexcept {
    ZaSurfaceCacheEntry& e = cache->entries[idx];
    e.lru_prev = UINT32_MAX;
    e.lru_next = cache->lru_head;
    if (cache->lru_head != UINT32_MAX) {
        cache->entries[cache->lru_head].lru_prev = idx;
    } else {
        cache->lru_tail = idx;
    }
    cache->lru_head = idx;
}

inline void lru_bump(ZaSurfaceCache* cache, uint32_t idx) noexcept {
    if (cache->lru_head == idx) return;
    lru_remove(cache, idx);
    lru_push_front(cache, idx);
}

inline void destroy_entry_vk_resources(ZaDeviceState* dev, ZaSurfaceCacheExt* ext, uint32_t idx) noexcept {
    ZaSurfaceCacheEntry& e = ext->base.entries[idx];
    const bool has_vk = (e.vk_image != VK_NULL_HANDLE ||
                         e.vk_image_view != VK_NULL_HANDLE ||
                         e.vk_memory != VK_NULL_HANDLE ||
                         e.bindless_sampled_slot != 0 ||
                         e.bindless_storage_slot != 0 ||
                         ext->storage_views[idx] != VK_NULL_HANDLE);
    if (has_vk && dev) {
        ZaTextureState tmp{};
        tmp.dev = dev;
        tmp.vk_image = e.vk_image;
        tmp.vk_image_view = e.vk_image_view;
        tmp.vk_storage_view = ext->storage_views[idx];
        tmp.alloc = ext->allocs[idx];
        if (tmp.alloc.memory == VK_NULL_HANDLE && e.vk_memory != VK_NULL_HANDLE) {
            tmp.alloc.memory = e.vk_memory;
            tmp.alloc.size = e.alloc_size;
            tmp.alloc.dedicated = true;
        }
        tmp.bindless_sampled_slot = e.bindless_sampled_slot;
        tmp.bindless_storage_slot = e.bindless_storage_slot;
        tmp.owns_vk_image = true;
        za_vk_destroy_image(dev, &tmp);
    }
    e.vk_image = VK_NULL_HANDLE;
    e.vk_image_view = VK_NULL_HANDLE;
    e.vk_memory = VK_NULL_HANDLE;
    e.bindless_sampled_slot = 0;
    e.bindless_storage_slot = 0;
    e.zero_copy = false;
    ext->storage_views[idx] = VK_NULL_HANDLE;
    memset(&ext->allocs[idx], 0, sizeof(ZaMemAlloc));
}

inline void rehash_buckets(ZaSurfaceCacheExt* ext) noexcept {
    ZaSurfaceCache* cache = &ext->base;
    fill_buckets_empty(cache);
    ext->tombstone_count = 0;
    for (uint32_t i = 0; i < ZA_SCACHE_CAP; ++i) {
        if (!cache->entries[i].valid) continue;
        const uint64_t key = cache->entries[i].key;
        const uint32_t start = static_cast<uint32_t>(za_fnv1a_u64(key)) & (ZA_SCACHE_BUCKETS - 1u);
        for (uint32_t step = 0; step < ZA_SCACHE_BUCKETS; ++step) {
            const uint32_t b = (start + step) & (ZA_SCACHE_BUCKETS - 1u);
            const uint8_t empty_mask = za_avx512_probe8_u64(cache->buckets[b].keys, kBucketEmpty);
            if (empty_mask != 0) {
                const uint32_t way = static_cast<uint32_t>(__builtin_ctz(empty_mask));
                cache->buckets[b].keys[way] = key;
                cache->buckets[b].entry_indices[way] = i;
                break;
            }
        }
    }
}

inline bool insert_bucket_key(ZaSurfaceCacheExt* ext, uint64_t key, uint32_t entry_idx) noexcept {
    ZaSurfaceCache* cache = &ext->base;
    const uint32_t start = static_cast<uint32_t>(za_fnv1a_u64(key)) & (ZA_SCACHE_BUCKETS - 1u);
    uint32_t first_tomb_b = UINT32_MAX;
    uint32_t first_tomb_w = 0;

    for (uint32_t step = 0; step < ZA_SCACHE_BUCKETS; ++step) {
        const uint32_t b = (start + step) & (ZA_SCACHE_BUCKETS - 1u);
        if (first_tomb_b == UINT32_MAX) {
            const uint8_t tomb_mask = za_avx512_probe8_u64(cache->buckets[b].keys, kBucketTombstone);
            if (tomb_mask != 0) {
                first_tomb_b = b;
                first_tomb_w = static_cast<uint32_t>(__builtin_ctz(tomb_mask));
            }
        }
        const uint8_t empty_mask = za_avx512_probe8_u64(cache->buckets[b].keys, kBucketEmpty);
        if (empty_mask != 0) {
            if (first_tomb_b != UINT32_MAX) {
                cache->buckets[first_tomb_b].keys[first_tomb_w] = key;
                cache->buckets[first_tomb_b].entry_indices[first_tomb_w] = entry_idx;
                if (ext->tombstone_count > 0) --ext->tombstone_count;
            } else {
                const uint32_t way = static_cast<uint32_t>(__builtin_ctz(empty_mask));
                cache->buckets[b].keys[way] = key;
                cache->buckets[b].entry_indices[way] = entry_idx;
            }
            return true;
        }
    }
    if (first_tomb_b != UINT32_MAX) {
        cache->buckets[first_tomb_b].keys[first_tomb_w] = key;
        cache->buckets[first_tomb_b].entry_indices[first_tomb_w] = entry_idx;
        if (ext->tombstone_count > 0) --ext->tombstone_count;
        return true;
    }
    return false;
}

inline void remove_bucket_key(ZaSurfaceCacheExt* ext, uint64_t key, uint32_t entry_idx) noexcept {
    ZaSurfaceCache* cache = &ext->base;
    const uint32_t start = static_cast<uint32_t>(za_fnv1a_u64(key)) & (ZA_SCACHE_BUCKETS - 1u);
    for (uint32_t step = 0; step < ZA_SCACHE_BUCKETS; ++step) {
        const uint32_t b = (start + step) & (ZA_SCACHE_BUCKETS - 1u);
        uint8_t hit = za_avx512_probe8_u64(cache->buckets[b].keys, key);
        while (hit) {
            const uint32_t way = static_cast<uint32_t>(__builtin_ctz(hit));
            hit &= static_cast<uint8_t>(hit - 1u);
            if (cache->buckets[b].entry_indices[way] == entry_idx) {
                cache->buckets[b].keys[way] = kBucketTombstone;
                cache->buckets[b].entry_indices[way] = UINT32_MAX;
                ++ext->tombstone_count;
                if (ext->tombstone_count >= 256u) {
                    rehash_buckets(ext);
                }
                return;
            }
        }
        if (za_avx512_probe8_u64(cache->buckets[b].keys, kBucketEmpty) != 0) {
            return;
        }
    }
}

inline uint32_t alloc_entry_slot(ZaDeviceState* dev, ZaSurfaceCacheExt* ext) noexcept {
    ZaSurfaceCache* cache = &ext->base;
    if (ext->free_head != UINT32_MAX) {
        const uint32_t idx = ext->free_head;
        ext->free_head = ext->free_next[idx];
        ext->free_next[idx] = UINT32_MAX;
        return idx;
    }

    // Evict least-recently-used unreferenced entry from lru_tail
    uint32_t cur = cache->lru_tail;
    while (cur != UINT32_MAX) {
        ZaSurfaceCacheEntry& e = cache->entries[cur];
        const uint32_t prev = e.lru_prev;
        if (e.valid && e.ref_count == 0) {
            remove_bucket_key(ext, e.key, cur);
            lru_remove(cache, cur);
            destroy_entry_vk_resources(dev, ext, cur);
            e.valid = false;
            e.key = 0;
            if (cache->active_count > 0) --cache->active_count;
            return cur;
        }
        cur = prev;
    }
    return UINT32_MAX;
}

inline void free_entry_slot(ZaSurfaceCacheExt* ext, uint32_t idx) noexcept {
    ext->free_next[idx] = ext->free_head;
    ext->free_head = idx;
}

inline bool import_surface_into_entry(
    ZaDeviceState* dev, ZaSurfaceCacheExt* ext, uint32_t idx,
    uint32_t surface_id, uint32_t plane,
    uint32_t width, uint32_t height, uint32_t pitch, uint64_t alloc_size,
    uint32_t mtl_pixel_format, uint32_t mtl_usage) noexcept {

    ZaSurfaceCacheEntry& e = ext->base.entries[idx];
    ZaTextureState tmp{};
    const bool ok = za_vk_import_iosurface(
        dev, surface_id, plane, width, height, pitch, alloc_size,
        mtl_pixel_format, mtl_usage, &tmp);

    if (!ok && dev->vk_engine.vulkan_ready && !dev->vk_engine.headless_fallback) {
        return false;
    }

    e.key = (static_cast<uint64_t>(surface_id) << 32) | static_cast<uint64_t>(plane);
    e.surface_id = surface_id;
    e.plane = plane;
    e.width = width;
    e.height = height;
    e.pitch = pitch;
    e.pixel_format = mtl_pixel_format;
    e.alloc_size = alloc_size;
    if (ok) {
        e.vk_image = tmp.vk_image;
        e.vk_image_view = tmp.vk_image_view;
        e.vk_memory = tmp.alloc.memory;
        e.bindless_sampled_slot = tmp.bindless_sampled_slot;
        e.bindless_storage_slot = tmp.bindless_storage_slot;
        e.zero_copy = (tmp.alloc.dedicated && tmp.alloc.memory != VK_NULL_HANDLE);
        ext->allocs[idx] = tmp.alloc;
        ext->storage_views[idx] = tmp.vk_storage_view;
    } else {
        e.vk_image = VK_NULL_HANDLE;
        e.vk_image_view = VK_NULL_HANDLE;
        e.vk_memory = VK_NULL_HANDLE;
        e.bindless_sampled_slot = 0;
        e.bindless_storage_slot = 0;
        e.zero_copy = false;
        memset(&ext->allocs[idx], 0, sizeof(ZaMemAlloc));
        ext->storage_views[idx] = VK_NULL_HANDLE;
    }
    e.last_used_ns = za_now_ns();
    e.valid = true;
    return true;
}

} // namespace

bool za_surface_cache_init(ZaDeviceState* dev) {
    if (!dev) return false;
    if (dev->surface_cache && dev->surface_cache->initialized) {
        return true;
    }

    ZaSurfaceCacheExt* ext = static_cast<ZaSurfaceCacheExt*>(
        za_zalloc_aligned(sizeof(ZaSurfaceCacheExt), ZA_CACHE_LINE));
    if (!ext) return false;

    ext->magic = kCacheExtMagic;
    ZaSurfaceCache* cache = &ext->base;
    cache->lock.init();
    fill_buckets_empty(cache);
    cache->lru_head = UINT32_MAX;
    cache->lru_tail = UINT32_MAX;
    cache->active_count = 0;
    ext->tombstone_count = 0;

    for (uint32_t i = 0; i < ZA_SCACHE_CAP; ++i) {
        cache->entries[i].lru_prev = UINT32_MAX;
        cache->entries[i].lru_next = UINT32_MAX;
        cache->entries[i].valid = false;
        cache->entries[i].ref_count = 0;
        ext->free_next[i] = (i + 1u < ZA_SCACHE_CAP) ? (i + 1u) : UINT32_MAX;
    }
    ext->free_head = 0;
    cache->initialized = true;
    dev->surface_cache = cache;
    return true;
}

void za_surface_cache_destroy(ZaDeviceState* dev) {
    if (!dev || !dev->surface_cache) return;
    ZaSurfaceCache* cache = dev->surface_cache;
    ZaSurfaceCacheExt* ext = get_cache_ext(cache);

    {
        SpinGuard g(cache->lock);
        if (ext) {
            for (uint32_t i = 0; i < ZA_SCACHE_CAP; ++i) {
                if (cache->entries[i].valid) {
                    destroy_entry_vk_resources(dev, ext, i);
                    cache->entries[i].valid = false;
                }
            }
        }
        cache->lru_head = UINT32_MAX;
        cache->lru_tail = UINT32_MAX;
        cache->active_count = 0;
        cache->initialized = false;
    }

    dev->surface_cache = nullptr;
    za_free_aligned(cache);
}

ZaSurfaceCacheEntry* za_surface_cache_lookup_or_insert(
    ZaDeviceState* dev, uint32_t surface_id, uint32_t plane,
    uint32_t width, uint32_t height, uint32_t pitch, uint64_t alloc_size,
    uint32_t mtl_pixel_format, uint32_t mtl_usage, bool* out_cache_hit) {

    if (out_cache_hit) *out_cache_hit = false;
    if (!dev) return nullptr;
    if (!dev->surface_cache && !za_surface_cache_init(dev)) {
        return nullptr;
    }

    ZaSurfaceCache* cache = dev->surface_cache;
    ZaSurfaceCacheExt* ext = get_cache_ext(cache);
    if (!ext || !cache->initialized) return nullptr;

    const uint64_t key = (static_cast<uint64_t>(surface_id) << 32) | static_cast<uint64_t>(plane);
    const uint32_t start_bucket = static_cast<uint32_t>(za_fnv1a_u64(key)) & (ZA_SCACHE_BUCKETS - 1u);

    SpinGuard g(cache->lock);

    // 1. AVX-512 8-way open-addressed probe
    for (uint32_t step = 0; step < ZA_SCACHE_BUCKETS; ++step) {
        const uint32_t b = (start_bucket + step) & (ZA_SCACHE_BUCKETS - 1u);
        const ZaSurfaceCacheBucket& bkt = cache->buckets[b];
        uint8_t hit_mask = za_avx512_probe8_u64(bkt.keys, key);
        while (hit_mask != 0) {
            const uint32_t way = static_cast<uint32_t>(__builtin_ctz(hit_mask));
            hit_mask &= static_cast<uint8_t>(hit_mask - 1u);
            const uint32_t idx = bkt.entry_indices[way];
            if (idx >= ZA_SCACHE_CAP) continue;
            ZaSurfaceCacheEntry& entry = cache->entries[idx];
            if (!entry.valid || entry.key != key) continue;

            // Verify geometry & format match; re-import if changed
            if (entry.width == width &&
                entry.height == height &&
                entry.pitch == pitch &&
                entry.pixel_format == mtl_pixel_format) {
                ++entry.ref_count;
                entry.last_used_ns = za_now_ns();
                lru_bump(cache, idx);
                if (out_cache_hit) *out_cache_hit = true;
                return &entry;
            }

            // Geometry or format changed: destroy old VkImage and re-import
            destroy_entry_vk_resources(dev, ext, idx);
            if (!import_surface_into_entry(dev, ext, idx, surface_id, plane,
                                           width, height, pitch, alloc_size,
                                           mtl_pixel_format, mtl_usage)) {
                remove_bucket_key(ext, key, idx);
                lru_remove(cache, idx);
                entry.valid = false;
                entry.ref_count = 0;
                free_entry_slot(ext, idx);
                if (cache->active_count > 0) --cache->active_count;
                return nullptr;
            }
            ++entry.ref_count;
            lru_bump(cache, idx);
            if (out_cache_hit) *out_cache_hit = false;
            return &entry;
        }

        if (za_avx512_probe8_u64(bkt.keys, kBucketEmpty) != 0) {
            break;
        }
    }

    // 2. Cache miss: allocate (or LRU-evict) an entry slot and import
    const uint32_t idx = alloc_entry_slot(dev, ext);
    if (idx == UINT32_MAX) {
        return nullptr;
    }

    ZaSurfaceCacheEntry& entry = cache->entries[idx];
    entry.ref_count = 0;
    entry.lru_prev = UINT32_MAX;
    entry.lru_next = UINT32_MAX;

    if (!import_surface_into_entry(dev, ext, idx, surface_id, plane,
                                   width, height, pitch, alloc_size,
                                   mtl_pixel_format, mtl_usage)) {
        entry.valid = false;
        free_entry_slot(ext, idx);
        return nullptr;
    }

    if (!insert_bucket_key(ext, key, idx)) {
        rehash_buckets(ext);
        if (!insert_bucket_key(ext, key, idx)) {
            destroy_entry_vk_resources(dev, ext, idx);
            entry.valid = false;
            free_entry_slot(ext, idx);
            return nullptr;
        }
    }

    entry.ref_count = 1u;
    lru_push_front(cache, idx);
    ++cache->active_count;
    if (out_cache_hit) *out_cache_hit = false;
    return &entry;
}

void za_surface_cache_release_entry(ZaDeviceState* dev, ZaSurfaceCacheEntry* entry) {
    if (!dev || !dev->surface_cache || !entry) return;
    ZaSurfaceCache* cache = dev->surface_cache;
    SpinGuard g(cache->lock);
    const uintptr_t base = reinterpret_cast<uintptr_t>(cache->entries);
    const uintptr_t ptr = reinterpret_cast<uintptr_t>(entry);
    const uintptr_t end = base + sizeof(ZaSurfaceCacheEntry) * ZA_SCACHE_CAP;
    if (ptr < base || ptr >= end) return;
    if (entry->valid && entry->ref_count > 0) {
        --entry->ref_count;
    }
}

void za_surface_cache_evict(ZaDeviceState* dev, uint32_t surface_id) {
    if (!dev || !dev->surface_cache) return;
    ZaSurfaceCache* cache = dev->surface_cache;
    ZaSurfaceCacheExt* ext = get_cache_ext(cache);
    if (!ext || !cache->initialized) return;

    SpinGuard g(cache->lock);
    const __m512i target_hi = _mm512_set1_epi64(static_cast<long long>(surface_id));
    bool removed_any = false;

    for (uint32_t b = 0; b < ZA_SCACHE_BUCKETS; ++b) {
        const __m512i vk = _mm512_loadu_si512(cache->buckets[b].keys);
        const __m512i hi = _mm512_srli_epi64(vk, 32);
        uint8_t match = static_cast<uint8_t>(_mm512_cmpeq_epi64_mask(hi, target_hi));
        while (match != 0) {
            const uint32_t way = static_cast<uint32_t>(__builtin_ctz(match));
            match &= static_cast<uint8_t>(match - 1u);
            const uint64_t k = cache->buckets[b].keys[way];
            if (k >= kBucketTombstone) continue;
            const uint32_t idx = cache->buckets[b].entry_indices[way];
            if (idx >= ZA_SCACHE_CAP) continue;
            ZaSurfaceCacheEntry& e = cache->entries[idx];
            if (!e.valid || e.surface_id != surface_id) continue;

            cache->buckets[b].keys[way] = kBucketTombstone;
            cache->buckets[b].entry_indices[way] = UINT32_MAX;
            ++ext->tombstone_count;

            lru_remove(cache, idx);
            destroy_entry_vk_resources(dev, ext, idx);
            e.valid = false;
            e.ref_count = 0;
            e.key = 0;
            free_entry_slot(ext, idx);
            if (cache->active_count > 0) --cache->active_count;
            removed_any = true;
        }
    }

    if (removed_any && ext->tombstone_count >= 256u) {
        rehash_buckets(ext);
    }
}

void za_surface_write_busy_tag(void* iosurface_ref, uint32_t plane, uint64_t ready_ns, uint32_t flags) {
#ifdef __APPLE__
    if (!iosurface_ref) return;
    IOSurfaceRef surf = static_cast<IOSurfaceRef>(iosurface_ref);

    char key_buf[32];
    snprintf(key_buf, sizeof(key_buf), "NVMTLBusyAt:p%u", plane);
    CFStringRef key = CFStringCreateWithCString(kCFAllocatorDefault, key_buf, kCFStringEncodingASCII);
    if (!key) return;

    ZaBusyTag tag{};
    tag.magic = ZA_BUSY_TAG_MAGIC;
    tag.ready_ns = ready_ns;
    tag.writer_pid = static_cast<uint32_t>(getpid());
    tag.flags = flags;

    CFDataRef data = CFDataCreate(
        kCFAllocatorDefault,
        reinterpret_cast<const UInt8*>(&tag),
        static_cast<CFIndex>(sizeof(ZaBusyTag)));
    if (data) {
        IOSurfaceSetValue(surf, key, data);
        CFRelease(data);
    }
    CFRelease(key);
#else
    (void)iosurface_ref;
    (void)plane;
    (void)ready_ns;
    (void)flags;
#endif
}

bool za_surface_read_busy_tag(void* iosurface_ref, uint32_t plane, ZaBusyTag* out_tag) {
#ifdef __APPLE__
    if (!iosurface_ref || !out_tag) return false;
    IOSurfaceRef surf = static_cast<IOSurfaceRef>(iosurface_ref);

    char key_buf[32];
    snprintf(key_buf, sizeof(key_buf), "NVMTLBusyAt:p%u", plane);
    CFStringRef key = CFStringCreateWithCString(kCFAllocatorDefault, key_buf, kCFStringEncodingASCII);
    if (!key) return false;

    CFTypeRef val = IOSurfaceCopyValue(surf, key);
    CFRelease(key);
    if (!val) return false;

    bool ok = false;
    if (CFGetTypeID(val) == CFDataGetTypeID()) {
        CFDataRef data = static_cast<CFDataRef>(val);
        if (CFDataGetLength(data) == static_cast<CFIndex>(sizeof(ZaBusyTag))) {
            ZaBusyTag tmp{};
            CFDataGetBytes(data, CFRangeMake(0, static_cast<CFIndex>(sizeof(ZaBusyTag))),
                           reinterpret_cast<UInt8*>(&tmp));
            if (tmp.magic == ZA_BUSY_TAG_MAGIC) {
                *out_tag = tmp;
                ok = true;
            }
        }
    }
    CFRelease(val);
    return ok;
#else
    (void)iosurface_ref;
    (void)plane;
    (void)out_tag;
    return false;
#endif
}

} // namespace zenada
