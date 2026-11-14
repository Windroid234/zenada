#pragma once

#include <immintrin.h>
#include <mach/mach_time.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <atomic>
#include <new>

// ============================================================================
// ZenAda Hardware & Architectural Constants (Zen 4 + AD107M RTX 4050 Tahoe)
// ============================================================================

#define ZA_CACHE_LINE 64u
#define ZA_CPU_THREADS 12u
#define ZA_GPU_VENDOR_ID 0x10DEu
#define ZA_GPU_DEVICE_ID 0x28E1u
#define ZA_GPU_REVISION_ID 0xA1u
#define ZA_GPU_SM_COUNT 24u
#define ZA_GPU_WARP_SIZE 32u
#define ZA_GPU_VRAM_BYTES 6442450944ULL
#define ZA_GPU_VRAM_MB 6144u
#define ZA_GPU_BAR1_MB 8192u
#define ZA_GPU_MAX_THREADS_PER_TG 1024u
#define ZA_GPU_MAX_TG_MEM_BYTES 32768u
#define ZA_GPU_MAX_TEX_LAYERS 2048u
#define ZA_GPU_SPARSE_TILE_BYTES 65536u
#define ZA_GPU_TIMESTAMP_FREQ_HZ 1000000000ULL

// ============================================================================
// Aligned Allocation & Hidden Inline operator new/delete (-nostdlib++ safe)
// ============================================================================

namespace zenada {

inline void* za_alloc_aligned(size_t size, size_t alignment = ZA_CACHE_LINE) noexcept {
    if (alignment < ZA_CACHE_LINE) {
        alignment = ZA_CACHE_LINE;
    }
    if ((alignment & (alignment - 1)) != 0) {
        size_t p2 = ZA_CACHE_LINE;
        while (p2 < alignment) p2 <<= 1;
        alignment = p2;
    }
    if (size == 0) {
        size = alignment;
    }
    size_t rounded = (size + alignment - 1) & ~(alignment - 1);
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, rounded) != 0) {
        return nullptr;
    }
    return ptr;
}

inline void* za_zalloc_aligned(size_t size, size_t alignment = ZA_CACHE_LINE) noexcept {
    void* ptr = za_alloc_aligned(size, alignment);
    if (ptr) {
        memset(ptr, 0, size == 0 ? alignment : size);
    }
    return ptr;
}

inline void za_free_aligned(void* ptr) noexcept {
    free(ptr);
}

template <typename T, typename... Args>
inline T* za_new(Args&&... args) noexcept {
    void* mem = za_alloc_aligned(sizeof(T), alignof(T) > ZA_CACHE_LINE ? alignof(T) : ZA_CACHE_LINE);
    if (!mem) return nullptr;
    return ::new (mem) T(static_cast<Args&&>(args)...);
}

template <typename T>
inline void za_delete(T* ptr) noexcept {
    if (!ptr) return;
    ptr->~T();
    za_free_aligned(ptr);
}

inline constexpr uint64_t za_align_up(uint64_t val, uint64_t align) noexcept {
    if (align <= 1) return val;
    return (val + align - 1) & ~(align - 1);
}

inline uint64_t za_now_ns() noexcept {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

inline uint64_t za_fnv1a_64(const void* data, size_t len) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001b3ULL;
    }
    return h;
}

inline uint64_t za_fnv1a_u64(uint64_t v) noexcept {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFu;
        h *= 0x100000001b3ULL;
    }
    return h;
}

} // namespace zenada

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Winline-new-delete"
inline void* operator new(size_t sz) {
    void* p = zenada::za_alloc_aligned(sz, ZA_CACHE_LINE);
    if (!p) __builtin_trap();
    return p;
}
inline void* operator new[](size_t sz) {
    void* p = zenada::za_alloc_aligned(sz, ZA_CACHE_LINE);
    if (!p) __builtin_trap();
    return p;
}
inline void* operator new(size_t sz, std::align_val_t al) {
    void* p = zenada::za_alloc_aligned(sz, static_cast<size_t>(al));
    if (!p) __builtin_trap();
    return p;
}
inline void* operator new[](size_t sz, std::align_val_t al) {
    void* p = zenada::za_alloc_aligned(sz, static_cast<size_t>(al));
    if (!p) __builtin_trap();
    return p;
}
inline void operator delete(void* p) noexcept { free(p); }
inline void operator delete[](void* p) noexcept { free(p); }
inline void operator delete(void* p, size_t) noexcept { free(p); }
inline void operator delete[](void* p, size_t) noexcept { free(p); }
inline void operator delete(void* p, std::align_val_t) noexcept { free(p); }
inline void operator delete[](void* p, std::align_val_t) noexcept { free(p); }
inline void operator delete(void* p, size_t, std::align_val_t) noexcept { free(p); }
inline void operator delete[](void* p, size_t, std::align_val_t) noexcept { free(p); }
#pragma clang diagnostic pop

namespace zenada {

// ============================================================================
// Synchronization Primitives (Zero @synchronized, Zero libc++)
// ============================================================================

struct alignas(64) SpinLock {
    std::atomic<uint32_t> state{0};

    inline void init() noexcept {
        state.store(0, std::memory_order_relaxed);
    }

    inline void lock() noexcept {
        for (;;) {
            if (state.exchange(1, std::memory_order_acquire) == 0) {
                return;
            }
            while (state.load(std::memory_order_relaxed) != 0) {
                _mm_pause();
            }
        }
    }

    inline bool try_lock() noexcept {
        return state.load(std::memory_order_relaxed) == 0 &&
               state.exchange(1, std::memory_order_acquire) == 0;
    }

    inline void unlock() noexcept {
        state.store(0, std::memory_order_release);
    }
};

struct SpinGuard {
    SpinLock& lock_;
    explicit SpinGuard(SpinLock& l) noexcept : lock_(l) { lock_.lock(); }
    ~SpinGuard() noexcept { lock_.unlock(); }
    SpinGuard(const SpinGuard&) = delete;
    SpinGuard& operator=(const SpinGuard&) = delete;
};

struct UnfairGuard {
    os_unfair_lock raw;

    inline void init() noexcept {
        raw = OS_UNFAIR_LOCK_INIT;
    }

    inline void lock() noexcept {
        os_unfair_lock_lock(&raw);
    }

    inline bool try_lock() noexcept {
        return os_unfair_lock_trylock(&raw);
    }

    inline void unlock() noexcept {
        os_unfair_lock_unlock(&raw);
    }

    struct Scope {
        UnfairGuard& g_;
        explicit Scope(UnfairGuard& g) noexcept : g_(g) { g_.lock(); }
        ~Scope() noexcept { g_.unlock(); }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    };
};

// ============================================================================
// AVX-512 Cache-Line Helpers (Unaligned-safe for ObjC heap safety)
// ============================================================================

inline void za_avx512_copy64(void* dst, const void* src) noexcept {
    const __m512i v = _mm512_loadu_si512(src);
    _mm512_storeu_si512(dst, v);
}

inline void za_avx512_zero64(void* dst) noexcept {
    const __m512i z = _mm512_setzero_si512();
    _mm512_storeu_si512(dst, z);
}

inline void za_avx512_copy_blocks(void* dst, const void* src, size_t bytes) noexcept {
    uint8_t* d = static_cast<uint8_t*>(dst);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    size_t off = 0;
    for (; off + 64 <= bytes; off += 64) {
        const __m512i v = _mm512_loadu_si512(s + off);
        _mm512_storeu_si512(d + off, v);
    }
    if (off < bytes) {
        memcpy(d + off, s + off, bytes - off);
    }
}

inline void za_avx512_zero_blocks(void* dst, size_t bytes) noexcept {
    uint8_t* d = static_cast<uint8_t*>(dst);
    const __m512i z = _mm512_setzero_si512();
    size_t off = 0;
    for (; off + 64 <= bytes; off += 64) {
        _mm512_storeu_si512(d + off, z);
    }
    if (off < bytes) {
        memset(d + off, 0, bytes - off);
    }
}

inline bool za_avx512_eq64(const void* a, const void* b) noexcept {
    const __m512i va = _mm512_loadu_si512(a);
    const __m512i vb = _mm512_loadu_si512(b);
    return _mm512_cmpeq_epi64_mask(va, vb) == 0xFFu;
}

inline uint8_t za_avx512_diff_mask8_u64(const uint64_t* a, const uint64_t* b) noexcept {
    const __m512i va = _mm512_loadu_si512(a);
    const __m512i vb = _mm512_loadu_si512(b);
    const __mmask8 eq = _mm512_cmpeq_epi64_mask(va, vb);
    return static_cast<uint8_t>(~eq);
}

inline uint16_t za_avx512_diff_mask16_u32(const uint32_t* a, const uint32_t* b) noexcept {
    const __m512i va = _mm512_loadu_si512(a);
    const __m512i vb = _mm512_loadu_si512(b);
    const __mmask16 eq = _mm512_cmpeq_epi32_mask(va, vb);
    return static_cast<uint16_t>(~eq);
}

inline uint8_t za_avx512_probe8_u64(const uint64_t* keys, uint64_t target) noexcept {
    const __m512i vk = _mm512_loadu_si512(keys);
    const __m512i vt = _mm512_set1_epi64(static_cast<long long>(target));
    return static_cast<uint8_t>(_mm512_cmpeq_epi64_mask(vk, vt));
}

inline uint16_t za_avx512_probe16_u32(const uint32_t* keys, uint32_t target) noexcept {
    const __m512i vk = _mm512_loadu_si512(keys);
    const __m512i vt = _mm512_set1_epi32(static_cast<int32_t>(target));
    return static_cast<uint16_t>(_mm512_cmpeq_epi32_mask(vk, vt));
}

// ============================================================================
// Fixed-Size & Chunked Zero-STL Containers
// ============================================================================

template <size_t N>
struct FixedStr {
    char data[N];
    uint32_t len;

    inline void clear() noexcept {
        data[0] = '\0';
        len = 0;
    }

    inline void set(const char* s) noexcept {
        if (!s) {
            clear();
            return;
        }
        size_t n = strnlen(s, N - 1);
        memcpy(data, s, n);
        data[n] = '\0';
        len = static_cast<uint32_t>(n);
    }

    inline bool equals(const char* s) const noexcept {
        if (!s) return len == 0;
        return strncmp(data, s, N) == 0;
    }
};

template <typename T, size_t Capacity>
struct alignas(64) FixedSlab {
    static_assert(Capacity > 0, "FixedSlab capacity must be positive");

    struct alignas(64) Slot {
        alignas(alignof(T) > 64 ? alignof(T) : 64) uint8_t storage[sizeof(T)];
        uint32_t next_free;
        uint32_t in_use;
    };

    Slot* slots;
    uint32_t free_head;
    uint32_t allocated_count;
    bool initialized;
    SpinLock lock;

    inline bool init() noexcept {
        lock.init();
        slots = static_cast<Slot*>(za_zalloc_aligned(sizeof(Slot) * Capacity, 64));
        if (!slots) return false;
        for (size_t i = 0; i < Capacity; ++i) {
            slots[i].next_free = (i + 1 < Capacity) ? static_cast<uint32_t>(i + 1) : UINT32_MAX;
            slots[i].in_use = 0;
        }
        free_head = 0;
        allocated_count = 0;
        initialized = true;
        return true;
    }

    inline void destroy() noexcept {
        if (!initialized) return;
        for (size_t i = 0; i < Capacity; ++i) {
            if (slots[i].in_use) {
                reinterpret_cast<T*>(slots[i].storage)->~T();
                slots[i].in_use = 0;
            }
        }
        za_free_aligned(slots);
        slots = nullptr;
        initialized = false;
    }

    template <typename... Args>
    inline T* alloc(Args&&... args) noexcept {
        SpinGuard g(lock);
        if (!initialized || free_head == UINT32_MAX) return nullptr;
        uint32_t idx = free_head;
        free_head = slots[idx].next_free;
        slots[idx].in_use = 1;
        ++allocated_count;
        return ::new (slots[idx].storage) T(static_cast<Args&&>(args)...);
    }

    inline void free_ptr(T* ptr) noexcept {
        if (!ptr || !initialized) return;
        const uintptr_t base = reinterpret_cast<uintptr_t>(slots);
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t end = base + sizeof(Slot) * Capacity;
        if (p < base || p >= end) return;
        const size_t idx = (p - base) / sizeof(Slot);
        SpinGuard g(lock);
        if (!slots[idx].in_use) return;
        ptr->~T();
        slots[idx].in_use = 0;
        slots[idx].next_free = free_head;
        free_head = static_cast<uint32_t>(idx);
        if (allocated_count > 0) --allocated_count;
    }

    inline bool owns(const T* ptr) const noexcept {
        if (!ptr || !initialized) return false;
        const uintptr_t base = reinterpret_cast<uintptr_t>(slots);
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        return p >= base && p < base + sizeof(Slot) * Capacity;
    }
};

struct alignas(64) FixedArena {
    uint8_t* base;
    size_t capacity;
    size_t offset;
    bool owns_mem;

    inline bool init(size_t bytes) noexcept {
        size_t cap = static_cast<size_t>(za_align_up(bytes, ZA_CACHE_LINE));
        base = static_cast<uint8_t*>(za_alloc_aligned(cap, ZA_CACHE_LINE));
        if (!base) return false;
        capacity = cap;
        offset = 0;
        owns_mem = true;
        return true;
    }

    inline void init_external(void* external_buf, size_t bytes) noexcept {
        base = static_cast<uint8_t*>(external_buf);
        capacity = bytes;
        offset = 0;
        owns_mem = false;
    }

    inline void destroy() noexcept {
        if (owns_mem && base) {
            za_free_aligned(base);
        }
        base = nullptr;
        capacity = 0;
        offset = 0;
        owns_mem = false;
    }

    inline void reset() noexcept {
        offset = 0;
    }

    inline void* alloc(size_t bytes, size_t align = 64) noexcept {
        if (!base || bytes == 0) return nullptr;
        if (align < 16) align = 16;
        uintptr_t cur = reinterpret_cast<uintptr_t>(base) + offset;
        uintptr_t aligned = (cur + align - 1) & ~(align - 1);
        size_t new_off = static_cast<size_t>(aligned - reinterpret_cast<uintptr_t>(base)) + bytes;
        if (new_off > capacity) return nullptr;
        offset = new_off;
        return reinterpret_cast<void*>(aligned);
    }
};

template <typename T, size_t Capacity>
struct alignas(64) FixedRing {
    static_assert((Capacity & (Capacity - 1)) == 0 && Capacity > 0, "Capacity must be power of 2");

    T items[Capacity];
    uint32_t head;
    uint32_t tail;
    uint32_t count;

    inline void init() noexcept {
        head = 0;
        tail = 0;
        count = 0;
    }

    inline bool empty() const noexcept { return count == 0; }
    inline bool full() const noexcept { return count == Capacity; }
    inline uint32_t size() const noexcept { return count; }

    inline bool push(const T& item) noexcept {
        if (count >= Capacity) return false;
        items[tail] = item;
        tail = (tail + 1) & (Capacity - 1);
        ++count;
        return true;
    }

    inline bool pop(T* out) noexcept {
        if (count == 0) return false;
        if (out) *out = items[head];
        head = (head + 1) & (Capacity - 1);
        --count;
        return true;
    }

    inline T* peek() noexcept {
        return count ? &items[head] : nullptr;
    }

    inline void clear() noexcept {
        head = 0;
        tail = 0;
        count = 0;
    }
};

} // namespace zenada
