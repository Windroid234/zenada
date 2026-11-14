#include "za_driver_state.hpp"

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <IOSurface/IOSurfaceRef.h>
#include <dispatch/dispatch.h>
#endif

namespace zenada {

namespace {

// ============================================================================
// Global Lock-Guarded Inline Arena Pool & Deferred Retirement Ring (Zero STL)
// ============================================================================

constexpr uint32_t kInlinePoolCap = 64u;
constexpr uint32_t kRetiredRingCap = 512u;

struct InlineArenaEntry {
    ZaDeviceState* dev;
    VkBuffer buf;
    ZaMemAlloc alloc;
    uint64_t gpu_addr;
    uint8_t* cpu_ptr;
    uint32_t capacity;
    bool in_use;
};

struct alignas(64) InlineArenaPool {
    SpinLock lock;
    InlineArenaEntry entries[kInlinePoolCap];
    uint32_t count;
};

struct RetiredCbResources {
    ZaDeviceState* dev;
    VkCommandBuffer vk_cmd;
    VkBuffer inline_buf;
    ZaMemAlloc inline_alloc;
    uint64_t inline_gpu_addr;
    uint8_t* inline_cpu_ptr;
    uint32_t inline_capacity;
    uint64_t timeline_val;
    bool active;
};

struct alignas(64) RetiredRing {
    SpinLock lock;
    RetiredCbResources items[kRetiredRingCap];
    uint32_t head;
    uint32_t tail;
    uint32_t count;
};

constexpr uint32_t kPendingCbCap = 256u;
constexpr uint32_t kFinalizingCap = 64u;

struct PendingCbSlot {
    ZaCommandBufferState* cb;
    ZaDeviceState* dev;
    uint64_t timeline_val;
    bool active;
};

struct alignas(64) PendingCompletionTable {
    SpinLock lock;
    PendingCbSlot slots[kPendingCbCap];
    std::atomic<uint32_t> active_count;
};

struct alignas(64) FinalizingSet {
    ZaCommandBufferState* cbs[kFinalizingCap];
    uint32_t count;
};

struct AsyncCbWaitCtx {
    ZaDeviceState* dev;
    uint64_t timeline_val;
};

constinit InlineArenaPool g_inline_pool{};
constinit RetiredRing g_retired_ring{};
constinit SpinLock g_cb_callback_lock{};
constinit PendingCompletionTable g_pending_cbs{};
constinit FinalizingSet g_finalizing_cbs{};

inline void release_inline_arena_now(ZaDeviceState* dev,
                                     VkBuffer buf,
                                     ZaMemAlloc* alloc,
                                     uint64_t gpu_addr,
                                     uint8_t* cpu_ptr,
                                     uint32_t capacity) noexcept {
    if (!dev || (!buf && !cpu_ptr)) return;

    // Return standard 256 KiB BAR1 buffers to the zero-syscall pool if room exists.
    if (buf != VK_NULL_HANDLE && cpu_ptr != nullptr && capacity == ZA_CB_INLINE_ARENA_BYTES) {
        SpinGuard g(g_inline_pool.lock);
        if (g_inline_pool.count < kInlinePoolCap) {
            InlineArenaEntry& e = g_inline_pool.entries[g_inline_pool.count++];
            e.dev = dev;
            e.buf = buf;
            e.alloc = *alloc;
            e.gpu_addr = gpu_addr;
            e.cpu_ptr = cpu_ptr;
            e.capacity = capacity;
            e.in_use = false;
            return;
        }
    }

    if (buf != VK_NULL_HANDLE) {
        ZaBufferState tmp{};
        tmp.dev = dev;
        tmp.vk_buffer = buf;
        tmp.alloc = *alloc;
        tmp.owns_vk_buffer = true;
        za_vk_destroy_buffer(dev, &tmp);
    } else if (cpu_ptr != nullptr) {
        za_free_aligned(cpu_ptr);
    }
}

inline bool acquire_inline_arena_from_pool(ZaDeviceState* dev, ZaCommandBufferState* cb) noexcept {
    SpinGuard g(g_inline_pool.lock);
    for (uint32_t i = g_inline_pool.count; i > 0; --i) {
        InlineArenaEntry& e = g_inline_pool.entries[i - 1];
        if (e.dev == dev) {
            cb->inline_buf = e.buf;
            cb->inline_alloc = e.alloc;
            cb->inline_gpu_addr = e.gpu_addr;
            cb->inline_cpu_ptr = e.cpu_ptr;
            cb->inline_capacity = e.capacity;
            cb->inline_offset = 0;
            g_inline_pool.entries[i - 1] = g_inline_pool.entries[g_inline_pool.count - 1];
            g_inline_pool.entries[g_inline_pool.count - 1] = {};
            --g_inline_pool.count;
            return true;
        }
    }
    return false;
}

inline void drain_inline_pool_for_device(ZaDeviceState* dev) noexcept {
    if (!dev) return;
    InlineArenaEntry to_free[kInlinePoolCap];
    uint32_t free_count = 0;
    {
        SpinGuard g(g_inline_pool.lock);
        uint32_t write_idx = 0;
        for (uint32_t i = 0; i < g_inline_pool.count; ++i) {
            if (g_inline_pool.entries[i].dev == dev) {
                to_free[free_count++] = g_inline_pool.entries[i];
            } else {
                g_inline_pool.entries[write_idx++] = g_inline_pool.entries[i];
            }
        }
        g_inline_pool.count = write_idx;
    }
    for (uint32_t i = 0; i < free_count; ++i) {
        if (to_free[i].buf != VK_NULL_HANDLE) {
            ZaBufferState tmp{};
            tmp.dev = dev;
            tmp.vk_buffer = to_free[i].buf;
            tmp.alloc = to_free[i].alloc;
            tmp.owns_vk_buffer = true;
            za_vk_destroy_buffer(dev, &tmp);
        } else if (to_free[i].cpu_ptr != nullptr) {
            za_free_aligned(to_free[i].cpu_ptr);
        }
    }
}

inline void reap_retired_for_device(ZaDeviceState* dev, bool force_wait) noexcept {
    if (!dev) return;
    uint64_t completed = za_vk_query_timeline(dev);
    RetiredCbResources ready[64];
    uint32_t ready_count = 0;

    for (;;) {
        ready_count = 0;
        uint64_t wait_val = 0;
        {
            SpinGuard g(g_retired_ring.lock);
            uint32_t checked = 0;
            while (g_retired_ring.count > 0 && checked < g_retired_ring.count && ready_count < 64u) {
                uint32_t idx = (g_retired_ring.head + checked) & (kRetiredRingCap - 1);
                RetiredCbResources& r = g_retired_ring.items[idx];
                if (r.dev == dev && (force_wait || r.timeline_val <= completed)) {
                    if (force_wait && r.timeline_val > completed) {
                        wait_val = r.timeline_val;
                        break;
                    }
                    ready[ready_count++] = r;
                    // Compact from head if possible, else swap with head and advance
                    if (checked == 0) {
                        r = {};
                        g_retired_ring.head = (g_retired_ring.head + 1) & (kRetiredRingCap - 1);
                        --g_retired_ring.count;
                    } else {
                        g_retired_ring.items[idx] = g_retired_ring.items[g_retired_ring.head];
                        g_retired_ring.items[g_retired_ring.head] = {};
                        g_retired_ring.head = (g_retired_ring.head + 1) & (kRetiredRingCap - 1);
                        --g_retired_ring.count;
                    }
                } else {
                    ++checked;
                }
            }
        }

        for (uint32_t i = 0; i < ready_count; ++i) {
            if (ready[i].vk_cmd != VK_NULL_HANDLE) {
                za_vk_recycle_cmd_buffer(dev, ready[i].vk_cmd);
            }
            release_inline_arena_now(dev,
                                     ready[i].inline_buf,
                                     &ready[i].inline_alloc,
                                     ready[i].inline_gpu_addr,
                                     ready[i].inline_cpu_ptr,
                                     ready[i].inline_capacity);
        }

        if (wait_val > 0) {
            if (!za_vk_wait_timeline(dev, wait_val, 5000000000ULL)) {
                break;
            }
            completed = za_vk_query_timeline(dev);
            continue;
        }
        if (ready_count < 64u) {
            break;
        }
    }
}

inline void retire_or_recycle_cb_resources(ZaCommandBufferState* cb) noexcept {
    ZaDeviceState* dev = cb->dev;
    if (!dev) return;

    const bool has_cmd = (cb->vk_cmd != VK_NULL_HANDLE);
    const bool has_inline = (cb->inline_buf != VK_NULL_HANDLE || cb->inline_cpu_ptr != nullptr);
    if (!has_cmd && !has_inline) return;

    const bool in_flight = (cb->status >= 2 &&
                            cb->submit_timeline_val > 0 &&
                            dev->vk_engine.vulkan_ready &&
                            !dev->vk_engine.headless_fallback &&
                            za_vk_query_timeline(dev) < cb->submit_timeline_val);

    if (!in_flight) {
        if (has_cmd) {
            za_vk_recycle_cmd_buffer(dev, cb->vk_cmd);
            cb->vk_cmd = VK_NULL_HANDLE;
        }
        if (has_inline) {
            release_inline_arena_now(dev,
                                     cb->inline_buf,
                                     &cb->inline_alloc,
                                     cb->inline_gpu_addr,
                                     cb->inline_cpu_ptr,
                                     cb->inline_capacity);
            cb->inline_buf = VK_NULL_HANDLE;
            cb->inline_alloc = {};
            cb->inline_gpu_addr = 0;
            cb->inline_cpu_ptr = nullptr;
            cb->inline_capacity = 0;
            cb->inline_offset = 0;
        }
        return;
    }

    // Queue for deferred retirement without blocking -dealloc.
    bool pushed = false;
    {
        SpinGuard g(g_retired_ring.lock);
        if (g_retired_ring.count < kRetiredRingCap) {
            RetiredCbResources& dst = g_retired_ring.items[g_retired_ring.tail];
            dst.dev = dev;
            dst.vk_cmd = cb->vk_cmd;
            dst.inline_buf = cb->inline_buf;
            dst.inline_alloc = cb->inline_alloc;
            dst.inline_gpu_addr = cb->inline_gpu_addr;
            dst.inline_cpu_ptr = cb->inline_cpu_ptr;
            dst.inline_capacity = cb->inline_capacity;
            dst.timeline_val = cb->submit_timeline_val;
            dst.active = true;
            g_retired_ring.tail = (g_retired_ring.tail + 1) & (kRetiredRingCap - 1);
            ++g_retired_ring.count;
            pushed = true;
        }
    }

    if (!pushed) {
        // Ring full: wait on this CB's timeline and release immediately.
        za_vk_wait_timeline(dev, cb->submit_timeline_val, 5000000000ULL);
        if (has_cmd) {
            za_vk_recycle_cmd_buffer(dev, cb->vk_cmd);
        }
        if (has_inline) {
            release_inline_arena_now(dev,
                                     cb->inline_buf,
                                     &cb->inline_alloc,
                                     cb->inline_gpu_addr,
                                     cb->inline_cpu_ptr,
                                     cb->inline_capacity);
        }
    }

    cb->vk_cmd = VK_NULL_HANDLE;
    cb->inline_buf = VK_NULL_HANDLE;
    cb->inline_alloc = {};
    cb->inline_gpu_addr = 0;
    cb->inline_cpu_ptr = nullptr;
    cb->inline_capacity = 0;
    cb->inline_offset = 0;
}

inline void flush_completed_handlers(ZaCommandBufferState* cb) noexcept {
    ZaCbHandlerFn fns[ZA_MAX_CB_CALLBACKS]{};
    void* ctxs[ZA_MAX_CB_CALLBACKS]{};
    uint32_t count = 0;

    {
        SpinGuard g(g_cb_callback_lock);
        count = cb->completed_count;
        if (count > ZA_MAX_CB_CALLBACKS) count = ZA_MAX_CB_CALLBACKS;
        for (uint32_t i = 0; i < count; ++i) {
            fns[i] = cb->completed_fns[i];
            ctxs[i] = cb->completed_ctx[i];
            cb->completed_fns[i] = nullptr;
            cb->completed_ctx[i] = nullptr;
        }
        cb->completed_count = 0;
    }

    for (uint32_t i = 0; i < count; ++i) {
        if (fns[i]) {
            fns[i](ctxs[i]);
        }
    }
}

inline void finalize_completed_state(ZaCommandBufferState* cb, uint64_t done_ns) noexcept {
    ZaDeviceState* dev = cb->dev;
    cb->gpu_end_ns = done_ns;

#ifdef __APPLE__
    for (uint32_t i = 0; i < cb->written_surface_count; ++i) {
        uint32_t sid = cb->written_surface_ids[i];
        uint32_t plane = cb->written_surface_planes[i];
        IOSurfaceRef surf = IOSurfaceLookup(sid);
        if (surf) {
            za_surface_write_busy_tag(surf, plane, done_ns, 0u);
            CFRelease(surf);
        }
    }
#endif

    const bool headless = (!dev || !dev->vk_engine.vulkan_ready || dev->vk_engine.headless_fallback);
    for (uint32_t i = 0; i < cb->sync_op_count; ++i) {
        const ZaCbSyncOp& op = cb->sync_ops[i];
        if (!op.is_signal) continue;
        if (op.shared_event) {
            if (headless || op.shared_event->vk_semaphore == VK_NULL_HANDLE) {
                za_shared_event_signal(op.shared_event, op.value);
            } else {
                uint64_t cur = op.shared_event->signaled_value.load(std::memory_order_acquire);
                while (cur < op.value &&
                       !op.shared_event->signaled_value.compare_exchange_weak(
                           cur, op.value, std::memory_order_release, std::memory_order_relaxed)) {
                }
                // Wake any registered CPU listeners for this shared event.
                ZaEventWaiter fire[ZA_MAX_EVENT_WAITERS]{};
                uint32_t fire_count = 0;
                {
                    SpinGuard wg(op.shared_event->waiter_lock);
                    for (uint32_t w = 0; w < ZA_MAX_EVENT_WAITERS; ++w) {
                        if (op.shared_event->waiters[w].active &&
                            op.shared_event->waiters[w].value <= op.value) {
                            fire[fire_count++] = op.shared_event->waiters[w];
                            op.shared_event->waiters[w].active = false;
                        }
                    }
                }
                for (uint32_t w = 0; w < fire_count; ++w) {
                    if (fire[w].callback) {
                        fire[w].callback(fire[w].ctx, op.value);
                    }
                }
            }
        }
        if (op.event) {
            uint64_t cur = op.event->signaled_value.load(std::memory_order_acquire);
            while (cur < op.value &&
                   !op.event->signaled_value.compare_exchange_weak(
                       cur, op.value, std::memory_order_release, std::memory_order_relaxed)) {
            }
        }
    }

    if (dev) {
        za_surface_writer_unregister(dev, cb);
    }
    cb->registered_in_writer_table = false;
    cb->status = 4; // MTLCommandBufferStatusCompleted
}

inline bool remove_finalizing_cb_and_extract(ZaCommandBufferState* cb,
                                             ZaCbHandlerFn* out_fns,
                                             void** out_ctxs,
                                             uint32_t& out_count) noexcept {
    SpinGuard g(g_cb_callback_lock);
    for (uint32_t i = 0; i < g_finalizing_cbs.count; ++i) {
        if (g_finalizing_cbs.cbs[i] == cb) {
            g_finalizing_cbs.cbs[i] = g_finalizing_cbs.cbs[--g_finalizing_cbs.count];
            break;
        }
    }
    uint32_t count = cb->completed_count;
    if (count > ZA_MAX_CB_CALLBACKS) count = ZA_MAX_CB_CALLBACKS;
    for (uint32_t i = 0; i < count; ++i) {
        out_fns[i] = cb->completed_fns[i];
        out_ctxs[i] = cb->completed_ctx[i];
        cb->completed_fns[i] = nullptr;
        cb->completed_ctx[i] = nullptr;
    }
    cb->completed_count = 0;
    out_count = count;
    return true;
}

inline void complete_and_flush_cb_once(ZaCommandBufferState* cb, uint64_t done_ns) noexcept {
    if (!cb) return;
    bool claimed = false;
    for (;;) {
        {
            SpinGuard g(g_cb_callback_lock);
            bool already_finalizing = false;
            for (uint32_t i = 0; i < g_finalizing_cbs.count; ++i) {
                if (g_finalizing_cbs.cbs[i] == cb) {
                    already_finalizing = true;
                    break;
                }
            }
            if (!already_finalizing) {
                if (cb->status >= 4) {
                    break;
                }
                if (g_finalizing_cbs.count < kFinalizingCap) {
                    g_finalizing_cbs.cbs[g_finalizing_cbs.count++] = cb;
                    claimed = true;
                    break;
                }
            }
        }
        __builtin_ia32_pause();
    }

    if (claimed) {
        finalize_completed_state(cb, done_ns);
        ZaCbHandlerFn fns[ZA_MAX_CB_CALLBACKS]{};
        void* ctxs[ZA_MAX_CB_CALLBACKS]{};
        uint32_t count = 0;
        remove_finalizing_cb_and_extract(cb, fns, ctxs, count);
        for (uint32_t i = 0; i < count; ++i) {
            if (fns[i]) fns[i](ctxs[i]);
        }
    } else {
        flush_completed_handlers(cb);
    }
}

inline void untrack_pending_cb(ZaCommandBufferState* cb) noexcept {
    if (!cb) return;
    if (g_pending_cbs.active_count.load(std::memory_order_acquire) > 0) {
        SpinGuard pg(g_pending_cbs.lock);
        for (uint32_t i = 0; i < kPendingCbCap; ++i) {
            if (g_pending_cbs.slots[i].active && g_pending_cbs.slots[i].cb == cb) {
                g_pending_cbs.slots[i].active = false;
                g_pending_cbs.slots[i].cb = nullptr;
                g_pending_cbs.slots[i].dev = nullptr;
                g_pending_cbs.slots[i].timeline_val = 0;
                g_pending_cbs.active_count.fetch_sub(1u, std::memory_order_release);
            }
        }
    }
    for (;;) {
        bool finalizing = false;
        {
            SpinGuard cg(g_cb_callback_lock);
            for (uint32_t i = 0; i < g_finalizing_cbs.count; ++i) {
                if (g_finalizing_cbs.cbs[i] == cb) {
                    finalizing = true;
                    break;
                }
            }
        }
        if (!finalizing) break;
        __builtin_ia32_pause();
    }
}

inline void drain_pending_completions_for_device(ZaDeviceState* dev) noexcept {
    if (!dev || g_pending_cbs.active_count.load(std::memory_order_acquire) == 0) {
        return;
    }

    const bool vk_live = (dev->vk_engine.vulkan_ready && !dev->vk_engine.headless_fallback);
    const uint64_t done_tl = vk_live ? za_vk_query_timeline(dev) : UINT64_MAX;

    for (;;) {
        ZaCommandBufferState* claimed_cbs[64]{};
        uint32_t claimed_count = 0;

        {
            SpinGuard pg(g_pending_cbs.lock);
            SpinGuard cg(g_cb_callback_lock);
            for (uint32_t i = 0; i < kPendingCbCap && claimed_count < 64u; ++i) {
                PendingCbSlot& slot = g_pending_cbs.slots[i];
                if (!slot.active || slot.dev != dev) continue;
                if (vk_live && slot.timeline_val > done_tl) continue;

                ZaCommandBufferState* cb = slot.cb;
                bool already_finalizing = false;
                for (uint32_t f = 0; f < g_finalizing_cbs.count; ++f) {
                    if (g_finalizing_cbs.cbs[f] == cb) {
                        already_finalizing = true;
                        break;
                    }
                }
                if (already_finalizing) {
                    // Another thread is currently finalizing this CB; remove from pending so it
                    // isn't picked up twice and let that thread finish.
                    slot.active = false;
                    slot.cb = nullptr;
                    slot.dev = nullptr;
                    slot.timeline_val = 0;
                    g_pending_cbs.active_count.fetch_sub(1u, std::memory_order_release);
                    continue;
                }

                if (cb && cb->status < 4) {
                    if (g_finalizing_cbs.count >= kFinalizingCap) {
                        break;
                    }
                    g_finalizing_cbs.cbs[g_finalizing_cbs.count++] = cb;
                    claimed_cbs[claimed_count++] = cb;
                }

                slot.active = false;
                slot.cb = nullptr;
                slot.dev = nullptr;
                slot.timeline_val = 0;
                g_pending_cbs.active_count.fetch_sub(1u, std::memory_order_release);
            }
        }

        if (claimed_count == 0) {
            break;
        }

        const uint64_t now = za_now_ns();
        for (uint32_t i = 0; i < claimed_count; ++i) {
            ZaCommandBufferState* cb = claimed_cbs[i];
            finalize_completed_state(cb, now);
            ZaCbHandlerFn fns[ZA_MAX_CB_CALLBACKS]{};
            void* ctxs[ZA_MAX_CB_CALLBACKS]{};
            uint32_t count = 0;
            remove_finalizing_cb_and_extract(cb, fns, ctxs, count);
            for (uint32_t h = 0; h < count; ++h) {
                if (fns[h]) fns[h](ctxs[h]);
            }
        }

        if (claimed_count < 64u) {
            break;
        }
    }
}

#ifdef __APPLE__
static void async_wait_cb_trampoline(void* raw) {
    AsyncCbWaitCtx* ctx = static_cast<AsyncCbWaitCtx*>(raw);
    if (!ctx) return;
    ZaDeviceState* dev = ctx->dev;
    const uint64_t tl = ctx->timeline_val;
    za_delete(ctx);
    if (!dev) return;

    bool still_needed = false;
    if (g_pending_cbs.active_count.load(std::memory_order_acquire) > 0) {
        SpinGuard pg(g_pending_cbs.lock);
        for (uint32_t i = 0; i < kPendingCbCap; ++i) {
            const PendingCbSlot& s = g_pending_cbs.slots[i];
            if (s.active && s.dev == dev && s.timeline_val <= tl) {
                still_needed = true;
                break;
            }
        }
    }
    if (still_needed && dev->vk_engine.vulkan_ready && !dev->vk_engine.headless_fallback) {
        za_vk_wait_timeline(dev, tl, 5000000000ULL);
    }
    drain_pending_completions_for_device(dev);
}
#endif

inline void track_pending_cb_and_dispatch_async(ZaCommandBufferState* cb, ZaDeviceState* dev) noexcept {
    if (!cb || !dev) return;
    bool tracked = false;
    {
        SpinGuard pg(g_pending_cbs.lock);
        for (uint32_t i = 0; i < kPendingCbCap; ++i) {
            if (g_pending_cbs.slots[i].active && g_pending_cbs.slots[i].cb == cb) {
                tracked = true;
                break;
            }
        }
        if (!tracked) {
            for (uint32_t i = 0; i < kPendingCbCap; ++i) {
                if (!g_pending_cbs.slots[i].active) {
                    g_pending_cbs.slots[i].cb = cb;
                    g_pending_cbs.slots[i].dev = dev;
                    g_pending_cbs.slots[i].timeline_val = cb->submit_timeline_val;
                    g_pending_cbs.slots[i].active = true;
                    g_pending_cbs.active_count.fetch_add(1u, std::memory_order_release);
                    tracked = true;
                    break;
                }
            }
        }
    }
#ifdef __APPLE__
    if (tracked && cb->submit_timeline_val > 0 && dev->vk_engine.vulkan_ready && !dev->vk_engine.headless_fallback) {
        AsyncCbWaitCtx* ctx = za_new<AsyncCbWaitCtx>(AsyncCbWaitCtx{dev, cb->submit_timeline_val});
        if (ctx) {
            dispatch_queue_t q = (cb->queue && cb->queue->completion_queue)
                ? static_cast<dispatch_queue_t>(cb->queue->completion_queue)
                : dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_async_f(q, ctx, async_wait_cb_trampoline);
        }
    }
#else
    (void)tracked;
#endif
}

} // namespace

// ============================================================================
// Command Queue & Command Buffer Public API
// ============================================================================

ZaCommandQueueState* za_cmd_queue_create(ZaDeviceState* dev, uint32_t max_cb) {
    if (!dev) return nullptr;
    ZaCommandQueueState* q = za_new<ZaCommandQueueState>();
    if (!q) return nullptr;
    q->dev = dev;
    q->max_command_buffers = max_cb ? max_cb : 64u;
    q->gpu_priority = 1u;
    q->bg_gpu_priority = 0u;
    q->completion_queue = nullptr;
    q->submission_queue = nullptr;
    q->lock.init();
    return q;
}

void za_cmd_queue_destroy(ZaDeviceState* dev, ZaCommandQueueState* q) {
    if (dev) {
        drain_pending_completions_for_device(dev);
        reap_retired_for_device(dev, true);
        drain_inline_pool_for_device(dev);
    }
    if (q) {
        za_delete(q);
    }
}

ZaCommandBufferState* za_cmd_buffer_create(ZaCommandQueueState* q, bool retained_refs, uint64_t error_opts) {
    if (!q || !q->dev) return nullptr;
    ZaDeviceState* dev = q->dev;

    reap_retired_for_device(dev, false);

    ZaCommandBufferState* cb = dev->cb_slab.alloc();
    if (!cb) {
        cb = za_new<ZaCommandBufferState>();
        if (!cb) return nullptr;
    }

    cb->dev = dev;
    cb->queue = q;
    cb->vk_cmd = VK_NULL_HANDLE;
    cb->vk_recording = false;
    cb->status = 0; // MTLCommandBufferStatusNotEnqueued
    cb->submit_timeline_val = 0;
    cb->kernel_start_ns = 0;
    cb->kernel_end_ns = 0;
    cb->gpu_start_ns = 0;
    cb->gpu_end_ns = 0;
    cb->retained_references = retained_refs;
    cb->error_options = error_opts;
    cb->protection_options = 0;
    cb->written_surface_count = 0;
    cb->registered_in_writer_table = false;
    cb->inline_buf = VK_NULL_HANDLE;
    cb->inline_alloc = {};
    cb->inline_gpu_addr = 0;
    cb->inline_cpu_ptr = nullptr;
    cb->inline_offset = 0;
    cb->inline_capacity = 0;
    cb->sync_op_count = 0;
    cb->scheduled_count = 0;
    cb->completed_count = 0;
    cb->has_active_encoder = false;
    cb->render_enc.ended = true;
    cb->compute_enc.ended = true;
    cb->blit_enc.ended = true;
    return cb;
}

void za_cmd_buffer_destroy(ZaCommandBufferState* cb) {
    if (!cb) return;
    untrack_pending_cb(cb);
    ZaDeviceState* dev = cb->dev;

    // Ephemeral CB safety: ALWAYS unregister from hazard writer table on destroy/dealloc,
    // even if dropped without committing.
    if (dev) {
        za_surface_writer_unregister(dev, cb);
    }
    cb->registered_in_writer_table = false;

    if (cb->vk_recording && cb->vk_cmd != VK_NULL_HANDLE && dev && dev->vk_engine.vk.vkEndCommandBuffer) {
        dev->vk_engine.vk.vkEndCommandBuffer(cb->vk_cmd);
        cb->vk_recording = false;
    }

    retire_or_recycle_cb_resources(cb);

    if (dev && dev->cb_slab.owns(cb)) {
        dev->cb_slab.free_ptr(cb);
    } else {
        za_delete(cb);
    }
}

void za_cmd_buffer_ensure_recording(ZaCommandBufferState* cb) {
    if (!cb || !cb->dev || cb->vk_recording) return;
    ZaDeviceState* dev = cb->dev;

    if (cb->vk_cmd == VK_NULL_HANDLE) {
        cb->vk_cmd = za_vk_acquire_cmd_buffer(dev);
    }

    if (cb->vk_cmd != VK_NULL_HANDLE && dev->vk_engine.vk.vkBeginCommandBuffer) {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        dev->vk_engine.vk.vkBeginCommandBuffer(cb->vk_cmd, &bi);
    }
    cb->vk_recording = true;
}

void za_cmd_buffer_enqueue(ZaCommandBufferState* cb) {
    if (!cb) return;
    if (cb->status == 0) {
        cb->status = 1; // MTLCommandBufferStatusEnqueued
    }
}

void za_cmd_buffer_commit(ZaCommandBufferState* cb) {
    if (!cb || !cb->dev) return;
    if (cb->status >= 2) return;

    ZaDeviceState* dev = cb->dev;
    cb->kernel_start_ns = za_now_ns();

    if (cb->vk_recording) {
        za_hazard_flush_barriers(cb);
    } else if (cb->vk_cmd == VK_NULL_HANDLE && dev->vk_engine.vulkan_ready && !dev->vk_engine.headless_fallback) {
        za_cmd_buffer_ensure_recording(cb);
    }

    if (cb->vk_recording) {
        if (cb->vk_cmd != VK_NULL_HANDLE && dev->vk_engine.vk.vkEndCommandBuffer) {
            dev->vk_engine.vk.vkEndCommandBuffer(cb->vk_cmd);
        }
        cb->vk_recording = false;
    }

    VkSemaphore wait_sems[ZA_MAX_CB_SYNC_OPS]{};
    uint64_t wait_vals[ZA_MAX_CB_SYNC_OPS]{};
    uint32_t wait_cnt = 0;

    VkSemaphore sig_sems[ZA_MAX_CB_SYNC_OPS]{};
    uint64_t sig_vals[ZA_MAX_CB_SYNC_OPS]{};
    uint32_t sig_cnt = 0;

    const bool vk_live = (dev->vk_engine.vulkan_ready && !dev->vk_engine.headless_fallback);

    for (uint32_t i = 0; i < cb->sync_op_count; ++i) {
        const ZaCbSyncOp& op = cb->sync_ops[i];
        VkSemaphore sem = VK_NULL_HANDLE;
        if (op.shared_event) {
            sem = op.shared_event->vk_semaphore;
        } else if (op.event) {
            sem = op.event->vk_semaphore;
        }

        if (vk_live && sem != VK_NULL_HANDLE) {
            if (op.is_signal) {
                sig_sems[sig_cnt] = sem;
                sig_vals[sig_cnt] = op.value;
                ++sig_cnt;
            } else {
                wait_sems[wait_cnt] = sem;
                wait_vals[wait_cnt] = op.value;
                ++wait_cnt;
            }
        } else if (!op.is_signal && op.shared_event) {
            za_shared_event_wait(op.shared_event, op.value, 1000u);
        }
    }

    cb->status = 2; // MTLCommandBufferStatusCommitted
    cb->submit_timeline_val = za_vk_submit_cmd_buffer(
        dev,
        cb->vk_cmd,
        wait_cnt ? wait_sems : nullptr,
        wait_cnt ? wait_vals : nullptr,
        wait_cnt,
        sig_cnt ? sig_sems : nullptr,
        sig_cnt ? sig_vals : nullptr,
        sig_cnt);

    const uint64_t now = za_now_ns();
    cb->kernel_end_ns = now;
    cb->gpu_start_ns = now;
    cb->status = 3; // MTLCommandBufferStatusScheduled

    // Flush dirty notifications and busy tags before scheduled handlers (e.g. drawable present).
    for (uint32_t i = 0; i < cb->written_surface_count; ++i) {
        const uint32_t sid = cb->written_surface_ids[i];
        const uint32_t plane = cb->written_surface_planes[i];
        za_vk_mark_surface_dirty(dev, sid, plane | ZA_NVRM_SS_PLANE_GPU_MARK);
#ifdef __APPLE__
        IOSurfaceRef surf = IOSurfaceLookup(sid);
        if (surf) {
            za_surface_write_busy_tag(surf, plane, now, 1u);
            CFRelease(surf);
        }
#endif
    }

    // Invoke scheduled handlers.
    {
        ZaCbHandlerFn fns[ZA_MAX_CB_CALLBACKS]{};
        void* ctxs[ZA_MAX_CB_CALLBACKS]{};
        uint32_t sc = 0;
        {
            SpinGuard g(g_cb_callback_lock);
            sc = cb->scheduled_count;
            if (sc > ZA_MAX_CB_CALLBACKS) sc = ZA_MAX_CB_CALLBACKS;
            for (uint32_t i = 0; i < sc; ++i) {
                fns[i] = cb->scheduled_fns[i];
                ctxs[i] = cb->scheduled_ctx[i];
                cb->scheduled_fns[i] = nullptr;
                cb->scheduled_ctx[i] = nullptr;
            }
            cb->scheduled_count = 0;
        }
        for (uint32_t i = 0; i < sc; ++i) {
            if (fns[i]) fns[i](ctxs[i]);
        }
    }

    // In headless/no-op timeline mode, or if timeline already reached, complete immediately.
    if (!vk_live || cb->submit_timeline_val == 0 || za_vk_query_timeline(dev) >= cb->submit_timeline_val) {
        complete_and_flush_cb_once(cb, za_now_ns());
    } else {
        bool needs_async = (cb->completed_count > 0);
        if (!needs_async) {
            for (uint32_t i = 0; i < cb->sync_op_count; ++i) {
                if (cb->sync_ops[i].is_signal) {
                    needs_async = true;
                    break;
                }
            }
        }
        if (needs_async) {
            track_pending_cb_and_dispatch_async(cb, dev);
        }
    }
}

void za_cmd_buffer_wait_scheduled(ZaCommandBufferState* cb) {
    if (!cb) return;
    if (cb->status < 2) {
        za_cmd_buffer_commit(cb);
    }
}

void za_cmd_buffer_wait_completed(ZaCommandBufferState* cb) {
    if (!cb || !cb->dev) return;
    if (cb->status < 2) {
        za_cmd_buffer_commit(cb);
    }

    ZaDeviceState* dev = cb->dev;
    if (cb->status < 4) {
        if (cb->submit_timeline_val > 0 && dev->vk_engine.vulkan_ready && !dev->vk_engine.headless_fallback) {
            za_vk_wait_timeline(dev, cb->submit_timeline_val, 5000000000ULL);
        }
        complete_and_flush_cb_once(cb, za_now_ns());
    } else {
        flush_completed_handlers(cb);
    }

    untrack_pending_cb(cb);
    drain_pending_completions_for_device(dev);
    reap_retired_for_device(dev, false);
}

void za_cmd_buffer_add_scheduled_handler(ZaCommandBufferState* cb, ZaCbHandlerFn fn, void* ctx) {
    if (!cb || !fn) return;
    bool invoke_now = false;
    {
        SpinGuard g(g_cb_callback_lock);
        if (cb->status >= 3) {
            invoke_now = true;
        } else if (cb->scheduled_count < ZA_MAX_CB_CALLBACKS) {
            cb->scheduled_fns[cb->scheduled_count] = fn;
            cb->scheduled_ctx[cb->scheduled_count] = ctx;
            ++cb->scheduled_count;
        } else {
            invoke_now = true;
        }
    }
    if (invoke_now) {
        fn(ctx);
    }
}

void za_cmd_buffer_add_completed_handler(ZaCommandBufferState* cb, ZaCbHandlerFn fn, void* ctx) {
    if (!cb || !fn) return;
    bool invoke_now = false;
    bool track_async = false;
    {
        SpinGuard g(g_cb_callback_lock);
        if (cb->status >= 4) {
            invoke_now = true;
        } else if (cb->completed_count < ZA_MAX_CB_CALLBACKS) {
            cb->completed_fns[cb->completed_count] = fn;
            cb->completed_ctx[cb->completed_count] = ctx;
            ++cb->completed_count;
            if (cb->status == 3) {
                track_async = true;
            }
        } else {
            invoke_now = true;
        }
    }
    if (invoke_now) {
        fn(ctx);
    } else if (track_async && cb->dev) {
        track_pending_cb_and_dispatch_async(cb, cb->dev);
    }
}

void za_cmd_buffer_record_written_surface(ZaCommandBufferState* cb, uint32_t surface_id, uint32_t plane) {
    if (!cb || !cb->dev || surface_id == 0) return;

    for (uint32_t i = 0; i < cb->written_surface_count; ++i) {
        if (cb->written_surface_ids[i] == surface_id && cb->written_surface_planes[i] == plane) {
            return;
        }
    }

    if (cb->written_surface_count < ZA_MAX_CB_WRITTEN_SURFACES) {
        cb->written_surface_ids[cb->written_surface_count] = surface_id;
        cb->written_surface_planes[cb->written_surface_count] = plane;
        ++cb->written_surface_count;
    }

    za_surface_writer_register(cb->dev, surface_id, cb);
    cb->registered_in_writer_table = true;
}

uint64_t za_cmd_buffer_alloc_inline_bytes(ZaCommandBufferState* cb, const void* bytes, uint32_t len, void** out_cpu_ptr) {
    if (out_cpu_ptr) *out_cpu_ptr = nullptr;
    if (!cb || !cb->dev || len == 0) return 0;

    ZaDeviceState* dev = cb->dev;

    if (cb->inline_cpu_ptr == nullptr) {
        if (len > ZA_CB_INLINE_ARENA_BYTES || !acquire_inline_arena_from_pool(dev, cb)) {
            const uint32_t cap = (len > ZA_CB_INLINE_ARENA_BYTES)
                                     ? static_cast<uint32_t>(za_align_up(len, 64))
                                     : ZA_CB_INLINE_ARENA_BYTES;
            ZaBufferState tmp{};
            const uint32_t vk_usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            const uint32_t mem_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if (za_vk_create_buffer(dev, cap, vk_usage, mem_props, true, &tmp) && tmp.contents != nullptr) {
                cb->inline_buf = tmp.vk_buffer;
                cb->inline_alloc = tmp.alloc;
                cb->inline_gpu_addr = tmp.gpu_address;
                cb->inline_cpu_ptr = static_cast<uint8_t*>(tmp.contents);
                cb->inline_capacity = cap;
                cb->inline_offset = 0;
            } else {
                if (tmp.owns_vk_buffer) {
                    za_vk_destroy_buffer(dev, &tmp);
                }
                cb->inline_buf = VK_NULL_HANDLE;
                cb->inline_alloc = {};
                cb->inline_cpu_ptr = static_cast<uint8_t*>(za_alloc_aligned(cap, 64));
                if (!cb->inline_cpu_ptr) return 0;
                cb->inline_gpu_addr = reinterpret_cast<uint64_t>(cb->inline_cpu_ptr);
                cb->inline_capacity = cap;
                cb->inline_offset = 0;
            }
        }
    }

    const uint32_t off = static_cast<uint32_t>(za_align_up(cb->inline_offset, 64));
    if (off + len > cb->inline_capacity) {
        return 0;
    }

    uint8_t* dst = cb->inline_cpu_ptr + off;
    if (bytes) {
        if (len >= 64u) {
            za_avx512_copy_blocks(dst, bytes, len);
        } else {
            memcpy(dst, bytes, len);
        }
    } else {
        memset(dst, 0, len);
    }

    cb->inline_offset = off + static_cast<uint32_t>(za_align_up(len, 64));
    if (out_cpu_ptr) {
        *out_cpu_ptr = dst;
    }
    return cb->inline_gpu_addr + off;
}

void za_cmd_buffer_encode_signal(ZaCommandBufferState* cb, ZaSharedEventState* ev, uint64_t value) {
    if (!cb || !ev) return;
    if (cb->sync_op_count < ZA_MAX_CB_SYNC_OPS) {
        cb->sync_ops[cb->sync_op_count++] = ZaCbSyncOp{ev, nullptr, value, true};
    }
}

void za_cmd_buffer_encode_wait(ZaCommandBufferState* cb, ZaSharedEventState* ev, uint64_t value) {
    if (!cb || !ev) return;
    if (cb->sync_op_count < ZA_MAX_CB_SYNC_OPS) {
        cb->sync_ops[cb->sync_op_count++] = ZaCbSyncOp{ev, nullptr, value, false};
    }
}

void za_cmd_buffer_present_surface(ZaCommandBufferState* cb, uint32_t surface_id, uint32_t plane) {
    if (!cb || !cb->dev || surface_id == 0) return;
    za_cmd_buffer_record_written_surface(cb, surface_id, plane);
    if (cb->status >= 3) {
        za_vk_mark_surface_dirty(cb->dev, surface_id, plane | ZA_NVRM_SS_PLANE_GPU_MARK);
    }
}

} // namespace zenada
