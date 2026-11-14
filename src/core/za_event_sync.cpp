#include "za_driver_state.hpp"

#include <sched.h>

namespace zenada {

namespace {

constinit std::atomic<uint64_t> g_shared_event_next_id{1};

inline VkSemaphore create_timeline_semaphore(ZaDeviceState* dev, uint64_t initial_val) noexcept {
    if (!dev || !dev->vk_engine.vulkan_ready || dev->vk_engine.headless_fallback ||
        dev->vk_engine.device == nullptr || !dev->vk_engine.vk.vkCreateSemaphore) {
        return VK_NULL_HANDLE;
    }

    VkSemaphoreTypeCreateInfo stci{};
    stci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    stci.pNext = nullptr;
    stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    stci.initialValue = initial_val;

    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &stci;
    sci.flags = 0;

    VkSemaphore sem = VK_NULL_HANDLE;
    if (dev->vk_engine.vk.vkCreateSemaphore(dev->vk_engine.device, &sci, nullptr, &sem) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return sem;
}

inline void destroy_timeline_semaphore(ZaDeviceState* dev, VkSemaphore sem) noexcept {
    if (sem == VK_NULL_HANDLE || !dev || !dev->vk_engine.vulkan_ready ||
        dev->vk_engine.device == nullptr || !dev->vk_engine.vk.vkDestroySemaphore) {
        return;
    }
    dev->vk_engine.vk.vkDestroySemaphore(dev->vk_engine.device, sem, nullptr);
}

inline void advance_atomic_max(std::atomic<uint64_t>& target, uint64_t val) noexcept {
    uint64_t cur = target.load(std::memory_order_acquire);
    while (cur < val && !target.compare_exchange_weak(cur, val, std::memory_order_acq_rel, std::memory_order_acquire)) {
    }
}

inline void fire_waiters_for_value(ZaSharedEventState* ev, uint64_t value) noexcept {
    ZaEventWaiter fired[ZA_MAX_EVENT_WAITERS];
    uint32_t fired_count = 0;

    {
        SpinGuard g(ev->waiter_lock);
        for (uint32_t i = 0; i < ZA_MAX_EVENT_WAITERS; ++i) {
            ZaEventWaiter& w = ev->waiters[i];
            if (w.active && value >= w.value) {
                fired[fired_count++] = w;
                w.active = false;
                w.callback = nullptr;
                w.ctx = nullptr;
            }
        }
    }

    for (uint32_t i = 0; i < fired_count; ++i) {
        if (fired[i].callback) {
            fired[i].callback(fired[i].ctx, value);
        }
    }
}

} // namespace

ZaEventState* za_event_create(ZaDeviceState* dev) {
    ZaEventState* ev = za_new<ZaEventState>();
    if (!ev) return nullptr;
    ev->dev = dev;
    ev->signaled_value.store(0, std::memory_order_relaxed);
    ev->vk_semaphore = create_timeline_semaphore(dev, 0);
    return ev;
}

void za_event_destroy(ZaDeviceState* dev, ZaEventState* ev) {
    if (!ev) return;
    ZaDeviceState* d = dev ? dev : ev->dev;
    destroy_timeline_semaphore(d, ev->vk_semaphore);
    ev->vk_semaphore = VK_NULL_HANDLE;
    za_delete(ev);
}

ZaSharedEventState* za_shared_event_create(ZaDeviceState* dev, uint64_t initial_val) {
    ZaSharedEventState* ev = za_new<ZaSharedEventState>();
    if (!ev) return nullptr;
    ev->dev = dev;
    ev->signaled_value.store(initial_val, std::memory_order_release);
    ev->vk_semaphore = create_timeline_semaphore(dev, initial_val);
    ev->global_id = g_shared_event_next_id.fetch_add(1, std::memory_order_relaxed);
    ev->waiter_lock.init();
    memset(ev->waiters, 0, sizeof(ev->waiters));
    return ev;
}

void za_shared_event_destroy(ZaDeviceState* dev, ZaSharedEventState* ev) {
    if (!ev) return;
    {
        SpinGuard g(ev->waiter_lock);
        for (uint32_t i = 0; i < ZA_MAX_EVENT_WAITERS; ++i) {
            ev->waiters[i].active = false;
            ev->waiters[i].callback = nullptr;
            ev->waiters[i].ctx = nullptr;
        }
    }
    ZaDeviceState* d = dev ? dev : ev->dev;
    destroy_timeline_semaphore(d, ev->vk_semaphore);
    ev->vk_semaphore = VK_NULL_HANDLE;
    za_delete(ev);
}

void za_shared_event_signal(ZaSharedEventState* ev, uint64_t value) {
    if (!ev) return;
    ev->signaled_value.store(value, std::memory_order_release);

    ZaDeviceState* dev = ev->dev;
    if (ev->vk_semaphore != VK_NULL_HANDLE &&
        dev &&
        dev->vk_engine.vulkan_ready &&
        !dev->vk_engine.headless_fallback &&
        dev->vk_engine.device != nullptr &&
        dev->vk_engine.vk.vkSignalSemaphore) {
        uint64_t vk_cur = 0;
        bool should_signal = true;
        if (dev->vk_engine.vk.vkGetSemaphoreCounterValue &&
            dev->vk_engine.vk.vkGetSemaphoreCounterValue(dev->vk_engine.device, ev->vk_semaphore, &vk_cur) == VK_SUCCESS) {
            should_signal = (value > vk_cur);
        }
        if (should_signal) {
            VkSemaphoreSignalInfo ssi{};
            ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
            ssi.pNext = nullptr;
            ssi.semaphore = ev->vk_semaphore;
            ssi.value = value;
            dev->vk_engine.vk.vkSignalSemaphore(dev->vk_engine.device, &ssi);
        }
    }

    fire_waiters_for_value(ev, value);
}

bool za_shared_event_wait(ZaSharedEventState* ev, uint64_t value, uint64_t timeout_ms) {
    if (!ev) return false;
    {
        const uint64_t cur = ev->signaled_value.load(std::memory_order_acquire);
        if (cur >= value) {
            fire_waiters_for_value(ev, cur);
            return true;
        }
    }

    ZaDeviceState* dev = ev->dev;
    if (ev->vk_semaphore != VK_NULL_HANDLE &&
        dev &&
        dev->vk_engine.vulkan_ready &&
        !dev->vk_engine.headless_fallback &&
        dev->vk_engine.device != nullptr) {
        if (dev->vk_engine.vk.vkGetSemaphoreCounterValue) {
            uint64_t vk_cur = 0;
            if (dev->vk_engine.vk.vkGetSemaphoreCounterValue(dev->vk_engine.device, ev->vk_semaphore, &vk_cur) == VK_SUCCESS &&
                vk_cur >= value) {
                advance_atomic_max(ev->signaled_value, vk_cur);
                fire_waiters_for_value(ev, vk_cur);
                return true;
            }
        }
        if (timeout_ms > 0 && dev->vk_engine.vk.vkWaitSemaphores) {
            const uint64_t timeout_ns = (timeout_ms >= UINT64_MAX / 1000000ULL)
                ? UINT64_MAX
                : timeout_ms * 1000000ULL;
            VkSemaphoreWaitInfo swi{};
            swi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            swi.pNext = nullptr;
            swi.flags = 0;
            swi.semaphoreCount = 1;
            swi.pSemaphores = &ev->vk_semaphore;
            swi.pValues = &value;
            if (dev->vk_engine.vk.vkWaitSemaphores(dev->vk_engine.device, &swi, timeout_ns) == VK_SUCCESS) {
                uint64_t actual = value;
                if (dev->vk_engine.vk.vkGetSemaphoreCounterValue) {
                    uint64_t vk_cur = 0;
                    if (dev->vk_engine.vk.vkGetSemaphoreCounterValue(dev->vk_engine.device, ev->vk_semaphore, &vk_cur) == VK_SUCCESS &&
                        vk_cur > actual) {
                        actual = vk_cur;
                    }
                }
                advance_atomic_max(ev->signaled_value, actual);
                fire_waiters_for_value(ev, actual);
                return true;
            }
            return ev->signaled_value.load(std::memory_order_acquire) >= value;
        }
    }

    if (timeout_ms == 0) {
        return ev->signaled_value.load(std::memory_order_acquire) >= value;
    }

    const uint64_t now = za_now_ns();
    const uint64_t wait_ns = (timeout_ms >= (UINT64_MAX - now) / 1000000ULL)
        ? (UINT64_MAX - now)
        : timeout_ms * 1000000ULL;
    const uint64_t deadline = (wait_ns > UINT64_MAX - now) ? UINT64_MAX : (now + wait_ns);

    uint32_t spin = 0;
    for (;;) {
        if (ev->signaled_value.load(std::memory_order_acquire) >= value) {
            return true;
        }
        const uint64_t cur_ns = za_now_ns();
        if (cur_ns >= deadline) {
            return ev->signaled_value.load(std::memory_order_acquire) >= value;
        }
        if (spin < 64u) {
            _mm_pause();
            ++spin;
        } else if (spin < 128u) {
            sched_yield();
            ++spin;
        } else {
            const uint64_t rem = deadline - cur_ns;
            const uint64_t sleep_ns = rem < 50000ULL ? rem : 50000ULL;
            struct timespec ts;
            ts.tv_sec = 0;
            ts.tv_nsec = static_cast<long>(sleep_ns);
            nanosleep(&ts, nullptr);
        }
    }
}

void za_shared_event_add_waiter(ZaSharedEventState* ev, uint64_t value, void (*cb)(void*, uint64_t), void* ctx) {
    if (!ev || !cb) return;

    uint64_t cur = ev->signaled_value.load(std::memory_order_acquire);
    if (cur < value &&
        ev->vk_semaphore != VK_NULL_HANDLE &&
        ev->dev &&
        ev->dev->vk_engine.vulkan_ready &&
        !ev->dev->vk_engine.headless_fallback &&
        ev->dev->vk_engine.device != nullptr &&
        ev->dev->vk_engine.vk.vkGetSemaphoreCounterValue) {
        uint64_t vk_cur = 0;
        if (ev->dev->vk_engine.vk.vkGetSemaphoreCounterValue(ev->dev->vk_engine.device, ev->vk_semaphore, &vk_cur) == VK_SUCCESS &&
            vk_cur > cur) {
            advance_atomic_max(ev->signaled_value, vk_cur);
            cur = vk_cur;
        }
    }

    bool fire_now = false;
    {
        SpinGuard g(ev->waiter_lock);
        const uint64_t latest = ev->signaled_value.load(std::memory_order_acquire);
        if (latest > cur) cur = latest;
        if (cur >= value) {
            fire_now = true;
        } else {
            for (uint32_t i = 0; i < ZA_MAX_EVENT_WAITERS; ++i) {
                if (!ev->waiters[i].active) {
                    ev->waiters[i].value = value;
                    ev->waiters[i].callback = cb;
                    ev->waiters[i].ctx = ctx;
                    ev->waiters[i].active = true;
                    return;
                }
            }
        }
    }

    if (fire_now) {
        cb(ctx, cur);
    }
}

ZaFenceState* za_fence_create(ZaDeviceState* dev) {
    ZaFenceState* f = za_new<ZaFenceState>();
    if (!f) return nullptr;
    f->dev = dev;
    f->generation.store(0, std::memory_order_relaxed);
    return f;
}

void za_fence_destroy(ZaDeviceState* dev, ZaFenceState* f) {
    (void)dev;
    if (!f) return;
    za_delete(f);
}

ZaResidencySetState* za_residency_set_create(ZaDeviceState* dev, uint32_t initial_cap) {
    ZaResidencySetState* rs = za_new<ZaResidencySetState>();
    if (!rs) return nullptr;

    const uint32_t cap = (initial_cap < 16u) ? 16u : initial_cap;
    uintptr_t* arr = static_cast<uintptr_t*>(za_zalloc_aligned(sizeof(uintptr_t) * cap, ZA_CACHE_LINE));
    if (!arr) {
        za_delete(rs);
        return nullptr;
    }

    rs->dev = dev;
    rs->allocations = arr;
    rs->count = 0;
    rs->capacity = cap;
    rs->total_bytes = 0;
    rs->committed = false;
    rs->resident = false;
    rs->lock.init();
    return rs;
}

void za_residency_set_destroy(ZaDeviceState* dev, ZaResidencySetState* rs) {
    (void)dev;
    if (!rs) return;
    if (rs->allocations) {
        za_free_aligned(rs->allocations);
        rs->allocations = nullptr;
    }
    za_delete(rs);
}

bool za_residency_set_add(ZaResidencySetState* rs, uintptr_t obj) {
    if (!rs || obj == 0) return false;
    SpinGuard g(rs->lock);
    for (uint32_t i = 0; i < rs->count; ++i) {
        if (rs->allocations[i] == obj) {
            return true;
        }
    }
    if (rs->count >= rs->capacity) {
        const uint32_t new_cap = rs->capacity ? (rs->capacity * 2u) : 16u;
        uintptr_t* new_arr = static_cast<uintptr_t*>(za_zalloc_aligned(sizeof(uintptr_t) * new_cap, ZA_CACHE_LINE));
        if (!new_arr) return false;
        if (rs->allocations && rs->count > 0) {
            memcpy(new_arr, rs->allocations, sizeof(uintptr_t) * rs->count);
        }
        za_free_aligned(rs->allocations);
        rs->allocations = new_arr;
        rs->capacity = new_cap;
    }
    rs->allocations[rs->count++] = obj;
    rs->committed = false;
    return true;
}

void za_residency_set_remove(ZaResidencySetState* rs, uintptr_t obj) {
    if (!rs || obj == 0) return;
    SpinGuard g(rs->lock);
    for (uint32_t i = 0; i < rs->count; ++i) {
        if (rs->allocations[i] == obj) {
            rs->allocations[i] = rs->allocations[rs->count - 1u];
            rs->allocations[rs->count - 1u] = 0;
            --rs->count;
            rs->committed = false;
            return;
        }
    }
}

void za_residency_set_clear(ZaResidencySetState* rs) {
    if (!rs) return;
    SpinGuard g(rs->lock);
    rs->count = 0;
    rs->committed = false;
}

bool za_residency_set_contains(const ZaResidencySetState* rs, uintptr_t obj) {
    if (!rs || obj == 0) return false;
    SpinGuard g(const_cast<SpinLock&>(rs->lock));
    for (uint32_t i = 0; i < rs->count; ++i) {
        if (rs->allocations[i] == obj) {
            return true;
        }
    }
    return false;
}

} // namespace zenada
