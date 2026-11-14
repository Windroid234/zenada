#include "za_driver_state.hpp"

#include <stdio.h>
#include <string.h>

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#endif

namespace zenada {

namespace {

#ifdef __APPLE__

inline bool read_cf_u32(CFTypeRef val, uint32_t* out) noexcept {
    if (!val || !out) return false;
    CFTypeID tid = CFGetTypeID(val);
    if (tid == CFDataGetTypeID()) {
        CFDataRef d = static_cast<CFDataRef>(val);
        CFIndex len = CFDataGetLength(d);
        if (len >= 4) {
            uint32_t v = 0;
            memcpy(&v, CFDataGetBytePtr(d), 4);
            *out = v;
            return true;
        }
        return false;
    }
    if (tid == CFNumberGetTypeID()) {
        int64_t v = 0;
        if (CFNumberGetValue(static_cast<CFNumberRef>(val), kCFNumberSInt64Type, &v)) {
            *out = static_cast<uint32_t>(v);
            return true;
        }
    }
    return false;
}

inline bool read_cf_u64(CFTypeRef val, uint64_t* out) noexcept {
    if (!val || !out) return false;
    CFTypeID tid = CFGetTypeID(val);
    if (tid == CFDataGetTypeID()) {
        CFDataRef d = static_cast<CFDataRef>(val);
        CFIndex len = CFDataGetLength(d);
        if (len >= 8) {
            uint64_t v = 0;
            memcpy(&v, CFDataGetBytePtr(d), 8);
            *out = v;
            return true;
        }
        if (len >= 4) {
            uint32_t v = 0;
            memcpy(&v, CFDataGetBytePtr(d), 4);
            *out = static_cast<uint64_t>(v);
            return true;
        }
        return false;
    }
    if (tid == CFNumberGetTypeID()) {
        int64_t v = 0;
        if (CFNumberGetValue(static_cast<CFNumberRef>(val), kCFNumberSInt64Type, &v)) {
            *out = static_cast<uint64_t>(v);
            return true;
        }
    }
    return false;
}

inline bool read_cf_str(CFTypeRef val, char* out, size_t max_len) noexcept {
    if (!val || !out || max_len == 0) return false;
    CFTypeID tid = CFGetTypeID(val);
    if (tid == CFStringGetTypeID()) {
        return CFStringGetCString(static_cast<CFStringRef>(val), out,
                                  static_cast<CFIndex>(max_len), kCFStringEncodingUTF8) != 0;
    }
    if (tid == CFDataGetTypeID()) {
        CFDataRef d = static_cast<CFDataRef>(val);
        CFIndex len = CFDataGetLength(d);
        if (len <= 0) return false;
        size_t copy_len = static_cast<size_t>(len);
        if (copy_len >= max_len) copy_len = max_len - 1;
        memcpy(out, CFDataGetBytePtr(d), copy_len);
        out[copy_len] = '\0';
        return out[0] != '\0';
    }
    return false;
}

void query_entry_properties(io_registry_entry_t entry, ZaDeviceState* dev) noexcept {
    if (!entry || !dev) return;

    if (CFTypeRef prop = IORegistryEntryCreateCFProperty(entry, CFSTR("vendor-id"), kCFAllocatorDefault, 0)) {
        uint32_t v = 0;
        if (read_cf_u32(prop, &v) && v != 0) {
            dev->vendor_id = v;
        }
        CFRelease(prop);
    }

    if (CFTypeRef prop = IORegistryEntryCreateCFProperty(entry, CFSTR("device-id"), kCFAllocatorDefault, 0)) {
        uint32_t v = 0;
        if (read_cf_u32(prop, &v) && v != 0) {
            dev->device_id = v;
        }
        CFRelease(prop);
    }

    if (CFTypeRef prop = IORegistryEntryCreateCFProperty(entry, CFSTR("revision-id"), kCFAllocatorDefault, 0)) {
        uint32_t v = 0;
        if (read_cf_u32(prop, &v)) {
            dev->revision_id = v;
        }
        CFRelease(prop);
    }

    if (CFTypeRef prop = IORegistryEntryCreateCFProperty(entry, CFSTR("VRAM,totalsize"), kCFAllocatorDefault, 0)) {
        uint64_t v = 0;
        if (read_cf_u64(prop, &v) && v >= (64ULL * 1024ULL * 1024ULL)) {
            dev->vram_total_bytes = v;
        }
        CFRelease(prop);
    } else if (CFTypeRef prop_mb = IORegistryEntryCreateCFProperty(entry, CFSTR("VRAM,totalMB"), kCFAllocatorDefault, 0)) {
        uint32_t mb = 0;
        if (read_cf_u32(prop_mb, &mb) && mb >= 64u) {
            dev->vram_total_bytes = static_cast<uint64_t>(mb) * 1024ULL * 1024ULL;
        }
        CFRelease(prop_mb);
    }

    if (CFTypeRef prop = IORegistryEntryCreateCFProperty(entry, CFSTR("nvrm-bar1-mb"), kCFAllocatorDefault, 0)) {
        uint64_t v = 0;
        if (read_cf_u64(prop, &v) && v > 0) {
            dev->bar1_mb = v;
        }
        CFRelease(prop);
    }

    if (CFTypeRef prop = IORegistryEntryCreateCFProperty(entry, CFSTR("model"), kCFAllocatorDefault, 0)) {
        char buf[128] = {};
        if (read_cf_str(prop, buf, sizeof(buf))) {
            snprintf(dev->device_name, sizeof(dev->device_name), "%s", buf);
        }
        CFRelease(prop);
    }
}

void update_arch_from_pci_id(ZaDeviceState* dev) noexcept {
    const uint32_t did = dev->device_id;
    if (did >= 0x2b80u && did <= 0x2f04u) {
        snprintf(dev->arch_name, sizeof(dev->arch_name), "sm_100");
    } else if (did >= 0x2684u && did <= 0x28e1u) {
        snprintf(dev->arch_name, sizeof(dev->arch_name), "sm_89");
        if (did == ZA_GPU_DEVICE_ID) {
            dev->sm_count = ZA_GPU_SM_COUNT;
        }
    } else if (did >= 0x2200u && did <= 0x25ecu) {
        snprintf(dev->arch_name, sizeof(dev->arch_name), "sm_86");
    } else if (did >= 0x1e02u && did <= 0x21d1u) {
        snprintf(dev->arch_name, sizeof(dev->arch_name), "sm_75");
    }
}

void query_iokit_device_info(uint64_t registry_id, ZaDeviceState* dev) noexcept {
    if (registry_id != 0) {
        CFMutableDictionaryRef match = IORegistryEntryIDMatching(registry_id);
        if (match) {
            io_service_t entry = IOServiceGetMatchingService(kIOMainPortDefault, match);
            if (entry != MACH_PORT_NULL) {
                query_entry_properties(entry, dev);
                io_registry_entry_t parent = MACH_PORT_NULL;
                if (IORegistryEntryGetParentEntry(entry, kIOServicePlane, &parent) == KERN_SUCCESS &&
                    parent != MACH_PORT_NULL) {
                    query_entry_properties(parent, dev);
                    IOObjectRelease(parent);
                }
                IOObjectRelease(entry);
            }
        }
    }

    if (CFMutableDictionaryRef accel_match = IOServiceMatching("NVAccel")) {
        io_service_t accel = IOServiceGetMatchingService(kIOMainPortDefault, accel_match);
        if (accel != MACH_PORT_NULL) {
            if (dev->registry_id == 0) {
                uint64_t rid = 0;
                if (IORegistryEntryGetRegistryEntryID(accel, &rid) == KERN_SUCCESS && rid != 0) {
                    dev->registry_id = rid;
                }
            }
            query_entry_properties(accel, dev);
            io_registry_entry_t parent = MACH_PORT_NULL;
            if (IORegistryEntryGetParentEntry(accel, kIOServicePlane, &parent) == KERN_SUCCESS &&
                parent != MACH_PORT_NULL) {
                query_entry_properties(parent, dev);
                IOObjectRelease(parent);
            }
            IOObjectRelease(accel);
        }
    }

    if (CFMutableDictionaryRef nvrm_match = IOServiceMatching("NVRM")) {
        io_service_t nvrm = IOServiceGetMatchingService(kIOMainPortDefault, nvrm_match);
        if (nvrm != MACH_PORT_NULL) {
            query_entry_properties(nvrm, dev);
            IOObjectRelease(nvrm);
        }
    }

    update_arch_from_pci_id(dev);
}

#endif // __APPLE__

} // namespace

ZaDeviceState* za_device_create(uint64_t registry_id) {
    void* mem = za_zalloc_aligned(sizeof(ZaDeviceState), alignof(ZaDeviceState));
    if (!mem) {
        return nullptr;
    }

    ZaDeviceState* dev = ::new (mem) ZaDeviceState();
    dev->registry_id = registry_id;
    dev->vendor_id = ZA_GPU_VENDOR_ID;
    dev->device_id = ZA_GPU_DEVICE_ID;
    dev->revision_id = ZA_GPU_REVISION_ID;
    dev->sm_count = ZA_GPU_SM_COUNT;
    dev->vram_total_bytes = ZA_GPU_VRAM_BYTES;
    dev->bar1_mb = ZA_GPU_BAR1_MB;
    snprintf(dev->device_name, sizeof(dev->device_name), "NVIDIA GeForce RTX 4050 Laptop GPU");
    snprintf(dev->arch_name, sizeof(dev->arch_name), "sm_89");
    dev->metal_assertions = false;
    dev->maximize_concurrent_compilation = false;
    dev->current_allocated_bytes.store(0, std::memory_order_relaxed);
    dev->next_trace_id.store(1, std::memory_order_relaxed);
    dev->translate_lock.init();

#ifdef __APPLE__
    query_iokit_device_info(registry_id, dev);
#endif

    if (dev->vram_total_bytes == 0) {
        dev->vram_total_bytes = ZA_GPU_VRAM_BYTES;
    }
    if (dev->sm_count == 0) {
        dev->sm_count = ZA_GPU_SM_COUNT;
    }

    if (!dev->cb_slab.init() || !dev->buf_slab.init() || !dev->tex_slab.init()) {
        dev->tex_slab.destroy();
        dev->buf_slab.destroy();
        dev->cb_slab.destroy();
        dev->~ZaDeviceState();
        za_free_aligned(dev);
        return nullptr;
    }

    (void)za_vk_engine_init(dev);
    (void)za_surface_cache_init(dev);
    (void)za_hazard_init(dev);
    (void)za_translate_init(dev);

    return dev;
}

void za_device_destroy(ZaDeviceState* dev) {
    if (!dev) {
        return;
    }

    za_translate_destroy(dev);
    za_hazard_destroy(dev);
    za_surface_cache_destroy(dev);
    za_vk_engine_destroy(dev);

    dev->tex_slab.destroy();
    dev->buf_slab.destroy();
    dev->cb_slab.destroy();

    dev->~ZaDeviceState();
    za_free_aligned(dev);
}

} // namespace zenada
