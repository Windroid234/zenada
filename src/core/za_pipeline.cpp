#include "za_driver_state.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace zenada {

namespace {

// ============================================================================
// Constants & Paths
// ============================================================================

constexpr const char* kTranslatePathPrimary =
    "/Library/GPUBundles/NVMTLDriver.bundle/Contents/MacOS/libnvmtl_translate.dylib";
constexpr const char* kTranslatePathFallback =
    "/Library/GPUBundles/nvmtl/libnvmtl_translate.dylib";
constexpr const char* kLibLLVMPath =
    "/Library/GPUBundles/NVMTLDriver.bundle/Contents/MacOS/air-runtime/libLLVM.dylib";
constexpr const char* kAirDisPath =
    "/Library/GPUBundles/NVMTLDriver.bundle/Contents/MacOS/nvmtl-air-dis";
constexpr const char* kNvmtlBaseDir = "/Library/GPUBundles/nvmtl";
constexpr const char* kAirCacheDir = "/Library/GPUBundles/nvmtl/aircache";
constexpr const char* kSpvCacheDir = "/Library/GPUBundles/nvmtl/spvcache";

constexpr uint32_t kTranslatorCaps = 0x0Bu; // StorageImageRead/WriteWithoutFormat | TypedDummySlots

// ============================================================================
// In-Process libLLVM.dylib Loader (Zero __cxa_guard_acquire, Zero TLS)
// ============================================================================

struct LlvmDisApi {
    os_unfair_lock lock;
    bool attempted;
    bool ready;
    void* handle;
    void* (*context_create)(void);
    void (*context_dispose)(void*);
    void* (*create_membuf)(const char*, size_t, const char*, int);
    int (*parse_bitcode2)(void*, void*, void**);
    char* (*print_module_to_string)(void*);
    void (*dispose_message)(char*);
    void (*dispose_module)(void*);
    void (*dispose_membuf)(void*);
};

constinit LlvmDisApi g_llvm = {
    OS_UNFAIR_LOCK_INIT,
    false,
    false,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

inline void set_err(char* err_buf, size_t err_len, const char* msg) noexcept {
    if (err_buf && err_len > 0) {
        snprintf(err_buf, err_len, "%s", msg ? msg : "unknown error");
    }
}

bool ensure_llvm_loaded() noexcept {
    os_unfair_lock_lock(&g_llvm.lock);
    if (g_llvm.attempted) {
        bool ok = g_llvm.ready;
        os_unfair_lock_unlock(&g_llvm.lock);
        return ok;
    }
    g_llvm.attempted = true;
    g_llvm.handle = dlopen(kLibLLVMPath, RTLD_LAZY | RTLD_LOCAL);
    if (g_llvm.handle) {
        g_llvm.context_create = reinterpret_cast<void* (*)(void)>(
            dlsym(g_llvm.handle, "LLVMContextCreate"));
        g_llvm.context_dispose = reinterpret_cast<void (*)(void*)>(
            dlsym(g_llvm.handle, "LLVMContextDispose"));
        g_llvm.create_membuf = reinterpret_cast<void* (*)(const char*, size_t, const char*, int)>(
            dlsym(g_llvm.handle, "LLVMCreateMemoryBufferWithMemoryRange"));
        g_llvm.parse_bitcode2 = reinterpret_cast<int (*)(void*, void*, void**)>(
            dlsym(g_llvm.handle, "LLVMParseBitcodeInContext2"));
        g_llvm.print_module_to_string = reinterpret_cast<char* (*)(void*)>(
            dlsym(g_llvm.handle, "LLVMPrintModuleToString"));
        g_llvm.dispose_message = reinterpret_cast<void (*)(char*)>(
            dlsym(g_llvm.handle, "LLVMDisposeMessage"));
        g_llvm.dispose_module = reinterpret_cast<void (*)(void*)>(
            dlsym(g_llvm.handle, "LLVMDisposeModule"));
        g_llvm.dispose_membuf = reinterpret_cast<void (*)(void*)>(
            dlsym(g_llvm.handle, "LLVMDisposeMemoryBuffer"));

        g_llvm.ready = (g_llvm.context_create && g_llvm.context_dispose &&
                        g_llvm.create_membuf && g_llvm.parse_bitcode2 &&
                        g_llvm.print_module_to_string && g_llvm.dispose_message &&
                        g_llvm.dispose_module && g_llvm.dispose_membuf);
    }
    bool ok = g_llvm.ready;
    os_unfair_lock_unlock(&g_llvm.lock);
    return ok;
}

// ============================================================================
// Binary & Validation Helpers
// ============================================================================

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0;
    memcpy(&v, p, 2);
    return v;
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    memcpy(&v, p, 4);
    return v;
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    memcpy(&v, p, 8);
    return v;
}

inline bool is_fourcc_upper(const uint8_t* p) noexcept {
    for (int i = 0; i < 4; ++i) {
        if (p[i] < 'A' || p[i] > 'Z') return false;
    }
    return true;
}

inline bool is_raw_bc_magic(const uint8_t* p, size_t len) noexcept {
    return len >= 8 && p[0] == 'B' && p[1] == 'C' && p[2] == 0xC0u && p[3] == 0xDEu;
}

bool unwrap_llvm_bitcode(const uint8_t* data, size_t len,
                         const uint8_t** out_ptr, size_t* out_len) noexcept {
    if (!data || len < 8 || !out_ptr || !out_len) return false;
    uint32_t magic = read_u32_le(data);
    if (magic == ZA_BC_WRAPPER_MAGIC) {
        if (len < 20) return false;
        uint32_t bc_off = read_u32_le(data + 8);
        uint32_t bc_sz = read_u32_le(data + 12);
        if (bc_off < 20 || bc_sz < 8) return false;
        if (static_cast<uint64_t>(bc_off) + bc_sz > len) return false;
        if (!is_raw_bc_magic(data + bc_off, bc_sz)) return false;
        *out_ptr = data + bc_off;
        *out_len = bc_sz;
        return true;
    }
    if (is_raw_bc_magic(data, len)) {
        *out_ptr = data;
        *out_len = len;
        return true;
    }
    return false;
}

inline bool za_validate_spirv(const uint8_t* spv, size_t len) noexcept {
    if (!spv || len < 20 || (len & 3u) != 0) return false;
    return read_u32_le(spv) == ZA_SPIRV_MAGIC;
}

inline uint32_t map_metallib_func_type(uint8_t raw_type, bool apple_metallib) noexcept {
    if (apple_metallib) {
        switch (raw_type) {
            case 0: return 1u; // MTLFunctionTypeVertex
            case 1: return 2u; // MTLFunctionTypeFragment
            case 2: return 3u; // MTLFunctionTypeKernel
            case 3: return 5u; // MTLFunctionTypeVisible
            case 4: return 6u; // MTLFunctionTypeIntersection
            case 5: return 7u; // MTLFunctionTypeMesh
            case 6: return 8u; // MTLFunctionTypeObject
            default: return 3u;
        }
    }
    if (raw_type == 0) return 1u;
    return static_cast<uint32_t>(raw_type);
}

// ============================================================================
// VCF1 / SPC1 On-Disk Cache Helpers
// ============================================================================

bool read_all_fd(int fd, uint8_t** out_buf, size_t* out_len, size_t max_bytes) noexcept {
    struct stat st = {};
    if (fstat(fd, &st) != 0 || st.st_size <= 0 ||
        static_cast<uint64_t>(st.st_size) > max_bytes) {
        return false;
    }
    size_t sz = static_cast<size_t>(st.st_size);
    uint8_t* buf = static_cast<uint8_t*>(za_alloc_aligned(sz + 1, ZA_CACHE_LINE));
    if (!buf) return false;
    size_t total = 0;
    while (total < sz) {
        ssize_t n = read(fd, buf + total, sz - total);
        if (n < 0) {
            if (errno == EINTR) continue;
            za_free_aligned(buf);
            return false;
        }
        if (n == 0) break;
        total += static_cast<size_t>(n);
    }
    if (total != sz) {
        za_free_aligned(buf);
        return false;
    }
    buf[sz] = '\0';
    *out_buf = buf;
    *out_len = sz;
    return true;
}

bool read_vcf1_cache(const char* path, uint8_t** out_payload, size_t* out_len) noexcept {
    if (!path || !out_payload || !out_len) return false;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;

    uint8_t* file_buf = nullptr;
    size_t file_len = 0;
    bool ok = read_all_fd(fd, &file_buf, &file_len, 64u * 1024u * 1024u);
    close(fd);
    if (!ok || file_len < sizeof(ZaCacheFooter)) {
        za_free_aligned(file_buf);
        return false;
    }

    ZaCacheFooter footer = {};
    memcpy(&footer, file_buf + file_len - sizeof(ZaCacheFooter), sizeof(ZaCacheFooter));
    if (footer.magic != ZA_CF_MAGIC ||
        footer.payload_len != file_len - sizeof(ZaCacheFooter)) {
        za_free_aligned(file_buf);
        return false;
    }
    if (za_fnv1a_64(file_buf, footer.payload_len) != footer.fnv1a_hash) {
        za_free_aligned(file_buf);
        return false;
    }

    file_buf[footer.payload_len] = '\0';
    *out_payload = file_buf;
    *out_len = footer.payload_len;
    return true;
}

void write_vcf1_cache(const char* dir_path, const char* file_path,
                      const void* payload, size_t payload_len) noexcept {
    if (!dir_path || !file_path || !payload || payload_len == 0 ||
        payload_len > 64u * 1024u * 1024u) {
        return;
    }

    (void)mkdir(kNvmtlBaseDir, 0755);
    (void)mkdir(dir_path, 0755);

    char tmp_path[512] = {};
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", file_path, static_cast<int>(getpid()));
    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return;

    ZaCacheFooter footer = {};
    footer.magic = ZA_CF_MAGIC;
    footer.payload_len = static_cast<uint32_t>(payload_len);
    footer.fnv1a_hash = za_fnv1a_64(payload, payload_len);

    const uint8_t* p = static_cast<const uint8_t*>(payload);
    size_t rem = payload_len;
    bool write_ok = true;
    while (rem > 0) {
        ssize_t n = write(fd, p, rem);
        if (n < 0) {
            if (errno == EINTR) continue;
            write_ok = false;
            break;
        }
        p += n;
        rem -= static_cast<size_t>(n);
    }

    if (write_ok) {
        const uint8_t* fp = reinterpret_cast<const uint8_t*>(&footer);
        size_t frem = sizeof(footer);
        while (frem > 0) {
            ssize_t n = write(fd, fp, frem);
            if (n < 0) {
                if (errno == EINTR) continue;
                write_ok = false;
                break;
            }
            fp += n;
            frem -= static_cast<size_t>(n);
        }
    }

    close(fd);
    if (!write_ok || rename(tmp_path, file_path) != 0) {
        unlink(tmp_path);
    }
}

// ============================================================================
// AIR Bitcode Disassembler (aircache -> libLLVM.dylib -> nvmtl-air-dis)
// ============================================================================

bool disassemble_via_libllvm(const uint8_t* bc, size_t bc_len,
                             char** out_ir, size_t* out_len) noexcept {
    if (!ensure_llvm_loaded()) return false;
    void* ctx = g_llvm.context_create();
    if (!ctx) return false;

    void* membuf = g_llvm.create_membuf(reinterpret_cast<const char*>(bc), bc_len, "air", 0);
    if (!membuf) {
        g_llvm.context_dispose(ctx);
        return false;
    }

    void* mod = nullptr;
    int fail = g_llvm.parse_bitcode2(ctx, membuf, &mod);
    g_llvm.dispose_membuf(membuf);
    if (fail != 0 || !mod) {
        if (mod) g_llvm.dispose_module(mod);
        g_llvm.context_dispose(ctx);
        return false;
    }

    char* ir_str = g_llvm.print_module_to_string(mod);
    g_llvm.dispose_module(mod);
    g_llvm.context_dispose(ctx);
    if (!ir_str) return false;

    size_t len = strlen(ir_str);
    char* copy = static_cast<char*>(za_alloc_aligned(len + 1, ZA_CACHE_LINE));
    if (!copy) {
        g_llvm.dispose_message(ir_str);
        return false;
    }
    memcpy(copy, ir_str, len + 1);
    g_llvm.dispose_message(ir_str);

    *out_ir = copy;
    *out_len = len;
    return len > 0;
}

bool disassemble_via_subprocess(const uint8_t* bc, size_t bc_len,
                                char** out_ir, size_t* out_len) noexcept {
    if (access(kAirDisPath, X_OK) != 0) return false;

    char in_path[128] = {};
    snprintf(in_path, sizeof(in_path), "/tmp/za_air_%d_%llu.bc",
             static_cast<int>(getpid()),
             static_cast<unsigned long long>(za_now_ns()));
    int in_fd = open(in_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (in_fd < 0) return false;

    size_t rem = bc_len;
    const uint8_t* p = bc;
    bool wrote = true;
    while (rem > 0) {
        ssize_t n = write(in_fd, p, rem);
        if (n < 0) {
            if (errno == EINTR) continue;
            wrote = false;
            break;
        }
        p += n;
        rem -= static_cast<size_t>(n);
    }
    close(in_fd);
    if (!wrote) {
        unlink(in_path);
        return false;
    }

    int pipe_fds[2] = {-1, -1};
    if (pipe(pipe_fds) != 0) {
        unlink(in_path);
        return false;
    }

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, pipe_fds[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&actions, pipe_fds[0]);
    posix_spawn_file_actions_addclose(&actions, pipe_fds[1]);

    char* const argv[] = {const_cast<char*>(kAirDisPath), in_path, nullptr};
    pid_t pid = 0;
    int rc = posix_spawn(&pid, kAirDisPath, &actions, nullptr, argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    close(pipe_fds[1]);

    if (rc != 0) {
        close(pipe_fds[0]);
        unlink(in_path);
        return false;
    }

    size_t cap = 65536;
    size_t total = 0;
    char* buf = static_cast<char*>(za_alloc_aligned(cap, ZA_CACHE_LINE));
    if (buf) {
        for (;;) {
            if (total + 4096 >= cap) {
                if (cap >= 32u * 1024u * 1024u) break;
                size_t new_cap = cap * 2;
                char* nb = static_cast<char*>(za_alloc_aligned(new_cap, ZA_CACHE_LINE));
                if (!nb) break;
                memcpy(nb, buf, total);
                za_free_aligned(buf);
                buf = nb;
                cap = new_cap;
            }
            ssize_t n = read(pipe_fds[0], buf + total, cap - total - 1);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            total += static_cast<size_t>(n);
        }
        buf[total] = '\0';
    }
    close(pipe_fds[0]);

    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    unlink(in_path);

    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || !buf || total == 0) {
        za_free_aligned(buf);
        return false;
    }

    *out_ir = buf;
    *out_len = total;
    return true;
}

bool disassemble_air_bitcode(const uint8_t* raw_slice, size_t raw_len,
                             char** out_ir, size_t* out_len) noexcept {
    if (!raw_slice || raw_len == 0 || !out_ir || !out_len) return false;

    const uint8_t* bc = nullptr;
    size_t bc_len = 0;
    if (!unwrap_llvm_bitcode(raw_slice, raw_len, &bc, &bc_len)) {
        return false;
    }

    uint64_t h = za_fnv1a_64(bc, bc_len);
    char cache_path[512] = {};
    snprintf(cache_path, sizeof(cache_path), "%s/%016llx.ll",
             kAirCacheDir, static_cast<unsigned long long>(h));

    uint8_t* cached_ir = nullptr;
    size_t cached_len = 0;
    if (read_vcf1_cache(cache_path, &cached_ir, &cached_len) && cached_len > 0) {
        *out_ir = reinterpret_cast<char*>(cached_ir);
        *out_len = cached_len;
        return true;
    }

    if (disassemble_via_libllvm(bc, bc_len, out_ir, out_len) ||
        disassemble_via_subprocess(bc, bc_len, out_ir, out_len)) {
        write_vcf1_cache(kAirCacheDir, cache_path, *out_ir, *out_len);
        return true;
    }

    return false;
}

// ============================================================================
// MTLB Directory Parser
// ============================================================================

uint32_t parse_mtlb_entries(const uint8_t* raw, size_t raw_len,
                            ZaFuncEntry* out_entries, uint32_t max_entries) noexcept {
    if (!raw || raw_len < 0x20 || memcmp(raw, "MTLB", 4) != 0) return 0;

    uint64_t dir_off = read_u64_le(raw + 0x18);
    if (dir_off < 0x20 || dir_off + 4 > raw_len) return 0;

    uint32_t entry_count = read_u32_le(raw + dir_off);
    if (entry_count == 0 || entry_count > 65536u) return 0;

    uint64_t hdr_pub_off = 0;
    uint64_t hdr_priv_off = 0;
    uint64_t hdr_bc_off = 0;
    bool has_section_hdr = (raw_len >= 0x58);
    if (has_section_hdr) {
        hdr_pub_off = read_u64_le(raw + 0x28);
        hdr_priv_off = read_u64_le(raw + 0x38);
        hdr_bc_off = read_u64_le(raw + 0x48);
    }
    const bool apple_metallib = (has_section_hdr && hdr_bc_off >= 0x58 && hdr_bc_off < raw_len);

    size_t pos = static_cast<size_t>(dir_off) + 4;
    uint32_t parsed = 0;

    for (uint32_t i = 0; i < entry_count && pos + 4 <= raw_len; ++i) {
        size_t entry_end = raw_len;
        if (!is_fourcc_upper(raw + pos)) {
            if (pos + 8 > raw_len) break;
            uint32_t esz = read_u32_le(raw + pos);
            if (esz < 8 || pos + esz > raw_len || !is_fourcc_upper(raw + pos + 4)) {
                break;
            }
            entry_end = pos + esz;
            pos += 4;
        }

        ZaFuncEntry ent = {};
        ent.func_type = 3u;
        bool saw_endt = false;

        while (pos + 4 <= entry_end) {
            const uint8_t* tag = raw + pos;
            pos += 4;

            if (memcmp(tag, "ENDT", 4) == 0) {
                saw_endt = true;
                if (entry_end < raw_len) {
                    pos = entry_end;
                } else if (pos + 2 <= raw_len && raw[pos] == 0 && raw[pos + 1] == 0) {
                    if (pos + 6 <= raw_len &&
                        (is_fourcc_upper(raw + pos + 2) ||
                         (pos + 10 <= raw_len && is_fourcc_upper(raw + pos + 6)))) {
                        pos += 2;
                    }
                }
                break;
            }

            if (pos + 2 > entry_end) break;
            uint16_t rec_len = read_u16_le(raw + pos);
            pos += 2;
            if (pos + rec_len > entry_end) break;

            if (memcmp(tag, "NAME", 4) == 0) {
                size_t copy_n = rec_len;
                if (copy_n >= sizeof(ent.name)) copy_n = sizeof(ent.name) - 1;
                memcpy(ent.name, raw + pos, copy_n);
                ent.name[copy_n] = '\0';
            } else if (memcmp(tag, "TYPE", 4) == 0 && rec_len >= 1) {
                ent.func_type = map_metallib_func_type(raw[pos], apple_metallib);
            } else if (memcmp(tag, "HASH", 4) == 0 && rec_len >= 32) {
                memcpy(ent.sha256, raw + pos, 32);
            } else if (memcmp(tag, "MDSZ", 4) == 0 && rec_len >= 8) {
                ent.bitcode_size = read_u64_le(raw + pos);
            } else if (memcmp(tag, "OFFT", 4) == 0 && rec_len >= 24) {
                ent.public_md_offset = read_u64_le(raw + pos);
                ent.private_md_offset = read_u64_le(raw + pos + 8);
                ent.bitcode_offset = read_u64_le(raw + pos + 16);
            }

            pos += rec_len;
        }

        if (!saw_endt && entry_end < raw_len) {
            pos = entry_end;
        }

        if (apple_metallib) {
            if (hdr_pub_off >= 0x58 && hdr_pub_off + ent.public_md_offset < raw_len) {
                ent.public_md_offset += hdr_pub_off;
            }
            if (hdr_priv_off >= 0x58 && hdr_priv_off + ent.private_md_offset < raw_len) {
                ent.private_md_offset += hdr_priv_off;
            }
            if (hdr_bc_off + ent.bitcode_offset < raw_len) {
                uint64_t rel = hdr_bc_off + ent.bitcode_offset;
                if (rel + 4 <= raw_len &&
                    (read_u32_le(raw + rel) == ZA_BC_WRAPPER_MAGIC ||
                     is_raw_bc_magic(raw + rel, raw_len - rel))) {
                    ent.bitcode_offset = rel;
                }
            }
        }

        if (ent.bitcode_size == 0 && ent.bitcode_offset + 20 <= raw_len &&
            read_u32_le(raw + ent.bitcode_offset) == ZA_BC_WRAPPER_MAGIC) {
            uint32_t w_off = read_u32_le(raw + ent.bitcode_offset + 8);
            uint32_t w_sz = read_u32_le(raw + ent.bitcode_offset + 12);
            ent.bitcode_size = static_cast<uint64_t>(w_off) + w_sz;
        }

        if (ent.name[0] != '\0') {
            if (out_entries && parsed < max_entries) {
                out_entries[parsed] = ent;
            }
            ++parsed;
        }
    }

    return parsed;
}

// ============================================================================
// Bounds-Safe Minimal JSON Reflection Scanners (Zero std::string / std::vector)
// ============================================================================

const char* json_find_key(const char* buf, size_t len, const char* key) noexcept {
    if (!buf || !key) return nullptr;
    size_t klen = strlen(key);
    for (size_t i = 0; i + klen + 2 < len; ++i) {
        if (buf[i] == '"' && memcmp(buf + i + 1, key, klen) == 0 &&
            buf[i + 1 + klen] == '"') {
            size_t j = i + 2 + klen;
            while (j < len && (buf[j] == ' ' || buf[j] == '\t' ||
                               buf[j] == '\n' || buf[j] == '\r')) {
                ++j;
            }
            if (j < len && buf[j] == ':') {
                ++j;
                while (j < len && (buf[j] == ' ' || buf[j] == '\t' ||
                                   buf[j] == '\n' || buf[j] == '\r')) {
                    ++j;
                }
                return buf + j;
            }
        }
    }
    return nullptr;
}

bool json_parse_string_val(const char* val, const char* end, char* out, size_t out_cap) noexcept {
    if (!val || val >= end || *val != '"' || !out || out_cap == 0) return false;
    ++val;
    size_t n = 0;
    while (val < end && *val != '"') {
        if (*val == '\\' && val + 1 < end) ++val;
        if (n + 1 < out_cap) out[n++] = *val;
        ++val;
    }
    out[n] = '\0';
    return n > 0;
}

bool json_parse_wg_size(const char* json, size_t json_len, uint32_t out_wg[3]) noexcept {
    if (!json || json_len == 0) return false;
    const char* end = json + json_len;
    const char* entries = json_find_key(json, json_len, "entries");
    if (entries) {
        const char* p = entries;
        while (p < end && (*p == ' ' || *p == '[' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
        if (p >= end || *p == ']') return false;
    }
    const char* wg = json_find_key(json, json_len, "workgroup_size");
    if (!wg || wg >= end || *wg != '[') return false;
    ++wg;
    uint32_t vals[3] = {1u, 1u, 1u};
    for (int i = 0; i < 3; ++i) {
        while (wg < end && (*wg == ' ' || *wg == ',' || *wg == '\t' || *wg == '\n' || *wg == '\r')) {
            ++wg;
        }
        if (wg >= end || *wg < '0' || *wg > '9') return false;
        uint32_t v = 0;
        while (wg < end && *wg >= '0' && *wg <= '9') {
            v = v * 10u + static_cast<uint32_t>(*wg - '0');
            ++wg;
        }
        vals[i] = v > 0 ? v : 1u;
    }
    out_wg[0] = vals[0];
    out_wg[1] = vals[1];
    out_wg[2] = vals[2];
    return true;
}

uint32_t infer_func_type_from_reflect_or_ir(const char* json, size_t json_len,
                                            const char* ir, size_t ir_len,
                                            uint32_t current_type) noexcept {
    if (json && json_len > 0) {
        const char* entries = json_find_key(json, json_len, "entries");
        if (entries) {
            const char* p = entries;
            const char* end = json + json_len;
            while (p < end && (*p == ' ' || *p == '[' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
            if (p < end && *p != ']') {
                const char* stage_val = json_find_key(p, static_cast<size_t>(end - p), "stage");
                char stage_str[32] = {};
                if (json_parse_string_val(stage_val, end, stage_str, sizeof(stage_str))) {
                    if (strcmp(stage_str, "vertex") == 0) return 1u;
                    if (strcmp(stage_str, "fragment") == 0) return 2u;
                    if (strcmp(stage_str, "kernel") == 0 || strcmp(stage_str, "compute") == 0) return 3u;
                    if (strcmp(stage_str, "mesh") == 0) return 7u;
                    if (strcmp(stage_str, "object") == 0) return 8u;
                }
            }
        }
    }
    if (ir && ir_len > 0) {
        if (strstr(ir, "!air.vertex") != nullptr) return 1u;
        if (strstr(ir, "!air.fragment") != nullptr) return 2u;
        if (strstr(ir, "!air.kernel") != nullptr) return 3u;
        if (strstr(ir, "!air.mesh") != nullptr) return 7u;
        if (strstr(ir, "!air.object") != nullptr) return 8u;
    }
    return current_type ? current_type : 3u;
}

// ============================================================================
// SPIR-V Translation, Specialization Cache & BDA Lowering Pipeline
// ============================================================================

const char* stage_prefix_for_type(uint32_t func_type) noexcept {
    switch (func_type) {
        case 1u: return "vertex";
        case 2u: return "fragment";
        case 3u: return "kernel";
        case 7u: return "mesh";
        case 8u: return "object";
        default: return "kernel";
    }
}

bool translate_function_to_spirv(ZaDeviceState* dev, ZaFunctionState* fn,
                                 uint32_t forced_func_type,
                                 uint8_t** out_spv, size_t* out_len,
                                 uint32_t* out_lowered_mask,
                                 uint32_t* out_inline_mask,
                                 char* err_buf, size_t err_len) noexcept {
    if (!dev || !fn || !out_spv || !out_len) {
        set_err(err_buf, err_len, "invalid translator arguments");
        return false;
    }
    if (!dev->translate.loaded || !dev->translate.translate || !dev->translate.translate_free) {
        set_err(err_buf, err_len, "shader translator dylib not loaded");
        return false;
    }
    if (!fn->llvm_ir_text || fn->llvm_ir_len == 0) {
        if (!fn->bitcode_ptr || fn->bitcode_len == 0 ||
            !disassemble_air_bitcode(fn->bitcode_ptr, fn->bitcode_len,
                                     &fn->llvm_ir_text, &fn->llvm_ir_len)) {
            set_err(err_buf, err_len, "function has no valid AIR bitcode or LLVM IR");
            return false;
        }
    }

    char stage_buf[300] = {};
    const char* prefix = stage_prefix_for_type(forced_func_type ? forced_func_type : fn->func_type);
    if (fn->name[0] != '\0') {
        snprintf(stage_buf, sizeof(stage_buf), "%s:%s", prefix, fn->name);
    } else {
        snprintf(stage_buf, sizeof(stage_buf), "%s", prefix);
    }

    // Build function constant pointer array
    const uint8_t* fc_ptrs[ZA_MAX_FUNC_CONSTANTS] = {};
    uint32_t fc_n = fn->fc_count;
    if (fc_n > ZA_MAX_FUNC_CONSTANTS) fc_n = ZA_MAX_FUNC_CONSTANTS;
    for (uint32_t i = 0; i < fc_n; ++i) {
        fc_ptrs[i] = fn->fc_payloads[i];
    }

    // Compute template key for SPC1 cache
    uint64_t ir_hash = za_fnv1a_64(fn->llvm_ir_text, fn->llvm_ir_len);
    uint64_t stage_hash = za_fnv1a_64(stage_buf, strlen(stage_buf));
    uint64_t tmpl_key = ir_hash ^ (stage_hash * 0x9e3779b97f4a7c15ULL);

    char spc_path[512] = {};
    snprintf(spc_path, sizeof(spc_path), "%s/%016llx.spc",
             kSpvCacheDir, static_cast<unsigned long long>(tmpl_key));

    uint8_t* raw_spv = nullptr;
    size_t raw_spv_len = 0;
    bool raw_from_translator = false;

    // Try SPC1 template cache + nvmtl_spec_apply fast path
    if (dev->translate.spec_apply) {
        uint8_t* cached_spc = nullptr;
        size_t cached_spc_len = 0;
        if (read_vcf1_cache(spc_path, &cached_spc, &cached_spc_len)) {
            if (cached_spc_len > 8 && read_u32_le(cached_spc) == ZA_SPC1_MAGIC) {
                uint32_t tbl_len = read_u32_le(cached_spc + 4);
                if ((tbl_len % sizeof(ZaSpecConstantEntry)) == 0 &&
                    8u + tbl_len + 20u <= cached_spc_len) {
                    const uint8_t* tbl = cached_spc + 8;
                    const uint8_t* tmpl_spv = cached_spc + 8 + tbl_len;
                    size_t tmpl_spv_len = cached_spc_len - 8 - tbl_len;
                    if (za_validate_spirv(tmpl_spv, tmpl_spv_len)) {
                        if (fc_n == 0 && tbl_len == 0) {
                            raw_spv = static_cast<uint8_t*>(za_alloc_aligned(tmpl_spv_len, ZA_CACHE_LINE));
                            if (raw_spv) {
                                memcpy(raw_spv, tmpl_spv, tmpl_spv_len);
                                raw_spv_len = tmpl_spv_len;
                            }
                        } else {
                            char spec_err[256] = {};
                            if (dev->translate.spec_apply(tmpl_spv, tmpl_spv_len, tbl, tbl_len,
                                                          fn->fc_indices, fn->fc_sizes, fc_ptrs, fc_n,
                                                          &raw_spv, &raw_spv_len, spec_err, sizeof(spec_err)) == 0 &&
                                za_validate_spirv(raw_spv, raw_spv_len)) {
                                raw_from_translator = true;
                            } else if (raw_spv) {
                                dev->translate.translate_free(raw_spv, raw_spv_len);
                                raw_spv = nullptr;
                                raw_spv_len = 0;
                            }
                        }
                    }
                }
            }
            za_free_aligned(cached_spc);
        }
    }

    // Cold-cache translation path
    if (!raw_spv) {
        SpinGuard tg(dev->translate_lock);
        if (dev->translate.set_threadgroup_lengths) {
            dev->translate.set_threadgroup_lengths(nullptr, 0);
        }
        if (dev->translate.set_raster_sample_count) {
            dev->translate.set_raster_sample_count(1u);
        }

        if (dev->translate.translate_spec && dev->translate.spec_apply) {
            uint8_t* tmpl_spv = nullptr;
            size_t tmpl_len = 0;
            uint8_t* tbl = nullptr;
            size_t tbl_len = 0;
            char local_err[256] = {};

            if (dev->translate.translate_spec(fn->llvm_ir_text, prefix,
                                              &tmpl_spv, &tmpl_len, &tbl, &tbl_len,
                                              local_err, sizeof(local_err)) == 0 &&
                za_validate_spirv(tmpl_spv, tmpl_len) &&
                (tbl_len % sizeof(ZaSpecConstantEntry)) == 0) {

                // Persist SPC1 + VCF1 template cache
                size_t spc_total = 8 + tbl_len + tmpl_len;
                uint8_t* spc_blob = static_cast<uint8_t*>(za_alloc_aligned(spc_total, ZA_CACHE_LINE));
                if (spc_blob) {
                    uint32_t hdr[2] = {ZA_SPC1_MAGIC, static_cast<uint32_t>(tbl_len)};
                    memcpy(spc_blob, hdr, 8);
                    if (tbl_len > 0 && tbl) memcpy(spc_blob + 8, tbl, tbl_len);
                    memcpy(spc_blob + 8 + tbl_len, tmpl_spv, tmpl_len);
                    write_vcf1_cache(kSpvCacheDir, spc_path, spc_blob, spc_total);
                    za_free_aligned(spc_blob);
                }

                if (fc_n == 0 && tbl_len == 0) {
                    raw_spv = tmpl_spv;
                    raw_spv_len = tmpl_len;
                    raw_from_translator = true;
                    tmpl_spv = nullptr;
                } else {
                    if (dev->translate.spec_apply(tmpl_spv, tmpl_len, tbl, tbl_len,
                                                  fn->fc_indices, fn->fc_sizes, fc_ptrs, fc_n,
                                                  &raw_spv, &raw_spv_len,
                                                  err_buf, err_len) == 0 &&
                        za_validate_spirv(raw_spv, raw_spv_len)) {
                        raw_from_translator = true;
                    } else if (raw_spv) {
                        dev->translate.translate_free(raw_spv, raw_spv_len);
                        raw_spv = nullptr;
                        raw_spv_len = 0;
                    }
                }
            }
            if (tmpl_spv) dev->translate.translate_free(tmpl_spv, tmpl_len);
            if (tbl) dev->translate.translate_free(tbl, tbl_len);
        }

        if (!raw_spv) {
            int rc = -1;
            if (fc_n > 0 && dev->translate.translate_fc) {
                rc = dev->translate.translate_fc(fn->llvm_ir_text, prefix,
                                                 fn->fc_indices, fn->fc_sizes, fc_ptrs, fc_n,
                                                 &raw_spv, &raw_spv_len, err_buf, err_len);
            } else {
                rc = dev->translate.translate(fn->llvm_ir_text, prefix,
                                              &raw_spv, &raw_spv_len, err_buf, err_len);
            }
            if (rc != 0 || !za_validate_spirv(raw_spv, raw_spv_len)) {
                if (raw_spv) dev->translate.translate_free(raw_spv, raw_spv_len);
                if (err_buf && err_len > 0 && err_buf[0] == '\0') {
                    set_err(err_buf, err_len, "AIR to SPIR-V translation produced invalid SPIR-V");
                }
                return false;
            }
            raw_from_translator = true;
        }
    }

    // Lower buffer bindings to PhysicalStorageBuffer64 (BDA)
    uint8_t* lowered = nullptr;
    size_t lowered_len = 0;
    uint32_t bda_lowered = 0;
    uint32_t bda_inline = 0;

    if (dev->translate.lower_buffer_addresses_g2) {
        uint32_t info[5] = {};
        char bda_err[256] = {};
        // Bit 0 (1): alignment guard; Bit 2 (4): inline root BDA in push constants;
        // Binding 30 remains StorageBuffer matching Set 0/1 descriptor layout.
        if (dev->translate.lower_buffer_addresses_g2(raw_spv, raw_spv_len, 0x5u, 0xFu,
                                                     &lowered, &lowered_len, info,
                                                     bda_err, sizeof(bda_err)) == 0 &&
            za_validate_spirv(lowered, lowered_len)) {
            bda_lowered = info[0];
            bda_inline = info[4];
        } else if (lowered) {
            dev->translate.translate_free(lowered, lowered_len);
            lowered = nullptr;
            lowered_len = 0;
        }
    }

    if (!lowered && dev->translate.lower_buffer_addresses_ex) {
        uint32_t info[4] = {};
        char bda_err[256] = {};
        if (dev->translate.lower_buffer_addresses_ex(raw_spv, raw_spv_len, 0x1u,
                                                     &lowered, &lowered_len, info,
                                                     bda_err, sizeof(bda_err)) == 0 &&
            za_validate_spirv(lowered, lowered_len)) {
            bda_lowered = info[0];
        } else if (lowered) {
            dev->translate.translate_free(lowered, lowered_len);
            lowered = nullptr;
            lowered_len = 0;
        }
    }

    if (!lowered && dev->translate.lower_buffer_addresses) {
        char bda_err[256] = {};
        if (dev->translate.lower_buffer_addresses(raw_spv, raw_spv_len,
                                                  &lowered, &lowered_len,
                                                  bda_err, sizeof(bda_err)) != 0 ||
            !za_validate_spirv(lowered, lowered_len)) {
            if (lowered) dev->translate.translate_free(lowered, lowered_len);
            lowered = nullptr;
            lowered_len = 0;
        }
    }

    if (lowered) {
        if (raw_from_translator) {
            dev->translate.translate_free(raw_spv, raw_spv_len);
        } else {
            za_free_aligned(raw_spv);
        }
        uint8_t* copy = static_cast<uint8_t*>(za_alloc_aligned(lowered_len, ZA_CACHE_LINE));
        if (!copy) {
            dev->translate.translate_free(lowered, lowered_len);
            set_err(err_buf, err_len, "OOM copying lowered SPIR-V");
            return false;
        }
        memcpy(copy, lowered, lowered_len);
        dev->translate.translate_free(lowered, lowered_len);
        *out_spv = copy;
        *out_len = lowered_len;
    } else {
        if (raw_from_translator) {
            uint8_t* copy = static_cast<uint8_t*>(za_alloc_aligned(raw_spv_len, ZA_CACHE_LINE));
            if (!copy) {
                dev->translate.translate_free(raw_spv, raw_spv_len);
                set_err(err_buf, err_len, "OOM copying SPIR-V");
                return false;
            }
            memcpy(copy, raw_spv, raw_spv_len);
            dev->translate.translate_free(raw_spv, raw_spv_len);
            *out_spv = copy;
            *out_len = raw_spv_len;
        } else {
            *out_spv = raw_spv;
            *out_len = raw_spv_len;
        }
    }

    if (out_lowered_mask) *out_lowered_mask = bda_lowered;
    if (out_inline_mask) *out_inline_mask = bda_inline;
    return za_validate_spirv(*out_spv, *out_len);
}

void update_function_reflection(ZaDeviceState* dev, ZaFunctionState* fn) noexcept {
    if (!dev || !fn || !fn->llvm_ir_text || fn->llvm_ir_len == 0) return;
    if (!dev->translate.loaded || !dev->translate.reflect) {
        fn->func_type = infer_func_type_from_reflect_or_ir(nullptr, 0,
                                                           fn->llvm_ir_text, fn->llvm_ir_len,
                                                           fn->func_type);
        return;
    }

    fn->func_type = infer_func_type_from_reflect_or_ir(nullptr, 0,
                                                       fn->llvm_ir_text, fn->llvm_ir_len,
                                                       fn->func_type);
    const char* stage_prefix = stage_prefix_for_type(fn->func_type);

    uint8_t* json = nullptr;
    size_t json_len = 0;
    char err[128] = {};
    int rc = -1;

    if (fn->fc_count > 0 && dev->translate.reflect_fc) {
        const uint8_t* ptrs[ZA_MAX_FUNC_CONSTANTS] = {};
        uint32_t n = fn->fc_count > ZA_MAX_FUNC_CONSTANTS ? ZA_MAX_FUNC_CONSTANTS : fn->fc_count;
        for (uint32_t i = 0; i < n; ++i) ptrs[i] = fn->fc_payloads[i];
        rc = dev->translate.reflect_fc(fn->llvm_ir_text, stage_prefix,
                                       fn->fc_indices, fn->fc_sizes, ptrs, n,
                                       &json, &json_len, err, sizeof(err));
    } else {
        rc = dev->translate.reflect(fn->llvm_ir_text, stage_prefix,
                                    &json, &json_len, err, sizeof(err));
    }

    if (rc == 0 && json && json_len > 0) {
        const char* jstr = reinterpret_cast<const char*>(json);
        fn->func_type = infer_func_type_from_reflect_or_ir(jstr, json_len,
                                                           fn->llvm_ir_text, fn->llvm_ir_len,
                                                           fn->func_type);
        (void)json_parse_wg_size(jstr, json_len, fn->workgroup_size);
    }
    if (json && dev->translate.translate_free) {
        dev->translate.translate_free(json, json_len);
    }
}

uint32_t extract_inline_bda_slots(uint32_t inline_mask, uint32_t* out_slots, uint32_t max_slots) noexcept {
    uint32_t count = 0;
    for (uint32_t bit = 0; bit < 30u && count < max_slots; ++bit) {
        if (inline_mask & (1u << bit)) {
            if (out_slots) out_slots[count] = bit;
            ++count;
        }
    }
    return count;
}

} // namespace

// ============================================================================
// Public Cross-Module Translator, Library, Function & PSO Entry Points
// ============================================================================

bool za_translate_init(ZaDeviceState* dev) {
    if (!dev) return false;
    if (dev->translate.loaded) return true;

    void* h = dlopen(kTranslatePathPrimary, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        h = dlopen(kTranslatePathFallback, RTLD_NOW | RTLD_LOCAL);
    }
    if (!h) {
        return false;
    }

    ZaTranslateDispatch& t = dev->translate;
    t.dylib_handle = h;
    t.translate = reinterpret_cast<PFN_nvmtl_translate>(dlsym(h, "nvmtl_translate"));
    t.translate_fc = reinterpret_cast<PFN_nvmtl_translate_fc>(dlsym(h, "nvmtl_translate_fc"));
    t.translate_free = reinterpret_cast<PFN_nvmtl_translate_free>(dlsym(h, "nvmtl_translate_free"));
    t.lower_buffer_addresses = reinterpret_cast<PFN_nvmtl_lower_buffer_addresses>(dlsym(h, "nvmtl_lower_buffer_addresses"));
    t.lower_buffer_addresses_ex = reinterpret_cast<PFN_nvmtl_lower_buffer_addresses_ex>(dlsym(h, "nvmtl_lower_buffer_addresses_ex"));
    t.lower_buffer_addresses_g2 = reinterpret_cast<PFN_nvmtl_lower_buffer_addresses_g2>(dlsym(h, "nvmtl_lower_buffer_addresses_g2"));
    t.table_to_uniform = reinterpret_cast<PFN_nvmtl_table_to_uniform>(dlsym(h, "nvmtl_table_to_uniform"));
    t.promote_gl_uniform = reinterpret_cast<PFN_nvmtl_promote_gl_uniform>(dlsym(h, "nvmtl_promote_gl_uniform"));
    t.translate_samplers = reinterpret_cast<PFN_nvmtl_translate_samplers>(dlsym(h, "nvmtl_translate_samplers"));
    t.set_threadgroup_lengths = reinterpret_cast<PFN_nvmtl_translate_set_threadgroup_lengths>(dlsym(h, "nvmtl_translate_set_threadgroup_lengths"));
    t.set_kernel_stage_in = reinterpret_cast<PFN_nvmtl_translate_set_kernel_stage_in>(dlsym(h, "nvmtl_translate_set_kernel_stage_in"));
    t.set_raster_sample_count = reinterpret_cast<PFN_nvmtl_translate_set_raster_sample_count>(dlsym(h, "nvmtl_translate_set_raster_sample_count"));
    t.translate_spec = reinterpret_cast<PFN_nvmtl_translate_spec>(dlsym(h, "nvmtl_translate_spec"));
    t.spec_apply = reinterpret_cast<PFN_nvmtl_spec_apply>(dlsym(h, "nvmtl_spec_apply"));
    t.reflect = reinterpret_cast<PFN_nvmtl_reflect>(dlsym(h, "nvmtl_reflect"));
    t.reflect_fc = reinterpret_cast<PFN_nvmtl_reflect_fc>(dlsym(h, "nvmtl_reflect_fc"));
    t.visible_refs = reinterpret_cast<PFN_nvmtl_visible_refs>(dlsym(h, "nvmtl_visible_refs"));
    t.link_visible = reinterpret_cast<PFN_nvmtl_link_visible>(dlsym(h, "nvmtl_link_visible"));
    t.link_runtime = reinterpret_cast<PFN_nvmtl_link_runtime>(dlsym(h, "nvmtl_link_runtime"));
    t.link_externs = reinterpret_cast<PFN_nvmtl_link_externs>(dlsym(h, "nvmtl_link_externs"));
    t.lower_mesh = reinterpret_cast<PFN_nvmtl_lower_mesh>(dlsym(h, "nvmtl_lower_mesh"));
    t.lower_mesh2 = reinterpret_cast<PFN_nvmtl_lower_mesh2>(dlsym(h, "nvmtl_lower_mesh2"));
    t.tile_rewrite = reinterpret_cast<PFN_nvmtl_tile_rewrite>(dlsym(h, "nvmtl_tile_rewrite"));
    t.set_caps = reinterpret_cast<PFN_nvmtl_translate_set_caps>(dlsym(h, "nvmtl_translate_set_caps"));

    t.loaded = (t.translate != nullptr && t.translate_free != nullptr);
    if (!t.loaded) {
        dlclose(h);
        memset(&t, 0, sizeof(t));
        return false;
    }

    if (t.set_caps) {
        t.set_caps(kTranslatorCaps);
    }
    return true;
}

void za_translate_destroy(ZaDeviceState* dev) {
    if (!dev) return;
    if (dev->translate.dylib_handle) {
        dlclose(dev->translate.dylib_handle);
    }
    memset(&dev->translate, 0, sizeof(dev->translate));
}

static inline uint32_t za_read_u32_be(const uint8_t* p) noexcept {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) |
           (uint32_t(p[2]) << 8)  | uint32_t(p[3]);
}

static inline uint64_t za_read_u64_be(const uint8_t* p) noexcept {
    return (uint64_t(za_read_u32_be(p)) << 32) | uint64_t(za_read_u32_be(p + 4));
}

// Unwrap Mach-O universal fat binary (0xCAFEBABE / 0xCAFEBABF) containing an MTLB / AIR slice
static bool unwrap_fat_metallib_slice(const uint8_t* b, size_t len,
                                      const uint8_t** out_ptr, size_t* out_len) noexcept {
    if (!b || len < 8 || !out_ptr || !out_len) return false;
    *out_ptr = b;
    *out_len = len;
    if (b[0] != 0xCAu || b[1] != 0xFEu || b[2] != 0xBAu || (b[3] != 0xBEu && b[3] != 0xBFu)) {
        return true;
    }
    const bool is64 = (b[3] == 0xBFu);
    const uint32_t nfat = za_read_u32_be(b + 4);
    if (nfat == 0u || nfat > 256u) return false;
    const size_t stride = is64 ? 32u : 20u;
    if (8u + size_t(nfat) * stride > len) return false;

    for (uint32_t i = 0; i < nfat; ++i) {
        const uint8_t* ent = b + 8u + size_t(i) * stride;
        const uint64_t foff = is64 ? za_read_u64_be(ent + 8) : za_read_u32_be(ent + 8);
        const uint64_t fsz  = is64 ? za_read_u64_be(ent + 16) : za_read_u32_be(ent + 12);
        if (foff > len || fsz < 4u || fsz > len - foff) continue;
        const uint8_t* sl = b + foff;
        if ((sl[0] == 'M' && sl[1] == 'T' && sl[2] == 'L' && sl[3] == 'B') ||
            read_u32_le(sl) == ZA_BC_WRAPPER_MAGIC ||
            is_raw_bc_magic(sl, static_cast<size_t>(fsz))) {
            *out_ptr = sl;
            *out_len = static_cast<size_t>(fsz);
            return true;
        }
    }
    return false;
}

bool za_validate_air_bitcode(const void* data, size_t len) {
    if (!data || len < 4) return false;
    const uint8_t* b = static_cast<const uint8_t*>(data);
    const uint8_t* slice = nullptr;
    size_t slice_len = 0;
    if (!unwrap_fat_metallib_slice(b, len, &slice, &slice_len)) return false;
    b = slice;
    len = slice_len;

    // 1. Apple .metallib ('MTLB') container
    if (b[0] == 'M' && b[1] == 'T' && b[2] == 'L' && b[3] == 'B') {
        if (len < 0x20) return false;
        uint64_t dir_off = read_u64_le(b + 0x18);
        if (dir_off < 0x20 || dir_off + 4 > len) return false;
        uint32_t entry_count = read_u32_le(b + dir_off);
        if (entry_count > 65536u) return false;
        if (entry_count > 0 && dir_off + 8 > len) return false;
        return true;
    }

    // 2. LLVM Bitcode Wrapper (0x0B17C0DE) -> inner raw bitcode ('BC\xC0\xDE')
    if (read_u32_le(b) == ZA_BC_WRAPPER_MAGIC) {
        const uint8_t* inner = nullptr;
        size_t inner_len = 0;
        return unwrap_llvm_bitcode(b, len, &inner, &inner_len);
    }

    // 3. Raw LLVM Bitcode ('BC\xC0\xDE')
    if (is_raw_bc_magic(b, len)) {
        return true;
    }

    return false;
}

ZaLibraryState* za_library_create_from_data(ZaDeviceState* dev, const void* data, size_t len,
                                            char* err_buf, size_t err_len) {
    if (!dev) {
        set_err(err_buf, err_len, "null device");
        return nullptr;
    }
    const uint8_t* slice = static_cast<const uint8_t*>(data);
    size_t slice_len = len;
    if (!unwrap_fat_metallib_slice(slice, len, &slice, &slice_len) ||
        !za_validate_air_bitcode(slice, slice_len)) {
        set_err(err_buf, err_len, "invalid or corrupt metallib / AIR bitcode payload");
        return nullptr;
    }

    uint8_t* raw_copy = static_cast<uint8_t*>(za_alloc_aligned(slice_len, ZA_CACHE_LINE));
    if (!raw_copy) {
        set_err(err_buf, err_len, "out of host memory allocating library data");
        return nullptr;
    }
    memcpy(raw_copy, slice, slice_len);

    void* mem = za_zalloc_aligned(sizeof(ZaLibraryState), alignof(ZaLibraryState));
    if (!mem) {
        za_free_aligned(raw_copy);
        set_err(err_buf, err_len, "out of host memory allocating ZaLibraryState");
        return nullptr;
    }

    ZaLibraryState* lib = ::new (mem) ZaLibraryState();
    lib->dev = dev;
    lib->raw_data = raw_copy;
    lib->raw_len = slice_len;
    lib->is_metallib = (slice_len >= 0x20 && memcmp(raw_copy, "MTLB", 4) == 0);
    if (lib->is_metallib) {
        lib->library_type = (raw_copy[0x0A] == 2u) ? 1u : 0u;
    } else {
        lib->library_type = 0u;
    }

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    CC_SHA256(raw_copy, static_cast<CC_LONG>(slice_len), lib->sha256);
#pragma clang diagnostic pop

    return lib;
}

void za_library_destroy(ZaLibraryState* lib) {
    if (!lib) return;
    if (lib->raw_data) {
        za_free_aligned(lib->raw_data);
        lib->raw_data = nullptr;
    }
    lib->~ZaLibraryState();
    za_free_aligned(lib);
}

uint32_t za_library_list_functions(ZaLibraryState* lib, ZaFuncEntry* out_entries, uint32_t max_entries) {
    if (!lib || !lib->raw_data || lib->raw_len == 0) return 0;

    if (lib->is_metallib) {
        return parse_mtlb_entries(lib->raw_data, lib->raw_len, out_entries, max_entries);
    }

    if (out_entries && max_entries >= 1) {
        ZaFuncEntry ent = {};
        snprintf(ent.name, sizeof(ent.name), "main");
        ent.func_type = 3u;
        memcpy(ent.sha256, lib->sha256, 32);
        ent.bitcode_offset = 0;
        ent.bitcode_size = lib->raw_len;
        out_entries[0] = ent;
    }
    return 1u;
}

ZaFunctionState* za_library_create_function(ZaLibraryState* lib, const char* name,
                                            const uint32_t* fc_indices, const uint32_t* fc_sizes,
                                            const uint8_t* const* fc_payloads, uint32_t fc_count,
                                            char* err_buf, size_t err_len) {
    if (!lib || !lib->dev || !name || name[0] == '\0') {
        set_err(err_buf, err_len, "invalid library or function name");
        return nullptr;
    }

    ZaFuncEntry matched = {};
    bool found = false;

    if (lib->is_metallib) {
        uint32_t total = za_library_list_functions(lib, nullptr, 0);
        if (total == 0) {
            set_err(err_buf, err_len, "metallib contains no function directory entries");
            return nullptr;
        }
        uint32_t cap = total > 4096u ? 4096u : total;
        ZaFuncEntry* entries = static_cast<ZaFuncEntry*>(
            za_alloc_aligned(sizeof(ZaFuncEntry) * cap, ZA_CACHE_LINE));
        if (!entries) {
            set_err(err_buf, err_len, "out of host memory listing metallib functions");
            return nullptr;
        }
        uint32_t count = za_library_list_functions(lib, entries, cap);
        for (uint32_t i = 0; i < count; ++i) {
            if (strncmp(entries[i].name, name, sizeof(entries[i].name)) == 0) {
                matched = entries[i];
                found = true;
                break;
            }
        }
        za_free_aligned(entries);
    } else {
        snprintf(matched.name, sizeof(matched.name), "%s", name);
        matched.func_type = 3u;
        memcpy(matched.sha256, lib->sha256, 32);
        matched.bitcode_offset = 0;
        matched.bitcode_size = lib->raw_len;
        found = true;
    }

    if (!found) {
        set_err(err_buf, err_len, "function not found in library");
        return nullptr;
    }

    if (matched.bitcode_size == 0 ||
        matched.bitcode_offset > lib->raw_len ||
        matched.bitcode_size > lib->raw_len - matched.bitcode_offset) {
        set_err(err_buf, err_len, "function bitcode slice is out of bounds");
        return nullptr;
    }

    const uint8_t* slice_ptr = lib->raw_data + matched.bitcode_offset;
    size_t slice_len = static_cast<size_t>(matched.bitcode_size);
    const uint8_t* unwrapped = nullptr;
    size_t unwrapped_len = 0;
    if (!unwrap_llvm_bitcode(slice_ptr, slice_len, &unwrapped, &unwrapped_len)) {
        set_err(err_buf, err_len, "function slice does not contain valid LLVM AIR bitcode");
        return nullptr;
    }

    void* fn_mem = za_zalloc_aligned(sizeof(ZaFunctionState), alignof(ZaFunctionState));
    if (!fn_mem) {
        set_err(err_buf, err_len, "out of host memory allocating ZaFunctionState");
        return nullptr;
    }

    ZaFunctionState* fn = ::new (fn_mem) ZaFunctionState();
    fn->dev = lib->dev;
    fn->lib = lib;
    snprintf(fn->name, sizeof(fn->name), "%s", matched.name);
    fn->func_type = matched.func_type;
    memcpy(fn->bitcode_hash, matched.sha256, 32);

    bool hash_zero = true;
    for (size_t i = 0; i < 32; ++i) {
        if (fn->bitcode_hash[i] != 0) {
            hash_zero = false;
            break;
        }
    }
    if (hash_zero) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        CC_SHA256(unwrapped, static_cast<CC_LONG>(unwrapped_len), fn->bitcode_hash);
#pragma clang diagnostic pop
    }

    fn->bitcode_ptr = static_cast<uint8_t*>(za_alloc_aligned(unwrapped_len, ZA_CACHE_LINE));
    if (!fn->bitcode_ptr) {
        za_function_destroy(fn);
        set_err(err_buf, err_len, "out of host memory copying bitcode slice");
        return nullptr;
    }
    memcpy(fn->bitcode_ptr, unwrapped, unwrapped_len);
    fn->bitcode_len = unwrapped_len;

    fn->workgroup_size[0] = 1u;
    fn->workgroup_size[1] = 1u;
    fn->workgroup_size[2] = 1u;

    if (fc_count > 0 && fc_indices && fc_sizes && fc_payloads) {
        uint32_t n = fc_count > ZA_MAX_FUNC_CONSTANTS ? ZA_MAX_FUNC_CONSTANTS : fc_count;
        fn->has_fc_values = true;
        fn->fc_count = n;
        for (uint32_t i = 0; i < n; ++i) {
            fn->fc_indices[i] = fc_indices[i];
            uint32_t sz = fc_sizes[i] <= 16u ? fc_sizes[i] : 16u;
            fn->fc_sizes[i] = sz;
            if (fc_payloads[i] && sz > 0) {
                memcpy(fn->fc_payloads[i], fc_payloads[i], sz);
            }
        }
    }

    (void)disassemble_air_bitcode(fn->bitcode_ptr, fn->bitcode_len,
                                  &fn->llvm_ir_text, &fn->llvm_ir_len);
    update_function_reflection(lib->dev, fn);

    return fn;
}

void za_function_destroy(ZaFunctionState* fn) {
    if (!fn) return;
    if (fn->bitcode_ptr) {
        za_free_aligned(fn->bitcode_ptr);
        fn->bitcode_ptr = nullptr;
    }
    if (fn->llvm_ir_text) {
        za_free_aligned(fn->llvm_ir_text);
        fn->llvm_ir_text = nullptr;
    }
    fn->~ZaFunctionState();
    za_free_aligned(fn);
}

ZaComputePipelineState* za_compute_pso_create(ZaDeviceState* dev, ZaFunctionState* fn,
                                              char* err_buf, size_t err_len) {
    if (!dev || !fn) {
        set_err(err_buf, err_len, "null device or compute function");
        return nullptr;
    }

    uint8_t* spv = nullptr;
    size_t spv_len = 0;
    uint32_t bda_mask = 0;
    uint32_t inline_mask = 0;
    if (!translate_function_to_spirv(dev, fn, 3u, &spv, &spv_len,
                                     &bda_mask, &inline_mask, err_buf, err_len)) {
        return nullptr;
    }

    if (!za_validate_spirv(spv, spv_len)) {
        za_free_aligned(spv);
        set_err(err_buf, err_len, "translated compute SPIR-V failed header validation");
        return nullptr;
    }

    void* mem = za_zalloc_aligned(sizeof(ZaComputePipelineState), alignof(ZaComputePipelineState));
    if (!mem) {
        za_free_aligned(spv);
        set_err(err_buf, err_len, "out of host memory allocating ZaComputePipelineState");
        return nullptr;
    }

    ZaComputePipelineState* pso = ::new (mem) ZaComputePipelineState();
    pso->dev = dev;
    pso->workgroup_size[0] = fn->workgroup_size[0] ? fn->workgroup_size[0] : 1u;
    pso->workgroup_size[1] = fn->workgroup_size[1] ? fn->workgroup_size[1] : 1u;
    pso->workgroup_size[2] = fn->workgroup_size[2] ? fn->workgroup_size[2] : 1u;
    pso->bda_lowered_mask = bda_mask;
    pso->inline_bda_count = extract_inline_bda_slots(inline_mask, pso->inline_bda_slots,
                                                     ZA_MAX_INLINE_ROOT_BDA);

    if (dev->vk_engine.vulkan_ready &&
        dev->vk_engine.device != VK_NULL_HANDLE &&
        dev->vk_engine.vk.vkCreateShaderModule &&
        dev->vk_engine.vk.vkCreateComputePipelines) {

        VkShaderModuleCreateInfo smci = {};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv_len;
        smci.pCode = reinterpret_cast<const uint32_t*>(spv);

        VkResult res = dev->vk_engine.vk.vkCreateShaderModule(
            dev->vk_engine.device, &smci, nullptr, &pso->comp_module);
        if (res != VK_SUCCESS || pso->comp_module == VK_NULL_HANDLE) {
            za_free_aligned(spv);
            za_compute_pso_destroy(pso);
            set_err(err_buf, err_len, "vkCreateShaderModule failed for compute pipeline");
            return nullptr;
        }

        const VkSpecializationMapEntry spec_entries[3] = {
            {0u, 0u, sizeof(uint32_t)},
            {1u, 4u, sizeof(uint32_t)},
            {2u, 8u, sizeof(uint32_t)},
        };
        const uint32_t spec_data[3] = {
            pso->workgroup_size[0],
            pso->workgroup_size[1],
            pso->workgroup_size[2],
        };
        VkSpecializationInfo spec_info = {};
        spec_info.mapEntryCount = 3u;
        spec_info.pMapEntries = spec_entries;
        spec_info.dataSize = sizeof(spec_data);
        spec_info.pData = spec_data;

        VkComputePipelineCreateInfo cpci = {};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = pso->comp_module;
        cpci.stage.pName = "main";
        cpci.stage.pSpecializationInfo = &spec_info;
        cpci.layout = dev->vk_engine.compute_pipeline_layout;

        res = dev->vk_engine.vk.vkCreateComputePipelines(
            dev->vk_engine.device, VK_NULL_HANDLE, 1u, &cpci, nullptr, &pso->vk_pipeline);
        if (res != VK_SUCCESS || pso->vk_pipeline == VK_NULL_HANDLE) {
            za_free_aligned(spv);
            za_compute_pso_destroy(pso);
            set_err(err_buf, err_len, "vkCreateComputePipelines failed");
            return nullptr;
        }
        pso->vk_layout = dev->vk_engine.compute_pipeline_layout;
    }

    za_free_aligned(spv);
    pso->gpu_resource_id = dev->next_trace_id.fetch_add(1, std::memory_order_relaxed);
    pso->valid = true;
    return pso;
}

void za_compute_pso_destroy(ZaComputePipelineState* pso) {
    if (!pso) return;
    if (pso->dev && pso->dev->vk_engine.device != VK_NULL_HANDLE) {
        if (pso->vk_pipeline != VK_NULL_HANDLE && pso->dev->vk_engine.vk.vkDestroyPipeline) {
            pso->dev->vk_engine.vk.vkDestroyPipeline(pso->dev->vk_engine.device, pso->vk_pipeline, nullptr);
            pso->vk_pipeline = VK_NULL_HANDLE;
        }
        if (pso->comp_module != VK_NULL_HANDLE && pso->dev->vk_engine.vk.vkDestroyShaderModule) {
            pso->dev->vk_engine.vk.vkDestroyShaderModule(pso->dev->vk_engine.device, pso->comp_module, nullptr);
            pso->comp_module = VK_NULL_HANDLE;
        }
    }
    if (pso->sass_code) {
        za_free_aligned(pso->sass_code);
        pso->sass_code = nullptr;
    }
    pso->~ZaComputePipelineState();
    za_free_aligned(pso);
}

ZaRenderPipelineState* za_render_pso_create(ZaDeviceState* dev,
                                            ZaFunctionState* vert_fn, ZaFunctionState* frag_fn,
                                            const uint32_t* color_formats, uint32_t color_count,
                                            uint32_t depth_format, uint32_t stencil_format,
                                            uint32_t sample_count,
                                            char* err_buf, size_t err_len) {
    if (!dev || !vert_fn) {
        set_err(err_buf, err_len, "null device or vertex function");
        return nullptr;
    }

    uint8_t* vert_spv = nullptr;
    size_t vert_spv_len = 0;
    uint32_t vert_bda = 0;
    uint32_t vert_inline = 0;
    if (!translate_function_to_spirv(dev, vert_fn, 1u, &vert_spv, &vert_spv_len,
                                     &vert_bda, &vert_inline, err_buf, err_len)) {
        return nullptr;
    }

    uint8_t* frag_spv = nullptr;
    size_t frag_spv_len = 0;
    uint32_t frag_bda = 0;
    uint32_t frag_inline = 0;
    if (frag_fn) {
        if (!translate_function_to_spirv(dev, frag_fn, 2u, &frag_spv, &frag_spv_len,
                                         &frag_bda, &frag_inline, err_buf, err_len)) {
            za_free_aligned(vert_spv);
            return nullptr;
        }
        // Rewrite fragment SPIR-V OpDecorate DescriptorSet 0 -> ZA_STAGE_FRAGMENT_SET (1),
        // keeping Set 2 (bindless heap) intact.
        if (frag_spv && frag_spv_len >= 20u && (frag_spv_len & 3u) == 0u) {
            uint32_t* words = reinterpret_cast<uint32_t*>(frag_spv);
            const size_t total_words = frag_spv_len / sizeof(uint32_t);
            if (words[0] == ZA_SPIRV_MAGIC) {
                for (size_t wi = 5u; wi < total_words;) {
                    const uint32_t insn = words[wi];
                    const uint32_t wc = insn >> 16;
                    const uint32_t op = insn & 0xFFFFu;
                    if (wc == 0u || wi + wc > total_words) break;
                    if (op == 71u /* OpDecorate */ && wc >= 4u &&
                        words[wi + 2u] == 34u /* DescriptorSet */ &&
                        words[wi + 3u] == 0u) {
                        words[wi + 3u] = ZA_STAGE_FRAGMENT_SET;
                    }
                    wi += wc;
                }
            }
        }
    }

    void* mem = za_zalloc_aligned(sizeof(ZaRenderPipelineState), alignof(ZaRenderPipelineState));
    if (!mem) {
        za_free_aligned(vert_spv);
        if (frag_spv) za_free_aligned(frag_spv);
        set_err(err_buf, err_len, "out of host memory allocating ZaRenderPipelineState");
        return nullptr;
    }

    ZaRenderPipelineState* pso = ::new (mem) ZaRenderPipelineState();
    pso->dev = dev;
    pso->color_count = color_count > 8u ? 8u : color_count;
    for (uint32_t i = 0; i < pso->color_count; ++i) {
        pso->color_formats[i] = color_formats ? color_formats[i] : 0u;
    }
    pso->depth_format = depth_format;
    pso->stencil_format = stencil_format;
    pso->sample_count = sample_count ? sample_count : 1u;
    pso->vertex_bda_mask = vert_bda;
    pso->frag_bda_mask = frag_bda;
    pso->vertex_inline_bda_count = extract_inline_bda_slots(vert_inline, nullptr, ZA_MAX_INLINE_ROOT_BDA);
    pso->frag_inline_bda_count = extract_inline_bda_slots(frag_inline, nullptr, ZA_MAX_INLINE_ROOT_BDA);

    if (dev->vk_engine.vulkan_ready &&
        dev->vk_engine.device != VK_NULL_HANDLE &&
        dev->vk_engine.vk.vkCreateShaderModule &&
        dev->vk_engine.vk.vkCreateGraphicsPipelines) {

        VkShaderModuleCreateInfo vsmci = {};
        vsmci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        vsmci.codeSize = vert_spv_len;
        vsmci.pCode = reinterpret_cast<const uint32_t*>(vert_spv);

        VkResult res = dev->vk_engine.vk.vkCreateShaderModule(
            dev->vk_engine.device, &vsmci, nullptr, &pso->vert_module);
        if (res != VK_SUCCESS || pso->vert_module == VK_NULL_HANDLE) {
            za_free_aligned(vert_spv);
            if (frag_spv) za_free_aligned(frag_spv);
            za_render_pso_destroy(pso);
            set_err(err_buf, err_len, "vkCreateShaderModule failed for vertex stage");
            return nullptr;
        }

        if (frag_spv) {
            VkShaderModuleCreateInfo fsmci = {};
            fsmci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            fsmci.codeSize = frag_spv_len;
            fsmci.pCode = reinterpret_cast<const uint32_t*>(frag_spv);

            res = dev->vk_engine.vk.vkCreateShaderModule(
                dev->vk_engine.device, &fsmci, nullptr, &pso->frag_module);
            if (res != VK_SUCCESS || pso->frag_module == VK_NULL_HANDLE) {
                za_free_aligned(vert_spv);
                za_free_aligned(frag_spv);
                za_render_pso_destroy(pso);
                set_err(err_buf, err_len, "vkCreateShaderModule failed for fragment stage");
                return nullptr;
            }
        }

        VkPipelineShaderStageCreateInfo stages[2] = {};
        uint32_t stage_count = 1u;
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = pso->vert_module;
        stages[0].pName = "main";

        if (pso->frag_module != VK_NULL_HANDLE) {
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = pso->frag_module;
            stages[1].pName = "main";
            stage_count = 2u;
        }

        VkPipelineVertexInputStateCreateInfo vi = {};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

        VkPipelineInputAssemblyStateCreateInfo ia = {};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vp = {};
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1u;
        vp.scissorCount = 1u;

        VkPipelineRasterizationStateCreateInfo rs = {};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms = {};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = pso->sample_count;

        VkPipelineDepthStencilStateCreateInfo ds = {};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;

        VkPipelineColorBlendAttachmentState blend_atts[8] = {};
        for (uint32_t i = 0; i < pso->color_count; ++i) {
            blend_atts[i].colorWriteMask = VK_COLOR_COMPONENT_ALL;
            blend_atts[i].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            blend_atts[i].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        }
        VkPipelineColorBlendStateCreateInfo cb = {};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = pso->color_count;
        cb.pAttachments = pso->color_count > 0 ? blend_atts : nullptr;

        const VkDynamicState dyn_states[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_LINE_WIDTH,
            VK_DYNAMIC_STATE_DEPTH_BIAS,
            VK_DYNAMIC_STATE_BLEND_CONSTANTS,
            VK_DYNAMIC_STATE_DEPTH_BOUNDS,
            VK_DYNAMIC_STATE_STENCIL_REFERENCE,
            VK_DYNAMIC_STATE_CULL_MODE,
            VK_DYNAMIC_STATE_FRONT_FACE,
            VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
        };
        VkPipelineDynamicStateCreateInfo dyn = {};
        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = static_cast<uint32_t>(sizeof(dyn_states) / sizeof(dyn_states[0]));
        dyn.pDynamicStates = dyn_states;

        VkFormat vk_color_fmts[8] = {};
        for (uint32_t i = 0; i < pso->color_count; ++i) {
            vk_color_fmts[i] = pso->color_formats[i] ? za_mtl_to_vk_format(pso->color_formats[i]) : VK_FORMAT_UNDEFINED;
        }
        VkPipelineRenderingCreateInfo rend_ci = {};
        rend_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rend_ci.colorAttachmentCount = pso->color_count;
        rend_ci.pColorAttachmentFormats = pso->color_count > 0 ? vk_color_fmts : nullptr;
        rend_ci.depthAttachmentFormat = depth_format ? za_mtl_to_vk_format(depth_format) : VK_FORMAT_UNDEFINED;
        rend_ci.stencilAttachmentFormat = stencil_format ? za_mtl_to_vk_format(stencil_format) : VK_FORMAT_UNDEFINED;

        VkGraphicsPipelineCreateInfo gpci = {};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &rend_ci;
        gpci.stageCount = stage_count;
        gpci.pStages = stages;
        gpci.pVertexInputState = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vp;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &ds;
        gpci.pColorBlendState = &cb;
        gpci.pDynamicState = &dyn;
        gpci.layout = dev->vk_engine.gfx_pipeline_layout;

        res = dev->vk_engine.vk.vkCreateGraphicsPipelines(
            dev->vk_engine.device, VK_NULL_HANDLE, 1u, &gpci, nullptr, &pso->vk_pipeline);
        if (res != VK_SUCCESS || pso->vk_pipeline == VK_NULL_HANDLE) {
            za_free_aligned(vert_spv);
            if (frag_spv) za_free_aligned(frag_spv);
            za_render_pso_destroy(pso);
            set_err(err_buf, err_len, "vkCreateGraphicsPipelines failed");
            return nullptr;
        }
        pso->vk_layout = dev->vk_engine.gfx_pipeline_layout;
    }

    za_free_aligned(vert_spv);
    if (frag_spv) za_free_aligned(frag_spv);
    pso->gpu_resource_id = dev->next_trace_id.fetch_add(1, std::memory_order_relaxed);
    pso->valid = true;
    return pso;
}

void za_render_pso_destroy(ZaRenderPipelineState* pso) {
    if (!pso) return;
    if (pso->dev && pso->dev->vk_engine.device != VK_NULL_HANDLE) {
        if (pso->vk_pipeline != VK_NULL_HANDLE && pso->dev->vk_engine.vk.vkDestroyPipeline) {
            pso->dev->vk_engine.vk.vkDestroyPipeline(pso->dev->vk_engine.device, pso->vk_pipeline, nullptr);
            pso->vk_pipeline = VK_NULL_HANDLE;
        }
        if (pso->vert_module != VK_NULL_HANDLE && pso->dev->vk_engine.vk.vkDestroyShaderModule) {
            pso->dev->vk_engine.vk.vkDestroyShaderModule(pso->dev->vk_engine.device, pso->vert_module, nullptr);
            pso->vert_module = VK_NULL_HANDLE;
        }
        if (pso->frag_module != VK_NULL_HANDLE && pso->dev->vk_engine.vk.vkDestroyShaderModule) {
            pso->dev->vk_engine.vk.vkDestroyShaderModule(pso->dev->vk_engine.device, pso->frag_module, nullptr);
            pso->frag_module = VK_NULL_HANDLE;
        }
    }
    pso->~ZaRenderPipelineState();
    za_free_aligned(pso);
}

} // namespace zenada
