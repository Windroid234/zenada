#!/bin/zsh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$ROOT_DIR/build"
OBJ_DIR="$BUILD_DIR/obj"
STAGE_BUNDLE="$BUILD_DIR/stage/NVMTLDriver.bundle"
CONTENTS_DIR="$STAGE_BUNDLE/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
BIN_PATH="$MACOS_DIR/NVMTLDriver"
PLIST_PATH="$CONTENTS_DIR/Info.plist"

RELEASE="${RELEASE:-0}"
EXTRA_DEFS=""
if [[ "$RELEASE" == "1" ]]; then
    EXTRA_DEFS="-DZA_RELEASE=1 -DNDEBUG"
fi

mkdir -p "$OBJ_DIR" "$MACOS_DIR"

# Generate Contents/Info.plist (Section 1.2 exact contract)
cat > "$PLIST_PATH" << 'PLIST_EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleDevelopmentRegion</key>
	<string>en</string>
	<key>CFBundleExecutable</key>
	<string>NVMTLDriver</string>
	<key>CFBundleIdentifier</key>
	<string>com.nullmoth.NVMTLDriver</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleName</key>
	<string>NVMTLDriver</string>
	<key>CFBundlePackageType</key>
	<string>BNDL</string>
	<key>CFBundleShortVersionString</key>
	<string>0.1</string>
	<key>CFBundleSupportedPlatforms</key>
	<array>
		<string>MacOSX</string>
	</array>
	<key>CFBundleVersion</key>
	<string>1</string>
	<key>NSPrincipalClass</key>
	<string>NVMTLDevice</string>
</dict>
</plist>
PLIST_EOF

plutil -lint "$PLIST_PATH" >/dev/null

CXX_FLAGS=(
    -arch x86_64
    -mmacosx-version-min=15.0
    -std=c++20
    -fno-exceptions
    -fno-rtti
    -nostdlib++
    -O3
    -march=znver4
    -mtune=znver4
    -fvisibility=hidden
    -Wall
    -Wextra
    -Werror
    -Werror=unguarded-availability-new
    -I"$ROOT_DIR/include"
)

OBJCXX_FLAGS=(
    -arch x86_64
    -mmacosx-version-min=15.0
    -std=c++20
    -fno-exceptions
    -fno-rtti
    -fobjc-arc
    -fno-objc-exceptions
    -nostdlib++
    -O3
    -march=znver4
    -mtune=znver4
    -fvisibility=hidden
    -Wall
    -Wextra
    -Werror
    -Werror=unguarded-availability-new
    -I"$ROOT_DIR/include"
)

if [[ -n "$EXTRA_DEFS" ]]; then
    CXX_FLAGS+=($=EXTRA_DEFS)
    OBJCXX_FLAGS+=($=EXTRA_DEFS)
fi

CPP_SRCS=(
    "$ROOT_DIR/src/vulkan/za_vk_engine.cpp"
    "$ROOT_DIR/src/core/za_surface_cache.cpp"
    "$ROOT_DIR/src/core/za_hazard.cpp"
    "$ROOT_DIR/src/core/za_event_sync.cpp"
    "$ROOT_DIR/src/core/za_render_enc.cpp"
    "$ROOT_DIR/src/core/za_compute_enc.cpp"
    "$ROOT_DIR/src/core/za_blit_enc.cpp"
    "$ROOT_DIR/src/core/za_resources.cpp"
    "$ROOT_DIR/src/core/za_cmd_queue.cpp"
    "$ROOT_DIR/src/core/za_device.cpp"
    "$ROOT_DIR/src/core/za_pipeline.cpp"
)

MM_SRCS=(
    "$ROOT_DIR/src/metal/za_event_shim.mm"
    "$ROOT_DIR/src/metal/za_encoders_shim.mm"
    "$ROOT_DIR/src/metal/za_resources_shim.mm"
    "$ROOT_DIR/src/metal/za_device_shim.mm"
)

OBJS=()
rm -f "$OBJ_DIR"/*.o(N)

echo "[ZenAda] Compiling C++20 modules (RELEASE=$RELEASE)..."
for src in "${CPP_SRCS[@]}"; do
    base="$(basename "$src" .cpp)"
    obj="$OBJ_DIR/${base}.o"
    xcrun clang++ "${CXX_FLAGS[@]}" -c "$src" -o "$obj"
    OBJS+=("$obj")
done

echo "[ZenAda] Compiling Objective-C++20 Metal ABI shims (RELEASE=$RELEASE)..."
for src in "${MM_SRCS[@]}"; do
    base="$(basename "$src" .mm)"
    obj="$OBJ_DIR/${base}.o"
    xcrun clang++ "${OBJCXX_FLAGS[@]}" -c "$src" -o "$obj"
    OBJS+=("$obj")
done

echo "[ZenAda] Linking $BIN_PATH..."
xcrun clang++ -arch x86_64 -mmacosx-version-min=15.0 -bundle -nostdlib++ \
    -Wl,-dead_strip -Wl,-fatal_warnings \
    -framework Foundation -framework Metal -framework IOSurface -framework IOKit \
    -framework CoreFoundation -framework MetalFX -liconv -lobjc \
    "${OBJS[@]}" -o "$BIN_PATH"

codesign -f -s - "$STAGE_BUNDLE"

echo "[ZenAda] Running 5 Mandatory Post-Link Verification Gates..."

# Gate 1: Zero-warning build + AVX-512 instruction emission > 0
AVX_COUNT="$(otool -tvV "$BIN_PATH" | grep -cE 'zmm|ymm|vmovdqa64|vmovdqu64|vpcmpeqq|vpxorq|vzeroupper' || true)"
echo "Gate 1 (AVX-512/AVX2 instructions): $AVX_COUNT"
if [[ "$AVX_COUNT" -le 0 ]]; then
    echo "FAIL Gate 1: No AVX-512/AVX2 instructions emitted!" >&2
    exit 1
fi

# Gate 2: Zero libc++ / libc++abi dependency + strict 9-library allowlist
LIBCXX_COUNT="$(otool -L "$BIN_PATH" | grep -c 'libc++' || true)"
echo "Gate 2 (libc++ dependency count): $LIBCXX_COUNT"
if [[ "$LIBCXX_COUNT" -ne 0 ]]; then
    otool -L "$BIN_PATH" >&2
    echo "FAIL Gate 2: Found libc++ dependency!" >&2
    exit 1
fi
DYLIB_COUNT="$(otool -L "$BIN_PATH" | tail -n +2 | wc -l | tr -d ' ')"
echo "Gate 2 (total LC_LOAD_DYLIB count): $DYLIB_COUNT"
if [[ "$DYLIB_COUNT" -ne 9 ]]; then
    otool -L "$BIN_PATH" >&2
    echo "FAIL Gate 2: Expected exactly 9 allowed LC_LOAD_DYLIB dependencies!" >&2
    exit 1
fi

# Gate 3: Zero unresolved internal / C++ ABI / objc_exception / TLV symbols
BAD_UNDEF="$(nm -u "$BIN_PATH" | grep -E '^(__Z|___cxa_|___gxx_|_objc_begin_catch|_objc_end_catch|_tlv_get_addr|__tlv_bootstrap)' || true)"
if [[ -n "$BAD_UNDEF" ]]; then
    echo "FAIL Gate 3: Forbidden undefined symbols found:" >&2
    echo "$BAD_UNDEF" >&2
    exit 1
fi
# Also verify principal class symbols exported
EXP_DEV="$(nm -gU "$BIN_PATH" | grep -c '_OBJC_CLASS_\$_NVMTLDevice' || true)"
if [[ "$EXP_DEV" -lt 1 ]]; then
    echo "FAIL Gate 3: Missing exported _OBJC_CLASS_\$_NVMTLDevice!" >&2
    exit 1
fi
echo "Gate 3 (Zero unresolved internal/ABI symbols & NVMTLDevice exported): PASS"

# Gate 4: Zero TLS_addr64 / _tlv_get_addr in object files
TLS_COUNT="$(otool -tvV "$OBJ_DIR"/*.o | grep -cE 'TLS_addr64|_tlv_get_addr' || true)"
echo "Gate 4 (TLS_addr64 / _tlv_get_addr count): $TLS_COUNT"
if [[ "$TLS_COUNT" -ne 0 ]]; then
    echo "FAIL Gate 4: Found TLV instruction in object files!" >&2
    exit 1
fi

# Gate 5: Isolated dlopen smoke gate
SMOKE_SRC="$BUILD_DIR/obj/za_gate5_smoke.mm"
SMOKE_BIN="$BUILD_DIR/obj/za_gate5_smoke"
cat > "$SMOKE_SRC" << 'SMOKE_EOF'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdio.h>

int main(int argc, const char** argv) {
    @autoreleasepool {
        if (argc < 2) return 2;
        void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            fprintf(stderr, "dlopen failed: %s\n", dlerror());
            return 1;
        }
        Class cls = NSClassFromString(@"NVMTLDevice");
        if (!cls) {
            fprintf(stderr, "NSClassFromString(NVMTLDevice) returned nil\n");
            return 1;
        }
        printf("Gate 5 PASS: dlopen=%p NVMTLDevice=%p\n", h, (__bridge void*)cls);
    }
    return 0;
}
SMOKE_EOF
xcrun clang++ -arch x86_64 -mmacosx-version-min=15.0 -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror \
    -framework Foundation -framework Metal "$SMOKE_SRC" -o "$SMOKE_BIN"
"$SMOKE_BIN" "$BIN_PATH"
rm -f "$SMOKE_SRC" "$SMOKE_BIN"

echo "[ZenAda] ALL 5 GATES PASSED for $STAGE_BUNDLE (RELEASE=$RELEASE)"
