#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="${0:A:h}"
ROOT_DIR="${SCRIPT_DIR:h}"
STAGE_BUNDLE="$ROOT_DIR/build/stage/NVMTLDriver.bundle"
DST_BUNDLE="/Library/GPUBundles/NVMTLDriver.bundle"
STAMP="$(date +%Y%m%d_%H%M%S)"
BACKUP_BUNDLE="/Library/GPUBundles/NVMTLDriver.bundle.bak.${STAMP}"

if [[ ! -f "$STAGE_BUNDLE/Contents/Info.plist" || ! -f "$STAGE_BUNDLE/Contents/MacOS/NVMTLDriver" ]]; then
    echo "Missing staged bundle in $STAGE_BUNDLE; run RELEASE=1 ./build/build.sh first." >&2
    exit 1
fi

if [[ "$(id -u)" -ne 0 ]]; then
    echo "Root privileges required to install into /Library/GPUBundles." >&2
    echo "Run: sudo $SCRIPT_DIR/install.sh" >&2
    exit 1
fi

if [[ -e "$DST_BUNDLE" ]]; then
    echo "[ZenAda] Backing up existing bundle to $BACKUP_BUNDLE ..."
    ditto "$DST_BUNDLE" "$BACKUP_BUNDLE"
else
    SEED_BUNDLE=""
    for cand in /Library/GPUBundles/NVMTLDriver.bundle.bak.*(NOn) /Library/GPUBundles/NVMTLDriver.bundle.disable(N); do
        if [[ -f "$cand/Contents/MacOS/libnvmtl_translate.dylib" ]]; then
            SEED_BUNDLE="$cand"
            break
        fi
    done
    if [[ -z "$SEED_BUNDLE" ]]; then
        echo "ERROR: $DST_BUNDLE is absent and no sibling backup (.bak.* / .disable) with libnvmtl_translate.dylib was found." >&2
        exit 1
    fi
    echo "[ZenAda] Restoring sibling bundle assets from $SEED_BUNDLE ..."
    ditto "$SEED_BUNDLE" "$DST_BUNDLE"
fi

if [[ ! -f "$DST_BUNDLE/Contents/MacOS/libnvmtl_translate.dylib" && ! -f "/Library/GPUBundles/nvmtl/libnvmtl_translate.dylib" ]]; then
    echo "ERROR: libnvmtl_translate.dylib not found in $DST_BUNDLE/Contents/MacOS or /Library/GPUBundles/nvmtl" >&2
    exit 1
fi

echo "[ZenAda] Installing Info.plist and NVMTLDriver (preserving sibling dylibs/resources)..."
install -d -o root -g wheel -m 0755 "$DST_BUNDLE/Contents" "$DST_BUNDLE/Contents/MacOS"
install -o root -g wheel -m 0644 "$STAGE_BUNDLE/Contents/Info.plist" "$DST_BUNDLE/Contents/Info.plist"
install -o root -g wheel -m 0755 "$STAGE_BUNDLE/Contents/MacOS/NVMTLDriver" "$DST_BUNDLE/Contents/MacOS/NVMTLDriver"

rm -rf "$DST_BUNDLE/Contents/_CodeSignature"
codesign --force --sign - "$DST_BUNDLE/Contents/MacOS/NVMTLDriver"

echo "[ZenAda] Verifying installed bundle load..."
VERIFY_SRC="/tmp/za_install_verify_$$.mm"
VERIFY_BIN="/tmp/za_install_verify_$$"
cat > "$VERIFY_SRC" << 'VERIFY_EOF'
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdio.h>

@interface NSObject (ZAInstallVerify)
- (instancetype)initWithAcceleratorPort:(uint32_t)port;
@end

int main(void) {
    @autoreleasepool {
        const char* drvPath = "/Library/GPUBundles/NVMTLDriver.bundle/Contents/MacOS/NVMTLDriver";
        const char* trPath  = "/Library/GPUBundles/NVMTLDriver.bundle/Contents/MacOS/libnvmtl_translate.dylib";
        if (!dlopen(trPath, RTLD_NOW | RTLD_LOCAL)) {
            fprintf(stderr, "dlopen(%s) failed: %s\n", trPath, dlerror());
            return 1;
        }
        io_service_t accel = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("NVAccel"));
        if (accel != IO_OBJECT_NULL) {
            IOObjectRelease(accel);
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) {
                fprintf(stderr, "NVAccel present but MTLCreateSystemDefaultDevice() returned nil\n");
                return 1;
            }
            printf("Installed Metal device (live NVAccel): class=%s name='%s' maxWorkingSet=%llu\n",
                   NSStringFromClass([dev class]).UTF8String,
                   dev.name.UTF8String,
                   (unsigned long long)dev.recommendedMaxWorkingSetSize);
            return [NSStringFromClass([dev class]) isEqualToString:@"NVMTLDevice"] ? 0 : 1;
        }
        void* h = dlopen(drvPath, RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            fprintf(stderr, "dlopen(%s) failed: %s\n", drvPath, dlerror());
            return 1;
        }
        Class cls = NSClassFromString(@"NVMTLDevice");
        id<MTLDevice> dev = cls ? [[cls alloc] initWithAcceleratorPort:0] : nil;
        if (!dev) {
            fprintf(stderr, "Direct NVMTLDevice initWithAcceleratorPort:0 failed\n");
            return 1;
        }
        printf("Installed bundle verified (NVAccel service absent/nvaccel=0): class=%s name='%s' maxWorkingSet=%llu\n",
               NSStringFromClass([dev class]).UTF8String,
               dev.name.UTF8String,
               (unsigned long long)dev.recommendedMaxWorkingSetSize);
        return [NSStringFromClass([dev class]) isEqualToString:@"NVMTLDevice"] ? 0 : 1;
    }
}
VERIFY_EOF
xcrun clang++ -arch x86_64 -mmacosx-version-min=15.0 -std=c++20 -fobjc-arc -O2 -Wall -Wextra -Werror \
    -framework Foundation -framework IOKit -framework Metal "$VERIFY_SRC" -o "$VERIFY_BIN"
"$VERIFY_BIN"
rm -f "$VERIFY_SRC" "$VERIFY_BIN"

echo "[ZenAda] Install complete."
if [[ -e "$BACKUP_BUNDLE" ]]; then
    echo "[ZenAda] Backup saved at: $BACKUP_BUNDLE"
    echo "[ZenAda] Rollback command: sudo rm -rf '$DST_BUNDLE' && sudo ditto '$BACKUP_BUNDLE' '$DST_BUNDLE'"
fi
