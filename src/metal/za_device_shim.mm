// SPDX-License-Identifier: MIT
// ZenAda Clean-Room Metal Driver — Device, Pipeline, Library, Reflection SPI,
// Metal 4 & MetalFX DLSS Objective-C++ Shim

#include "za_driver_state.hpp"

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>

#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <os/lock.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace {

// 320-byte static limits block installed at MTLIOAccelDevice + 0xF8 if NULL/0.
// Index 17 = maxVertexAttributes = 31.
alignas(64) uint32_t g_nvmtl_limits_block[80] = {};
dispatch_once_t g_nvmtl_load_once = 0;

const void* const kSharedTexIOSurfaceAssocKey = &kSharedTexIOSurfaceAssocKey;

IMP g_orig_shared_tex_init_with_iosurface = nullptr;
IMP g_orig_shared_tex_iosurface = nullptr;

static void init_limits_block() noexcept {
    if (g_nvmtl_limits_block[17] == 0) {
        g_nvmtl_limits_block[0] = 320u;
        g_nvmtl_limits_block[1] = 16384u;
        g_nvmtl_limits_block[16] = 31u;
        g_nvmtl_limits_block[17] = 31u;
        g_nvmtl_limits_block[18] = 31u;
        g_nvmtl_limits_block[19] = 128u;
        g_nvmtl_limits_block[20] = 16u;
        g_nvmtl_limits_block[21] = 1024u;
    }
}

static NSError* make_nvmtl_error(NSString* desc, NSInteger code) {
    NSString* msg = desc ? desc : @"ZenAda Metal driver error";
    return [NSError errorWithDomain:@"com.zenada.nvmtl"
                               code:code
                           userInfo:@{NSLocalizedDescriptionKey : msg}];
}

static NSError* make_nvmtl_c_error(const char* cmsg, NSInteger code) {
    NSString* s = (cmsg && cmsg[0]) ? [NSString stringWithUTF8String:cmsg]
                                    : @"ZenAda Metal pipeline/library error";
    return make_nvmtl_error(s, code);
}

static id nvmtl_shared_tex_init_hook(id self, SEL _cmd, IOSurfaceRef surface, NSString* label) {
    id res = nil;
    if (g_orig_shared_tex_init_with_iosurface) {
        using Fn = id (*)(id, SEL, IOSurfaceRef, NSString*);
        res = reinterpret_cast<Fn>(g_orig_shared_tex_init_with_iosurface)(
            self, _cmd, surface, label);
    } else {
        struct objc_super sup = {self, class_getSuperclass(object_getClass(self))};
        using SuperInitFn = id (*)(struct objc_super*, SEL);
        res = reinterpret_cast<SuperInitFn>(objc_msgSendSuper)(&sup, @selector(init));
    }
    if (res && surface) {
        objc_setAssociatedObject(res, kSharedTexIOSurfaceAssocKey,
                                 (__bridge id)surface, OBJC_ASSOCIATION_RETAIN);
    }
    return res;
}

static IOSurfaceRef nvmtl_shared_tex_iosurface_hook(id self, SEL _cmd) {
    if (g_orig_shared_tex_iosurface) {
        using Fn = IOSurfaceRef (*)(id, SEL);
        IOSurfaceRef s = reinterpret_cast<Fn>(g_orig_shared_tex_iosurface)(self, _cmd);
        if (s) return s;
    }
    id assoc = objc_getAssociatedObject(self, kSharedTexIOSurfaceAssocKey);
    return (__bridge IOSurfaceRef)assoc;
}

static NSData* nsobject_fallback_bitcode_data(id, SEL) {
    return nil;
}

static NSUInteger nsobject_fallback_max_threads(id, SEL) {
    return ZA_GPU_MAX_THREADS_PER_TG;
}

static id nsobject_fallback_new_extern_fn(id self, SEL, NSString* name) {
    if (name && [self respondsToSelector:@selector(newFunctionWithName:)]) {
        return [(id<MTLLibrary>)self newFunctionWithName:name];
    }
    return nil;
}

static MTLPixelFormat mtl_pixel_format_from_iosurface(IOSurfaceRef surf) noexcept {
    if (!surf) return MTLPixelFormatBGRA8Unorm;
    OSType ost = IOSurfaceGetPixelFormat(surf);
    switch (ost) {
        case 'BGRA': return MTLPixelFormatBGRA8Unorm;
        case 'RGBA': return MTLPixelFormatRGBA8Unorm;
        case 'R10K':
        case 'b3aA':
        case 'w30r':
        case 'l10r': return MTLPixelFormatBGR10A2Unorm;
        case 'RGhA': return MTLPixelFormatRGBA16Float;
        case 'RGfA': return MTLPixelFormatRGBA32Float;
        case 'L008':
        case '2C08': return MTLPixelFormatR8Unorm;
        case 'L016': return MTLPixelFormatR16Unorm;
        default: return MTLPixelFormatBGRA8Unorm;
    }
}

static void write_u16_le(NSMutableData* dst, uint16_t v) {
    uint8_t b[2] = {static_cast<uint8_t>(v & 0xFFu), static_cast<uint8_t>((v >> 8) & 0xFFu)};
    [dst appendBytes:b length:2];
}

static void write_u32_le(NSMutableData* dst, uint32_t v) {
    uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
    };
    [dst appendBytes:b length:4];
}

static void append_tag_u16(NSMutableData* dst, const char tag[4], const void* payload, uint16_t len) {
    [dst appendBytes:tag length:4];
    write_u16_le(dst, len);
    if (len > 0 && payload) [dst appendBytes:payload length:len];
}

// Builds an MTLB container recognized by za_pipeline.cpp from one or more
// (_MTLFunction bitcodeData) slices when [super newLibraryWithSource:...] returns
// raw LLVM bitcode per function rather than an MTLB container.
static NSData* pack_functions_to_mtlb(NSArray<id<MTLFunction>>* funcs,
                                      NSArray<NSData*>* slices) {
    if (!funcs || !slices || funcs.count == 0 || funcs.count != slices.count) return nil;

    // Header (0x58 bytes) + directory starts at 0x58.
    constexpr uint64_t kHdrSize = 0x58u;
    NSMutableData* dir = [NSMutableData dataWithCapacity:512];
    write_u32_le(dir, static_cast<uint32_t>(funcs.count));

    // Pre-compute directory entry sizes to know absolute bitcode offsets.
    // First pass records offset slots or uses two passes.
    uint64_t total_dir_entries_bytes = 0;
    for (NSUInteger i = 0; i < funcs.count; ++i) {
        id<MTLFunction> fn = funcs[i];
        const char* cname = fn.name ? [fn.name UTF8String] : "main";
        uint16_t name_len = static_cast<uint16_t>(strlen(cname) + 1);
        // esz(4) + NAME(6+name_len) + TYPE(7) + HASH(38) + MDSZ(14) + OFFT(30) + ENDT(4)
        total_dir_entries_bytes += 4u + 6u + name_len + 7u + 38u + 14u + 30u + 4u;
    }

    uint64_t cur_bc_off = kHdrSize + 4u + total_dir_entries_bytes;
    NSMutableData* bc_blob = [NSMutableData dataWithCapacity:4096];

    for (NSUInteger i = 0; i < funcs.count; ++i) {
        id<MTLFunction> fn = funcs[i];
        NSData* slice = slices[i];
        const char* cname = fn.name ? [fn.name UTF8String] : "main";
        uint16_t name_len = static_cast<uint16_t>(strlen(cname) + 1);
        uint32_t esz = 4u + 6u + name_len + 7u + 38u + 14u + 30u + 4u;
        write_u32_le(dir, esz);

        append_tag_u16(dir, "NAME", cname, name_len);
        uint8_t ftype = static_cast<uint8_t>(fn.functionType);
        append_tag_u16(dir, "TYPE", &ftype, 1);

        uint8_t hash32[32] = {};
        SEL bchSel = NSSelectorFromString(@"bitCodeHash");
        if ([fn respondsToSelector:bchSel]) {
            using BchFn = const void* (*)(id, SEL);
            const void* h = reinterpret_cast<BchFn>(objc_msgSend)(fn, bchSel);
            if (h) memcpy(hash32, h, 32);
        } else {
            uint64_t h1 = zenada::za_fnv1a_64(slice.bytes, slice.length);
            uint64_t h2 = zenada::za_fnv1a_64(cname, name_len);
            memcpy(hash32, &h1, 8);
            memcpy(hash32 + 8, &h2, 8);
            memcpy(hash32 + 16, &h1, 8);
            memcpy(hash32 + 24, &h2, 8);
        }
        append_tag_u16(dir, "HASH", hash32, 32);

        uint8_t mdsz[8] = {};
        uint64_t slen = static_cast<uint64_t>(slice.length);
        for (int b = 0; b < 8; ++b) mdsz[b] = static_cast<uint8_t>((slen >> (b * 8)) & 0xFFu);
        append_tag_u16(dir, "MDSZ", mdsz, 8);

        uint8_t offt[24] = {};
        for (int b = 0; b < 8; ++b) {
            offt[16 + b] = static_cast<uint8_t>((cur_bc_off >> (b * 8)) & 0xFFu);
        }
        append_tag_u16(dir, "OFFT", offt, 24);
        [dir appendBytes:"ENDT" length:4];

        [bc_blob appendData:slice];
        cur_bc_off += slen;
    }

    uint8_t hdr[kHdrSize] = {};
    memcpy(hdr, "MTLB", 4);
    hdr[4] = 1;
    hdr[8] = 2;
    for (int b = 0; b < 8; ++b) {
        hdr[0x10 + b] = static_cast<uint8_t>((cur_bc_off >> (b * 8)) & 0xFFu);
        hdr[0x18 + b] = static_cast<uint8_t>((kHdrSize >> (b * 8)) & 0xFFu);
    }

    NSMutableData* out = [NSMutableData dataWithCapacity:static_cast<NSUInteger>(cur_bc_off)];
    [out appendBytes:hdr length:kHdrSize];
    [out appendData:dir];
    [out appendData:bc_blob];
    return out;
}

static bool extract_fc_arrays(MTLFunctionConstantValues* cv,
                              uint32_t** out_indices,
                              uint32_t** out_sizes,
                              uint8_t*** out_payloads,
                              uint32_t* out_count) {
    *out_indices = nullptr;
    *out_sizes = nullptr;
    *out_payloads = nullptr;
    *out_count = 0;
    if (!cv) return true;

    // Public MTLFunctionConstantValues only has setters; SPI constantValues may respond
    // to -constantValues or -serializedConstantData. Safely probe without crashing.
    SEL sel = NSSelectorFromString(@"constantValues");
    if (![cv respondsToSelector:sel]) return true;

    using GetterFn = id (*)(id, SEL);
    id dictOrArr = reinterpret_cast<GetterFn>(objc_msgSend)(cv, sel);
    if (![dictOrArr isKindOfClass:[NSDictionary class]]) return true;

    NSDictionary* dict = (NSDictionary*)dictOrArr;
    NSUInteger n = dict.count;
    if (n == 0) return true;

    uint32_t* idxs = static_cast<uint32_t*>(calloc(n, sizeof(uint32_t)));
    uint32_t* szs = static_cast<uint32_t*>(calloc(n, sizeof(uint32_t)));
    uint8_t** plds = static_cast<uint8_t**>(calloc(n, sizeof(uint8_t*)));
    if (!idxs || !szs || !plds) {
        free(idxs);
        free(szs);
        free(plds);
        return false;
    }

    uint32_t k = 0;
    for (id key in dict) {
        id val = dict[key];
        if ([key isKindOfClass:[NSNumber class]] && [val isKindOfClass:[NSData class]]) {
            NSData* d = (NSData*)val;
            if (d.length > 0 && d.length <= 4096) {
                idxs[k] = static_cast<uint32_t>([(NSNumber*)key unsignedIntValue]);
                szs[k] = static_cast<uint32_t>(d.length);
                plds[k] = static_cast<uint8_t*>(malloc(d.length));
                if (plds[k]) {
                    memcpy(plds[k], d.bytes, d.length);
                    ++k;
                }
            }
        }
    }

    *out_indices = idxs;
    *out_sizes = szs;
    *out_payloads = plds;
    *out_count = k;
    return true;
}

static void free_fc_arrays(uint32_t* idxs, uint32_t* szs, uint8_t** plds, uint32_t n) {
    if (plds) {
        for (uint32_t i = 0; i < n; ++i) free(plds[i]);
        free(plds);
    }
    free(szs);
    free(idxs);
}

} // namespace

// ============================================================================
// Architecture Subclass (Public MTLArchitecture Safe Wrapper)
// ============================================================================

API_AVAILABLE(macos(14.0), ios(17.0))
@interface NVMTLArchitecture : MTLArchitecture {
@private
    NSString* _archName;
}
- (instancetype)initWithName:(NSString*)name;
@end

@implementation NVMTLArchitecture
- (instancetype)initWithName:(NSString*)name {
    self = [super init];
    if (self) {
        _archName = name ? [name copy] : @"sm_89";
    }
    return self;
}
- (NSString*)name {
    return _archName;
}
- (id)copyWithZone:(NSZone*)zone {
    (void)zone;
    return [[NVMTLArchitecture alloc] initWithName:_archName];
}
@end

// ============================================================================
// Reflection & Type Introspection SPI Classes
// ============================================================================

@interface NVMTLType : MTLType {
@private
    MTLDataType _dataType;
}
- (instancetype)initWithDataType:(MTLDataType)dataType;
@end

@implementation NVMTLType
- (instancetype)initWithDataType:(MTLDataType)dataType {
    self = [super init];
    if (self) _dataType = dataType;
    return self;
}
- (MTLDataType)dataType {
    return _dataType;
}
@end

@interface NVMTLTextureReferenceType : MTLTextureReferenceType {
@private
    MTLDataType _textureDataType;
    MTLTextureType _textureType;
    MTLBindingAccess _access;
    BOOL _isDepthTexture;
}
- (instancetype)initWithTextureDataType:(MTLDataType)dt
                            textureType:(MTLTextureType)tt
                                 access:(MTLBindingAccess)access
                                isDepth:(BOOL)isDepth;
@end

@implementation NVMTLTextureReferenceType
- (instancetype)initWithTextureDataType:(MTLDataType)dt
                            textureType:(MTLTextureType)tt
                                 access:(MTLBindingAccess)access
                                isDepth:(BOOL)isDepth {
    self = [super init];
    if (self) {
        _textureDataType = dt;
        _textureType = tt;
        _access = access;
        _isDepthTexture = isDepth;
    }
    return self;
}
- (MTLDataType)dataType { return MTLDataTypeTexture; }
- (MTLDataType)textureDataType { return _textureDataType; }
- (MTLTextureType)textureType { return _textureType; }
- (MTLBindingAccess)access { return _access; }
- (BOOL)isDepthTexture { return _isDepthTexture; }
@end

@interface NVMTLStructType : MTLStructType {
@private
    NSArray<MTLStructMember*>* _members;
}
- (instancetype)initWithMembers:(NSArray<MTLStructMember*>*)members;
@end

@interface NVMTLArrayType : MTLArrayType {
@private
    MTLDataType _elementType;
    NSUInteger _arrayLength;
    NSUInteger _stride;
    NSUInteger _argumentIndexStride;
    MTLStructType* _elementStructType;
    MTLArrayType* _elementArrayType;
    MTLTextureReferenceType* _elementTextureRefType;
    MTLPointerType* _elementPointerType;
}
- (instancetype)initWithElementType:(MTLDataType)elementType
                        arrayLength:(NSUInteger)arrayLength
                             stride:(NSUInteger)stride;
@end

@interface NVMTLPointerType : MTLPointerType {
@private
    MTLDataType _elementType;
    MTLBindingAccess _access;
    NSUInteger _alignment;
    NSUInteger _dataSize;
    BOOL _elementIsArgumentBuffer;
    MTLStructType* _elementStructType;
    MTLArrayType* _elementArrayType;
}
- (instancetype)initWithElementType:(MTLDataType)elementType
                             access:(MTLBindingAccess)access
                          alignment:(NSUInteger)alignment
                           dataSize:(NSUInteger)dataSize
                      isArgBuffer:(BOOL)isArgBuf;
@end

@interface NVMTLStructMember : MTLStructMember {
@private
    NSString* _name;
    NSUInteger _offset;
    MTLDataType _dataType;
    NSUInteger _argumentIndex;
    MTLStructType* _structType;
    MTLArrayType* _arrayType;
    MTLTextureReferenceType* _textureReferenceType;
    MTLPointerType* _pointerType;
}
- (instancetype)initWithName:(NSString*)name
                      offset:(NSUInteger)offset
                    dataType:(MTLDataType)dataType
               argumentIndex:(NSUInteger)argIndex;
@end

@implementation NVMTLStructMember
- (instancetype)initWithName:(NSString*)name
                      offset:(NSUInteger)offset
                    dataType:(MTLDataType)dataType
               argumentIndex:(NSUInteger)argIndex {
    self = [super init];
    if (self) {
        _name = name ? [name copy] : @"";
        _offset = offset;
        _dataType = dataType;
        _argumentIndex = argIndex;
    }
    return self;
}
- (NSString*)name { return _name; }
- (NSUInteger)offset { return _offset; }
- (MTLDataType)dataType { return _dataType; }
- (NSUInteger)argumentIndex { return _argumentIndex; }
- (MTLStructType*)structType { return _structType; }
- (MTLArrayType*)arrayType { return _arrayType; }
- (MTLTextureReferenceType*)textureReferenceType { return _textureReferenceType; }
- (MTLPointerType*)pointerType { return _pointerType; }
- (MTLTensorReferenceType*)tensorReferenceType API_AVAILABLE(macos(26.0)) { return nil; }
@end

@implementation NVMTLStructType
- (instancetype)initWithMembers:(NSArray<MTLStructMember*>*)members {
    self = [super init];
    if (self) {
        _members = members ? [members copy] : @[];
    }
    return self;
}
- (MTLDataType)dataType { return MTLDataTypeStruct; }
- (NSArray<MTLStructMember*>*)members { return _members; }
- (MTLStructMember*)memberByName:(NSString*)name {
    if (!name) return nil;
    for (MTLStructMember* m in _members) {
        if ([m.name isEqualToString:name]) return m;
    }
    return nil;
}
@end

@implementation NVMTLArrayType
- (instancetype)initWithElementType:(MTLDataType)elementType
                        arrayLength:(NSUInteger)arrayLength
                             stride:(NSUInteger)stride {
    self = [super init];
    if (self) {
        _elementType = elementType;
        _arrayLength = arrayLength;
        _stride = stride;
        _argumentIndexStride = 1;
    }
    return self;
}
- (MTLDataType)dataType { return MTLDataTypeArray; }
- (MTLDataType)elementType { return _elementType; }
- (NSUInteger)arrayLength { return _arrayLength; }
- (NSUInteger)stride { return _stride; }
- (NSUInteger)argumentIndexStride { return _argumentIndexStride; }
- (MTLStructType*)elementStructType { return _elementStructType; }
- (MTLArrayType*)elementArrayType { return _elementArrayType; }
- (MTLTextureReferenceType*)elementTextureReferenceType { return _elementTextureRefType; }
- (MTLPointerType*)elementPointerType { return _elementPointerType; }
- (MTLTensorReferenceType*)elementTensorReferenceType API_AVAILABLE(macos(26.0)) { return nil; }
@end

@implementation NVMTLPointerType
- (instancetype)initWithElementType:(MTLDataType)elementType
                             access:(MTLBindingAccess)access
                          alignment:(NSUInteger)alignment
                           dataSize:(NSUInteger)dataSize
                      isArgBuffer:(BOOL)isArgBuf {
    self = [super init];
    if (self) {
        _elementType = elementType;
        _access = access;
        _alignment = alignment;
        _dataSize = dataSize;
        _elementIsArgumentBuffer = isArgBuf;
    }
    return self;
}
- (MTLDataType)dataType { return MTLDataTypePointer; }
- (MTLDataType)elementType { return _elementType; }
- (MTLBindingAccess)access { return _access; }
- (NSUInteger)alignment { return _alignment; }
- (NSUInteger)dataSize { return _dataSize; }
- (BOOL)elementIsArgumentBuffer { return _elementIsArgumentBuffer; }
- (MTLStructType*)elementStructType { return _elementStructType; }
- (MTLArrayType*)elementArrayType { return _elementArrayType; }
@end

@interface NVMTLVertexAttribute : MTLVertexAttribute {
@private
    NSString* _name;
    NSUInteger _attributeIndex;
    MTLDataType _attributeType;
    BOOL _active;
    BOOL _patchData;
    BOOL _patchControlPointData;
}
- (instancetype)initWithName:(NSString*)name index:(NSUInteger)idx type:(MTLDataType)dt;
@end

@implementation NVMTLVertexAttribute
- (instancetype)initWithName:(NSString*)name index:(NSUInteger)idx type:(MTLDataType)dt {
    self = [super init];
    if (self) {
        _name = name ? [name copy] : @"";
        _attributeIndex = idx;
        _attributeType = dt;
        _active = YES;
    }
    return self;
}
- (NSString*)name { return _name; }
- (NSUInteger)attributeIndex { return _attributeIndex; }
- (MTLDataType)attributeType { return _attributeType; }
- (BOOL)isActive { return _active; }
- (BOOL)isPatchData { return _patchData; }
- (BOOL)isPatchControlPointData { return _patchControlPointData; }
@end

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wdeprecated-implementations"
@interface NVMTLArgument : MTLArgument <MTLBinding> {
@protected
    NSString* _name;
    MTLBindingType _bindingType;
    MTLBindingAccess _access;
    NSUInteger _index;
    BOOL _used;
    BOOL _argument;
    NSUInteger _bufferAlignment;
    NSUInteger _bufferDataSize;
    MTLDataType _bufferDataType;
    MTLStructType* _bufferStructType;
    MTLPointerType* _bufferPointerType;
    NSUInteger _tgAlignment;
    NSUInteger _tgDataSize;
    MTLTextureType _textureType;
    MTLDataType _textureDataType;
    BOOL _isDepthTexture;
    NSUInteger _arrayLength;
}
- (instancetype)initWithName:(NSString*)name
                        type:(MTLBindingType)type
                      access:(MTLBindingAccess)access
                       index:(NSUInteger)index;
@end

@implementation NVMTLArgument
- (instancetype)initWithName:(NSString*)name
                        type:(MTLBindingType)type
                      access:(MTLBindingAccess)access
                       index:(NSUInteger)index {
    self = [super init];
    if (self) {
        _name = name ? [name copy] : @"arg";
        _bindingType = type;
        _access = access;
        _index = index;
        _used = YES;
        _argument = YES;
        _bufferAlignment = 16;
        _bufferDataSize = 64;
        _bufferDataType = MTLDataTypeStruct;
        _textureType = MTLTextureType2D;
        _textureDataType = MTLDataTypeFloat;
        _arrayLength = 1;
    }
    return self;
}
- (NSString*)name { return _name; }
- (MTLBindingType)type { return _bindingType; }
- (MTLBindingAccess)access { return _access; }
- (NSUInteger)index { return _index; }
- (BOOL)isActive { return _used; }
- (BOOL)isUsed { return _used; }
- (BOOL)isArgument { return _argument; }
- (NSUInteger)bufferAlignment { return _bufferAlignment; }
- (NSUInteger)bufferDataSize { return _bufferDataSize; }
- (MTLDataType)bufferDataType { return _bufferDataType; }
- (MTLStructType*)bufferStructType { return _bufferStructType; }
- (MTLPointerType*)bufferPointerType { return _bufferPointerType; }
- (NSUInteger)threadgroupMemoryAlignment { return _tgAlignment; }
- (NSUInteger)threadgroupMemoryDataSize { return _tgDataSize; }
- (MTLTextureType)textureType { return _textureType; }
- (MTLDataType)textureDataType { return _textureDataType; }
- (BOOL)isDepthTexture { return _isDepthTexture; }
- (NSUInteger)arrayLength { return _arrayLength; }
@end
#pragma clang diagnostic pop

@interface NVMTLBufferArgument : NVMTLArgument <MTLBufferBinding>
- (instancetype)initWithName:(NSString*)name
                       index:(NSUInteger)index
                   alignment:(NSUInteger)align
                    dataSize:(NSUInteger)sz
                    dataType:(MTLDataType)dt
                      access:(MTLBindingAccess)access;
@end

@implementation NVMTLBufferArgument
- (instancetype)initWithName:(NSString*)name
                       index:(NSUInteger)index
                   alignment:(NSUInteger)align
                    dataSize:(NSUInteger)sz
                    dataType:(MTLDataType)dt
                      access:(MTLBindingAccess)access {
    self = [super initWithName:name type:MTLBindingTypeBuffer access:access index:index];
    if (self) {
        _bufferAlignment = align ? align : 16;
        _bufferDataSize = sz;
        _bufferDataType = dt;
    }
    return self;
}
@end

@interface NVMTLTextureArgument : NVMTLArgument <MTLTextureBinding>
- (instancetype)initWithName:(NSString*)name
                       index:(NSUInteger)index
                 textureType:(MTLTextureType)tt
                    dataType:(MTLDataType)dt
                     isDepth:(BOOL)isDepth
                      access:(MTLBindingAccess)access;
@end

@implementation NVMTLTextureArgument
- (instancetype)initWithName:(NSString*)name
                       index:(NSUInteger)index
                 textureType:(MTLTextureType)tt
                    dataType:(MTLDataType)dt
                     isDepth:(BOOL)isDepth
                      access:(MTLBindingAccess)access {
    self = [super initWithName:name type:MTLBindingTypeTexture access:access index:index];
    if (self) {
        _textureType = tt;
        _textureDataType = dt;
        _isDepthTexture = isDepth;
    }
    return self;
}
- (BOOL)isDepthTexture { return _isDepthTexture; }
@end

@interface NVMTLStageInArgument : NVMTLArgument
@end
@implementation NVMTLStageInArgument
@end

@interface NVMTLGLPointerType : NVMTLPointerType
@end
@implementation NVMTLGLPointerType
@end

@interface NVMTLGLBinding : NVMTLBufferArgument
@end
@implementation NVMTLGLBinding
@end

@interface NVMTLGLTexBinding : NVMTLTextureArgument
@end
@implementation NVMTLGLTexBinding
@end

@interface NVMTLCIBinding : NVMTLArgument
@end
@implementation NVMTLCIBinding
@end

@interface NVMTLCIStitchBinding : NVMTLArgument
@end
@implementation NVMTLCIStitchBinding
@end

@interface NVMTLCIStructType : NVMTLStructType
@end
@implementation NVMTLCIStructType
@end

@interface NVMTLComputeVariant : NSObject {
@private
    id _compilerOutput;
    id _pipelineStatisticsOutput;
}
- (instancetype)initWithCompilerOutput:(id)compilerOutput stats:(id)stats;
- (id)compilerOutput;
- (id)pipelineStatisticsOutput;
@end

@implementation NVMTLComputeVariant
- (instancetype)initWithCompilerOutput:(id)compilerOutput stats:(id)stats {
    self = [super init];
    if (self) {
        _compilerOutput = compilerOutput;
        _pipelineStatisticsOutput = stats;
    }
    return self;
}
- (id)compilerOutput { return _compilerOutput; }
- (id)pipelineStatisticsOutput { return _pipelineStatisticsOutput; }
@end

@interface NVMTLGLFunctionReflection : NSObject {
@private
    NSArray* _arguments;
    NSArray* _bindings;
    NSArray* _builtInArguments;
    NSArray* _tags;
    NSData* _pluginReturnData;
    NSUInteger _primitiveKind;
}
- (instancetype)initWithBindings:(NSArray*)bindings;
- (NSArray*)arguments;
- (NSArray*)bindings;
- (NSArray*)builtInArguments;
- (NSArray*)tags;
- (NSData*)pluginReturnData;
- (NSUInteger)primitiveKind;
@end

@implementation NVMTLGLFunctionReflection
- (instancetype)initWithBindings:(NSArray*)bindings {
    self = [super init];
    if (self) {
        _bindings = bindings ? [bindings copy] : @[];
        _arguments = _bindings;
        _builtInArguments = @[];
        _tags = @[];
    }
    return self;
}
- (NSArray*)arguments { return _arguments; }
- (NSArray*)bindings { return _bindings; }
- (NSArray*)builtInArguments { return _builtInArguments; }
- (NSArray*)tags { return _tags; }
- (NSData*)pluginReturnData { return _pluginReturnData; }
- (NSUInteger)primitiveKind { return _primitiveKind; }
@end

@interface NVMTLRenderPipelineReflection : MTLRenderPipelineReflection {
@private
    NSArray<id<MTLBinding>>* _vertexBindings;
    NSArray<id<MTLBinding>>* _fragmentBindings;
    NSArray<id<MTLBinding>>* _tileBindings;
    NSArray<id<MTLBinding>>* _objectBindings;
    NSArray<id<MTLBinding>>* _meshBindings;
    NSDictionary* _performanceStatistics;
}
- (instancetype)initWithVertexBindings:(NSArray<id<MTLBinding>>*)vb
                      fragmentBindings:(NSArray<id<MTLBinding>>*)fb;
- (nullable NSData*)vertexPluginReturnData;
- (nullable NSData*)fragmentPluginReturnData;
- (nullable NSDictionary*)performanceStatistics;
- (NSUInteger)usageFlags;
@end

@implementation NVMTLRenderPipelineReflection
- (instancetype)initWithVertexBindings:(NSArray<id<MTLBinding>>*)vb
                      fragmentBindings:(NSArray<id<MTLBinding>>*)fb {
    self = [super init];
    if (self) {
        _vertexBindings = vb ? [vb copy] : @[];
        _fragmentBindings = fb ? [fb copy] : @[];
        _tileBindings = @[];
        _objectBindings = @[];
        _meshBindings = @[];
        _performanceStatistics = @{};
    }
    return self;
}
- (NSArray<id<MTLBinding>>*)vertexBindings { return _vertexBindings; }
- (NSArray<id<MTLBinding>>*)fragmentBindings { return _fragmentBindings; }
- (NSArray<id<MTLBinding>>*)tileBindings { return _tileBindings; }
- (NSArray<id<MTLBinding>>*)objectBindings { return _objectBindings; }
- (NSArray<id<MTLBinding>>*)meshBindings { return _meshBindings; }
- (NSArray<MTLArgument*>*)vertexArguments { return (NSArray<MTLArgument*>*)_vertexBindings; }
- (NSArray<MTLArgument*>*)fragmentArguments { return (NSArray<MTLArgument*>*)_fragmentBindings; }
- (NSArray<MTLArgument*>*)tileArguments { return @[]; }
- (nullable NSData*)vertexPluginReturnData { return nil; }
- (nullable NSData*)fragmentPluginReturnData { return nil; }
- (nullable NSDictionary*)performanceStatistics { return _performanceStatistics; }
- (NSUInteger)usageFlags { return 0; }
@end

@interface NVMTLComputePipelineReflection : MTLComputePipelineReflection {
@private
    NSArray<id<MTLBinding>>* _bindings;
}
- (instancetype)initWithBindings:(NSArray<id<MTLBinding>>*)bindings;
- (nullable NSData*)pluginReturnData;
@end

@implementation NVMTLComputePipelineReflection
- (instancetype)initWithBindings:(NSArray<id<MTLBinding>>*)bindings {
    self = [super init];
    if (self) {
        _bindings = bindings ? [bindings copy] : @[];
    }
    return self;
}
- (NSArray<id<MTLBinding>>*)bindings { return _bindings; }
- (NSArray<MTLArgument*>*)arguments { return (NSArray<MTLArgument*>*)_bindings; }
- (nullable NSData*)pluginReturnData { return nil; }
@end

// Helper to build conservative binding array from lowered BDA bitmask without dereferencing NULL.
static NSArray<id<MTLBinding>>* build_bindings_from_bda_mask(uint32_t bda_mask) {
    if (bda_mask == 0) return @[];
    NSMutableArray<id<MTLBinding>>* arr = [NSMutableArray array];
    for (uint32_t i = 0; i < 31; ++i) {
        if ((bda_mask >> i) & 1u) {
            NSString* nm = [NSString stringWithFormat:@"buffer%u", i];
            [arr addObject:[[NVMTLBufferArgument alloc] initWithName:nm
                                                               index:i
                                                           alignment:16
                                                            dataSize:0
                                                            dataType:MTLDataTypeStruct
                                                              access:MTLBindingAccessReadWrite]];
        }
    }
    return arr;
}

// ============================================================================
// NVMTLFunctionHandle / NVMTLFunction / NVMTLLibrary
// ============================================================================

@implementation NVMTLFunctionHandle {
@private
    __weak NVMTLDevice* _device;
    NSString* _name;
    MTLFunctionType _functionType;
    MTLResourceID _gpuResourceID;
}

- (instancetype)initWithDevice:(NVMTLDevice*)device
                          name:(NSString*)name
                  functionType:(MTLFunctionType)type
                 gpuResourceID:(MTLResourceID)rid {
    self = [super init];
    if (self) {
        _device = device;
        _name = name ? [name copy] : @"";
        _functionType = type;
        _gpuResourceID = rid;
    }
    return self;
}

- (id<MTLDevice>)device { return _device; }
- (NSString*)name { return _name; }
- (MTLFunctionType)functionType { return _functionType; }
- (MTLResourceID)gpuResourceID API_AVAILABLE(macos(26.0)) { return _gpuResourceID; }
@end

@implementation NVMTLFunction {
@private
    __weak NVMTLDevice* _device;
    zenada::ZaFunctionState* _state;
    NSString* _label;
    NSString* _name;
    NSData* _bitcodeSlice;
    id<MTLFunction> _backingAppleFn;
}

- (instancetype)initWithDevice:(NVMTLDevice*)device state:(zenada::ZaFunctionState*)state {
    self = [super init];
    if (self) {
        _device = device;
        _state = state;
        _name = (state && state->name[0]) ? [NSString stringWithUTF8String:state->name] : @"";
        if (state && state->bitcode_ptr && state->bitcode_len > 0) {
            _bitcodeSlice = [NSData dataWithBytes:state->bitcode_ptr
                                           length:static_cast<NSUInteger>(state->bitcode_len)];
        }
    }
    return self;
}

- (void)dealloc {
    if (_state) {
        zenada::za_function_destroy(_state);
        _state = nullptr;
    }
}

- (zenada::ZaFunctionState*)zaState { return _state; }
- (void)setBackingAppleFunction:(id<MTLFunction>)fn { _backingAppleFn = fn; }
- (nullable NSData*)bitcodeData { return _bitcodeSlice; }

- (NSString*)label { return _label; }
- (void)setLabel:(NSString*)label { _label = [label copy]; }
- (id<MTLDevice>)device { return _device; }
- (NSString*)name { return _name; }

- (MTLFunctionType)functionType {
    return _state ? static_cast<MTLFunctionType>(_state->func_type) : MTLFunctionTypeKernel;
}

- (MTLPatchType)patchType { return MTLPatchTypeNone; }
- (NSInteger)patchControlPointCount { return -1; }
- (nullable NSArray<MTLVertexAttribute*>*)vertexAttributes { return @[]; }
- (nullable NSArray<MTLAttribute*>*)stageInputAttributes { return @[]; }

- (NSDictionary<NSString*, MTLFunctionConstant*>*)functionConstantsDictionary {
    if (_backingAppleFn) return _backingAppleFn.functionConstantsDictionary;
    return @{};
}

- (MTLFunctionOptions)options { return MTLFunctionOptionNone; }

- (const void*)bitCodeHash {
    return _state ? _state->bitcode_hash : nullptr;
}

- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex {
    (void)bufferIndex;
    NVMTLDevice* dev = _device;
    if (!dev) return nil;
    return [[NVMTLArgumentEncoder alloc] initWithDevice:dev arguments:@[]];
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wdeprecated-implementations"
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex
                                                 reflection:(MTLAutoreleasedArgument*)reflection {
    if (reflection) *reflection = nil;
    return [self newArgumentEncoderWithBufferIndex:bufferIndex];
}
#pragma clang diagnostic pop

- (id)reflectionWithOptions:(NSUInteger)options {
    (void)options;
    return [[NVMTLGLFunctionReflection alloc] initWithBindings:@[]];
}

- (id)returnType { return nil; }
- (NSArray*)arguments { return @[]; }
- (NSArray*)importedLibraries { return @[]; }

- (id<MTLFunction>)newFunctionWithPluginData:(NSData*)pluginData
                                 bitcodeType:(unsigned char)bitcodeType {
    (void)pluginData;
    (void)bitcodeType;
    return nil;
}

- (NSArray*)importedSymbols { return @[]; }
- (NSArray*)relocations { return @[]; }
- (void)setRelocations:(NSArray*)relocations { (void)relocations; }
- (NSArray*)bindings { return @[]; }
- (id)debugInstrumentationData { return nil; }
- (NSString*)filePath { return nil; }
- (id<MTLFunctionHandle>)functionHandle { return nil; }
- (NSInteger)lineNumber { return 0; }
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex pipelineLibrary:(id)pipelineLibrary {
    (void)pipelineLibrary;
    return [self newArgumentEncoderWithBufferIndex:bufferIndex];
}
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex reflection:(MTLAutoreleasedArgument*)reflection binaryArchives:(NSArray*)archives {
    (void)archives;
    return [self newArgumentEncoderWithBufferIndex:bufferIndex reflection:reflection];
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex reflection:(MTLAutoreleasedArgument*)reflection pipelineLibrary:(id)pipelineLibrary {
    (void)pipelineLibrary;
    return [self newArgumentEncoderWithBufferIndex:bufferIndex reflection:reflection];
}
#pragma clang diagnostic pop
- (id)reflectionWithOptions:(NSUInteger)options binaryArchives:(NSArray*)archives {
    (void)archives;
    return [self reflectionWithOptions:options];
}
- (void)reflectionWithOptions:(NSUInteger)options completionHandler:(void (^)(id))completionHandler {
    id r = [self reflectionWithOptions:options];
    if (completionHandler) completionHandler(r);
}
- (id)reflectionWithOptions:(NSUInteger)options pipelineLibrary:(id)pipelineLibrary {
    (void)pipelineLibrary;
    return [self reflectionWithOptions:options];
}
- (NSUInteger)renderTargetArrayIndexType { return 0; }
- (NSString*)unpackedFilePath { return nil; }

@end

@implementation NVMTLLibrary {
@private
    __weak NVMTLDevice* _device;
    zenada::ZaLibraryState* _state;
    NSString* _label;
    MTLLibraryType _libType;
    NSString* _installName;
    id<MTLLibrary> _backingAppleLib;
    NSArray<NSString*>* _cachedFunctionNames;
    NSString* _overrideTriple;
    BOOL _shaderValidationEnabled;
}

- (instancetype)initWithDevice:(NVMTLDevice*)device
                         state:(zenada::ZaLibraryState*)state
                         label:(NSString*)label {
    self = [super init];
    if (self) {
        _device = device;
        _state = state;
        _label = [label copy];
        _libType = MTLLibraryTypeExecutable;
    }
    return self;
}

- (void)dealloc {
    if (_state) {
        zenada::za_library_destroy(_state);
        _state = nullptr;
    }
}

- (zenada::ZaLibraryState*)zaState { return _state; }
- (void)setLibraryType:(MTLLibraryType)t { _libType = t; }
- (void)setInstallName:(NSString*)s { _installName = [s copy]; }
- (void)setBackingAppleLibrary:(id<MTLLibrary>)lib { _backingAppleLib = lib; }
- (id<MTLLibrary>)backingAppleLibrary { return _backingAppleLib; }

- (NSString*)label { return _label; }
- (void)setLabel:(NSString*)label { _label = [label copy]; }
- (id<MTLDevice>)device { return _device; }
- (MTLLibraryType)type { return _libType; }
- (nullable NSString*)installName { return _installName; }

- (NSArray<NSString*>*)functionNames {
    if (_cachedFunctionNames) return _cachedFunctionNames;
    if (!_state) {
        return _backingAppleLib ? _backingAppleLib.functionNames : @[];
    }
    uint32_t cnt = zenada::za_library_list_functions(_state, nullptr, 0);
    if (cnt == 0) {
        _cachedFunctionNames = @[];
        return _cachedFunctionNames;
    }
    zenada::ZaFuncEntry* entries = static_cast<zenada::ZaFuncEntry*>(
        calloc(cnt, sizeof(zenada::ZaFuncEntry)));
    if (!entries) return @[];
    uint32_t got = zenada::za_library_list_functions(_state, entries, cnt);
    NSMutableArray<NSString*>* names = [NSMutableArray arrayWithCapacity:got];
    for (uint32_t i = 0; i < got; ++i) {
        if (entries[i].name[0] != '\0') {
            NSString* s = [NSString stringWithUTF8String:entries[i].name];
            if (s) [names addObject:s];
        }
    }
    free(entries);
    _cachedFunctionNames = [names copy];
    return _cachedFunctionNames;
}

- (NSArray<NSString*>*)externFunctionNames {
    return [self functionNames];
}

- (nullable id<MTLFunction>)newFunctionWithName:(NSString*)functionName {
    if (!functionName || !_state || !_device) return nil;
    char err_buf[256] = {};
    zenada::ZaFunctionState* fst = zenada::za_library_create_function(
        _state, [functionName UTF8String], nullptr, nullptr, nullptr, 0,
        err_buf, sizeof(err_buf));
    if (!fst) return nil;
    NVMTLFunction* fn = [[NVMTLFunction alloc] initWithDevice:_device state:fst];
    if (_backingAppleLib) {
        id<MTLFunction> afn = [_backingAppleLib newFunctionWithName:functionName];
        if (afn) [fn setBackingAppleFunction:afn];
    }
    return fn;
}

- (nullable id<MTLFunction>)newFunctionWithName:(NSString*)name
                                 constantValues:(MTLFunctionConstantValues*)constantValues
                                          error:(NSError**)error {
    if (error) *error = nil;
    if (!name || !_state || !_device) {
        if (error) *error = make_nvmtl_error(@"Invalid function name or library state", 1);
        return nil;
    }

    uint32_t* idxs = nullptr;
    uint32_t* szs = nullptr;
    uint8_t** plds = nullptr;
    uint32_t fc_cnt = 0;
    extract_fc_arrays(constantValues, &idxs, &szs, &plds, &fc_cnt);

    char err_buf[512] = {};
    zenada::ZaFunctionState* fst = zenada::za_library_create_function(
        _state, [name UTF8String], idxs, szs,
        const_cast<const uint8_t* const*>(plds), fc_cnt,
        err_buf, sizeof(err_buf));
    free_fc_arrays(idxs, szs, plds, fc_cnt);

    if (!fst) {
        if (error) *error = make_nvmtl_c_error(err_buf, 2);
        return nil;
    }
    NVMTLFunction* fn = [[NVMTLFunction alloc] initWithDevice:_device state:fst];
    if (_backingAppleLib) {
        id<MTLFunction> afn = [_backingAppleLib newFunctionWithName:name
                                                     constantValues:constantValues
                                                              error:nil];
        if (afn) [fn setBackingAppleFunction:afn];
    }
    return fn;
}

- (void)newFunctionWithName:(NSString*)name
             constantValues:(MTLFunctionConstantValues*)constantValues
          completionHandler:(void (^)(id<MTLFunction> _Nullable, NSError* _Nullable))completionHandler {
    NSError* err = nil;
    id<MTLFunction> fn = [self newFunctionWithName:name constantValues:constantValues error:&err];
    if (completionHandler) completionHandler(fn, err);
}

- (nullable id<MTLFunction>)newFunctionWithDescriptor:(MTLFunctionDescriptor*)descriptor
                                                error:(NSError**)error {
    if (error) *error = nil;
    if (!descriptor || !descriptor.name) {
        if (error) *error = make_nvmtl_error(@"MTLFunctionDescriptor missing name", 3);
        return nil;
    }
    return [self newFunctionWithName:descriptor.name
                      constantValues:descriptor.constantValues
                               error:error];
}

- (void)newFunctionWithDescriptor:(MTLFunctionDescriptor*)descriptor
                completionHandler:(void (^)(id<MTLFunction> _Nullable, NSError* _Nullable))completionHandler {
    NSError* err = nil;
    id<MTLFunction> fn = [self newFunctionWithDescriptor:descriptor error:&err];
    if (completionHandler) completionHandler(fn, err);
}

- (nullable id<MTLFunction>)newIntersectionFunctionWithDescriptor:(MTLIntersectionFunctionDescriptor*)descriptor
                                                            error:(NSError**)error {
    if (error) *error = nil;
    if (!descriptor || !descriptor.name) {
        if (error) *error = make_nvmtl_error(@"MTLIntersectionFunctionDescriptor missing name", 4);
        return nil;
    }
    return [self newFunctionWithName:descriptor.name
                      constantValues:descriptor.constantValues
                               error:error];
}

- (void)newIntersectionFunctionWithDescriptor:(MTLIntersectionFunctionDescriptor*)descriptor
                            completionHandler:(void (^)(id<MTLFunction> _Nullable, NSError* _Nullable))completionHandler {
    NSError* err = nil;
    id<MTLFunction> fn = [self newIntersectionFunctionWithDescriptor:descriptor error:&err];
    if (completionHandler) completionHandler(fn, err);
}

- (nullable id)newExternFunctionWithName:(NSString*)name {
    return [self newFunctionWithName:name];
}

- (nullable id)reflectionForFunctionWithName:(NSString*)functionName API_AVAILABLE(macos(26.0)) {
    (void)functionName;
    return nil;
}

- (NSUUID*)libraryIdentifier { return [NSUUID UUID]; }
- (nullable id<MTLFunction>)newFunctionWithDescriptor:(MTLFunctionDescriptor*)descriptor
                                   destinationArchive:(id<MTLBinaryArchive>)destinationArchive
                                                error:(NSError**)error {
    if (error) *error = nil;
    (void)destinationArchive;
    return [self newFunctionWithDescriptor:descriptor error:error];
}
- (nullable id<MTLFunction>)newFunctionWithName:(NSString*)name
                                 constantValues:(MTLFunctionConstantValues*)constantValues
                                  functionCache:(id)functionCache
                                          error:(NSError**)error {
    if (error) *error = nil;
    (void)functionCache;
    return [self newFunctionWithName:name constantValues:constantValues error:error];
}
- (void)newFunctionWithName:(NSString*)name
             constantValues:(MTLFunctionConstantValues*)constantValues
            pipelineLibrary:(id)pipelineLibrary
          completionHandler:(void (^)(id<MTLFunction> _Nullable, NSError* _Nullable))completionHandler {
    (void)pipelineLibrary;
    NSError* err = nil;
    id<MTLFunction> fn = [self newFunctionWithName:name constantValues:constantValues error:&err];
    if (completionHandler) completionHandler(fn, err);
}
- (nullable id<MTLFunction>)newFunctionWithName:(NSString*)name
                                 constantValues:(MTLFunctionConstantValues*)constantValues
                                pipelineLibrary:(id)pipelineLibrary
                                          error:(NSError**)error {
    if (error) *error = nil;
    (void)pipelineLibrary;
    return [self newFunctionWithName:name constantValues:constantValues error:error];
}
- (NSString*)overrideTriple { return _overrideTriple; }
- (void)setOverrideTriple:(NSString*)triple { _overrideTriple = [triple copy]; }
- (BOOL)serializeToURL:(NSURL*)url error:(NSError**)error {
    if (error) *error = nil;
    if (!url || !_state || !_state->raw_data || _state->raw_len == 0) {
        if (error) *error = make_nvmtl_error(@"Library payload unavailable for serializeToURL", 20);
        return NO;
    }
    NSData* d = [NSData dataWithBytesNoCopy:_state->raw_data length:_state->raw_len freeWhenDone:NO];
    return [d writeToURL:url options:NSDataWritingAtomic error:error];
}
- (BOOL)shaderValidationEnabled { return _shaderValidationEnabled; }
- (void)setShaderValidationEnabled:(BOOL)enabled { _shaderValidationEnabled = enabled; }

@end

// ============================================================================
// NVMTLRenderPipelineState & NVMTLComputePipelineState
// ============================================================================

@implementation NVMTLRenderPipelineState {
@private
    __weak NVMTLDevice* _device;
    zenada::ZaRenderPipelineState* _state;
    NSString* _label;
    MTLShaderValidation _shaderValidation;
    BOOL _supportICB;
}

- (instancetype)initWithDevice:(NVMTLDevice*)device
                         state:(zenada::ZaRenderPipelineState*)state
                         label:(NSString*)label {
    self = [super init];
    if (self) {
        _device = device;
        _state = state;
        _label = [label copy];
        _shaderValidation = MTLShaderValidationDisabled;
        _supportICB = YES;
    }
    return self;
}

- (void)dealloc {
    if (_state) {
        zenada::za_render_pso_destroy(_state);
        _state = nullptr;
    }
}

- (zenada::ZaRenderPipelineState*)zaState { return _state; }
- (void)setSupportIndirectCommandBuffers:(BOOL)v { _supportICB = v; }
- (void)setShaderValidation:(MTLShaderValidation)v { _shaderValidation = v; }

- (nullable NSString*)label { return _label; }
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)allocatedSize { return 4096; }

- (MTLRenderPipelineReflection*)reflection API_AVAILABLE(macos(26.0)) {
    return nil;
}

- (nullable id<MTLFunctionHandle>)functionHandleWithName:(NSString*)name
                                                   stage:(MTLRenderStages)stage
    API_AVAILABLE(macos(26.0)) {
    (void)stage;
    NVMTLDevice* dev = _device;
    if (!dev || !name) return nil;
    MTLResourceID rid = {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(_state))};
    return [[NVMTLFunctionHandle alloc] initWithDevice:dev
                                                  name:name
                                          functionType:MTLFunctionTypeVertex
                                         gpuResourceID:rid];
}

- (nullable id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTL4BinaryFunction>)function
                                                             stage:(MTLRenderStages)stage
    API_AVAILABLE(macos(26.0)) {
    if (!function) return nil;
    return [self functionHandleWithName:(function.name ? function.name : @"") stage:stage];
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithBinaryFunctions:(MTL4RenderPipelineBinaryFunctionsDescriptor*)binaryFunctionsDescriptor
                                                                           error:(NSError**)error
    API_AVAILABLE(macos(26.0)) {
    if (error) *error = nil;
    (void)binaryFunctionsDescriptor;
    (void)error;
    return self;
}

- (MTL4PipelineDescriptor*)newRenderPipelineDescriptorForSpecialization API_AVAILABLE(macos(26.0)) {
    return nil;
}

- (NSUInteger)maxTotalThreadsPerThreadgroup { return ZA_GPU_MAX_THREADS_PER_TG; }
- (BOOL)threadgroupSizeMatchesTileSize { return NO; }
- (NSUInteger)imageblockSampleLength { return 0; }
- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)imageblockDimensions {
    (void)imageblockDimensions;
    return 0;
}
- (BOOL)supportIndirectCommandBuffers { return _supportICB; }
- (NSUInteger)maxTotalThreadsPerObjectThreadgroup { return ZA_GPU_MAX_THREADS_PER_TG; }
- (NSUInteger)maxTotalThreadsPerMeshThreadgroup { return ZA_GPU_MAX_THREADS_PER_TG; }
- (NSUInteger)objectThreadExecutionWidth { return ZA_GPU_WARP_SIZE; }
- (NSUInteger)meshThreadExecutionWidth { return ZA_GPU_WARP_SIZE; }
- (NSUInteger)maxTotalThreadgroupsPerMeshGrid { return 65535; }
- (MTLResourceID)gpuResourceID {
    return MTLResourceID{static_cast<uint64_t>(reinterpret_cast<uintptr_t>(_state))};
}

- (nullable id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function
                                                       stage:(MTLRenderStages)stage {
    (void)stage;
    NVMTLDevice* dev = _device;
    if (!dev || !function) return nil;
    MTLResourceID rid = {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(_state))};
    return [[NVMTLFunctionHandle alloc] initWithDevice:dev
                                                  name:function.name
                                          functionType:function.functionType
                                         gpuResourceID:rid];
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:(MTLVisibleFunctionTableDescriptor*)descriptor
                                                                        stage:(MTLRenderStages)stage {
    (void)stage;
    NVMTLDevice* dev = _device;
    if (!dev) return nil;
    return [[NVMTLVisibleFunctionTable alloc] initWithDevice:dev descriptor:descriptor];
}

- (nullable id<MTLIntersectionFunctionTable>)newIntersectionFunctionTableWithDescriptor:(MTLIntersectionFunctionTableDescriptor*)descriptor
                                                                                  stage:(MTLRenderStages)stage {
    (void)stage;
    NVMTLDevice* dev = _device;
    if (!dev) return nil;
    return [[NVMTLIntersectionFunctionTable alloc] initWithDevice:dev descriptor:descriptor];
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithAdditionalBinaryFunctions:(MTLRenderPipelineFunctionsDescriptor*)additionalBinaryFunctions
                                                                                     error:(NSError**)error {
    if (error) *error = nil;
    (void)additionalBinaryFunctions;
    (void)error;
    return self;
}

- (MTLShaderValidation)shaderValidation { return _shaderValidation; }
- (MTLSize)requiredThreadsPerTileThreadgroup API_AVAILABLE(macos(26.0)) { return MTLSizeMake(0, 0, 0); }
- (MTLSize)requiredThreadsPerObjectThreadgroup API_AVAILABLE(macos(26.0)) { return MTLSizeMake(0, 0, 0); }
- (MTLSize)requiredThreadsPerMeshThreadgroup API_AVAILABLE(macos(26.0)) { return MTLSizeMake(0, 0, 0); }

- (uint64_t)uniqueIdentifier { return (uint64_t)(uintptr_t)_state; }
- (uint64_t)gpuHandle { return _state ? _state->gpu_resource_id : (uint64_t)(uintptr_t)_state; }
- (NSArray*)pipelineBinaries { return @[]; }
- (NSInteger)shaderValidationState { return 0; }
- (NSInteger)textureWriteRoundingMode { return 0; }
- (uint32_t)getVertexShaderTelemetryID { return 0; }
- (uint32_t)getFragmentShaderTelemetryID { return 0; }
- (id<MTLFunctionHandle>)vertexFunctionHandleWithFunction:(id<MTLFunction>)fn { return [self functionHandleWithFunction:fn stage:MTLRenderStageVertex]; }
- (id<MTLFunctionHandle>)fragmentFunctionHandleWithFunction:(id<MTLFunction>)fn { return [self functionHandleWithFunction:fn stage:MTLRenderStageFragment]; }
- (id<MTLFunctionHandle>)tileFunctionHandleWithFunction:(id<MTLFunction>)fn { return [self functionHandleWithFunction:fn stage:MTLRenderStageTile]; }
- (id<MTLFunctionHandle>)objectFunctionHandleWithFunction:(id<MTLFunction>)fn { return [self functionHandleWithFunction:fn stage:MTLRenderStageObject]; }
- (id<MTLFunctionHandle>)meshFunctionHandleWithFunction:(id<MTLFunction>)fn { return [self functionHandleWithFunction:fn stage:MTLRenderStageMesh]; }
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromVertexStageWithDescriptor:(MTLVisibleFunctionTableDescriptor*)d { return [self newVisibleFunctionTableWithDescriptor:d stage:MTLRenderStageVertex]; }
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromFragmentStageWithDescriptor:(MTLVisibleFunctionTableDescriptor*)d { return [self newVisibleFunctionTableWithDescriptor:d stage:MTLRenderStageFragment]; }
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromTileStageWithDescriptor:(MTLVisibleFunctionTableDescriptor*)d { return [self newVisibleFunctionTableWithDescriptor:d stage:MTLRenderStageTile]; }
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromObjectStageWithDescriptor:(MTLVisibleFunctionTableDescriptor*)d { return [self newVisibleFunctionTableWithDescriptor:d stage:MTLRenderStageObject]; }
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromMeshStageWithDescriptor:(MTLVisibleFunctionTableDescriptor*)d { return [self newVisibleFunctionTableWithDescriptor:d stage:MTLRenderStageMesh]; }
- (id<MTLIntersectionFunctionTable>)newVertexIntersectionFunctionTableWithDescriptor:(MTLIntersectionFunctionTableDescriptor*)d { return [self newIntersectionFunctionTableWithDescriptor:d stage:MTLRenderStageVertex]; }
- (id<MTLIntersectionFunctionTable>)newFragmentIntersectionFunctionTableWithDescriptor:(MTLIntersectionFunctionTableDescriptor*)d { return [self newIntersectionFunctionTableWithDescriptor:d stage:MTLRenderStageFragment]; }
- (id<MTLIntersectionFunctionTable>)newTileIntersectionFunctionTableWithDescriptor:(MTLIntersectionFunctionTableDescriptor*)d { return [self newIntersectionFunctionTableWithDescriptor:d stage:MTLRenderStageTile]; }
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithAdditionalBinaryFunctions:(NSArray*)vf fragmentAdditionalBinaryFunctions:(NSArray*)ff error:(NSError**)error {
    if (error) *error = nil;
    (void)vf; (void)ff;
    return self;
}
- (id<MTLRenderPipelineState>)newTileRenderPipelineStateWithAdditionalBinaryFunctions:(NSArray*)tf error:(NSError**)error {
    if (error) *error = nil;
    (void)tf;
    return self;
}
- (id)functionReflectionWithFunctionDescriptor:(id)fd stage:(MTLRenderStages)stage { (void)fd; (void)stage; return nil; }
- (id)reflectionForFunctionDescriptor:(id)fd { (void)fd; return nil; }
- (id)vertexDebugInstrumentationData { return nil; }
- (id)fragmentDebugInstrumentationData { return nil; }
- (id)tileDebugInstrumentationData { return nil; }
- (id)objectDebugInstrumentationData { return nil; }
- (id)meshDebugInstrumentationData { return nil; }
- (NSData*)newVertexShaderDebugInfo { return nil; }
- (NSData*)newFragmentShaderDebugInfo { return nil; }
- (NSUInteger)vertexGlobalConstantsBase { return 0; }
- (void)setVertexGlobalConstantsBase:(NSUInteger)v { (void)v; }
- (NSUInteger)vertexGlobalConstantsSize { return 0; }
- (void)setVertexGlobalConstantsSize:(NSUInteger)v { (void)v; }
- (NSUInteger)fragmentGlobalConstantsBase { return 0; }
- (void)setFragmentGlobalConstantsBase:(NSUInteger)v { (void)v; }
- (NSUInteger)fragmentGlobalConstantsSize { return 0; }
- (void)setFragmentGlobalConstantsSize:(NSUInteger)v { (void)v; }
- (NSUInteger)tileGlobalConstantsBase { return 0; }
- (void)setTileGlobalConstantsBase:(NSUInteger)v { (void)v; }
- (NSUInteger)tileGlobalConstantsSize { return 0; }
- (void)setTileGlobalConstantsSize:(NSUInteger)v { (void)v; }
- (NSUInteger)objectGlobalConstantsBase { return 0; }
- (void)setObjectGlobalConstantsBase:(NSUInteger)v { (void)v; }
- (NSUInteger)objectGlobalConstantsSize { return 0; }
- (void)setObjectGlobalConstantsSize:(NSUInteger)v { (void)v; }
- (NSUInteger)meshGlobalConstantsBase { return 0; }
- (void)setMeshGlobalConstantsBase:(NSUInteger)v { (void)v; }
- (NSUInteger)meshGlobalConstantsSize { return 0; }
- (void)setMeshGlobalConstantsSize:(NSUInteger)v { (void)v; }
- (BOOL)usesMeshShaderEmulation { return NO; }
- (void)setUsesMeshShaderEmulation:(BOOL)v { (void)v; }
- (NSUInteger)emulationMeshMaxPrimitiveCount { return 0; }
- (void)setEmulationMeshMaxPrimitiveCount:(NSUInteger)v { (void)v; }
- (NSUInteger)emulationMeshMaxVertexCount { return 0; }
- (void)setEmulationMeshMaxVertexCount:(NSUInteger)v { (void)v; }
- (NSUInteger)emulationMeshSize { return 0; }
- (void)setEmulationMeshSize:(NSUInteger)v { (void)v; }
- (NSUInteger)emulationPayloadMemoryLength { return 0; }
- (void)setEmulationPayloadMemoryLength:(NSUInteger)v { (void)v; }
- (NSUInteger)emulationPrimitiveTopology { return 0; }
- (void)setEmulationPrimitiveTopology:(NSUInteger)v { (void)v; }
- (NSUInteger)emulationMeshShaderIntermediateBufferSlot { return 0; }
- (void)setEmulationMeshShaderIntermediateBufferSlot:(NSUInteger)v { (void)v; }
- (NSUInteger)emulationObjectShaderIntermediateBufferSlot { return 0; }
- (void)setEmulationObjectShaderIntermediateBufferSlot:(NSUInteger)v { (void)v; }
- (NSUInteger)emulationVertexShaderIntermediateBufferSlot { return 0; }
- (void)setEmulationVertexShaderIntermediateBufferSlot:(NSUInteger)v { (void)v; }
- (id)emulationMeshPrefixSum1PSO { return nil; }
- (id)emulationMeshPrefixSum2PSO { return nil; }
- (id)emulationMeshPrefixSum3PSO { return nil; }
- (id)emulationMeshShaderPSO { return nil; }
- (void)setEmulationMeshShaderPSO:(id)v { (void)v; }
- (id)emulationNoObjectPrefixSumPSO { return nil; }
- (id)emulationObjectPrefixSumPSO { return nil; }
- (id)emulationObjectShaderPSO { return nil; }
- (void)setEmulationObjectShaderPSO:(id)v { (void)v; }

@end

@implementation NVMTLComputePipelineState {
@private
    __weak NVMTLDevice* _device;
    zenada::ZaComputePipelineState* _state;
    NSString* _label;
    MTLShaderValidation _shaderValidation;
    BOOL _supportICB;
    MTLSize _requiredTG;
}

- (instancetype)initWithDevice:(NVMTLDevice*)device
                         state:(zenada::ZaComputePipelineState*)state
                         label:(NSString*)label {
    self = [super init];
    if (self) {
        _device = device;
        _state = state;
        _label = [label copy];
        _shaderValidation = MTLShaderValidationDisabled;
        _supportICB = YES;
        _requiredTG = MTLSizeMake(0, 0, 0);
    }
    return self;
}

- (void)dealloc {
    if (_state) {
        zenada::za_compute_pso_destroy(_state);
        _state = nullptr;
    }
}

- (zenada::ZaComputePipelineState*)zaState { return _state; }
- (void)setSupportIndirectCommandBuffers:(BOOL)v { _supportICB = v; }
- (void)setShaderValidation:(MTLShaderValidation)v { _shaderValidation = v; }
- (void)setRequiredThreadsPerThreadgroup:(MTLSize)s { _requiredTG = s; }

- (nullable NSString*)label { return _label; }
- (void)setLabel:(NSString*)label { _label = [label copy]; }
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)allocatedSize { return 4096; }

- (MTLComputePipelineReflection*)reflection API_AVAILABLE(macos(26.0)) {
    return nil;
}

- (nullable id<MTLFunctionHandle>)functionHandleWithName:(NSString*)name API_AVAILABLE(macos(26.0)) {
    NVMTLDevice* dev = _device;
    if (!dev || !name) return nil;
    MTLResourceID rid = {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(_state))};
    return [[NVMTLFunctionHandle alloc] initWithDevice:dev
                                                  name:name
                                          functionType:MTLFunctionTypeKernel
                                         gpuResourceID:rid];
}

- (nullable id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTL4BinaryFunction>)function
    API_AVAILABLE(macos(26.0)) {
    if (!function) return nil;
    return [self functionHandleWithName:(function.name ? function.name : @"")];
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithBinaryFunctions:(NSArray<id<MTL4BinaryFunction>>*)additionalBinaryFunctions
                                                                             error:(NSError**)error
    API_AVAILABLE(macos(26.0)) {
    if (error) *error = nil;
    (void)additionalBinaryFunctions;
    (void)error;
    return self;
}

- (NSUInteger)maxTotalThreadsPerThreadgroup { return ZA_GPU_MAX_THREADS_PER_TG; }
- (NSUInteger)threadExecutionWidth { return ZA_GPU_WARP_SIZE; }
- (NSUInteger)staticThreadgroupMemoryLength {
    return _state ? _state->static_tg_mem_len : 0;
}
- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)imageblockDimensions {
    (void)imageblockDimensions;
    return 0;
}
- (BOOL)supportIndirectCommandBuffers { return _supportICB; }
- (MTLResourceID)gpuResourceID {
    return MTLResourceID{static_cast<uint64_t>(reinterpret_cast<uintptr_t>(_state))};
}

- (nullable id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function {
    NVMTLDevice* dev = _device;
    if (!dev || !function) return nil;
    MTLResourceID rid = {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(_state))};
    return [[NVMTLFunctionHandle alloc] initWithDevice:dev
                                                  name:function.name
                                          functionType:function.functionType
                                         gpuResourceID:rid];
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithAdditionalBinaryFunctions:(NSArray<id<MTLFunction>>*)functions
                                                                                       error:(NSError**)error {
    if (error) *error = nil;
    (void)functions;
    (void)error;
    return self;
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:(MTLVisibleFunctionTableDescriptor*)descriptor {
    NVMTLDevice* dev = _device;
    if (!dev) return nil;
    return [[NVMTLVisibleFunctionTable alloc] initWithDevice:dev descriptor:descriptor];
}

- (nullable id<MTLIntersectionFunctionTable>)newIntersectionFunctionTableWithDescriptor:(MTLIntersectionFunctionTableDescriptor*)descriptor {
    NVMTLDevice* dev = _device;
    if (!dev) return nil;
    return [[NVMTLIntersectionFunctionTable alloc] initWithDevice:dev descriptor:descriptor];
}

- (MTLShaderValidation)shaderValidation { return _shaderValidation; }
- (MTLSize)requiredThreadsPerThreadgroup API_AVAILABLE(macos(26.0)) { return _requiredTG; }

- (uint64_t)uniqueIdentifier { return (uint64_t)(uintptr_t)_state; }
- (uint64_t)gpuHandle { return _state ? _state->gpu_resource_id : (uint64_t)(uintptr_t)_state; }
- (NSArray*)pipelineBinaries { return @[]; }
- (id)debugInstrumentationData { return nil; }
- (id)functionReflectionWithFunctionDescriptor:(id)fd { (void)fd; return nil; }
- (uint32_t)getComputeKernelTelemetryID { return 0; }
- (NSUInteger)globalConstantsBase { return 0; }
- (void)setGlobalConstantsBase:(NSUInteger)v { (void)v; }
- (NSUInteger)globalConstantsSize { return 0; }
- (void)setGlobalConstantsSize:(NSUInteger)v { (void)v; }
- (id<MTLComputePipelineState>)newComputePipelineStateWithAdditionalBinaryFunctions:(NSArray*)fns resourceIndices:(NSUInteger*)indices error:(NSError**)error {
    if (error) *error = nil;
    (void)fns; (void)indices;
    return self;
}
- (NSInteger)shaderValidationState { return 0; }
- (NSInteger)textureWriteRoundingMode { return 0; }

@end

// ============================================================================
// NVMTLBinaryArchive & NVMTLDynamicLibrary
// ============================================================================

@implementation NVMTLBinaryArchive {
@private
    __weak NVMTLDevice* _device;
    NSString* _label;
    NSURL* _sourceURL;
    NSMutableArray* _entries;
}

- (instancetype)initWithDevice:(NVMTLDevice*)device
                    descriptor:(MTLBinaryArchiveDescriptor*)descriptor {
    self = [super init];
    if (self) {
        _device = device;
        _sourceURL = descriptor ? [descriptor.url copy] : nil;
        _entries = [NSMutableArray array];
    }
    return self;
}

- (nullable NSString*)label { return _label; }
- (void)setLabel:(nullable NSString*)label { _label = [label copy]; }
- (id<MTLDevice>)device { return _device; }

- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor*)descriptor
                                            error:(NSError**)error {
    if (error) *error = nil;
    (void)error;
    if (descriptor) [_entries addObject:[descriptor copy]];
    return YES;
}

- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor*)descriptor
                                           error:(NSError**)error {
    if (error) *error = nil;
    (void)error;
    if (descriptor) [_entries addObject:[descriptor copy]];
    return YES;
}

- (BOOL)addTileRenderPipelineFunctionsWithDescriptor:(MTLTileRenderPipelineDescriptor*)descriptor
                                               error:(NSError**)error {
    if (error) *error = nil;
    (void)error;
    if (descriptor) [_entries addObject:[descriptor copy]];
    return YES;
}

- (BOOL)addMeshRenderPipelineFunctionsWithDescriptor:(MTLMeshRenderPipelineDescriptor*)descriptor
                                               error:(NSError**)error {
    if (error) *error = nil;
    (void)error;
    if (descriptor) [_entries addObject:[descriptor copy]];
    return YES;
}

- (BOOL)addLibraryWithDescriptor:(MTLStitchedLibraryDescriptor*)descriptor
                           error:(NSError**)error {
    if (error) *error = nil;
    (void)error;
    if (descriptor) [_entries addObject:[descriptor copy]];
    return YES;
}

- (BOOL)addFunctionWithDescriptor:(MTLFunctionDescriptor*)descriptor
                          library:(id<MTLLibrary>)library
                            error:(NSError**)error {
    if (error) *error = nil;
    (void)library;
    (void)error;
    if (descriptor) [_entries addObject:[descriptor copy]];
    return YES;
}

- (BOOL)serializeToURL:(NSURL*)url error:(NSError**)error {
    if (error) *error = nil;
    if (!url) {
        if (error) *error = make_nvmtl_error(@"Invalid archive URL", 10);
        return NO;
    }
    const char magic[8] = {'N', 'V', 'B', 'A', 1, 0, 0, 0};
    NSData* d = [NSData dataWithBytes:magic length:sizeof(magic)];
    return [d writeToURL:url options:NSDataWritingAtomic error:error];
}
@end

@implementation NVMTLDynamicLibrary {
@private
    __weak NVMTLDevice* _device;
    id<MTLLibrary> _library;
    NSString* _label;
    NSString* _installName;
}

- (instancetype)initWithDevice:(NVMTLDevice*)device
                       library:(id<MTLLibrary>)library
                   installName:(NSString*)installName {
    self = [super init];
    if (self) {
        _device = device;
        _library = library;
        _installName = installName ? [installName copy] : @"@rpath/nvmtl_dynlib.metallib";
    }
    return self;
}

- (nullable NSString*)label { return _label; }
- (void)setLabel:(nullable NSString*)label { _label = [label copy]; }
- (id<MTLDevice>)device { return _device; }
- (NSString*)installName { return _installName; }

- (dispatch_data_t)airData NS_RETURNS_RETAINED {
    if ([_library isKindOfClass:[NVMTLLibrary class]]) {
        zenada::ZaLibraryState* st = [(NVMTLLibrary*)_library zaState];
        if (st && st->raw_data && st->raw_len > 0) {
            return dispatch_data_create(st->raw_data, st->raw_len,
                                        dispatch_get_global_queue(0, 0),
                                        DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        }
    }
    return dispatch_data_empty;
}

- (BOOL)serializeToURL:(NSURL*)url error:(NSError**)error {
    if (error) *error = nil;
    if (!url) {
        if (error) *error = make_nvmtl_error(@"Invalid dynamic library URL", 11);
        return NO;
    }
    if ([_library isKindOfClass:[NVMTLLibrary class]]) {
        zenada::ZaLibraryState* st = [(NVMTLLibrary*)_library zaState];
        if (st && st->raw_data && st->raw_len > 0) {
            NSData* d = [NSData dataWithBytes:st->raw_data length:st->raw_len];
            return [d writeToURL:url options:NSDataWritingAtomic error:error];
        }
    }
    NSData* emptyHdr = [NSData dataWithBytes:"MTLB\1\0\0\0" length:8];
    return [emptyHdr writeToURL:url options:NSDataWritingAtomic error:error];
}
@end

// ============================================================================
// Metal 4 (macOS 26.0+) Implementation Classes
// ============================================================================

API_AVAILABLE(macos(26.0))
@interface NVMTL4Feedback : NSObject <MTL4CommitFeedback> {
@private
    NSError* _error;
    CFTimeInterval _gpuStart;
    CFTimeInterval _gpuEnd;
}
- (instancetype)initWithError:(nullable NSError*)err start:(CFTimeInterval)s end:(CFTimeInterval)e;
@end

@implementation NVMTL4Feedback
- (instancetype)initWithError:(nullable NSError*)err start:(CFTimeInterval)s end:(CFTimeInterval)e {
    self = [super init];
    if (self) {
        _error = err;
        _gpuStart = s;
        _gpuEnd = e;
    }
    return self;
}
- (nullable NSError*)error { return _error; }
- (CFTimeInterval)GPUStartTime { return _gpuStart; }
- (CFTimeInterval)GPUEndTime { return _gpuEnd; }
@end

API_AVAILABLE(macos(26.0))
@interface NVMTL4CounterHeap : NSObject <MTL4CounterHeap> {
@private
    NSString* _label;
    NSUInteger _count;
    MTL4CounterHeapType _type;
    NSMutableData* _storage;
}
- (instancetype)initWithDescriptor:(MTL4CounterHeapDescriptor*)desc;
@end

@implementation NVMTL4CounterHeap
- (instancetype)initWithDescriptor:(MTL4CounterHeapDescriptor*)desc {
    self = [super init];
    if (self) {
        _count = desc ? desc.count : 0;
        _type = desc ? desc.type : MTL4CounterHeapTypeTimestamp;
        _storage = [NSMutableData dataWithLength:_count * sizeof(uint64_t)];
    }
    return self;
}
- (NSString*)label { return _label; }
- (void)setLabel:(NSString*)label { _label = [label copy]; }
- (NSUInteger)count { return _count; }
- (MTL4CounterHeapType)type { return _type; }
- (nullable NSData*)resolveCounterRange:(NSRange)range {
    if (range.location + range.length > _count) return nil;
    return [NSData dataWithBytes:static_cast<const uint64_t*>(_storage.bytes) + range.location
                          length:range.length * sizeof(uint64_t)];
}
- (void)invalidateCounterRange:(NSRange)range {
    if (range.location + range.length <= _count) {
        memset(static_cast<uint64_t*>(_storage.mutableBytes) + range.location, 0,
               range.length * sizeof(uint64_t));
    }
}
@end

API_AVAILABLE(macos(26.0))
@interface NVMTL4Allocator : NSObject <MTL4CommandAllocator> {
@private
    __weak NVMTLDevice* _device;
    NSString* _label;
}
- (instancetype)initWithDevice:(NVMTLDevice*)dev label:(nullable NSString*)label;
@end

@implementation NVMTL4Allocator
- (instancetype)initWithDevice:(NVMTLDevice*)dev label:(nullable NSString*)label {
    self = [super init];
    if (self) {
        _device = dev;
        _label = [label copy];
    }
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (nullable NSString*)label { return _label; }
- (uint64_t)allocatedSize { return 65536; }
- (void)reset {}
@end

API_AVAILABLE(macos(26.0))
@interface NVMTL4ArgumentTable : NSObject <MTL4ArgumentTable> {
@private
    __weak NVMTLDevice* _device;
    NSString* _label;
    uint64_t _bufferAddrs[32];
    uint32_t _bufferStrides[32];
    uint64_t _textureIDs[128];
    uint64_t _samplerIDs[32];
}
- (instancetype)initWithDevice:(NVMTLDevice*)dev descriptor:(nullable MTL4ArgumentTableDescriptor*)desc;
@end

@implementation NVMTL4ArgumentTable
- (instancetype)initWithDevice:(NVMTLDevice*)dev descriptor:(nullable MTL4ArgumentTableDescriptor*)desc {
    self = [super init];
    if (self) {
        _device = dev;
        _label = desc ? [desc.label copy] : nil;
    }
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (nullable NSString*)label { return _label; }
- (void)setAddress:(MTLGPUAddress)gpuAddress atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex < 32) _bufferAddrs[bindingIndex] = gpuAddress;
}
- (void)setAddress:(MTLGPUAddress)gpuAddress
   attributeStride:(NSUInteger)stride
           atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex < 32) {
        _bufferAddrs[bindingIndex] = gpuAddress;
        _bufferStrides[bindingIndex] = static_cast<uint32_t>(stride);
    }
}
- (void)setResource:(MTLResourceID)resourceID atBufferIndex:(NSUInteger)bindingIndex {
    if (bindingIndex < 32) _bufferAddrs[bindingIndex] = resourceID._impl;
}
- (void)setTexture:(MTLResourceID)resourceID atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex < 128) _textureIDs[bindingIndex] = resourceID._impl;
}
- (void)setSamplerState:(MTLResourceID)resourceID atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex < 32) _samplerIDs[bindingIndex] = resourceID._impl;
}
@end

API_AVAILABLE(macos(26.0))
@interface NVMTL4Archive : NSObject <MTL4Archive> {
@private
    __weak NVMTLDevice* _device;
    NSString* _label;
}
- (instancetype)initWithDevice:(NVMTLDevice*)dev;
@end

@implementation NVMTL4Archive
- (instancetype)initWithDevice:(NVMTLDevice*)dev {
    self = [super init];
    if (self) _device = dev;
    return self;
}
- (nullable NSString*)label { return _label; }
- (void)setLabel:(nullable NSString*)label { _label = [label copy]; }
- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)descriptor
                                                                        error:(NSError**)error {
    if (error) *error = nil;
    (void)descriptor;
    if (error) *error = make_nvmtl_error(@"Pipeline not found in MTL4Archive", 20);
    return nil;
}
- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)descriptor
                                                     dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor*)dynamicLinkingDescriptor
                                                                        error:(NSError**)error {
    if (error) *error = nil;
    (void)dynamicLinkingDescriptor;
    return [self newComputePipelineStateWithDescriptor:descriptor error:error];
}
- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)descriptor
                                                                      error:(NSError**)error {
    if (error) *error = nil;
    (void)descriptor;
    if (error) *error = make_nvmtl_error(@"Render pipeline not found in MTL4Archive", 21);
    return nil;
}
- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)descriptor
                                                   dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor*)dynamicLinkingDescriptor
                                                                      error:(NSError**)error {
    if (error) *error = nil;
    (void)dynamicLinkingDescriptor;
    return [self newRenderPipelineStateWithDescriptor:descriptor error:error];
}
- (nullable id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor*)descriptor
                                                             error:(NSError**)error {
    if (error) *error = nil;
    (void)descriptor;
    if (error) *error = make_nvmtl_error(@"Binary function not found in MTL4Archive", 22);
    return nil;
}
@end

API_AVAILABLE(macos(26.0))
@interface NVMTL4PipelineDataSetSerializer : NSObject <MTL4PipelineDataSetSerializer>
@end

@implementation NVMTL4PipelineDataSetSerializer
- (BOOL)serializeAsArchiveAndFlushToURL:(NSURL*)url error:(NSError**)error {
    if (error) *error = nil;
    if (!url) {
        if (error) *error = make_nvmtl_error(@"Invalid URL", 23);
        return NO;
    }
    NSData* d = [NSData dataWithBytes:"NV4S\1\0\0\0" length:8];
    return [d writeToURL:url options:NSDataWritingAtomic error:error];
}
- (nullable NSData*)serializeAsPipelinesScriptWithError:(NSError**)error {
    if (error) *error = nil;
    (void)error;
    return [NSData data];
}
@end

API_AVAILABLE(macos(26.0))
@interface NVMTL4CompilerTask : NSObject <MTL4CompilerTask> {
@private
    __weak id<MTL4Compiler> _compiler;
    MTL4CompilerTaskStatus _status;
}
- (instancetype)initWithCompiler:(id<MTL4Compiler>)compiler status:(MTL4CompilerTaskStatus)st;
@end

@implementation NVMTL4CompilerTask
- (instancetype)initWithCompiler:(id<MTL4Compiler>)compiler status:(MTL4CompilerTaskStatus)st {
    self = [super init];
    if (self) {
        _compiler = compiler;
        _status = st;
    }
    return self;
}
- (id<MTL4Compiler>)compiler { return _compiler; }
- (MTL4CompilerTaskStatus)status { return _status; }
- (void)waitUntilCompleted {}
@end

API_AVAILABLE(macos(26.0))
@interface NVMTL4Compiler : NSObject <MTL4Compiler> {
@private
    __weak NVMTLDevice* _device;
    NSString* _label;
    id<MTL4PipelineDataSetSerializer> _serializer;
}
- (instancetype)initWithDevice:(NVMTLDevice*)dev descriptor:(nullable MTL4CompilerDescriptor*)desc;
@end

@implementation NVMTL4Compiler
- (instancetype)initWithDevice:(NVMTLDevice*)dev descriptor:(nullable MTL4CompilerDescriptor*)desc {
    self = [super init];
    if (self) {
        _device = dev;
        _label = desc ? [desc.label copy] : nil;
        _serializer = desc ? desc.pipelineDataSetSerializer : nil;
    }
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (nullable NSString*)label { return _label; }
- (nullable id<MTL4PipelineDataSetSerializer>)pipelineDataSetSerializer { return _serializer; }

- (nullable id<MTLLibrary>)newLibraryWithDescriptor:(MTL4LibraryDescriptor*)descriptor
                                              error:(NSError**)error {
    if (error) *error = nil;
    NVMTLDevice* dev = _device;
    if (!dev || !descriptor) {
        if (error) *error = make_nvmtl_error(@"Invalid MTL4LibraryDescriptor", 30);
        return nil;
    }
    if (descriptor.source) {
        return [dev newLibraryWithSource:descriptor.source options:nil error:error];
    }
    if (error) *error = make_nvmtl_error(@"MTL4LibraryDescriptor has no source", 31);
    return nil;
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library error:(NSError**)error {
    if (error) *error = nil;
    NVMTLDevice* dev = _device;
    return dev ? [dev newDynamicLibrary:library error:error] : nil;
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL*)url error:(NSError**)error {
    if (error) *error = nil;
    NVMTLDevice* dev = _device;
    return dev ? [dev newDynamicLibraryWithURL:url error:error] : nil;
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)descriptor
                                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions*)compilerTaskOptions
                                                                        error:(NSError**)error {
    if (error) *error = nil;
    (void)descriptor;
    (void)compilerTaskOptions;
    if (error) *error = make_nvmtl_error(@"MTL4ComputePipelineDescriptor compilation unsupported without function descriptor", 32);
    return nil;
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)descriptor
                                                     dynamicLinkingDescriptor:(nullable MTL4PipelineStageDynamicLinkingDescriptor*)dynamicLinkingDescriptor
                                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions*)compilerTaskOptions
                                                                        error:(NSError**)error {
    if (error) *error = nil;
    (void)dynamicLinkingDescriptor;
    return [self newComputePipelineStateWithDescriptor:descriptor compilerTaskOptions:compilerTaskOptions error:error];
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)descriptor
                                                        compilerTaskOptions:(nullable MTL4CompilerTaskOptions*)compilerTaskOptions
                                                                      error:(NSError**)error {
    if (error) *error = nil;
    (void)descriptor;
    (void)compilerTaskOptions;
    if (error) *error = make_nvmtl_error(@"MTL4PipelineDescriptor compilation unsupported without function descriptor", 33);
    return nil;
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)descriptor
                                                   dynamicLinkingDescriptor:(nullable MTL4RenderPipelineDynamicLinkingDescriptor*)dynamicLinkingDescriptor
                                                        compilerTaskOptions:(nullable MTL4CompilerTaskOptions*)compilerTaskOptions
                                                                      error:(NSError**)error {
    if (error) *error = nil;
    (void)dynamicLinkingDescriptor;
    return [self newRenderPipelineStateWithDescriptor:descriptor compilerTaskOptions:compilerTaskOptions error:error];
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor*)descriptor
                                                                                   pipeline:(id<MTLRenderPipelineState>)pipeline
                                                                                      error:(NSError**)error {
    if (error) *error = nil;
    (void)descriptor;
    (void)error;
    return pipeline;
}

- (nullable id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor*)descriptor
                                               compilerTaskOptions:(nullable MTL4CompilerTaskOptions*)compilerTaskOptions
                                                             error:(NSError**)error {
    if (error) *error = nil;
    (void)descriptor;
    (void)compilerTaskOptions;
    if (error) *error = make_nvmtl_error(@"Binary function compilation requires IR input", 34);
    return nil;
}

- (id<MTL4CompilerTask>)newLibraryWithDescriptor:(MTL4LibraryDescriptor*)descriptor
                               completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    NSError* err = nil;
    id<MTLLibrary> lib = [self newLibraryWithDescriptor:descriptor error:&err];
    if (completionHandler) completionHandler(lib, err);
    return [[NVMTL4CompilerTask alloc] initWithCompiler:self status:MTL4CompilerTaskStatusFinished];
}

- (id<MTL4CompilerTask>)newDynamicLibrary:(id<MTLLibrary>)library
                        completionHandler:(MTLNewDynamicLibraryCompletionHandler)completionHandler {
    NSError* err = nil;
    id<MTLDynamicLibrary> dlib = [self newDynamicLibrary:library error:&err];
    if (completionHandler) completionHandler(dlib, err);
    return [[NVMTL4CompilerTask alloc] initWithCompiler:self status:MTL4CompilerTaskStatusFinished];
}

- (id<MTL4CompilerTask>)newDynamicLibraryWithURL:(NSURL*)url
                               completionHandler:(MTLNewDynamicLibraryCompletionHandler)completionHandler {
    NSError* err = nil;
    id<MTLDynamicLibrary> dlib = [self newDynamicLibraryWithURL:url error:&err];
    if (completionHandler) completionHandler(dlib, err);
    return [[NVMTL4CompilerTask alloc] initWithCompiler:self status:MTL4CompilerTaskStatusFinished];
}

- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)descriptor
                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions*)compilerTaskOptions
                                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descriptor
                                                              compilerTaskOptions:compilerTaskOptions
                                                                            error:&err];
    if (completionHandler) completionHandler(pso, err);
    return [[NVMTL4CompilerTask alloc] initWithCompiler:self status:MTL4CompilerTaskStatusFinished];
}

- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)descriptor
                                     dynamicLinkingDescriptor:(nullable MTL4PipelineStageDynamicLinkingDescriptor*)dynamicLinkingDescriptor
                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions*)compilerTaskOptions
                                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descriptor
                                                         dynamicLinkingDescriptor:dynamicLinkingDescriptor
                                                              compilerTaskOptions:compilerTaskOptions
                                                                            error:&err];
    if (completionHandler) completionHandler(pso, err);
    return [[NVMTL4CompilerTask alloc] initWithCompiler:self status:MTL4CompilerTaskStatusFinished];
}

- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)descriptor
                                         compilerTaskOptions:(nullable MTL4CompilerTaskOptions*)compilerTaskOptions
                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    NSError* err = nil;
    id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descriptor
                                                            compilerTaskOptions:compilerTaskOptions
                                                                          error:&err];
    if (completionHandler) completionHandler(pso, err);
    return [[NVMTL4CompilerTask alloc] initWithCompiler:self status:MTL4CompilerTaskStatusFinished];
}

- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)descriptor
                                    dynamicLinkingDescriptor:(nullable MTL4RenderPipelineDynamicLinkingDescriptor*)dynamicLinkingDescriptor
                                         compilerTaskOptions:(nullable MTL4CompilerTaskOptions*)compilerTaskOptions
                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    NSError* err = nil;
    id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descriptor
                                                       dynamicLinkingDescriptor:dynamicLinkingDescriptor
                                                            compilerTaskOptions:compilerTaskOptions
                                                                          error:&err];
    if (completionHandler) completionHandler(pso, err);
    return [[NVMTL4CompilerTask alloc] initWithCompiler:self status:MTL4CompilerTaskStatusFinished];
}

- (id<MTL4CompilerTask>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor*)descriptor
                                                                    pipeline:(id<MTLRenderPipelineState>)pipeline
                                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    NSError* err = nil;
    id<MTLRenderPipelineState> pso = [self newRenderPipelineStateBySpecializationWithDescriptor:descriptor
                                                                                       pipeline:pipeline
                                                                                          error:&err];
    if (completionHandler) completionHandler(pso, err);
    return [[NVMTL4CompilerTask alloc] initWithCompiler:self status:MTL4CompilerTaskStatusFinished];
}

- (id<MTL4CompilerTask>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor*)descriptor
                                    compilerTaskOptions:(nullable MTL4CompilerTaskOptions*)compilerTaskOptions
                                      completionHandler:(MTL4NewBinaryFunctionCompletionHandler)completionHandler {
    NSError* err = nil;
    id<MTL4BinaryFunction> bf = [self newBinaryFunctionWithDescriptor:descriptor
                                                   compilerTaskOptions:compilerTaskOptions
                                                                 error:&err];
    if (completionHandler) completionHandler(bf, err);
    return [[NVMTL4CompilerTask alloc] initWithCompiler:self status:MTL4CompilerTaskStatusFinished];
}

- (nullable id<MTL4MachineLearningPipelineState>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor*)descriptor
                                                                                         error:(NSError**)error {
    if (error) *error = nil;
    (void)descriptor;
    if (error) *error = make_nvmtl_error(@"ML pipeline unsupported", 35);
    return nil;
}

- (id<MTL4CompilerTask>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor*)descriptor
                                                    completionHandler:(MTL4NewMachineLearningPipelineStateCompletionHandler)completionHandler {
    NSError* err = make_nvmtl_error(@"ML pipeline unsupported", 35);
    if (completionHandler) completionHandler(nil, err);
    return [[NVMTL4CompilerTask alloc] initWithCompiler:self status:MTL4CompilerTaskStatusFinished];
}
@end

API_AVAILABLE(macos(26.0))
@interface NVMTL4ComputeEncoder : NSObject <MTL4ComputeCommandEncoder> {
@private
    __weak id<MTL4CommandBuffer> _cmdBuf;
    NSString* _label;
}
- (instancetype)initWithCommandBuffer:(id<MTL4CommandBuffer>)cb;
@end

@implementation NVMTL4ComputeEncoder
- (instancetype)initWithCommandBuffer:(id<MTL4CommandBuffer>)cb {
    self = [super init];
    if (self) _cmdBuf = cb;
    return self;
}
- (NSString*)label { return _label; }
- (void)setLabel:(NSString*)label { _label = [label copy]; }
- (nullable id<MTL4CommandBuffer>)commandBuffer { return _cmdBuf; }
- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages visibilityOptions:(MTL4VisibilityOptions)visibilityOptions { (void)afterQueueStages; (void)beforeStages; (void)visibilityOptions; }
- (void)barrierAfterStages:(MTLStages)afterStages beforeQueueStages:(MTLStages)beforeQueueStages visibilityOptions:(MTL4VisibilityOptions)visibilityOptions { (void)afterStages; (void)beforeQueueStages; (void)visibilityOptions; }
- (void)barrierAfterEncoderStages:(MTLStages)afterEncoderStages beforeEncoderStages:(MTLStages)beforeEncoderStages visibilityOptions:(MTL4VisibilityOptions)visibilityOptions { (void)afterEncoderStages; (void)beforeEncoderStages; (void)visibilityOptions; }
- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)afterEncoderStages { (void)fence; (void)afterEncoderStages; }
- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)beforeEncoderStages { (void)fence; (void)beforeEncoderStages; }
- (void)insertDebugSignpost:(NSString*)string { (void)string; }
- (void)pushDebugGroup:(NSString*)string { (void)string; }
- (void)popDebugGroup {}
- (void)endEncoding {}
- (MTLStages)stages { return MTLStageDispatch; }
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state { (void)state; }
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index { (void)length; (void)index; }
- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height { (void)width; (void)height; }
- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup { (void)threadsPerGrid; (void)threadsPerThreadgroup; }
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup { (void)threadgroupsPerGrid; (void)threadsPerThreadgroup; }
- (void)dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup { (void)indirectBuffer; (void)threadsPerThreadgroup; }
- (void)dispatchThreadsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer { (void)indirectBuffer; }
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)executionRange { (void)indirectCommandBuffer; (void)executionRange; }
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandbuffer indirectBuffer:(MTLGPUAddress)indirectRangeBuffer { (void)indirectCommandbuffer; (void)indirectRangeBuffer; }
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture toTexture:(id<MTLTexture>)destinationTexture { (void)sourceTexture; (void)destinationTexture; }
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel sliceCount:(NSUInteger)sliceCount levelCount:(NSUInteger)levelCount { (void)sourceTexture; (void)sourceSlice; (void)sourceLevel; (void)destinationTexture; (void)destinationSlice; (void)destinationLevel; (void)sliceCount; (void)levelCount; }
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin { (void)sourceTexture; (void)sourceSlice; (void)sourceLevel; (void)sourceOrigin; (void)sourceSize; (void)destinationTexture; (void)destinationSlice; (void)destinationLevel; (void)destinationOrigin; }
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toBuffer:(id<MTLBuffer>)destinationBuffer destinationOffset:(NSUInteger)destinationOffset destinationBytesPerRow:(NSUInteger)destinationBytesPerRow destinationBytesPerImage:(NSUInteger)destinationBytesPerImage { (void)sourceTexture; (void)sourceSlice; (void)sourceLevel; (void)sourceOrigin; (void)sourceSize; (void)destinationBuffer; (void)destinationOffset; (void)destinationBytesPerRow; (void)destinationBytesPerImage; }
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture sourceSlice:(NSUInteger)sourceSlice sourceLevel:(NSUInteger)sourceLevel sourceOrigin:(MTLOrigin)sourceOrigin sourceSize:(MTLSize)sourceSize toBuffer:(id<MTLBuffer>)destinationBuffer destinationOffset:(NSUInteger)destinationOffset destinationBytesPerRow:(NSUInteger)destinationBytesPerRow destinationBytesPerImage:(NSUInteger)destinationBytesPerImage options:(MTLBlitOption)options { (void)sourceTexture; (void)sourceSlice; (void)sourceLevel; (void)sourceOrigin; (void)sourceSize; (void)destinationBuffer; (void)destinationOffset; (void)destinationBytesPerRow; (void)destinationBytesPerImage; (void)options; }
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer sourceOffset:(NSUInteger)sourceOffset sourceBytesPerRow:(NSUInteger)sourceBytesPerRow sourceBytesPerImage:(NSUInteger)sourceBytesPerImage sourceSize:(MTLSize)sourceSize toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin { (void)sourceBuffer; (void)sourceOffset; (void)sourceBytesPerRow; (void)sourceBytesPerImage; (void)sourceSize; (void)destinationTexture; (void)destinationSlice; (void)destinationLevel; (void)destinationOrigin; }
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer sourceOffset:(NSUInteger)sourceOffset sourceBytesPerRow:(NSUInteger)sourceBytesPerRow sourceBytesPerImage:(NSUInteger)sourceBytesPerImage sourceSize:(MTLSize)sourceSize toTexture:(id<MTLTexture>)destinationTexture destinationSlice:(NSUInteger)destinationSlice destinationLevel:(NSUInteger)destinationLevel destinationOrigin:(MTLOrigin)destinationOrigin options:(MTLBlitOption)options { (void)sourceBuffer; (void)sourceOffset; (void)sourceBytesPerRow; (void)sourceBytesPerImage; (void)sourceSize; (void)destinationTexture; (void)destinationSlice; (void)destinationLevel; (void)destinationOrigin; (void)options; }
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer sourceOffset:(NSUInteger)sourceOffset toBuffer:(id<MTLBuffer>)destinationBuffer destinationOffset:(NSUInteger)destinationOffset size:(NSUInteger)size { (void)sourceBuffer; (void)sourceOffset; (void)destinationBuffer; (void)destinationOffset; (void)size; }
- (void)copyFromTensor:(id<MTLTensor>)sourceTensor sourceOrigin:(MTLTensorExtents*)sourceOrigin sourceDimensions:(MTLTensorExtents*)sourceDimensions toTensor:(id<MTLTensor>)destinationTensor destinationOrigin:(MTLTensorExtents*)destinationOrigin destinationDimensions:(MTLTensorExtents*)destinationDimensions { (void)sourceTensor; (void)sourceOrigin; (void)sourceDimensions; (void)destinationTensor; (void)destinationOrigin; (void)destinationDimensions; }
- (void)generateMipmapsForTexture:(id<MTLTexture>)texture { (void)texture; }
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value { (void)buffer; (void)range; (void)value; }
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture { (void)texture; }
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level { (void)texture; (void)slice; (void)level; }
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture { (void)texture; }
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level { (void)texture; (void)slice; (void)level; }
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range { (void)buffer; (void)range; }
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source sourceRange:(NSRange)sourceRange destination:(id<MTLIndirectCommandBuffer>)destination destinationIndex:(NSUInteger)destinationIndex { (void)source; (void)sourceRange; (void)destination; (void)destinationIndex; }
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)range { (void)indirectCommandBuffer; (void)range; }
- (void)setArgumentTable:(nullable id<MTL4ArgumentTable>)argumentTable { (void)argumentTable; }
- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure descriptor:(MTLAccelerationStructureDescriptor*)descriptor scratchBuffer:(MTL4BufferRange)scratchBuffer { (void)accelerationStructure; (void)descriptor; (void)scratchBuffer; }
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure descriptor:(MTLAccelerationStructureDescriptor*)descriptor destination:(nullable id<MTLAccelerationStructure>)destinationAccelerationStructure scratchBuffer:(MTL4BufferRange)scratchBuffer { (void)sourceAccelerationStructure; (void)descriptor; (void)destinationAccelerationStructure; (void)scratchBuffer; }
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure descriptor:(MTLAccelerationStructureDescriptor*)descriptor destination:(nullable id<MTLAccelerationStructure>)destinationAccelerationStructure scratchBuffer:(MTL4BufferRange)scratchBuffer options:(MTLAccelerationStructureRefitOptions)options { (void)sourceAccelerationStructure; (void)descriptor; (void)destinationAccelerationStructure; (void)scratchBuffer; (void)options; }
- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure { (void)sourceAccelerationStructure; (void)destinationAccelerationStructure; }
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure toBuffer:(MTL4BufferRange)buffer { (void)accelerationStructure; (void)buffer; }
- (void)copyAndCompactAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure { (void)sourceAccelerationStructure; (void)destinationAccelerationStructure; }
- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity intoHeap:(id<MTL4CounterHeap>)counterHeap atIndex:(NSUInteger)index { (void)granularity; (void)counterHeap; (void)index; }
@end

API_AVAILABLE(macos(26.0))
@interface NVMTL4RenderEncoder : NSObject <MTL4RenderCommandEncoder> {
@private
    __weak id<MTL4CommandBuffer> _cmdBuf;
    NSString* _label;
}
- (instancetype)initWithCommandBuffer:(id<MTL4CommandBuffer>)cb;
@end

@implementation NVMTL4RenderEncoder
- (instancetype)initWithCommandBuffer:(id<MTL4CommandBuffer>)cb {
    self = [super init];
    if (self) _cmdBuf = cb;
    return self;
}
- (NSString*)label { return _label; }
- (void)setLabel:(NSString*)label { _label = [label copy]; }
- (nullable id<MTL4CommandBuffer>)commandBuffer { return _cmdBuf; }
- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages visibilityOptions:(MTL4VisibilityOptions)visibilityOptions { (void)afterQueueStages; (void)beforeStages; (void)visibilityOptions; }
- (void)barrierAfterStages:(MTLStages)afterStages beforeQueueStages:(MTLStages)beforeQueueStages visibilityOptions:(MTL4VisibilityOptions)visibilityOptions { (void)afterStages; (void)beforeQueueStages; (void)visibilityOptions; }
- (void)barrierAfterEncoderStages:(MTLStages)afterEncoderStages beforeEncoderStages:(MTLStages)beforeEncoderStages visibilityOptions:(MTL4VisibilityOptions)visibilityOptions { (void)afterEncoderStages; (void)beforeEncoderStages; (void)visibilityOptions; }
- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)afterEncoderStages { (void)fence; (void)afterEncoderStages; }
- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)beforeEncoderStages { (void)fence; (void)beforeEncoderStages; }
- (void)insertDebugSignpost:(NSString*)string { (void)string; }
- (void)pushDebugGroup:(NSString*)string { (void)string; }
- (void)popDebugGroup {}
- (void)endEncoding {}
- (NSUInteger)tileWidth { return 32; }
- (NSUInteger)tileHeight { return 32; }
- (void)setColorAttachmentMap:(nullable MTLLogicalToPhysicalColorAttachmentMap*)mapping { (void)mapping; }
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState { (void)pipelineState; }
- (void)setViewport:(MTLViewport)viewport { (void)viewport; }
- (void)setViewports:(const MTLViewport[])viewports count:(NSUInteger)count { (void)viewports; (void)count; }
- (void)setVertexAmplificationCount:(NSUInteger)count viewMappings:(nullable const MTLVertexAmplificationViewMapping[])viewMappings { (void)count; (void)viewMappings; }
- (void)setCullMode:(MTLCullMode)cullMode { (void)cullMode; }
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode { (void)depthClipMode; }
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp { (void)depthBias; (void)slopeScale; (void)clamp; }
- (void)setDepthTestMinBound:(float)minBound maxBound:(float)maxBound { (void)minBound; (void)maxBound; }
- (void)setScissorRect:(MTLScissorRect)rect { (void)rect; }
- (void)setScissorRects:(const MTLScissorRect[])scissorRects count:(NSUInteger)count { (void)scissorRects; (void)count; }
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode { (void)fillMode; }
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha { (void)red; (void)green; (void)blue; (void)alpha; }
- (void)setDepthStencilState:(nullable id<MTLDepthStencilState>)depthStencilState { (void)depthStencilState; }
- (void)setStencilReferenceValue:(uint32_t)referenceValue { (void)referenceValue; }
- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue backReferenceValue:(uint32_t)backReferenceValue { (void)frontReferenceValue; (void)backReferenceValue; }
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset { (void)mode; (void)offset; }
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex { (void)storeAction; (void)colorAttachmentIndex; }
- (void)setDepthStoreAction:(MTLStoreAction)storeAction { (void)storeAction; }
- (void)setStencilStoreAction:(MTLStoreAction)storeAction { (void)storeAction; }
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount { (void)primitiveType; (void)vertexStart; (void)vertexCount; }
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount { (void)primitiveType; (void)vertexStart; (void)vertexCount; (void)instanceCount; }
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount instanceCount:(NSUInteger)instanceCount baseInstance:(NSUInteger)baseInstance { (void)primitiveType; (void)vertexStart; (void)vertexCount; (void)instanceCount; (void)baseInstance; }
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(MTLGPUAddress)indexBuffer indexBufferLength:(NSUInteger)indexBufferLength { (void)primitiveType; (void)indexCount; (void)indexType; (void)indexBuffer; (void)indexBufferLength; }
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(MTLGPUAddress)indexBuffer indexBufferLength:(NSUInteger)indexBufferLength instanceCount:(NSUInteger)instanceCount { (void)primitiveType; (void)indexCount; (void)indexType; (void)indexBuffer; (void)indexBufferLength; (void)instanceCount; }
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType indexBuffer:(MTLGPUAddress)indexBuffer indexBufferLength:(NSUInteger)indexBufferLength instanceCount:(NSUInteger)instanceCount baseVertex:(NSInteger)baseVertex baseInstance:(NSUInteger)baseInstance { (void)primitiveType; (void)indexCount; (void)indexType; (void)indexBuffer; (void)indexBufferLength; (void)instanceCount; (void)baseVertex; (void)baseInstance; }
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType indirectBuffer:(MTLGPUAddress)indirectBuffer { (void)primitiveType; (void)indirectBuffer; }
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexType:(MTLIndexType)indexType indexBuffer:(MTLGPUAddress)indexBuffer indexBufferLength:(NSUInteger)indexBufferLength indirectBuffer:(MTLGPUAddress)indirectBuffer { (void)primitiveType; (void)indexType; (void)indexBuffer; (void)indexBufferLength; (void)indirectBuffer; }
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer withRange:(NSRange)executionRange { (void)indirectCommandBuffer; (void)executionRange; }
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer indirectBuffer:(MTLGPUAddress)indirectRangeBuffer { (void)indirectCommandBuffer; (void)indirectRangeBuffer; }
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index { (void)length; (void)index; }
- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup { (void)threadgroupsPerGrid; (void)threadsPerObjectThreadgroup; (void)threadsPerMeshThreadgroup; }
- (void)drawMeshThreads:(MTLSize)threadsPerGrid threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup { (void)threadsPerGrid; (void)threadsPerObjectThreadgroup; (void)threadsPerMeshThreadgroup; }
- (void)drawMeshThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup { (void)indirectBuffer; (void)threadsPerObjectThreadgroup; (void)threadsPerMeshThreadgroup; }
- (void)dispatchThreadsPerTile:(MTLSize)threadsPerTile { (void)threadsPerTile; }
- (void)setThreadgroupMemoryLength:(NSUInteger)length offset:(NSUInteger)offset atIndex:(NSUInteger)index { (void)length; (void)offset; (void)index; }
- (void)setArgumentTable:(nullable id<MTL4ArgumentTable>)argumentTable atStages:(MTLStages)stages { (void)argumentTable; (void)stages; }
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding { (void)frontFacingWinding; }
- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity afterStage:(MTLRenderStages)stage intoHeap:(id<MTL4CounterHeap>)counterHeap atIndex:(NSUInteger)index { (void)granularity; (void)stage; (void)counterHeap; (void)index; }
@end

API_AVAILABLE(macos(26.0))
@interface NVMTL4CommandBuffer : NSObject <MTL4CommandBuffer> {
@private
    __weak NVMTLDevice* _device;
    NSString* _label;
    id<MTL4CommandAllocator> _allocator;
}
- (instancetype)initWithDevice:(NVMTLDevice*)dev;
@end

@implementation NVMTL4CommandBuffer
- (instancetype)initWithDevice:(NVMTLDevice*)dev {
    self = [super init];
    if (self) _device = dev;
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (nullable NSString*)label { return _label; }
- (void)setLabel:(nullable NSString*)label { _label = [label copy]; }
- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)allocator {
    _allocator = allocator;
}
- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)allocator
                                options:(MTL4CommandBufferOptions*)options {
    (void)options;
    _allocator = allocator;
}
- (void)endCommandBuffer {}
- (nullable id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor*)descriptor {
    (void)descriptor;
    return [[NVMTL4RenderEncoder alloc] initWithCommandBuffer:self];
}
- (nullable id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor*)descriptor
                                                                    options:(MTL4RenderEncoderOptions)options {
    (void)descriptor;
    (void)options;
    return [[NVMTL4RenderEncoder alloc] initWithCommandBuffer:self];
}
- (nullable id<MTL4ComputeCommandEncoder>)computeCommandEncoder {
    return [[NVMTL4ComputeEncoder alloc] initWithCommandBuffer:self];
}
- (nullable id<MTL4MachineLearningCommandEncoder>)machineLearningCommandEncoder {
    return nil;
}
- (void)useResidencySet:(id<MTLResidencySet>)residencySet { (void)residencySet; }
- (void)useResidencySets:(const id<MTLResidencySet>[])residencySets count:(NSUInteger)count { (void)residencySets; (void)count; }
- (void)pushDebugGroup:(NSString*)string { (void)string; }
- (void)popDebugGroup {}
- (void)writeTimestampIntoHeap:(id<MTL4CounterHeap>)counterHeap atIndex:(NSUInteger)index { (void)counterHeap; (void)index; }
- (void)resolveCounterHeap:(id<MTL4CounterHeap>)counterHeap withRange:(NSRange)range intoBuffer:(MTL4BufferRange)bufferRange waitFence:(nullable id<MTLFence>)fenceToWait updateFence:(nullable id<MTLFence>)fenceToUpdate { (void)counterHeap; (void)range; (void)bufferRange; (void)fenceToWait; (void)fenceToUpdate; }
@end

API_AVAILABLE(macos(26.0))
@interface NVMTL4Queue : NSObject <MTL4CommandQueue> {
@private
    __weak NVMTLDevice* _device;
    NSString* _label;
}
- (instancetype)initWithDevice:(NVMTLDevice*)dev label:(nullable NSString*)label;
@end

@implementation NVMTL4Queue
- (instancetype)initWithDevice:(NVMTLDevice*)dev label:(nullable NSString*)label {
    self = [super init];
    if (self) {
        _device = dev;
        _label = [label copy];
    }
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (nullable NSString*)label { return _label; }
- (void)commit:(const id<MTL4CommandBuffer>[])commandBuffers count:(NSUInteger)count {
    (void)commandBuffers;
    (void)count;
}
- (void)commit:(const id<MTL4CommandBuffer>[])commandBuffers
         count:(NSUInteger)count
       options:(MTL4CommitOptions*)options {
    (void)commandBuffers;
    (void)count;
    (void)options;
}
- (void)signalEvent:(id<MTLEvent>)event value:(uint64_t)value { (void)event; (void)value; }
- (void)waitForEvent:(id<MTLEvent>)event value:(uint64_t)value { (void)event; (void)value; }
- (void)signalDrawable:(id<MTLDrawable>)drawable { (void)drawable; }
- (void)waitForDrawable:(id<MTLDrawable>)drawable { (void)drawable; }
- (void)addResidencySet:(id<MTLResidencySet>)residencySet { (void)residencySet; }
- (void)addResidencySets:(const id<MTLResidencySet>[])residencySets count:(NSUInteger)count { (void)residencySets; (void)count; }
- (void)removeResidencySet:(id<MTLResidencySet>)residencySet { (void)residencySet; }
- (void)removeResidencySets:(const id<MTLResidencySet>[])residencySets count:(NSUInteger)count { (void)residencySets; (void)count; }
- (void)updateTextureMappings:(id<MTLTexture>)texture heap:(nullable id<MTLHeap>)heap operations:(const MTL4UpdateSparseTextureMappingOperation[])operations count:(NSUInteger)count { (void)texture; (void)heap; (void)operations; (void)count; }
- (void)copyTextureMappingsFromTexture:(id<MTLTexture>)sourceTexture toTexture:(id<MTLTexture>)destinationTexture operations:(const MTL4CopySparseTextureMappingOperation[])operations count:(NSUInteger)count { (void)sourceTexture; (void)destinationTexture; (void)operations; (void)count; }
- (void)updateBufferMappings:(id<MTLBuffer>)buffer heap:(nullable id<MTLHeap>)heap operations:(const MTL4UpdateSparseBufferMappingOperation[])operations count:(NSUInteger)count { (void)buffer; (void)heap; (void)operations; (void)count; }
- (void)copyBufferMappingsFromBuffer:(id<MTLBuffer>)sourceBuffer toBuffer:(id<MTLBuffer>)destinationBuffer operations:(const MTL4CopySparseBufferMappingOperation[])operations count:(NSUInteger)count { (void)sourceBuffer; (void)destinationBuffer; (void)operations; (void)count; }
@end

// ============================================================================
// MetalFX / NVIDIA NGX DLSS Classes
// ============================================================================

@interface NVMTLDLSSScaler : NSObject <MTLFXTemporalScaler> {
@private
    MTLPixelFormat _colorFmt, _depthFmt, _motionFmt, _reactiveFmt, _outputFmt;
    NSUInteger _inW, _inH, _outW, _outH, _contentW, _contentH;
    id<MTLTexture> _colorTex, _depthTex, _motionTex, _outputTex, _exposureTex, _reactiveTex;
    id<MTLFence> _fence;
    float _preExposure, _jitterX, _jitterY, _mvScaleX, _mvScaleY;
    float _minScale, _maxScale;
    BOOL _reset, _depthReversed;
}
- (instancetype)initWithDescriptor:(MTLFXTemporalScalerDescriptor*)descriptor;
@end

@implementation NVMTLDLSSScaler
- (instancetype)initWithDescriptor:(MTLFXTemporalScalerDescriptor*)descriptor {
    self = [super init];
    if (self && descriptor) {
        _colorFmt = descriptor.colorTextureFormat;
        _depthFmt = descriptor.depthTextureFormat;
        _motionFmt = descriptor.motionTextureFormat;
        _reactiveFmt = MTLPixelFormatR8Unorm;
        _outputFmt = descriptor.outputTextureFormat;
        _inW = descriptor.inputWidth;
        _inH = descriptor.inputHeight;
        _outW = descriptor.outputWidth;
        _outH = descriptor.outputHeight;
        _contentW = _inW;
        _contentH = _inH;
        _preExposure = 1.0f;
        _mvScaleX = 1.0f;
        _mvScaleY = 1.0f;
        _minScale = 0.33f;
        _maxScale = 1.0f;
        _depthReversed = YES;
    }
    return self;
}
- (MTLTextureUsage)colorTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)depthTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)motionTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)reactiveTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)outputTextureUsage { return MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget; }
- (NSUInteger)inputContentWidth { return _contentW; }
- (void)setInputContentWidth:(NSUInteger)v { _contentW = v; }
- (NSUInteger)inputContentHeight { return _contentH; }
- (void)setInputContentHeight:(NSUInteger)v { _contentH = v; }
- (id<MTLTexture>)colorTexture { return _colorTex; }
- (void)setColorTexture:(id<MTLTexture>)t { _colorTex = t; }
- (id<MTLTexture>)depthTexture { return _depthTex; }
- (void)setDepthTexture:(id<MTLTexture>)t { _depthTex = t; }
- (id<MTLTexture>)motionTexture { return _motionTex; }
- (void)setMotionTexture:(id<MTLTexture>)t { _motionTex = t; }
- (id<MTLTexture>)outputTexture { return _outputTex; }
- (void)setOutputTexture:(id<MTLTexture>)t { _outputTex = t; }
- (id<MTLTexture>)exposureTexture { return _exposureTex; }
- (void)setExposureTexture:(id<MTLTexture>)t { _exposureTex = t; }
- (id<MTLTexture>)reactiveMaskTexture { return _reactiveTex; }
- (void)setReactiveMaskTexture:(id<MTLTexture>)t { _reactiveTex = t; }
- (float)preExposure { return _preExposure; }
- (void)setPreExposure:(float)v { _preExposure = v; }
- (float)jitterOffsetX { return _jitterX; }
- (void)setJitterOffsetX:(float)v { _jitterX = v; }
- (float)jitterOffsetY { return _jitterY; }
- (void)setJitterOffsetY:(float)v { _jitterY = v; }
- (float)motionVectorScaleX { return _mvScaleX; }
- (void)setMotionVectorScaleX:(float)v { _mvScaleX = v; }
- (float)motionVectorScaleY { return _mvScaleY; }
- (void)setMotionVectorScaleY:(float)v { _mvScaleY = v; }
- (BOOL)reset { return _reset; }
- (void)setReset:(BOOL)v { _reset = v; }
- (BOOL)isDepthReversed { return _depthReversed; }
- (void)setDepthReversed:(BOOL)v { _depthReversed = v; }
- (MTLPixelFormat)colorTextureFormat { return _colorFmt; }
- (MTLPixelFormat)depthTextureFormat { return _depthFmt; }
- (MTLPixelFormat)motionTextureFormat { return _motionFmt; }
- (MTLPixelFormat)reactiveMaskTextureFormat { return _reactiveFmt; }
- (MTLPixelFormat)outputTextureFormat { return _outputFmt; }
- (NSUInteger)inputWidth { return _inW; }
- (NSUInteger)inputHeight { return _inH; }
- (NSUInteger)outputWidth { return _outW; }
- (NSUInteger)outputHeight { return _outH; }
- (float)inputContentMinScale { return _minScale; }
- (float)inputContentMaxScale { return _maxScale; }
- (id<MTLFence>)fence { return _fence; }
- (void)setFence:(id<MTLFence>)f { _fence = f; }
- (void)encodeToCommandBuffer:(id<MTLCommandBuffer>)commandBuffer {
    if (!commandBuffer || !_colorTex || !_outputTex) return;
    if (![commandBuffer respondsToSelector:@selector(blitCommandEncoder)]) return;
    id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
    if (blit) {
        if (_colorTex.width == _outputTex.width && _colorTex.height == _outputTex.height &&
            _colorTex.pixelFormat == _outputTex.pixelFormat) {
            [blit copyFromTexture:_colorTex toTexture:_outputTex];
        }
        [blit endEncoding];
    }
}
@end

API_AVAILABLE(macos(26.0))
@interface NVMTLDLSSDenoisedScaler : NSObject <MTLFXTemporalDenoisedScaler> {
@private
    MTLPixelFormat _colorFmt, _depthFmt, _motionFmt, _diffFmt, _specFmt, _normFmt, _roughFmt;
    MTLPixelFormat _hitDistFmt, _denoiseFmt, _transFmt, _reactiveFmt, _outputFmt;
    NSUInteger _inW, _inH, _outW, _outH, _contentW, _contentH;
    id<MTLTexture> _colorTex, _depthTex, _motionTex, _diffTex, _specTex, _normTex, _roughTex;
    id<MTLTexture> _hitDistTex, _denoiseTex, _transTex, _outputTex, _exposureTex, _reactiveTex;
    id<MTLFence> _fence;
    float _preExposure, _jitterX, _jitterY, _mvScaleX, _mvScaleY;
    float _minScale, _maxScale;
    BOOL _shouldResetHistory, _depthReversed;
    simd_float4x4 _worldToView, _viewToClip;
}
- (instancetype)initWithDescriptor:(MTLFXTemporalDenoisedScalerDescriptor*)descriptor;
@end

@implementation NVMTLDLSSDenoisedScaler
- (instancetype)initWithDescriptor:(MTLFXTemporalDenoisedScalerDescriptor*)descriptor {
    self = [super init];
    if (self && descriptor) {
        _colorFmt = descriptor.colorTextureFormat;
        _depthFmt = descriptor.depthTextureFormat;
        _motionFmt = descriptor.motionTextureFormat;
        _diffFmt = descriptor.diffuseAlbedoTextureFormat;
        _specFmt = descriptor.specularAlbedoTextureFormat;
        _normFmt = descriptor.normalTextureFormat;
        _roughFmt = descriptor.roughnessTextureFormat;
        _hitDistFmt = descriptor.specularHitDistanceTextureFormat;
        _denoiseFmt = descriptor.denoiseStrengthMaskTextureFormat;
        _transFmt = descriptor.transparencyOverlayTextureFormat;
        _reactiveFmt = MTLPixelFormatR8Unorm;
        _outputFmt = descriptor.outputTextureFormat;
        _inW = descriptor.inputWidth;
        _inH = descriptor.inputHeight;
        _outW = descriptor.outputWidth;
        _outH = descriptor.outputHeight;
        _contentW = _inW;
        _contentH = _inH;
        _preExposure = 1.0f;
        _mvScaleX = 1.0f;
        _mvScaleY = 1.0f;
        _minScale = 0.33f;
        _maxScale = 1.0f;
        _depthReversed = YES;
        _worldToView = matrix_identity_float4x4;
        _viewToClip = matrix_identity_float4x4;
    }
    return self;
}
- (MTLTextureUsage)colorTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)depthTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)motionTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)reactiveTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)diffuseAlbedoTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)specularAlbedoTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)normalTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)roughnessTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)specularHitDistanceTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)denoiseStrengthMaskTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)transparencyOverlayTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)outputTextureUsage { return MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget; }
- (NSUInteger)inputContentWidth { return _contentW; }
- (void)setInputContentWidth:(NSUInteger)v { _contentW = v; }
- (NSUInteger)inputContentHeight { return _contentH; }
- (void)setInputContentHeight:(NSUInteger)v { _contentH = v; }
- (id<MTLTexture>)colorTexture { return _colorTex; }
- (void)setColorTexture:(id<MTLTexture>)t { _colorTex = t; }
- (id<MTLTexture>)depthTexture { return _depthTex; }
- (void)setDepthTexture:(id<MTLTexture>)t { _depthTex = t; }
- (id<MTLTexture>)motionTexture { return _motionTex; }
- (void)setMotionTexture:(id<MTLTexture>)t { _motionTex = t; }
- (id<MTLTexture>)diffuseAlbedoTexture { return _diffTex; }
- (void)setDiffuseAlbedoTexture:(id<MTLTexture>)t { _diffTex = t; }
- (id<MTLTexture>)specularAlbedoTexture { return _specTex; }
- (void)setSpecularAlbedoTexture:(id<MTLTexture>)t { _specTex = t; }
- (id<MTLTexture>)normalTexture { return _normTex; }
- (void)setNormalTexture:(id<MTLTexture>)t { _normTex = t; }
- (id<MTLTexture>)roughnessTexture { return _roughTex; }
- (void)setRoughnessTexture:(id<MTLTexture>)t { _roughTex = t; }
- (id<MTLTexture>)specularHitDistanceTexture { return _hitDistTex; }
- (void)setSpecularHitDistanceTexture:(id<MTLTexture>)t { _hitDistTex = t; }
- (id<MTLTexture>)denoiseStrengthMaskTexture { return _denoiseTex; }
- (void)setDenoiseStrengthMaskTexture:(id<MTLTexture>)t { _denoiseTex = t; }
- (id<MTLTexture>)transparencyOverlayTexture { return _transTex; }
- (void)setTransparencyOverlayTexture:(id<MTLTexture>)t { _transTex = t; }
- (id<MTLTexture>)outputTexture { return _outputTex; }
- (void)setOutputTexture:(id<MTLTexture>)t { _outputTex = t; }
- (id<MTLTexture>)exposureTexture { return _exposureTex; }
- (void)setExposureTexture:(id<MTLTexture>)t { _exposureTex = t; }
- (float)preExposure { return _preExposure; }
- (void)setPreExposure:(float)v { _preExposure = v; }
- (id<MTLTexture>)reactiveMaskTexture { return _reactiveTex; }
- (void)setReactiveMaskTexture:(id<MTLTexture>)t { _reactiveTex = t; }
- (float)jitterOffsetX { return _jitterX; }
- (void)setJitterOffsetX:(float)v { _jitterX = v; }
- (float)jitterOffsetY { return _jitterY; }
- (void)setJitterOffsetY:(float)v { _jitterY = v; }
- (float)motionVectorScaleX { return _mvScaleX; }
- (void)setMotionVectorScaleX:(float)v { _mvScaleX = v; }
- (float)motionVectorScaleY { return _mvScaleY; }
- (void)setMotionVectorScaleY:(float)v { _mvScaleY = v; }
- (BOOL)shouldResetHistory { return _shouldResetHistory; }
- (void)setShouldResetHistory:(BOOL)v { _shouldResetHistory = v; }
- (BOOL)isDepthReversed { return _depthReversed; }
- (void)setDepthReversed:(BOOL)v { _depthReversed = v; }
- (MTLPixelFormat)colorTextureFormat { return _colorFmt; }
- (MTLPixelFormat)depthTextureFormat { return _depthFmt; }
- (MTLPixelFormat)motionTextureFormat { return _motionFmt; }
- (MTLPixelFormat)diffuseAlbedoTextureFormat { return _diffFmt; }
- (MTLPixelFormat)specularAlbedoTextureFormat { return _specFmt; }
- (MTLPixelFormat)normalTextureFormat { return _normFmt; }
- (MTLPixelFormat)roughnessTextureFormat { return _roughFmt; }
- (MTLPixelFormat)specularHitDistanceTextureFormat { return _hitDistFmt; }
- (MTLPixelFormat)denoiseStrengthMaskTextureFormat { return _denoiseFmt; }
- (MTLPixelFormat)transparencyOverlayTextureFormat { return _transFmt; }
- (MTLPixelFormat)reactiveMaskTextureFormat { return _reactiveFmt; }
- (MTLPixelFormat)outputTextureFormat { return _outputFmt; }
- (NSUInteger)inputWidth { return _inW; }
- (NSUInteger)inputHeight { return _inH; }
- (NSUInteger)outputWidth { return _outW; }
- (NSUInteger)outputHeight { return _outH; }
- (float)inputContentMinScale { return _minScale; }
- (float)inputContentMaxScale { return _maxScale; }
- (simd_float4x4)worldToViewMatrix { return _worldToView; }
- (void)setWorldToViewMatrix:(simd_float4x4)m { _worldToView = m; }
- (simd_float4x4)viewToClipMatrix { return _viewToClip; }
- (void)setViewToClipMatrix:(simd_float4x4)m { _viewToClip = m; }
- (id<MTLFence>)fence { return _fence; }
- (void)setFence:(id<MTLFence>)f { _fence = f; }
- (void)encodeToCommandBuffer:(id<MTLCommandBuffer>)commandBuffer {
    if (!commandBuffer || !_colorTex || !_outputTex) return;
    id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
    if (blit) {
        if (_colorTex.width == _outputTex.width && _colorTex.height == _outputTex.height &&
            _colorTex.pixelFormat == _outputTex.pixelFormat) {
            [blit copyFromTexture:_colorTex toTexture:_outputTex];
        }
        [blit endEncoding];
    }
}
@end

API_AVAILABLE(macos(26.0))
@interface NVMTLDLSSFrameInterpolator : NSObject <MTLFXFrameInterpolator> {
@private
    MTLPixelFormat _colorFmt, _depthFmt, _motionFmt, _outputFmt, _uiFmt;
    NSUInteger _inW, _inH, _outW, _outH;
    id<MTLTexture> _colorTex, _prevColorTex, _depthTex, _motionTex, _uiTex, _outputTex;
    id<MTLFence> _fence;
    float _mvScaleX, _mvScaleY, _deltaTime, _nearPlane, _farPlane, _fov, _aspectRatio;
    float _jitterX, _jitterY;
    BOOL _uiComposited, _shouldResetHistory, _depthReversed;
}
- (instancetype)initWithDescriptor:(MTLFXFrameInterpolatorDescriptor*)descriptor;
@end

@implementation NVMTLDLSSFrameInterpolator
- (instancetype)initWithDescriptor:(MTLFXFrameInterpolatorDescriptor*)descriptor {
    self = [super init];
    if (self && descriptor) {
        _colorFmt = descriptor.colorTextureFormat;
        _depthFmt = descriptor.depthTextureFormat;
        _motionFmt = descriptor.motionTextureFormat;
        _outputFmt = descriptor.outputTextureFormat;
        _uiFmt = descriptor.uiTextureFormat;
        _inW = descriptor.inputWidth;
        _inH = descriptor.inputHeight;
        _outW = descriptor.outputWidth;
        _outH = descriptor.outputHeight;
        _mvScaleX = 1.0f;
        _mvScaleY = 1.0f;
        _depthReversed = YES;
    }
    return self;
}
- (MTLTextureUsage)colorTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)outputTextureUsage { return MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget; }
- (MTLTextureUsage)depthTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)motionTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLTextureUsage)uiTextureUsage { return MTLTextureUsageShaderRead; }
- (MTLPixelFormat)colorTextureFormat { return _colorFmt; }
- (MTLPixelFormat)depthTextureFormat { return _depthFmt; }
- (MTLPixelFormat)motionTextureFormat { return _motionFmt; }
- (MTLPixelFormat)outputTextureFormat { return _outputFmt; }
- (NSUInteger)inputWidth { return _inW; }
- (NSUInteger)inputHeight { return _inH; }
- (NSUInteger)outputWidth { return _outW; }
- (NSUInteger)outputHeight { return _outH; }
- (MTLPixelFormat)uiTextureFormat { return _uiFmt; }
- (id<MTLTexture>)colorTexture { return _colorTex; }
- (void)setColorTexture:(id<MTLTexture>)t { _colorTex = t; }
- (id<MTLTexture>)prevColorTexture { return _prevColorTex; }
- (void)setPrevColorTexture:(id<MTLTexture>)t { _prevColorTex = t; }
- (id<MTLTexture>)depthTexture { return _depthTex; }
- (void)setDepthTexture:(id<MTLTexture>)t { _depthTex = t; }
- (id<MTLTexture>)motionTexture { return _motionTex; }
- (void)setMotionTexture:(id<MTLTexture>)t { _motionTex = t; }
- (float)motionVectorScaleX { return _mvScaleX; }
- (void)setMotionVectorScaleX:(float)v { _mvScaleX = v; }
- (float)motionVectorScaleY { return _mvScaleY; }
- (void)setMotionVectorScaleY:(float)v { _mvScaleY = v; }
- (float)deltaTime { return _deltaTime; }
- (void)setDeltaTime:(float)v { _deltaTime = v; }
- (float)nearPlane { return _nearPlane; }
- (void)setNearPlane:(float)v { _nearPlane = v; }
- (float)farPlane { return _farPlane; }
- (void)setFarPlane:(float)v { _farPlane = v; }
- (float)fieldOfView { return _fov; }
- (void)setFieldOfView:(float)v { _fov = v; }
- (float)aspectRatio { return _aspectRatio; }
- (void)setAspectRatio:(float)v { _aspectRatio = v; }
- (id<MTLTexture>)uiTexture { return _uiTex; }
- (void)setUITexture:(id<MTLTexture>)t { _uiTex = t; }
- (float)jitterOffsetX { return _jitterX; }
- (void)setJitterOffsetX:(float)v { _jitterX = v; }
- (float)jitterOffsetY { return _jitterY; }
- (void)setJitterOffsetY:(float)v { _jitterY = v; }
- (BOOL)isUITextureComposited { return _uiComposited; }
- (void)setIsUITextureComposited:(BOOL)v { _uiComposited = v; }
- (BOOL)shouldResetHistory { return _shouldResetHistory; }
- (void)setShouldResetHistory:(BOOL)v { _shouldResetHistory = v; }
- (id<MTLTexture>)outputTexture { return _outputTex; }
- (void)setOutputTexture:(id<MTLTexture>)t { _outputTex = t; }
- (id<MTLFence>)fence { return _fence; }
- (void)setFence:(id<MTLFence>)f { _fence = f; }
- (BOOL)isDepthReversed { return _depthReversed; }
- (void)setDepthReversed:(BOOL)v { _depthReversed = v; }
- (void)encodeToCommandBuffer:(id<MTLCommandBuffer>)commandBuffer {
    if (!commandBuffer || !_colorTex || !_outputTex) return;
    id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
    if (blit) {
        if (_colorTex.width == _outputTex.width && _colorTex.height == _outputTex.height &&
            _colorTex.pixelFormat == _outputTex.pixelFormat) {
            [blit copyFromTexture:_colorTex toTexture:_outputTex];
        }
        [blit endEncoding];
    }
}
@end

// ============================================================================
// NVMTLDevice : MTLIOAccelDevice <MTLDevice>
// ============================================================================

@implementation NVMTLDevice {
@private
    zenada::ZaDeviceState* _za_dev;
    os_unfair_lock _lock;
    BOOL _metalAssertionsEnabled;
    BOOL _maximizeConcurrentCompilation;
    NSArray<id<MTLCounterSet>>* _counterSets;
    MTLArchitecture* _architecture;
    NSString* _deviceName;
}

+ (void)load {
    dispatch_once(&g_nvmtl_load_once, ^{
        init_limits_block();

        // Register Metal public + SPI protocol conformance required by MTLAddDevice and SPI callers.
        struct SpiProtoMap {
            const char* cls_name;
            const char* proto_name;
        };
        static const SpiProtoMap kSpiMap[] = {
            {"NVMTLDevice", "MTLDeviceSPI"},
            {"NVMTLCommandQueue", "MTLCommandQueueSPI"},
            {"NVMTLCommandBuffer", "MTLCommandBufferSPI"},
            {"NVMTLTexture", "MTLTextureSPI"},
            {"NVMTLBuffer", "MTLBufferSPI"},
            {"NVMTLLibrary", "MTLLibrarySPI"},
            {"NVMTLFunction", "MTLFunctionSPI"},
            {"NVMTLRenderPipelineState", "MTLRenderPipelineStateSPI"},
            {"NVMTLComputePipelineState", "MTLComputePipelineStateSPI"},
            {"NVMTLRenderCommandEncoder", "MTLRenderCommandEncoderSPI"},
            {"NVMTLParallelRenderCommandEncoder", "MTLParallelRenderCommandEncoderSPI"},
            {"NVMTLComputeCommandEncoder", "MTLComputeCommandEncoderSPI"},
            {"NVMTLBlitCommandEncoder", "MTLBlitCommandEncoderSPI"},
            {"NVMTLResourceStateCommandEncoder", "MTLResourceStateCommandEncoderSPI"},
            {"NVMTLAccelerationStructureCommandEncoder", "MTLAccelerationStructureCommandEncoderSPI"},
            {"NVMTLEvent", "MTLEventSPI"},
            {"NVMTLSharedEvent", "MTLSharedEventSPI"},
            {"NVMTLHeap", "MTLHeapSPI"},
            {"NVMTLSamplerState", "MTLSamplerStateSPI"},
            {"NVMTLDepthStencilState", "MTLDepthStencilStateSPI"},
            {"NVMTLFence", "MTLFenceSPI"},
            {"NVMTLResidencySet", "MTLResidencySetSPI"},
            {"NVMTLIndirectCommandBuffer", "MTLIndirectCommandBufferSPI"},
            {"NVMTLArgumentEncoder", "MTLArgumentEncoderSPI"},
        };
        for (size_t i = 0; i < sizeof(kSpiMap) / sizeof(kSpiMap[0]); ++i) {
            Class c = objc_lookUpClass(kSpiMap[i].cls_name);
            Protocol* p = objc_getProtocol(kSpiMap[i].proto_name);
            if (c && p && !class_conformsToProtocol(c, p)) {
                class_addProtocol(c, p);
            }
        }

        // Safe SPI fallbacks on NSObject via class_addMethod (never overrides subclasses).
        Class nsObjCls = [NSObject class];
        class_addMethod(nsObjCls, @selector(bitcodeData),
                        reinterpret_cast<IMP>(nsobject_fallback_bitcode_data), "@@:");
        class_addMethod(nsObjCls, @selector(maxTotalThreadsPerThreadgroup),
                        reinterpret_cast<IMP>(nsobject_fallback_max_threads), "Q@:");
        class_addMethod(nsObjCls, @selector(newExternFunctionWithName:),
                        reinterpret_cast<IMP>(nsobject_fallback_new_extern_fn), "@@:@");

        // Safe swizzle for MTLSharedTextureHandle (-initWithIOSurface:label: & -ioSurface)
        Class sthCls = NSClassFromString(@"MTLSharedTextureHandle");
        if (sthCls) {
            SEL initSel = NSSelectorFromString(@"initWithIOSurface:label:");
            Method mInit = class_getInstanceMethod(sthCls, initSel);
            if (mInit) {
                g_orig_shared_tex_init_with_iosurface = method_setImplementation(
                    mInit, reinterpret_cast<IMP>(nvmtl_shared_tex_init_hook));
            } else {
                class_addMethod(sthCls, initSel,
                                reinterpret_cast<IMP>(nvmtl_shared_tex_init_hook), "@@:^{__IOSurface}@");
            }

            SEL surfSel = NSSelectorFromString(@"ioSurface");
            Method mSurf = class_getInstanceMethod(sthCls, surfSel);
            if (mSurf) {
                g_orig_shared_tex_iosurface = method_setImplementation(
                    mSurf, reinterpret_cast<IMP>(nvmtl_shared_tex_iosurface_hook));
            } else {
                class_addMethod(sthCls, surfSel,
                                reinterpret_cast<IMP>(nvmtl_shared_tex_iosurface_hook), "^{__IOSurface}@:");
            }
        }
    });
}

- (nullable instancetype)initWithAcceleratorPort:(mach_port_t)port {
    init_limits_block();

    if (port != MACH_PORT_NULL &&
        [MTLIOAccelDevice instancesRespondToSelector:@selector(initWithAcceleratorPort:)]) {
        self = [super initWithAcceleratorPort:port];
        if (!self) {
            self = [[NVMTLDevice alloc] initWithAcceleratorPort:MACH_PORT_NULL];
            return self;
        }
    } else {
        self = [super init];
    }
    if (!self) return nil;

    // Populate MTLIOAccelDevice private limits block at offset 0xF8 (248) with limits[17] = 31
    // only when superclass instance size safely covers offset 0xF8 + sizeof(void*).
    size_t ioaccelSz = class_getInstanceSize([MTLIOAccelDevice class]);
    if (ioaccelSz >= 256) {
        uint32_t** limitsSlot = reinterpret_cast<uint32_t**>(
            reinterpret_cast<uint8_t*>((__bridge void*)self) + 0xF8);
        if (*limitsSlot == nullptr) {
            *limitsSlot = g_nvmtl_limits_block;
        }
        if ((*limitsSlot)[17] == 0) {
            (*limitsSlot)[17] = 31u;
        }
    }

    uint64_t regID = 0;
    if (port != MACH_PORT_NULL) {
        (void)IORegistryEntryGetRegistryEntryID(static_cast<io_registry_entry_t>(port), &regID);
    }
    if (regID == 0) regID = 0x4E564D544C31ULL;

    _lock = OS_UNFAIR_LOCK_INIT;
    _za_dev = zenada::za_device_create(regID);
    if (!_za_dev) {
        return nil;
    }

    if (_za_dev->device_name[0] != '\0') {
        _deviceName = [NSString stringWithUTF8String:_za_dev->device_name];
    }
    if (!_deviceName) {
        _deviceName = @"NVIDIA GeForce RTX 4050 Laptop GPU";
    }
    return self;
}

- (nullable instancetype)init {
    return [self initWithAcceleratorPort:MACH_PORT_NULL];
}

- (void)dealloc {
    if (_za_dev) {
        zenada::za_device_destroy(_za_dev);
        _za_dev = nullptr;
    }
}

- (zenada::ZaDeviceState*)zaState {
    return _za_dev;
}

// ============================================================================
// Device Identity, Architecture & Capabilities
// ============================================================================

- (NSString*)name {
    return _deviceName ? _deviceName : @"NVIDIA GeForce RTX 4050 Laptop GPU";
}

- (NSString*)vendorName {
    return @"NVIDIA";
}

- (uint64_t)registryID {
    return _za_dev ? _za_dev->registry_id : 0x4E564D544C31ULL;
}

- (MTLDeviceLocation)location { return MTLDeviceLocationBuiltIn; }
- (NSUInteger)locationNumber { return 0; }
- (uint64_t)maxTransferRate { return 32000000000ULL; }

- (MTLArchitecture*)architecture API_AVAILABLE(macos(14.0)) {
    os_unfair_lock_lock(&_lock);
    if (!_architecture) {
        NSString* archName = (_za_dev && _za_dev->arch_name[0])
                                 ? [NSString stringWithUTF8String:_za_dev->arch_name]
                                 : @"sm_89";
        _architecture = [[NVMTLArchitecture alloc] initWithName:archName];
    }
    MTLArchitecture* ret = _architecture;
    os_unfair_lock_unlock(&_lock);
    return ret;
}

- (id)targetDeviceArchitecture {
    return [self architecture];
}

- (NSUInteger)featureProfile { return 0; }

- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    switch (static_cast<NSInteger>(gpuFamily)) {
        case MTLGPUFamilyCommon1:
        case MTLGPUFamilyCommon2:
        case MTLGPUFamilyCommon3:
        case MTLGPUFamilyMac1:
        case MTLGPUFamilyMac2:
        case MTLGPUFamilyApple1:
        case MTLGPUFamilyApple2:
        case MTLGPUFamilyApple3:
        case MTLGPUFamilyApple4:
        case MTLGPUFamilyApple5:
        case MTLGPUFamilyApple6:
        case MTLGPUFamilyApple7:
        case MTLGPUFamilyApple8:
        case MTLGPUFamilyApple9:
        case MTLGPUFamilyMetal3:
            return YES;
        case 5002: // MTLGPUFamilyMetal4
            return YES;
        default:
            return NO;
    }
#pragma clang diagnostic pop
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wdeprecated-implementations"
- (BOOL)supportsFeatureSet:(MTLFeatureSet)featureSet {
    (void)featureSet;
    return YES;
}
#pragma clang diagnostic pop

- (BOOL)hasUnifiedMemory { return NO; }
- (BOOL)isLowPower { return NO; }
- (BOOL)isHeadless { return NO; }
- (BOOL)isRemovable { return NO; }

- (uint64_t)dedicatedMemorySize {
    return _za_dev ? _za_dev->vram_total_bytes : ZA_GPU_VRAM_BYTES;
}

- (uint64_t)recommendedMaxWorkingSetSize {
    return _za_dev ? _za_dev->vram_total_bytes : ZA_GPU_VRAM_BYTES;
}

- (NSUInteger)currentAllocatedSize {
    if (!_za_dev) return 0;
    return static_cast<NSUInteger>(_za_dev->current_allocated_bytes.load(std::memory_order_relaxed));
}

- (NSUInteger)maxBufferLength {
    return static_cast<NSUInteger>(ZA_GPU_VRAM_BYTES);
}

- (NSUInteger)maxThreadgroupMemoryLength { return ZA_GPU_MAX_TG_MEM_BYTES; }
- (NSUInteger)maxComputeThreadgroupMemory { return ZA_GPU_MAX_TG_MEM_BYTES; }
- (MTLSize)maxThreadsPerThreadgroup { return MTLSizeMake(1024, 1024, 64); }
- (NSUInteger)maxTextureLayers { return ZA_GPU_MAX_TEX_LAYERS; }
- (NSUInteger)maxArgumentBufferSamplerCount { return 2048; }
- (NSUInteger)gpuCoreCount { return _za_dev ? _za_dev->sm_count : ZA_GPU_SM_COUNT; }
- (NSUInteger)singleFPConfig { return 0x3Fu; }
- (NSUInteger)doubleFPConfig { return 0x3Fu; }
- (NSUInteger)halfFPConfig { return 0x3Fu; }
- (MTLArgumentBuffersTier)argumentBuffersSupport { return MTLArgumentBuffersTier2; }
- (MTLReadWriteTextureTier)readWriteTextureSupport { return MTLReadWriteTextureTier2; }
- (BOOL)areBarycentricCoordsSupported { return YES; }
- (BOOL)supportsShaderBarycentricCoordinates { return YES; }
- (BOOL)areProgrammableSamplePositionsSupported { return YES; }
- (BOOL)areRasterOrderGroupsSupported { return NO; }
- (BOOL)isDepth24Stencil8PixelFormatSupported { return YES; }
- (BOOL)isQuadDataSharingSupported { return YES; }
- (BOOL)supports32BitFloatFiltering { return YES; }
- (BOOL)supports32BitMSAA { return YES; }
- (BOOL)supportsBCTextureCompression { return YES; }
- (BOOL)supportsCounterSampling:(MTLCounterSamplingPoint)samplingPoint {
    switch (samplingPoint) {
        case MTLCounterSamplingPointAtStageBoundary:
        case MTLCounterSamplingPointAtDrawBoundary:
        case MTLCounterSamplingPointAtDispatchBoundary:
        case MTLCounterSamplingPointAtBlitBoundary:
            return YES;
        default:
            return NO;
    }
}
- (BOOL)supportsDynamicLibraries { return YES; }
- (BOOL)supportsRenderDynamicLibraries { return YES; }
- (BOOL)supportsFunctionPointers { return YES; }
- (BOOL)supportsFunctionPointersFromRender { return YES; }
- (BOOL)supportsInt64 { return YES; }
- (BOOL)supportsPrimitiveMotionBlur { return NO; }
- (BOOL)supportsPullModelInterpolation { return YES; }
- (BOOL)supportsQueryTextureLOD { return YES; }
- (BOOL)supportsRasterizationRateMapWithLayerCount:(NSUInteger)layerCount {
    (void)layerCount;
    return NO;
}
- (BOOL)supportsRaytracing { return YES; }
- (BOOL)supportsRaytracingFromRender { return YES; }
- (BOOL)supportsSampleCount:(NSUInteger)sampleCount {
    return sampleCount == 1 || sampleCount == 2 || sampleCount == 4 || sampleCount == 8;
}
- (BOOL)supportsTextureSampleCount:(NSUInteger)sampleCount {
    return [self supportsSampleCount:sampleCount];
}
- (BOOL)supportsVertexAmplificationCount:(NSUInteger)count {
    return count == 1 || count == 2;
}
- (BOOL)supportsPlacementSparse API_AVAILABLE(macos(26.4)) { return YES; }

- (void)getDefaultSamplePositions:(MTLSamplePosition*)positions count:(NSUInteger)count {
    if (!positions || count == 0) return;
    static const MTLSamplePosition kPos1[1] = {{0.5f, 0.5f}};
    static const MTLSamplePosition kPos2[2] = {{0.75f, 0.75f}, {0.25f, 0.25f}};
    static const MTLSamplePosition kPos4[4] = {
        {0.375f, 0.125f}, {0.875f, 0.375f}, {0.125f, 0.625f}, {0.625f, 0.875f}
    };
    static const MTLSamplePosition kPos8[8] = {
        {0.5625f, 0.3125f}, {0.4375f, 0.6875f}, {0.8125f, 0.5625f}, {0.3125f, 0.1875f},
        {0.1875f, 0.8125f}, {0.0625f, 0.4375f}, {0.6875f, 0.9375f}, {0.9375f, 0.0625f}
    };
    const MTLSamplePosition* src = kPos1;
    NSUInteger srcN = 1;
    if (count == 2) { src = kPos2; srcN = 2; }
    else if (count == 4) { src = kPos4; srcN = 4; }
    else if (count == 8) { src = kPos8; srcN = 8; }
    for (NSUInteger i = 0; i < count; ++i) {
        positions[i] = src[i % srcN];
    }
}

- (BOOL)metalAssertionsEnabled { return _metalAssertionsEnabled; }
- (void)setMetalAssertionsEnabled:(BOOL)enabled { _metalAssertionsEnabled = enabled; }
- (BOOL)shouldMaximizeConcurrentCompilation { return _maximizeConcurrentCompilation; }
- (void)setShouldMaximizeConcurrentCompilation:(BOOL)maximize {
    _maximizeConcurrentCompilation = maximize;
}
- (NSUInteger)maximumConcurrentCompilationTaskCount {
    return ZA_CPU_THREADS;
}

// ============================================================================
// Alignment, Heap Sizing & Sparse Tile Queries
// ============================================================================

- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format {
    (void)format;
    return 256;
}

- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)format {
    (void)format;
    return 256;
}

- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length
                                            options:(MTLResourceOptions)options {
    (void)options;
    NSUInteger aligned = static_cast<NSUInteger>(zenada::za_align_up(length ? length : 256, 256));
    return MTLSizeAndAlign{aligned, 256};
}

- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor*)desc {
    if (!desc) return MTLSizeAndAlign{65536, 65536};
    VkFormat vkfmt = zenada::za_mtl_to_vk_format(static_cast<uint32_t>(desc.pixelFormat));
    uint32_t bpp = zenada::za_vk_format_bytes_per_pixel(vkfmt);
    if (bpp == 0) bpp = 4;
    NSUInteger sz = desc.width * desc.height * desc.depth * desc.arrayLength * bpp;
    if (desc.mipmapLevelCount > 1) sz = sz + (sz >> 1);
    sz *= (desc.sampleCount > 1 ? desc.sampleCount : 1);
    NSUInteger aligned = static_cast<NSUInteger>(zenada::za_align_up(sz ? sz : 65536, 65536));
    return MTLSizeAndAlign{aligned, 65536};
}

- (MTLSizeAndAlign)heapAccelerationStructureSizeAndAlignWithSize:(NSUInteger)size {
    NSUInteger aligned = static_cast<NSUInteger>(zenada::za_align_up(size ? size : 256, 256));
    return MTLSizeAndAlign{aligned, 256};
}

- (MTLSizeAndAlign)heapAccelerationStructureSizeAndAlignWithDescriptor:(MTLAccelerationStructureDescriptor*)descriptor {
    MTLAccelerationStructureSizes s = [self accelerationStructureSizesWithDescriptor:descriptor];
    return MTLSizeAndAlign{static_cast<NSUInteger>(zenada::za_align_up(s.accelerationStructureSize, 256)), 256};
}

- (MTLAccelerationStructureSizes)accelerationStructureSizesWithDescriptor:(MTLAccelerationStructureDescriptor*)descriptor {
    (void)descriptor;
    return MTLAccelerationStructureSizes{65536, 65536, 65536};
}

- (NSUInteger)sparseTileSizeInBytes { return ZA_GPU_SPARSE_TILE_BYTES; }
- (NSUInteger)sparseTileSizeInBytesForSparsePageSize:(MTLSparsePageSize)sparsePageSize {
    (void)sparsePageSize;
    return ZA_GPU_SPARSE_TILE_BYTES;
}

- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType
                             pixelFormat:(MTLPixelFormat)pixelFormat
                             sampleCount:(NSUInteger)sampleCount {
    (void)textureType;
    (void)pixelFormat;
    (void)sampleCount;
    return MTLSizeMake(128, 128, 1);
}

- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType
                             pixelFormat:(MTLPixelFormat)pixelFormat
                             sampleCount:(NSUInteger)sampleCount
                          sparsePageSize:(MTLSparsePageSize)sparsePageSize {
    (void)sparsePageSize;
    return [self sparseTileSizeWithTextureType:textureType
                                   pixelFormat:pixelFormat
                                   sampleCount:sampleCount];
}

- (MTLSize)tileSizeWithTextureType:(MTLTextureType)type
                       pixelFormat:(NSUInteger)format
                       sampleCount:(NSUInteger)sampleCount {
    (void)type;
    (void)format;
    (void)sampleCount;
    return MTLSizeMake(32, 32, 1);
}

- (MTLSizeAndAlign)tensorSizeAndAlignWithDescriptor:(MTLTensorDescriptor*)descriptor
    API_AVAILABLE(macos(26.0)) {
    (void)descriptor;
    return MTLSizeAndAlign{65536, 256};
}

// ============================================================================
// Timestamps & Counter Sampling
// ============================================================================

- (nullable NSArray<id<MTLCounterSet>>*)counterSets {
    os_unfair_lock_lock(&_lock);
    if (!_counterSets) {
        NVMTLCounter* ts = [[NVMTLCounter alloc] initWithName:@"GPUTimestamp"];
        NVMTLCounterSet* set = [[NVMTLCounterSet alloc] initWithName:MTLCommonCounterSetTimestamp
                                                            counters:@[ts]];
        _counterSets = @[set];
    }
    NSArray<id<MTLCounterSet>>* res = _counterSets;
    os_unfair_lock_unlock(&_lock);
    return res;
}

- (nullable id<MTLCounterSampleBuffer>)newCounterSampleBufferWithDescriptor:(MTLCounterSampleBufferDescriptor*)descriptor
                                                                      error:(NSError**)error {
    if (error) *error = nil;
    (void)error;
    return [[NVMTLCounterSampleBuffer alloc] initWithDevice:self descriptor:descriptor];
}

- (void)sampleTimestamps:(MTLTimestamp*)cpuTimestamp gpuTimestamp:(MTLTimestamp*)gpuTimestamp {
    uint64_t now = zenada::za_now_ns();
    if (cpuTimestamp) *cpuTimestamp = now;
    if (gpuTimestamp) *gpuTimestamp = now;
}

- (NSUInteger)getTimestampFrequency {
    return static_cast<NSUInteger>(ZA_GPU_TIMESTAMP_FREQ_HZ);
}

- (uint64_t)queryTimestampFrequency API_AVAILABLE(macos(26.0)) {
    return ZA_GPU_TIMESTAMP_FREQ_HZ;
}

- (NSUInteger)sizeOfCounterHeapEntry:(MTL4CounterHeapType)type API_AVAILABLE(macos(26.0)) {
    (void)type;
    return sizeof(uint64_t);
}

- (nullable id<MTL4CounterHeap>)newCounterHeapWithDescriptor:(MTL4CounterHeapDescriptor*)descriptor
                                                       error:(NSError**)error
    API_AVAILABLE(macos(26.0)) {
    if (error) *error = nil;
    (void)error;
    return [[NVMTL4CounterHeap alloc] initWithDescriptor:descriptor];
}

// ============================================================================
// Command Queue, Buffer, Texture, Heap, Sampler, DepthStencil & Sync Factories
// ============================================================================

- (nullable id<MTLCommandQueue>)newCommandQueue {
    return [self newCommandQueueWithMaxCommandBufferCount:64];
}

- (nullable id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)maxCommandBufferCount {
    if (!_za_dev) return nil;
    uint32_t max_cb = maxCommandBufferCount > 0 ? static_cast<uint32_t>(maxCommandBufferCount) : 64u;
    zenada::ZaCommandQueueState* q = zenada::za_cmd_queue_create(_za_dev, max_cb);
    if (!q) return nil;
    return [[NVMTLCommandQueue alloc] initWithDevice:self state:q];
}

- (nullable id<MTLCommandQueue>)newCommandQueueWithDescriptor:(MTLCommandQueueDescriptor*)descriptor {
    NSUInteger cnt = descriptor ? descriptor.maxCommandBufferCount : 64;
    return [self newCommandQueueWithMaxCommandBufferCount:cnt];
}

- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length
                                      options:(MTLResourceOptions)options {
    if (!_za_dev) return nil;
    zenada::ZaBufferState* buf = zenada::za_buffer_create(
        _za_dev, static_cast<uint64_t>(length), nullptr,
        static_cast<uint32_t>(options), false, nullptr, nullptr);
    return buf ? [[NVMTLBuffer alloc] initWithDevice:self state:buf] : nil;
}

- (nullable id<MTLBuffer>)newBufferWithBytes:(const void*)pointer
                                      length:(NSUInteger)length
                                     options:(MTLResourceOptions)options {
    if (!_za_dev) return nil;
    zenada::ZaBufferState* buf = zenada::za_buffer_create(
        _za_dev, static_cast<uint64_t>(length), pointer,
        static_cast<uint32_t>(options), false, nullptr, nullptr);
    return buf ? [[NVMTLBuffer alloc] initWithDevice:self state:buf] : nil;
}

- (nullable id<MTLBuffer>)newBufferWithBytesNoCopy:(void*)pointer
                                            length:(NSUInteger)length
                                           options:(MTLResourceOptions)options
                                       deallocator:(void (^)(void* pointer, NSUInteger length))deallocator {
    if (!_za_dev) return nil;
    void* retainedBlock = deallocator ? (__bridge_retained void*)[deallocator copy] : nullptr;
    zenada::ZaBufferState* buf = zenada::za_buffer_create(
        _za_dev, static_cast<uint64_t>(length), pointer,
        static_cast<uint32_t>(options), true, retainedBlock, nullptr);
    if (!buf) {
        if (retainedBlock) CFRelease(retainedBlock);
        return nil;
    }
    return [[NVMTLBuffer alloc] initWithDevice:self state:buf];
}

- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length
                                      options:(MTLResourceOptions)options
                      placementSparsePageSize:(MTLSparsePageSize)placementSparsePageSize
    API_AVAILABLE(macos(26.0)) {
    (void)placementSparsePageSize;
    return [self newBufferWithLength:length options:options];
}

- (nullable id)newBufferWithDescriptor:(id)descriptor {
    if (!descriptor) return nil;
    NSUInteger len = 0;
    MTLResourceOptions opts = MTLResourceStorageModeShared;
    void* contents = nullptr;
    BOOL noCopy = NO;
    id deallocObj = nil;

    if ([descriptor respondsToSelector:@selector(length)]) {
        len = [(id)descriptor length];
    }
    if ([descriptor respondsToSelector:@selector(resourceOptions)]) {
        opts = [(id)descriptor resourceOptions];
    }
    SEL contentsSel = NSSelectorFromString(@"contents");
    if ([descriptor respondsToSelector:contentsSel]) {
        using ContentsFn = void* (*)(id, SEL);
        contents = reinterpret_cast<ContentsFn>(objc_msgSend)(descriptor, contentsSel);
    }
    SEL noCopySel = NSSelectorFromString(@"noCopy");
    if ([descriptor respondsToSelector:noCopySel]) {
        using BoolFn = BOOL (*)(id, SEL);
        noCopy = reinterpret_cast<BoolFn>(objc_msgSend)(descriptor, noCopySel);
    }
    SEL deallocSel = NSSelectorFromString(@"deallocator");
    if ([descriptor respondsToSelector:deallocSel]) {
        using IdFn = id (*)(id, SEL);
        deallocObj = reinterpret_cast<IdFn>(objc_msgSend)(descriptor, deallocSel);
    }

    if (noCopy && contents) {
        return [self newBufferWithBytesNoCopy:contents
                                       length:len
                                      options:opts
                                  deallocator:(void (^)(void*, NSUInteger))deallocObj];
    }
    if (contents) {
        return [self newBufferWithBytes:contents length:len options:opts];
    }
    return [self newBufferWithLength:len options:opts];
}

- (nullable id<MTLBuffer>)newBufferWithIOSurface:(IOSurfaceRef)iosurface {
    if (!_za_dev || !iosurface) return nil;
    size_t sz = IOSurfaceGetAllocSize(iosurface);
    void* base = IOSurfaceGetBaseAddress(iosurface);
    zenada::ZaBufferState* buf = zenada::za_buffer_create(
        _za_dev, static_cast<uint64_t>(sz), base,
        static_cast<uint32_t>(MTLResourceStorageModeShared),
        true, nullptr, iosurface);
    return buf ? [[NVMTLBuffer alloc] initWithDevice:self state:buf] : nil;
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)descriptor {
    if (!_za_dev || !descriptor) return nil;
    zenada::ZaTextureState* tex = zenada::za_texture_create(
        _za_dev,
        static_cast<uint32_t>(descriptor.textureType),
        static_cast<uint32_t>(descriptor.pixelFormat),
        static_cast<uint32_t>(descriptor.width),
        static_cast<uint32_t>(descriptor.height),
        static_cast<uint32_t>(descriptor.depth),
        static_cast<uint32_t>(descriptor.mipmapLevelCount),
        static_cast<uint32_t>(descriptor.sampleCount),
        static_cast<uint32_t>(descriptor.arrayLength),
        static_cast<uint32_t>(descriptor.usage),
        static_cast<uint32_t>(descriptor.resourceOptions),
        nullptr, 0);
    return tex ? [[NVMTLTexture alloc] initWithDevice:self state:tex] : nil;
}

- (nullable id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)descriptor
                                          iosurface:(IOSurfaceRef)iosurface
                                              plane:(NSUInteger)plane {
    if (!_za_dev || !descriptor || !iosurface) return nil;
    zenada::ZaTextureState* tex = zenada::za_texture_create_iosurface(
        _za_dev,
        static_cast<uint32_t>(descriptor.textureType),
        static_cast<uint32_t>(descriptor.pixelFormat),
        static_cast<uint32_t>(descriptor.width),
        static_cast<uint32_t>(descriptor.height),
        static_cast<uint32_t>(descriptor.usage),
        iosurface,
        static_cast<uint32_t>(plane));
    return tex ? [[NVMTLTexture alloc] initWithDevice:self state:tex] : nil;
}

- (nullable id<MTLTexture>)newSharedTextureWithDescriptor:(MTLTextureDescriptor*)descriptor {
    return [self newTextureWithDescriptor:descriptor];
}

- (nullable id<MTLTexture>)newSharedTextureWithHandle:(MTLSharedTextureHandle*)sharedHandle {
    if (!sharedHandle) return nil;
    SEL surfSel = NSSelectorFromString(@"ioSurface");
    if (![sharedHandle respondsToSelector:surfSel]) return nil;
    using SurfFn = IOSurfaceRef (*)(id, SEL);
    IOSurfaceRef surf = reinterpret_cast<SurfFn>(objc_msgSend)(sharedHandle, surfSel);
    if (!surf) return nil;

    size_t w = IOSurfaceGetWidth(surf);
    size_t h = IOSurfaceGetHeight(surf);
    MTLPixelFormat fmt = mtl_pixel_format_from_iosurface(surf);
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                    width:(w ? w : 1)
                                                                                   height:(h ? h : 1)
                                                                                mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    id<MTLTexture> tex = [self newTextureWithDescriptor:desc iosurface:surf plane:0];
    if (tex && sharedHandle.label) tex.label = sharedHandle.label;
    return tex;
}

- (NSMutableDictionary*)copyIOSurfaceSharedTextureProperties:(MTLTextureDescriptor*)descriptor
    NS_RETURNS_RETAINED {
    NSUInteger w = descriptor ? descriptor.width : 1;
    NSUInteger h = descriptor ? descriptor.height : 1;
    VkFormat vkfmt = descriptor
                         ? zenada::za_mtl_to_vk_format(static_cast<uint32_t>(descriptor.pixelFormat))
                         : VK_FORMAT_B8G8R8A8_UNORM;
    uint32_t bpp = zenada::za_vk_format_bytes_per_pixel(vkfmt);
    if (bpp == 0) bpp = 4;
    NSUInteger bpr = static_cast<NSUInteger>(zenada::za_align_up(w * bpp, 64));
    NSUInteger allocSz = static_cast<NSUInteger>(zenada::za_align_up(bpr * h, 4096));

    return [[NSMutableDictionary alloc] initWithDictionary:@{
        (NSString*)kIOSurfaceWidth : @(w),
        (NSString*)kIOSurfaceHeight : @(h),
        (NSString*)kIOSurfaceBytesPerElement : @(bpp),
        (NSString*)kIOSurfaceBytesPerRow : @(bpr),
        (NSString*)kIOSurfaceAllocSize : @(allocSz),
        (NSString*)kIOSurfacePixelFormat : @((uint32_t)'BGRA'),
    }];
}

- (nullable id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor*)descriptor {
    if (!_za_dev || !descriptor) return nil;
    zenada::ZaHeapState* heap = zenada::za_heap_create(
        _za_dev, static_cast<uint64_t>(descriptor.size),
        static_cast<uint32_t>(descriptor.type),
        static_cast<uint32_t>(descriptor.resourceOptions));
    return heap ? [[NVMTLHeap alloc] initWithDevice:self state:heap] : nil;
}

- (nullable id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor*)descriptor {
    if (!_za_dev || !descriptor) return nil;
    VkSamplerCreateInfo ci = {};
    ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    ci.magFilter = (descriptor.magFilter == MTLSamplerMinMagFilterLinear) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ci.minFilter = (descriptor.minFilter == MTLSamplerMinMagFilterLinear) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ci.mipmapMode = (descriptor.mipFilter == MTLSamplerMipFilterLinear)
                        ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                        : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    auto addrMap = [](MTLSamplerAddressMode m) -> VkSamplerAddressMode {
        switch (m) {
            case MTLSamplerAddressModeRepeat: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
            case MTLSamplerAddressModeMirrorRepeat: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
            case MTLSamplerAddressModeClampToEdge: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            case MTLSamplerAddressModeClampToZero:
            case MTLSamplerAddressModeClampToBorderColor: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
            default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        }
    };
    ci.addressModeU = addrMap(descriptor.sAddressMode);
    ci.addressModeV = addrMap(descriptor.tAddressMode);
    ci.addressModeW = addrMap(descriptor.rAddressMode);
    ci.anisotropyEnable = (descriptor.maxAnisotropy > 1) ? VK_TRUE : VK_FALSE;
    ci.maxAnisotropy = static_cast<float>(descriptor.maxAnisotropy > 1 ? descriptor.maxAnisotropy : 1);
    ci.compareEnable = (descriptor.compareFunction != MTLCompareFunctionNever) ? VK_TRUE : VK_FALSE;
    ci.compareOp = static_cast<VkCompareOp>(descriptor.compareFunction);
    ci.minLod = descriptor.lodMinClamp;
    ci.maxLod = descriptor.lodMaxClamp;

    zenada::ZaSamplerState* samp = zenada::za_sampler_create(_za_dev, &ci);
    return samp ? [[NVMTLSamplerState alloc] initWithDevice:self state:samp label:descriptor.label] : nil;
}

- (nullable id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor*)descriptor {
    if (!_za_dev || !descriptor) return nil;
    zenada::ZaDepthStencilState tmpl = {};
    tmpl.depth_compare_op = static_cast<VkCompareOp>(descriptor.depthCompareFunction);
    tmpl.depth_test_enable = (descriptor.depthCompareFunction != MTLCompareFunctionAlways ||
                              descriptor.isDepthWriteEnabled) ? VK_TRUE : VK_FALSE;
    tmpl.depth_write_enable = descriptor.isDepthWriteEnabled ? VK_TRUE : VK_FALSE;
    tmpl.reads_depth = (descriptor.depthCompareFunction != MTLCompareFunctionAlways);
    tmpl.writes_depth = descriptor.isDepthWriteEnabled;
    if (descriptor.frontFaceStencil) {
        tmpl.stencil_test_enable = VK_TRUE;
        tmpl.reads_stencil = YES;
        tmpl.writes_stencil = (descriptor.frontFaceStencil.writeMask != 0);
        tmpl.front_stencil.failOp = static_cast<VkStencilOp>(descriptor.frontFaceStencil.stencilFailureOperation);
        tmpl.front_stencil.passOp = static_cast<VkStencilOp>(descriptor.frontFaceStencil.depthStencilPassOperation);
        tmpl.front_stencil.depthFailOp = static_cast<VkStencilOp>(descriptor.frontFaceStencil.depthFailureOperation);
        tmpl.front_stencil.compareOp = static_cast<VkCompareOp>(descriptor.frontFaceStencil.stencilCompareFunction);
        tmpl.front_stencil.compareMask = descriptor.frontFaceStencil.readMask;
        tmpl.front_stencil.writeMask = descriptor.frontFaceStencil.writeMask;
    }
    if (descriptor.backFaceStencil) {
        tmpl.stencil_test_enable = VK_TRUE;
        tmpl.reads_stencil = YES;
        if (descriptor.backFaceStencil.writeMask != 0) tmpl.writes_stencil = true;
        tmpl.back_stencil.failOp = static_cast<VkStencilOp>(descriptor.backFaceStencil.stencilFailureOperation);
        tmpl.back_stencil.passOp = static_cast<VkStencilOp>(descriptor.backFaceStencil.depthStencilPassOperation);
        tmpl.back_stencil.depthFailOp = static_cast<VkStencilOp>(descriptor.backFaceStencil.depthFailureOperation);
        tmpl.back_stencil.compareOp = static_cast<VkCompareOp>(descriptor.backFaceStencil.stencilCompareFunction);
        tmpl.back_stencil.compareMask = descriptor.backFaceStencil.readMask;
        tmpl.back_stencil.writeMask = descriptor.backFaceStencil.writeMask;
    }
    zenada::ZaDepthStencilState* dss = zenada::za_dss_create(_za_dev, &tmpl);
    return dss ? [[NVMTLDepthStencilState alloc] initWithDevice:self state:dss label:descriptor.label] : nil;
}

- (nullable id<MTLEvent>)newEvent {
    if (!_za_dev) return nil;
    zenada::ZaEventState* ev = zenada::za_event_create(_za_dev);
    return ev ? [[NVMTLEvent alloc] initWithDevice:self state:ev] : nil;
}

- (nullable id<MTLSharedEvent>)newSharedEvent {
    if (!_za_dev) return nil;
    zenada::ZaSharedEventState* ev = zenada::za_shared_event_create(_za_dev, 0);
    return ev ? [[NVMTLSharedEvent alloc] initWithDevice:self state:ev] : nil;
}

- (nullable id<MTLSharedEvent>)newSharedEventWithHandle:(MTLSharedEventHandle*)sharedEventHandle {
    (void)sharedEventHandle;
    return [self newSharedEvent];
}

- (nullable id<MTLFence>)newFence {
    if (!_za_dev) return nil;
    zenada::ZaFenceState* f = zenada::za_fence_create(_za_dev);
    return f ? [[NVMTLFence alloc] initWithDevice:self state:f] : nil;
}

- (nullable id<MTLResidencySet>)newResidencySetWithDescriptor:(MTLResidencySetDescriptor*)descriptor
                                                        error:(NSError**)error
    API_AVAILABLE(macos(15.0)) {
    if (error) *error = nil;
    if (!_za_dev) {
        if (error) *error = make_nvmtl_error(@"Device uninitialized", 40);
        return nil;
    }
    uint32_t cap = (descriptor && descriptor.initialCapacity > 0)
                       ? static_cast<uint32_t>(descriptor.initialCapacity)
                       : 64u;
    zenada::ZaResidencySetState* rs = zenada::za_residency_set_create(_za_dev, cap);
    if (!rs) {
        if (error) *error = make_nvmtl_error(@"Failed to allocate residency set", 41);
        return nil;
    }
    return [[NVMTLResidencySet alloc] initWithDevice:self
                                               state:rs
                                               label:(descriptor ? descriptor.label : nil)];
}

- (nullable id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor*)descriptor
                                            error:(NSError**)error
    API_AVAILABLE(macos(26.0)) {
    if (error) *error = nil;
    (void)descriptor;
    if (error) *error = make_nvmtl_error(@"MTL4 Tensor allocation unsupported", 42);
    return nil;
}

- (nullable id<MTLLogState>)newLogStateWithDescriptor:(MTLLogStateDescriptor*)descriptor
                                                error:(NSError**)error {
    if (error) *error = nil;
    (void)descriptor;
    (void)error;
    return nil;
}

// ============================================================================
// Library, Archive & Pipeline State Factories
// ============================================================================

- (nullable id<MTLLibrary>)newDefaultLibrary {
    return [self newDefaultLibraryWithBundle:[NSBundle mainBundle] error:nil];
}

- (nullable id<MTLLibrary>)newDefaultLibraryWithBundle:(NSBundle*)bundle error:(NSError**)error {
    if (error) *error = nil;
    if (!bundle) {
        if (error) *error = make_nvmtl_error(@"Nil bundle", 50);
        return nil;
    }
    NSURL* url = [bundle URLForResource:@"default" withExtension:@"metallib"];
    if (!url) {
        if (error) *error = make_nvmtl_error(@"default.metallib not found in bundle", 51);
        return nil;
    }
    return [self newLibraryWithURL:url error:error];
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wdeprecated-implementations"
- (nullable id<MTLLibrary>)newLibraryWithFile:(NSString*)filepath error:(NSError**)error {
    if (error) *error = nil;
    if (!filepath) {
        if (error) *error = make_nvmtl_error(@"Nil filepath", 52);
        return nil;
    }
    NSData* data = [NSData dataWithContentsOfFile:filepath options:0 error:error];
    if (!data) return nil;
    char err_buf[512] = {};
    zenada::ZaLibraryState* st = zenada::za_library_create_from_data(
        _za_dev, data.bytes, data.length, err_buf, sizeof(err_buf));
    if (!st) {
        if (error) *error = make_nvmtl_c_error(err_buf, 53);
        return nil;
    }
    return [[NVMTLLibrary alloc] initWithDevice:self state:st label:[filepath lastPathComponent]];
}
#pragma clang diagnostic pop

- (nullable id<MTLLibrary>)newLibraryWithURL:(NSURL*)url error:(NSError**)error {
    if (error) *error = nil;
    if (!url) {
        if (error) *error = make_nvmtl_error(@"Nil URL", 54);
        return nil;
    }
    NSData* data = [NSData dataWithContentsOfURL:url options:0 error:error];
    if (!data) return nil;
    char err_buf[512] = {};
    zenada::ZaLibraryState* st = zenada::za_library_create_from_data(
        _za_dev, data.bytes, data.length, err_buf, sizeof(err_buf));
    if (!st) {
        if (error) *error = make_nvmtl_c_error(err_buf, 55);
        return nil;
    }
    return [[NVMTLLibrary alloc] initWithDevice:self state:st label:url.lastPathComponent];
}

- (nullable id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data error:(NSError**)error {
    if (error) *error = nil;
    if (!data || !_za_dev) {
        if (error) *error = make_nvmtl_error(@"Nil dispatch_data_t", 56);
        return nil;
    }
    const void* ptr = nullptr;
    size_t sz = 0;
    dispatch_data_t contig = dispatch_data_create_map(data, &ptr, &sz);
    char err_buf[512] = {};
    zenada::ZaLibraryState* st = nullptr;
    if (ptr && sz > 0) {
        st = zenada::za_library_create_from_data(_za_dev, ptr, sz, err_buf, sizeof(err_buf));
    } else {
        snprintf(err_buf, sizeof(err_buf), "Empty library dispatch_data_t");
    }
    (void)contig;
    if (!st) {
        if (error) *error = make_nvmtl_c_error(err_buf, 57);
        return nil;
    }
    return [[NVMTLLibrary alloc] initWithDevice:self state:st label:nil];
}

- (nullable id<MTLLibrary>)newLibraryWithSource:(NSString*)source
                                        options:(MTLCompileOptions*)options
                                          error:(NSError**)error {
    if (error) *error = nil;
    if (!_za_dev || !source) {
        if (error) *error = make_nvmtl_error(@"Invalid shader source", 58);
        return nil;
    }

    SEL superSel = @selector(newLibraryWithSource:options:error:);
    if (!class_getInstanceMethod([MTLIOAccelDevice class], superSel)) {
        if (error) *error = make_nvmtl_error(@"MSL source compiler unavailable on superclass", 59);
        return nil;
    }

    id<MTLLibrary> appleLib = [super newLibraryWithSource:source options:options error:error];
    if (!appleLib) return nil;

    // 1. Check if _MTLLibrary directly exposes bitcodeData as an MTLB container.
    //    Multi-function libraries may return concatenated 0x0B17C0DE wrappers here;
    //    require strict "MTLB" magic so concatenated wrappers fall through to pack_functions_to_mtlb.
    if ([appleLib respondsToSelector:@selector(bitcodeData)]) {
        NSData* libData = [(id)appleLib bitcodeData];
        if (libData && libData.length >= 4 &&
            memcmp(libData.bytes, "MTLB", 4) == 0 &&
            zenada::za_validate_air_bitcode(libData.bytes, libData.length)) {
            char err_buf[512] = {};
            zenada::ZaLibraryState* st = zenada::za_library_create_from_data(
                _za_dev, libData.bytes, libData.length, err_buf, sizeof(err_buf));
            if (st) {
                NVMTLLibrary* wrapped = [[NVMTLLibrary alloc] initWithDevice:self state:st label:appleLib.label];
                [wrapped setBackingAppleLibrary:appleLib];
                return wrapped;
            }
        }
    }

    // 2. Otherwise extract [fn bitcodeData] from each compiled _MTLFunction.
    NSArray<NSString*>* names = appleLib.functionNames;
    NSMutableArray<id<MTLFunction>>* funcs = [NSMutableArray arrayWithCapacity:names.count];
    NSMutableArray<NSData*>* slices = [NSMutableArray arrayWithCapacity:names.count];
    NSData* wholeMTLB = nil;

    for (NSString* fnName in names) {
        id<MTLFunction> appleFn = [appleLib newFunctionWithName:fnName];
        if (!appleFn) continue;
        NSData* bc = [appleFn respondsToSelector:@selector(bitcodeData)]
                         ? [(id)appleFn bitcodeData]
                         : nil;
        if (!bc || !zenada::za_validate_air_bitcode(bc.bytes, bc.length)) continue;
        if (bc.length >= 4 && memcmp(bc.bytes, "MTLB", 4) == 0 && !wholeMTLB) {
            wholeMTLB = bc;
        }
        [funcs addObject:appleFn];
        [slices addObject:bc];
    }

    NSData* mtlbData = wholeMTLB ? wholeMTLB : pack_functions_to_mtlb(funcs, slices);
    if (!mtlbData) {
        if (error) *error = make_nvmtl_error(@"Compiled MSL library yielded no valid AIR bitcode", 60);
        return nil;
    }

    char err_buf[512] = {};
    zenada::ZaLibraryState* st = zenada::za_library_create_from_data(
        _za_dev, mtlbData.bytes, mtlbData.length, err_buf, sizeof(err_buf));
    if (!st) {
        if (error) *error = make_nvmtl_c_error(err_buf, 61);
        return nil;
    }
    NVMTLLibrary* wrapped = [[NVMTLLibrary alloc] initWithDevice:self state:st label:appleLib.label];
    [wrapped setBackingAppleLibrary:appleLib];
    return wrapped;
}

- (void)newLibraryWithSource:(NSString*)source
                     options:(MTLCompileOptions*)options
           completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    NSError* err = nil;
    id<MTLLibrary> lib = [self newLibraryWithSource:source options:options error:&err];
    if (completionHandler) completionHandler(lib, err);
}

- (nullable id<MTLLibrary>)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor*)descriptor
                                                      error:(NSError**)error {
    if (error) *error = nil;
    (void)descriptor;
    if (error) *error = make_nvmtl_error(@"Stitched library requires precompiled AIR", 62);
    return nil;
}

- (nullable id<MTLLibrary>)newLibraryWithStitchedDescriptor:(id)descriptor
                                   destinationBinaryArchive:(id)archive
                                                      error:(NSError**)error {
    if (error) *error = nil;
    (void)archive;
    return [self newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor*)descriptor error:error];
}

- (nullable id<MTLLibrary>)newLibraryWithStitchedDescriptorSPI:(id)descriptor error:(NSError**)error {
    if (error) *error = nil;
    return [self newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor*)descriptor error:error];
}

- (void)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor*)descriptor
                       completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    NSError* err = nil;
    id<MTLLibrary> lib = [self newLibraryWithStitchedDescriptor:descriptor error:&err];
    if (completionHandler) completionHandler(lib, err);
}

- (nullable id<MTLLibrary>)newLibraryWithDAG:(NSString*)dag
                                   functions:(NSArray*)functions
                                       error:(NSError**)error {
    if (error) *error = nil;
    (void)dag;
    (void)functions;
    if (error) *error = make_nvmtl_error(@"DAG library unsupported", 63);
    return nil;
}

- (nullable id)newLibraryWithCIFilters:(id)functions
               imageFilterFunctionInfo:(const void*)info
                                 error:(NSError**)error {
    if (error) *error = nil;
    (void)functions;
    (void)info;
    if (error) *error = make_nvmtl_error(@"CIFilter library unsupported", 64);
    return nil;
}

- (nullable id)newLibraryWithImageFilterFunctionsSPI:(id)functions
                             imageFilterFunctionInfo:(const void*)info
                                               error:(NSError**)error {
    if (error) *error = nil;
    return [self newLibraryWithCIFilters:functions imageFilterFunctionInfo:info error:error];
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library error:(NSError**)error {
    if (error) *error = nil;
    if (!library) {
        if (error) *error = make_nvmtl_error(@"Nil library", 65);
        return nil;
    }
    return [[NVMTLDynamicLibrary alloc] initWithDevice:self
                                               library:library
                                           installName:library.installName];
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL*)url error:(NSError**)error {
    if (error) *error = nil;
    id<MTLLibrary> lib = [self newLibraryWithURL:url error:error];
    if (!lib) return nil;
    return [[NVMTLDynamicLibrary alloc] initWithDevice:self
                                               library:lib
                                           installName:url.path];
}

- (nullable id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor*)descriptor
                                                          error:(NSError**)error {
    if (error) *error = nil;
    (void)error;
    return [[NVMTLBinaryArchive alloc] initWithDevice:self descriptor:descriptor];
}

- (nullable id<MTL4Archive>)newArchiveWithURL:(NSURL*)url
                                        error:(NSError**)error
    API_AVAILABLE(macos(26.0)) {
    if (error) *error = nil;
    (void)url;
    (void)error;
    return [[NVMTL4Archive alloc] initWithDevice:self];
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)descriptor
                                                                      error:(NSError**)error {
    if (error) *error = nil;
    return [self newRenderPipelineStateWithDescriptor:descriptor
                                              options:MTLPipelineOptionNone
                                           reflection:nil
                                                error:error];
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)descriptor
                                                                    options:(MTLPipelineOption)options
                                                                 reflection:(MTLAutoreleasedRenderPipelineReflection*)reflection
                                                                      error:(NSError**)error {
    if (error) *error = nil;
    if (!_za_dev || !descriptor || !descriptor.vertexFunction) {
        if (error) *error = make_nvmtl_error(@"RenderPipelineDescriptor missing vertexFunction", 70);
        return nil;
    }

    zenada::ZaFunctionState* vertSt = nullptr;
    if ([descriptor.vertexFunction isKindOfClass:[NVMTLFunction class]]) {
        vertSt = [(NVMTLFunction*)descriptor.vertexFunction zaState];
    }
    if (!vertSt) {
        if (error) *error = make_nvmtl_error(@"vertexFunction is not an NVMTLFunction", 71);
        return nil;
    }

    zenada::ZaFunctionState* fragSt = nullptr;
    if (descriptor.fragmentFunction && [descriptor.fragmentFunction isKindOfClass:[NVMTLFunction class]]) {
        fragSt = [(NVMTLFunction*)descriptor.fragmentFunction zaState];
    }

    uint32_t colorFmts[8] = {};
    uint32_t colorCount = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        MTLRenderPipelineColorAttachmentDescriptor* ca = descriptor.colorAttachments[i];
        if (ca && ca.pixelFormat != MTLPixelFormatInvalid) {
            colorFmts[i] = static_cast<uint32_t>(ca.pixelFormat);
            colorCount = i + 1;
        }
    }

    uint32_t depthFmt = static_cast<uint32_t>(descriptor.depthAttachmentPixelFormat);
    uint32_t stencilFmt = static_cast<uint32_t>(descriptor.stencilAttachmentPixelFormat);
    uint32_t sampleCount = static_cast<uint32_t>(descriptor.rasterSampleCount ? descriptor.rasterSampleCount : 1);

    char err_buf[512] = {};
    zenada::ZaRenderPipelineState* pso = zenada::za_render_pso_create(
        _za_dev, vertSt, fragSt, colorFmts, colorCount, depthFmt, stencilFmt,
        sampleCount, err_buf, sizeof(err_buf));
    if (!pso) {
        if (error) *error = make_nvmtl_c_error(err_buf, 72);
        return nil;
    }

    if (reflection && (options & MTLPipelineOptionBindingInfo)) {
        NSArray<id<MTLBinding>>* vb = build_bindings_from_bda_mask(pso->vertex_bda_mask);
        NSArray<id<MTLBinding>>* fb = build_bindings_from_bda_mask(pso->frag_bda_mask);
        *reflection = [[NVMTLRenderPipelineReflection alloc] initWithVertexBindings:vb
                                                                    fragmentBindings:fb];
    } else if (reflection) {
        *reflection = [[NVMTLRenderPipelineReflection alloc] initWithVertexBindings:@[]
                                                                    fragmentBindings:@[]];
    }

    return [[NVMTLRenderPipelineState alloc] initWithDevice:self
                                                      state:pso
                                                      label:descriptor.label];
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)descriptor
                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    NSError* err = nil;
    id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descriptor error:&err];
    if (completionHandler) completionHandler(pso, err);
}

- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)descriptor
                                     options:(MTLPipelineOption)options
                           completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    NSError* err = nil;
    MTLRenderPipelineReflection* refl = nil;
    id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descriptor
                                                                        options:options
                                                                     reflection:&refl
                                                                          error:&err];
    if (completionHandler) completionHandler(pso, refl, err);
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor*)descriptor
                                                                        options:(MTLPipelineOption)options
                                                                     reflection:(MTLAutoreleasedRenderPipelineReflection*)reflection
                                                                          error:(NSError**)error {
    if (error) *error = nil;
    (void)options;
    if (!descriptor || !descriptor.tileFunction) {
        if (error) *error = make_nvmtl_error(@"Tile descriptor missing tileFunction", 73);
        return nil;
    }
    if (reflection) {
        *reflection = [[NVMTLRenderPipelineReflection alloc] initWithVertexBindings:@[]
                                                                    fragmentBindings:@[]];
    }
    if (error) *error = make_nvmtl_error(@"Tile render pipeline requires tileFunction rewrite", 74);
    return nil;
}

- (void)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor*)descriptor
                                         options:(MTLPipelineOption)options
                               completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    NSError* err = nil;
    MTLRenderPipelineReflection* refl = nil;
    id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithTileDescriptor:descriptor
                                                                            options:options
                                                                         reflection:&refl
                                                                              error:&err];
    if (completionHandler) completionHandler(pso, refl, err);
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor*)descriptor
                                                                        options:(MTLPipelineOption)options
                                                                     reflection:(MTLAutoreleasedRenderPipelineReflection*)reflection
                                                                          error:(NSError**)error {
    if (error) *error = nil;
    (void)options;
    if (!descriptor || !descriptor.meshFunction) {
        if (error) *error = make_nvmtl_error(@"Mesh descriptor missing meshFunction", 75);
        return nil;
    }
    if (reflection) {
        *reflection = [[NVMTLRenderPipelineReflection alloc] initWithVertexBindings:@[]
                                                                    fragmentBindings:@[]];
    }
    if (error) *error = make_nvmtl_error(@"Mesh render pipeline compilation deferred", 76);
    return nil;
}

- (void)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor*)descriptor
                                         options:(MTLPipelineOption)options
                               completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)completionHandler {
    NSError* err = nil;
    MTLRenderPipelineReflection* refl = nil;
    id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithMeshDescriptor:descriptor
                                                                            options:options
                                                                         reflection:&refl
                                                                              error:&err];
    if (completionHandler) completionHandler(pso, refl, err);
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                                                      error:(NSError**)error {
    if (error) *error = nil;
    return [self newComputePipelineStateWithFunction:computeFunction
                                             options:MTLPipelineOptionNone
                                          reflection:nil
                                               error:error];
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                                                    options:(MTLPipelineOption)options
                                                                 reflection:(MTLAutoreleasedComputePipelineReflection*)reflection
                                                                      error:(NSError**)error {
    if (error) *error = nil;
    if (!_za_dev || !computeFunction) {
        if (error) *error = make_nvmtl_error(@"Compute pipeline missing computeFunction", 80);
        return nil;
    }
    zenada::ZaFunctionState* fnSt = nil;
    if ([computeFunction isKindOfClass:[NVMTLFunction class]]) {
        fnSt = [(NVMTLFunction*)computeFunction zaState];
    }
    if (!fnSt) {
        if (error) *error = make_nvmtl_error(@"computeFunction is not an NVMTLFunction", 81);
        return nil;
    }

    char err_buf[512] = {};
    zenada::ZaComputePipelineState* pso = zenada::za_compute_pso_create(
        _za_dev, fnSt, err_buf, sizeof(err_buf));
    if (!pso) {
        if (error) *error = make_nvmtl_c_error(err_buf, 82);
        return nil;
    }

    if (reflection && (options & MTLPipelineOptionBindingInfo)) {
        NSArray<id<MTLBinding>>* binds = build_bindings_from_bda_mask(pso->bda_lowered_mask);
        *reflection = [[NVMTLComputePipelineReflection alloc] initWithBindings:binds];
    } else if (reflection) {
        *reflection = [[NVMTLComputePipelineReflection alloc] initWithBindings:@[]];
    }

    return [[NVMTLComputePipelineState alloc] initWithDevice:self state:pso label:computeFunction.label];
}

- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                          completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [self newComputePipelineStateWithFunction:computeFunction error:&err];
    if (completionHandler) completionHandler(pso, err);
}

- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)computeFunction
                                    options:(MTLPipelineOption)options
                          completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    NSError* err = nil;
    MTLComputePipelineReflection* refl = nil;
    id<MTLComputePipelineState> pso = [self newComputePipelineStateWithFunction:computeFunction
                                                                        options:options
                                                                     reflection:&refl
                                                                          error:&err];
    if (completionHandler) completionHandler(pso, refl, err);
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)descriptor
                                                                        error:(NSError**)error {
    if (error) *error = nil;
    return [self newComputePipelineStateWithDescriptor:descriptor
                                               options:MTLPipelineOptionNone
                                            reflection:nil
                                                 error:error];
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)descriptor
                                                                      options:(MTLPipelineOption)options
                                                                   reflection:(MTLAutoreleasedComputePipelineReflection*)reflection
                                                                        error:(NSError**)error {
    if (error) *error = nil;
    if (!descriptor || !descriptor.computeFunction) {
        if (error) *error = make_nvmtl_error(@"ComputePipelineDescriptor missing computeFunction", 83);
        return nil;
    }
    id<MTLComputePipelineState> pso = [self newComputePipelineStateWithFunction:descriptor.computeFunction
                                                                        options:options
                                                                     reflection:reflection
                                                                          error:error];
    if (pso && descriptor.label) {
        [(NVMTLComputePipelineState*)pso setLabel:descriptor.label];
    }
    return pso;
}

- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)descriptor
                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descriptor error:&err];
    if (completionHandler) completionHandler(pso, err);
}

- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)descriptor
                                      options:(MTLPipelineOption)options
                            completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)completionHandler {
    NSError* err = nil;
    MTLComputePipelineReflection* refl = nil;
    id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descriptor
                                                                          options:options
                                                                       reflection:&refl
                                                                            error:&err];
    if (completionHandler) completionHandler(pso, refl, err);
}

// ============================================================================
// Argument Encoder, ICB, Raytracing, Vendor Compiler SPI & Metal 4 Factories
// ============================================================================

- (nullable id<MTLArgumentEncoder>)newArgumentEncoderWithArguments:(NSArray<MTLArgumentDescriptor*>*)arguments {
    return [[NVMTLArgumentEncoder alloc] initWithDevice:self arguments:arguments];
}

- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferBinding:(id<MTLBufferBinding>)bufferBinding {
    (void)bufferBinding;
    return [[NVMTLArgumentEncoder alloc] initWithDevice:self arguments:@[]];
}

- (nullable id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:(MTLIndirectCommandBufferDescriptor*)descriptor
                                                                maxCommandCount:(NSUInteger)maxCount
                                                                        options:(MTLResourceOptions)options {
    return [[NVMTLIndirectCommandBuffer alloc] initWithDevice:self
                                                   descriptor:descriptor
                                              maxCommandCount:maxCount
                                                      options:options];
}

- (nullable id)newIndirectComputeCommandEncoderWithBuffer:(id)buffer {
    (void)buffer;
    return nil;
}

- (nullable id)newIndirectRenderCommandEncoderWithBuffer:(id)buffer {
    (void)buffer;
    return nil;
}

- (nullable id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size {
    if (!_za_dev) return nil;
    zenada::ZaBufferState* buf = zenada::za_buffer_create(
        _za_dev, static_cast<uint64_t>(size ? size : 4096), nullptr,
        static_cast<uint32_t>(MTLResourceStorageModePrivate), false, nullptr, nullptr);
    return buf ? [[NVMTLAccelerationStructure alloc] initWithDevice:self state:buf size:size] : nil;
}

- (nullable id<MTLAccelerationStructure>)newAccelerationStructureWithDescriptor:(MTLAccelerationStructureDescriptor*)descriptor {
    MTLAccelerationStructureSizes sz = [self accelerationStructureSizesWithDescriptor:descriptor];
    return [self newAccelerationStructureWithSize:sz.accelerationStructureSize];
}

- (nullable id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:(MTLVisibleFunctionTableDescriptor*)descriptor {
    return [[NVMTLVisibleFunctionTable alloc] initWithDevice:self descriptor:descriptor];
}

- (nullable id<MTLIntersectionFunctionTable>)newIntersectionFunctionTableWithDescriptor:(MTLIntersectionFunctionTableDescriptor*)descriptor {
    return [[NVMTLIntersectionFunctionTable alloc] initWithDevice:self descriptor:descriptor];
}

- (nullable id<MTLRasterizationRateMap>)newRasterizationRateMapWithDescriptor:(MTLRasterizationRateMapDescriptor*)descriptor {
    (void)descriptor;
    return nil;
}

- (nullable id)newMotionEstimationPipelineWithDescriptor:(id)descriptor {
    (void)descriptor;
    return nil;
}

- (nullable id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function
    API_AVAILABLE(macos(26.0)) {
    if (!function) return nil;
    return [[NVMTLFunctionHandle alloc] initWithDevice:self
                                                  name:function.name
                                          functionType:function.functionType
                                         gpuResourceID:MTLResourceID{1}];
}

- (nullable id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTL4BinaryFunction>)function
    API_AVAILABLE(macos(26.0)) {
    if (!function) return nil;
    return [[NVMTLFunctionHandle alloc] initWithDevice:self
                                                  name:(function.name ? function.name : @"")
                                          functionType:function.functionType
                                         gpuResourceID:MTLResourceID{1}];
}

- (id)compiler {
    return self;
}

- (NSUInteger)compilerFlags {
    return 0;
}

- (char*)getComputeFunctionId:(const void*)script compilerOptions:(char**)options {
    (void)script;
    (void)options;
    return strdup("main0");
}

- (char*)getComputeFunctionId:(const void*)script function:(id)function {
    (void)script;
    if (function && [function respondsToSelector:@selector(name)]) {
        NSString* nm = [function name];
        if (nm) return strdup([nm UTF8String]);
    }
    return strdup("main0");
}

- (char**)newTranslatedDriverCompilerOptions:(id)options compilerOptionsSize:(uint64_t*)size {
    (void)options;
    char** arr = static_cast<char**>(calloc(1, sizeof(char*)));
    if (size) *size = 0;
    return arr;
}

- (void)freeTranslatedDriverCompilerOptions:(char**)options compilerOptionsSize:(uint64_t)size {
    if (!options) return;
    for (uint64_t i = 0; i < size; ++i) {
        free(options[i]);
    }
    free(options);
}

- (id)computeVariantWithCompilerOutput:(id)compilerOutput pipelineStatisticsOutput:(id)stats {
    return [[NVMTLComputeVariant alloc] initWithCompilerOutput:compilerOutput stats:stats];
}

- (NSUInteger)resourcePatchingTypeForResourceType:(NSUInteger)resourceType {
    (void)resourceType;
    return 0;
}

- (void)reserveResourceIndicesForResourceType:(NSUInteger)resourceType
                                      indices:(NSUInteger*)indices
                                   indexCount:(NSUInteger)indexCount {
    (void)resourceType;
    if (!indices) return;
    for (NSUInteger i = 0; i < indexCount; ++i) {
        indices[i] = i;
    }
}

- (void)receive:(id)message {
    (void)message;
}

// Metal 4 Device Entry Points (API_AVAILABLE(macos(26.0)))
- (nullable id<MTL4CommandQueue>)newMTL4CommandQueue API_AVAILABLE(macos(26.0)) {
    return [[NVMTL4Queue alloc] initWithDevice:self label:nil];
}

- (nullable id<MTL4CommandQueue>)newMTL4CommandQueueWithDescriptor:(MTL4CommandQueueDescriptor*)descriptor
                                                              error:(NSError**)error
    API_AVAILABLE(macos(26.0)) {
    if (error) *error = nil;
    (void)error;
    return [[NVMTL4Queue alloc] initWithDevice:self label:(descriptor ? descriptor.label : nil)];
}

- (nullable id<MTL4CommandAllocator>)newCommandAllocator API_AVAILABLE(macos(26.0)) {
    return [[NVMTL4Allocator alloc] initWithDevice:self label:nil];
}

- (nullable id<MTL4CommandAllocator>)newCommandAllocatorWithDescriptor:(MTL4CommandAllocatorDescriptor*)descriptor
                                                                 error:(NSError**)error
    API_AVAILABLE(macos(26.0)) {
    if (error) *error = nil;
    (void)error;
    return [[NVMTL4Allocator alloc] initWithDevice:self label:(descriptor ? descriptor.label : nil)];
}

- (nullable id<MTL4CommandBuffer>)newCommandBuffer API_AVAILABLE(macos(26.0)) {
    return [[NVMTL4CommandBuffer alloc] initWithDevice:self];
}

- (nullable id<MTL4ArgumentTable>)newArgumentTableWithDescriptor:(MTL4ArgumentTableDescriptor*)descriptor
                                                           error:(NSError**)error
    API_AVAILABLE(macos(26.0)) {
    if (error) *error = nil;
    (void)error;
    return [[NVMTL4ArgumentTable alloc] initWithDevice:self descriptor:descriptor];
}

- (nullable id<MTLTextureViewPool>)newTextureViewPoolWithDescriptor:(MTLResourceViewPoolDescriptor*)descriptor
                                                              error:(NSError**)error
    API_AVAILABLE(macos(26.0)) {
    if (error) *error = nil;
    (void)descriptor;
    if (error) *error = make_nvmtl_error(@"MTLTextureViewPool not supported", 90);
    return nil;
}

- (nullable id<MTL4Compiler>)newCompilerWithDescriptor:(MTL4CompilerDescriptor*)descriptor
                                                 error:(NSError**)error
    API_AVAILABLE(macos(26.0)) {
    if (error) *error = nil;
    (void)error;
    return [[NVMTL4Compiler alloc] initWithDevice:self descriptor:descriptor];
}

- (id<MTL4PipelineDataSetSerializer>)newPipelineDataSetSerializerWithDescriptor:(MTL4PipelineDataSetSerializerDescriptor*)descriptor
    API_AVAILABLE(macos(26.0)) {
    (void)descriptor;
    return [[NVMTL4PipelineDataSetSerializer alloc] init];
}

- (uint64_t)peerGroupID { return 0; }
- (uint32_t)peerIndex { return 0; }
- (uint32_t)peerCount { return 0; }

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-implementations"
- (nullable id<MTLIOFileHandle>)newIOHandleWithURL:(NSURL*)url error:(NSError**)error {
    if (error) *error = nil;
    return [self newIOFileHandleWithURL:url error:error];
}

- (nullable id<MTLIOFileHandle>)newIOHandleWithURL:(NSURL*)url
                                 compressionMethod:(MTLIOCompressionMethod)compressionMethod
                                             error:(NSError**)error {
    if (error) *error = nil;
    return [self newIOFileHandleWithURL:url compressionMethod:compressionMethod error:error];
}
#pragma clang diagnostic pop

- (nullable id<MTLIOFileHandle>)newIOFileHandleWithURL:(NSURL*)url
                                                 error:(NSError**)error API_AVAILABLE(macos(14.0)) {
    if (error) *error = nil;
    (void)url;
    if (error) *error = make_nvmtl_error(@"MTLIOFileHandle unsupported", 91);
    return nil;
}

- (nullable id<MTLIOFileHandle>)newIOFileHandleWithURL:(NSURL*)url
                                     compressionMethod:(MTLIOCompressionMethod)compressionMethod
                                                 error:(NSError**)error API_AVAILABLE(macos(14.0)) {
    if (error) *error = nil;
    (void)url;
    (void)compressionMethod;
    if (error) *error = make_nvmtl_error(@"MTLIOFileHandle compressed unsupported", 92);
    return nil;
}

- (nullable id<MTLIOCommandQueue>)newIOCommandQueueWithDescriptor:(MTLIOCommandQueueDescriptor*)descriptor
                                                            error:(NSError**)error API_AVAILABLE(macos(13.0)) {
    if (error) *error = nil;
    (void)descriptor;
    if (error) *error = make_nvmtl_error(@"MTLIOCommandQueue unsupported", 93);
    return nil;
}

- (nullable id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:(MTLIndirectCommandBufferDescriptor*)descriptor
                                                                     maxCount:(NSUInteger)maxCount
                                                                      options:(MTLResourceOptions)options {
    return [self newIndirectCommandBufferWithDescriptor:descriptor maxCommandCount:maxCount options:options];
}

@end
