#import "za_driver_state.hpp"

#import <mach/mach.h>
#import <os/lock.h>

@interface NVMTLSharedEventHandle : MTLSharedEventHandle {
@public
    uint64_t _globalID;
    NSString *_handleLabel;
}
- (instancetype)initWithGlobalID:(uint64_t)globalID label:(NSString *)label;
@end

@implementation NVMTLSharedEventHandle

+ (BOOL)supportsSecureCoding {
    return YES;
}

- (instancetype)initWithGlobalID:(uint64_t)globalID label:(NSString *)label {
    self = [super init];
    if (self) {
        _globalID = globalID;
        _handleLabel = [label copy];
    }
    return self;
}

- (instancetype)initWithCoder:(NSCoder *)coder {
    self = [super init];
    if (self) {
        _globalID = static_cast<uint64_t>([coder decodeInt64ForKey:@"za_globalID"]);
        _handleLabel = [[coder decodeObjectOfClass:[NSString class] forKey:@"za_label"] copy];
    }
    return self;
}

- (void)encodeWithCoder:(NSCoder *)coder {
    [coder encodeInt64:static_cast<int64_t>(_globalID) forKey:@"za_globalID"];
    if (_handleLabel) {
        [coder encodeObject:_handleLabel forKey:@"za_label"];
    }
}

- (NSString *)label {
    return _handleLabel;
}

- (mach_port_t)eventPort {
    return MACH_PORT_NULL;
}

- (uint64_t)labelTraceID {
    return _globalID;
}

@end

@interface NVMTLSharedEventWaiterCtx : NSObject {
@public
    NVMTLSharedEvent *_event;
    dispatch_queue_t _queue;
    MTLSharedEventNotificationBlock _block;
}
@end

@implementation NVMTLSharedEventWaiterCtx
@end

static void za_objc_shared_event_waiter_cb(void *ctx, uint64_t value) {
    if (!ctx) return;
    NVMTLSharedEventWaiterCtx *w = (__bridge_transfer NVMTLSharedEventWaiterCtx *)ctx;
    MTLSharedEventNotificationBlock blk = w->_block;
    NVMTLSharedEvent *ev = w->_event;
    dispatch_queue_t q = w->_queue;
    w->_block = nil;
    w->_event = nil;
    w->_queue = nil;

    if (!blk || !ev) return;
    if (q) {
        dispatch_async(q, ^{
            blk(ev, value);
        });
    } else {
        blk(ev, value);
    }
}

@implementation NVMTLEvent {
    NVMTLDevice *_device;
    zenada::ZaEventState *_state;
    NSString *_label;
    os_unfair_lock _labelLock;
    BOOL _enableBarrier;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaEventState *)state {
    self = [super init];
    if (self) {
        _device = device;
        _state = state;
        _label = nil;
        _labelLock = OS_UNFAIR_LOCK_INIT;
    }
    return self;
}

- (void)dealloc {
    if (_state) {
        zenada::ZaDeviceState *dev = _device ? [_device zaState] : nullptr;
        zenada::za_event_destroy(dev, _state);
        _state = nullptr;
    }
}

- (zenada::ZaEventState *)zaState {
    return _state;
}

- (id<MTLDevice>)device {
    return _device;
}

- (NSString *)label {
    os_unfair_lock_lock(&_labelLock);
    NSString *ret = _label;
    os_unfair_lock_unlock(&_labelLock);
    return ret;
}

- (void)setLabel:(NSString *)label {
    NSString *copied = [label copy];
    os_unfair_lock_lock(&_labelLock);
    _label = copied;
    os_unfair_lock_unlock(&_labelLock);
}

- (uint64_t)signaledValue {
    return _state ? _state->signaled_value.load(std::memory_order_acquire) : 0ULL;
}

- (void)setSignaledValue:(uint64_t)signaledValue {
    if (_state) {
        _state->signaled_value.store(signaledValue, std::memory_order_release);
    }
}

- (BOOL)enableBarrier {
    return _enableBarrier;
}

- (void)setEnableBarrier:(BOOL)enableBarrier {
    _enableBarrier = enableBarrier;
}

- (BOOL)supportsRollback {
    return NO;
}

@end

static inline uint64_t za_query_shared_event_value(zenada::ZaSharedEventState *st) noexcept {
    if (!st) return 0ULL;
    uint64_t cur = st->signaled_value.load(std::memory_order_acquire);
    zenada::ZaDeviceState *dev = st->dev;
    if (st->vk_semaphore != VK_NULL_HANDLE &&
        dev &&
        dev->vk_engine.vulkan_ready &&
        !dev->vk_engine.headless_fallback &&
        dev->vk_engine.device != nullptr &&
        dev->vk_engine.vk.vkGetSemaphoreCounterValue) {
        uint64_t vk_cur = 0;
        if (dev->vk_engine.vk.vkGetSemaphoreCounterValue(dev->vk_engine.device, st->vk_semaphore, &vk_cur) == VK_SUCCESS &&
            vk_cur > cur) {
            zenada::za_shared_event_wait(st, vk_cur, 0);
            cur = st->signaled_value.load(std::memory_order_acquire);
        }
    }
    return cur;
}

@implementation NVMTLSharedEvent {
    NVMTLDevice *_device;
    zenada::ZaSharedEventState *_state;
    NSString *_label;
    os_unfair_lock _labelLock;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaSharedEventState *)state {
    self = [super init];
    if (self) {
        _device = device;
        _state = state;
        _label = nil;
        _labelLock = OS_UNFAIR_LOCK_INIT;
    }
    return self;
}

- (void)dealloc {
    if (_state) {
        zenada::ZaDeviceState *dev = _device ? [_device zaState] : nullptr;
        zenada::za_shared_event_destroy(dev, _state);
        _state = nullptr;
    }
}

- (zenada::ZaSharedEventState *)zaState {
    return _state;
}

- (id<MTLDevice>)device {
    return _device;
}

- (NSString *)label {
    os_unfair_lock_lock(&_labelLock);
    NSString *ret = _label;
    os_unfair_lock_unlock(&_labelLock);
    return ret;
}

- (void)setLabel:(NSString *)label {
    NSString *copied = [label copy];
    os_unfair_lock_lock(&_labelLock);
    _label = copied;
    os_unfair_lock_unlock(&_labelLock);
}

- (uint64_t)signaledValue {
    return za_query_shared_event_value(_state);
}

- (void)setSignaledValue:(uint64_t)signaledValue {
    if (_state) {
        zenada::za_shared_event_signal(_state, signaledValue);
    }
}

- (void)notifyListener:(MTLSharedEventListener *)listener
               atValue:(uint64_t)value
                 block:(MTLSharedEventNotificationBlock)block {
    if (!_state || !block) return;

    dispatch_queue_t q = listener ? listener.dispatchQueue : nil;
    if (!q) {
        q = dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
    }

    NVMTLSharedEventWaiterCtx *ctx = [[NVMTLSharedEventWaiterCtx alloc] init];
    ctx->_event = self;
    ctx->_queue = q;
    ctx->_block = [block copy];

    void *rawCtx = (__bridge_retained void *)ctx;
    zenada::za_shared_event_add_waiter(_state, value, za_objc_shared_event_waiter_cb, rawCtx);

    if (_state->signaled_value.load(std::memory_order_acquire) < value &&
        _state->vk_semaphore != VK_NULL_HANDLE &&
        _state->dev &&
        _state->dev->vk_engine.vulkan_ready &&
        !_state->dev->vk_engine.headless_fallback) {
        NVMTLSharedEvent *retainedEvent = self;
        zenada::ZaSharedEventState *st = _state;
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            zenada::za_shared_event_wait(st, value, 10000);
            (void)retainedEvent;
        });
    }
}

- (MTLSharedEventHandle *)newSharedEventHandle {
    uint64_t gid = _state ? _state->global_id : 0ULL;
    return [[NVMTLSharedEventHandle alloc] initWithGlobalID:gid label:[self label]];
}

- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)milliseconds {
    if (!_state) return NO;
    return zenada::za_shared_event_wait(_state, value, milliseconds) ? YES : NO;
}

- (id)IOSurfaceSharedEvent {
    return nil;
}

- (BOOL)supportsRollback {
    return NO;
}

@end

@implementation NVMTLFence {
    NVMTLDevice *_device;
    zenada::ZaFenceState *_state;
    NSString *_label;
    os_unfair_lock _labelLock;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device state:(zenada::ZaFenceState *)state {
    self = [super init];
    if (self) {
        _device = device;
        _state = state;
        _label = nil;
        _labelLock = OS_UNFAIR_LOCK_INIT;
    }
    return self;
}

- (void)dealloc {
    if (_state) {
        zenada::ZaDeviceState *dev = _device ? [_device zaState] : nullptr;
        zenada::za_fence_destroy(dev, _state);
        _state = nullptr;
    }
}

- (zenada::ZaFenceState *)zaState {
    return _state;
}

- (id<MTLDevice>)device {
    return _device;
}

- (NSString *)label {
    os_unfair_lock_lock(&_labelLock);
    NSString *ret = _label;
    os_unfair_lock_unlock(&_labelLock);
    return ret;
}

- (void)setLabel:(NSString *)label {
    NSString *copied = [label copy];
    os_unfair_lock_lock(&_labelLock);
    _label = copied;
    os_unfair_lock_unlock(&_labelLock);
}

@end

@implementation NVMTLResidencySet {
    NVMTLDevice *_device;
    zenada::ZaResidencySetState *_state;
    NSString *_label;
    NSMutableSet<id<MTLAllocation>> *_allocations;
    os_unfair_lock _lock;
}

- (instancetype)initWithDevice:(NVMTLDevice *)device
                         state:(zenada::ZaResidencySetState *)state
                         label:(NSString *)label {
    self = [super init];
    if (self) {
        _device = device;
        _state = state;
        _label = [label copy];
        _allocations = [[NSMutableSet alloc] init];
        _lock = OS_UNFAIR_LOCK_INIT;
    }
    return self;
}

- (void)dealloc {
    if (_state) {
        zenada::ZaDeviceState *dev = _device ? [_device zaState] : nullptr;
        zenada::za_residency_set_destroy(dev, _state);
        _state = nullptr;
    }
}

- (zenada::ZaResidencySetState *)zaState {
    return _state;
}

- (id<MTLDevice>)device {
    return _device;
}

- (NSString *)label {
    return _label;
}

- (uint64_t)allocatedSize {
    os_unfair_lock_lock(&_lock);
    uint64_t sz = _state ? _state->total_bytes : 0ULL;
    os_unfair_lock_unlock(&_lock);
    return sz;
}

- (NSUInteger)allocationCount {
    os_unfair_lock_lock(&_lock);
    NSUInteger cnt = _allocations ? [_allocations count] : 0;
    os_unfair_lock_unlock(&_lock);
    return cnt;
}

- (NSArray<id<MTLAllocation>> *)allAllocations {
    os_unfair_lock_lock(&_lock);
    NSArray<id<MTLAllocation>> *arr = _allocations ? [_allocations allObjects] : @[];
    os_unfair_lock_unlock(&_lock);
    return arr;
}

- (BOOL)containsAllocation:(id<MTLAllocation>)anAllocation {
    if (!anAllocation) return NO;
    os_unfair_lock_lock(&_lock);
    BOOL found = NO;
    if (_state) {
        found = zenada::za_residency_set_contains(
            _state, reinterpret_cast<uintptr_t>((__bridge void *)anAllocation)) ? YES : NO;
    } else if (_allocations) {
        found = [_allocations containsObject:anAllocation];
    }
    os_unfair_lock_unlock(&_lock);
    return found;
}

- (void)addAllocation:(id<MTLAllocation>)allocation {
    if (!allocation) return;
    os_unfair_lock_lock(&_lock);
    [_allocations addObject:allocation];
    if (_state) {
        zenada::za_residency_set_add(_state, reinterpret_cast<uintptr_t>((__bridge void *)allocation));
    }
    os_unfair_lock_unlock(&_lock);
}

- (void)addAllocations:(const id<MTLAllocation> _Nonnull[])allocations count:(NSUInteger)count {
    if (!allocations || count == 0) return;
    os_unfair_lock_lock(&_lock);
    for (NSUInteger i = 0; i < count; ++i) {
        id<MTLAllocation> alloc = allocations[i];
        if (!alloc) continue;
        [_allocations addObject:alloc];
        if (_state) {
            zenada::za_residency_set_add(_state, reinterpret_cast<uintptr_t>((__bridge void *)alloc));
        }
    }
    os_unfair_lock_unlock(&_lock);
}

- (void)removeAllocation:(id<MTLAllocation>)allocation {
    if (!allocation) return;
    os_unfair_lock_lock(&_lock);
    [_allocations removeObject:allocation];
    if (_state) {
        zenada::za_residency_set_remove(_state, reinterpret_cast<uintptr_t>((__bridge void *)allocation));
    }
    os_unfair_lock_unlock(&_lock);
}

- (void)removeAllocations:(const id<MTLAllocation> _Nonnull[])allocations count:(NSUInteger)count {
    if (!allocations || count == 0) return;
    os_unfair_lock_lock(&_lock);
    for (NSUInteger i = 0; i < count; ++i) {
        id<MTLAllocation> alloc = allocations[i];
        if (!alloc) continue;
        [_allocations removeObject:alloc];
        if (_state) {
            zenada::za_residency_set_remove(_state, reinterpret_cast<uintptr_t>((__bridge void *)alloc));
        }
    }
    os_unfair_lock_unlock(&_lock);
}

- (void)removeAllAllocations {
    os_unfair_lock_lock(&_lock);
    [_allocations removeAllObjects];
    if (_state) {
        zenada::za_residency_set_clear(_state);
    }
    os_unfair_lock_unlock(&_lock);
}

- (void)commit {
    os_unfair_lock_lock(&_lock);
    uint64_t total = 0;
    for (id<MTLAllocation> obj in _allocations) {
        if ([obj respondsToSelector:@selector(allocatedSize)]) {
            total += static_cast<uint64_t>([obj allocatedSize]);
        }
    }
    if (_state) {
        _state->total_bytes = total;
        _state->committed = true;
    }
    os_unfair_lock_unlock(&_lock);
}

- (void)requestResidency {
    os_unfair_lock_lock(&_lock);
    if (_state) {
        _state->resident = true;
    }
    os_unfair_lock_unlock(&_lock);
}

- (void)endResidency {
    os_unfair_lock_lock(&_lock);
    if (_state) {
        _state->resident = false;
    }
    os_unfair_lock_unlock(&_lock);
}

@end
