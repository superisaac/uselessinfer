// The Objective-C side of the Metal backend: a C ABI over the few Metal calls the backend needs, so that metal.zig
// declares these functions itself (extern fn) and needs no translate-c. Every object handed to Zig is a retained
// reference (+1); the matching mtl_*_release gives it back to ARC. Compiled with -fobjc-arc.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

// ---- device ----------------------------------------------------------------------------------------------------

void *mtl_device_create(void) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    return (__bridge_retained void *)dev;
}

void mtl_release(void *obj) {
    if (obj) { id o = (__bridge_transfer id)obj; (void)o; }
}

size_t mtl_device_max_buffer_length(void *dev) {
    return (size_t)[(__bridge id<MTLDevice>)dev maxBufferLength];
}

size_t mtl_page_size(void) { return (size_t)getpagesize(); }

// GPU family probing: 7 = Apple7 (M1), 8 = Apple8 (M2), 9 = Apple9 (M3).
int mtl_device_supports_apple(void *dev, int family) {
    id<MTLDevice> d = (__bridge id<MTLDevice>)dev;
    switch (family) {
        case 7: return [d supportsFamily:MTLGPUFamilyApple7];
        case 8: return [d supportsFamily:MTLGPUFamilyApple8];
        case 9: return [d supportsFamily:MTLGPUFamilyApple9];
        default: return 0;
    }
}

void mtl_device_name(void *dev, char *out, size_t n) {
    const char *s = [[(__bridge id<MTLDevice>)dev name] UTF8String];
    strlcpy(out, s ? s : "", n);
}

void *mtl_queue_create(void *dev) {
    return (__bridge_retained void *)[(__bridge id<MTLDevice>)dev newCommandQueue];
}

// ---- buffers ---------------------------------------------------------------------------------------------------

// Shared storage, zero filled; untracked, because the backend orders everything through one serial encoder and syncs
// explicitly before the CPU looks at a result.
static const MTLResourceOptions kOptions = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;

void *mtl_buffer_create(void *dev, size_t bytes) {
    id<MTLBuffer> b = [(__bridge id<MTLDevice>)dev newBufferWithLength:bytes options:kOptions];
    return (__bridge_retained void *)b;
}

// Wrap host memory without copying it. `ptr` must be page aligned and `bytes` a multiple of the page size; NULL when
// Metal refuses.
void *mtl_buffer_wrap(void *dev, void *ptr, size_t bytes) {
    id<MTLBuffer> b = [(__bridge id<MTLDevice>)dev newBufferWithBytesNoCopy:ptr length:bytes options:kOptions deallocator:nil];
    return (__bridge_retained void *)b;
}

void *mtl_buffer_contents(void *buf) { return [(__bridge id<MTLBuffer>)buf contents]; }

size_t mtl_buffer_length(void *buf) { return (size_t)[(__bridge id<MTLBuffer>)buf length]; }

// ---- shader library and pipelines ------------------------------------------------------------------------------

static void copy_error(NSError *err, char *out, size_t n) {
    if (out && n) strlcpy(out, err ? [[err localizedDescription] UTF8String] : "unknown error", n);
}

// Compile MSL source at run time, with safe (non fast) math. NULL on failure, with the compiler's message in `err`.
void *mtl_library_create(void *dev, const char *src, size_t len, char *err, size_t err_len) {
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion3_1;
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
    } else {
        opts.fastMathEnabled = NO;
    }
    NSString *source = [[NSString alloc] initWithBytes:src length:len encoding:NSUTF8StringEncoding];
    NSError *e = nil;
    id<MTLLibrary> lib = [(__bridge id<MTLDevice>)dev newLibraryWithSource:source options:opts error:&e];
    if (!lib) copy_error(e, err, err_len);
    return (__bridge_retained void *)lib;
}

// A compute pipeline for the kernel `name`, specialized by `n_consts` int32 function constants given as (index, value) pairs.
void *mtl_pipeline_create(void *dev, void *library, const char *name, const int32_t *consts, size_t n_consts, char *err, size_t err_len) {
    id<MTLLibrary> lib = (__bridge id<MTLLibrary>)library;
    NSString *fname = [NSString stringWithUTF8String:name];
    NSError *e = nil;
    id<MTLFunction> fn;
    if (n_consts == 0) {
        fn = [lib newFunctionWithName:fname];
    } else {
        MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
        for (size_t i = 0; i < n_consts; i++) {
            int32_t v = consts[2 * i + 1];
            [cv setConstantValue:&v type:MTLDataTypeInt atIndex:consts[2 * i]];
        }
        fn = [lib newFunctionWithName:fname constantValues:cv error:&e];
    }
    if (!fn) { copy_error(e, err, err_len); return NULL; }
    id<MTLComputePipelineState> pso = [(__bridge id<MTLDevice>)dev newComputePipelineStateWithFunction:fn error:&e];
    if (!pso) copy_error(e, err, err_len);
    return (__bridge_retained void *)pso;
}

size_t mtl_pipeline_max_threads(void *pso) {
    return (size_t)[(__bridge id<MTLComputePipelineState>)pso maxTotalThreadsPerThreadgroup];
}

size_t mtl_pipeline_thread_width(void *pso) {
    return (size_t)[(__bridge id<MTLComputePipelineState>)pso threadExecutionWidth];
}

// ---- commands --------------------------------------------------------------------------------------------------

@interface MtlCmd : NSObject {
@public
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
}
@end
@implementation MtlCmd
@end

// A command buffer with one compute encoder. A serial encoder runs the dispatches in order, each seeing the memory the
// previous ones wrote; a concurrent one may overlap them, and only `mtl_cmd_barrier` orders what comes before it with
// what comes after (the buffers are untracked, so nothing else does). The buffers it uses are kept alive by the caller
// (unretained references), which syncs before freeing.
void *mtl_cmd_begin(void *queue, int concurrent) {
    MtlCmd *c = [MtlCmd new];
    c->cb = [(__bridge id<MTLCommandQueue>)queue commandBufferWithUnretainedReferences];
    c->enc = [c->cb computeCommandEncoderWithDispatchType:concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
    return (__bridge_retained void *)c;
}

// The dispatches encoded so far finish, and their writes to buffers are visible, before the ones encoded next start.
void mtl_cmd_barrier(void *cmd) {
    [((__bridge MtlCmd *)cmd)->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void mtl_cmd_set_pipeline(void *cmd, void *pso) {
    [((__bridge MtlCmd *)cmd)->enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
}

void mtl_cmd_set_buffer(void *cmd, void *buf, size_t offset, uint32_t index) {
    [((__bridge MtlCmd *)cmd)->enc setBuffer:(__bridge id<MTLBuffer>)buf offset:offset atIndex:index];
}

void mtl_cmd_set_bytes(void *cmd, const void *p, size_t n, uint32_t index) {
    [((__bridge MtlCmd *)cmd)->enc setBytes:p length:n atIndex:index];
}

void mtl_cmd_set_threadgroup_memory(void *cmd, size_t bytes, uint32_t index) {
    [((__bridge MtlCmd *)cmd)->enc setThreadgroupMemoryLength:bytes atIndex:index];
}

void mtl_cmd_dispatch(void *cmd, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz) {
    [((__bridge MtlCmd *)cmd)->enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

void mtl_cmd_commit(void *cmd) {
    MtlCmd *c = (__bridge MtlCmd *)cmd;
    [c->enc endEncoding];
    [c->cb commit];
}

// Wait for a committed command buffer. 0 when it completed, else the MTLCommandBufferStatus (with `err` set when
// Metal gave a reason).
int mtl_cmd_wait(void *cmd, char *err, size_t err_len) {
    MtlCmd *c = (__bridge MtlCmd *)cmd;
    [c->cb waitUntilCompleted];
    if (c->cb.status == MTLCommandBufferStatusCompleted) return 0;
    copy_error(c->cb.error, err, err_len);
    return (int)c->cb.status;
}

// Seconds the GPU spent on a completed command buffer.
double mtl_cmd_gpu_seconds(void *cmd) {
    MtlCmd *c = (__bridge MtlCmd *)cmd;
    return c->cb.GPUEndTime - c->cb.GPUStartTime;
}

// A monotonic clock in nanoseconds, for the backend's own accounting.
uint64_t mtl_now_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}
