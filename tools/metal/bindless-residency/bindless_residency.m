// Probe 5 of docs/metal/BINDING_SYNC.md §4: residency for bindless reads.
//
// MSC shaders reach title memory only through GPU addresses in the heap
// argument buffer, never through bound buffers. So Metal doesn't know which
// NoCopy buffers a dispatch touches. This probe makes N NoCopy buffers over
// anonymous memory (VirtualAlloc-like, 256 KiB each), writes their gpuAddress
// into a table, and runs one dispatch per frame that reads and writes every
// buffer through the table, with three ways of telling Metal about them:
//
//   none  nothing: are the buffers resident anyway, does anything fault?
//   use   [encoder useResources:count:usage:] with all N, every frame
//   set   one MTLResidencySet with all N, committed once, added to the queue
//
// Each mode gets fresh buffers, so one mode can't make the next one's resident.
// Build and run: tools/metal/bindless-residency/run.sh [N...]   (default 1024 4096 8192)
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static NSString *const KERNEL = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct Ptr { device uint *p; };\n"
"kernel void gather(device const Ptr *ptrs [[buffer(0)]], device uint *out [[buffer(1)]],\n"
"                   constant uint &words [[buffer(2)]], constant uint &n [[buffer(3)]],\n"
"                   constant uint &frame [[buffer(4)]], uint i [[thread_position_in_grid]]) {\n"
"    if (i >= n) return;\n"
"    device uint *p = ptrs[i].p;\n"
"    out[i] = p[0] + p[words - 1];\n"
"    p[1] = i ^ frame;\n"
"}\n";

enum { WORDS = (256 << 10) / 4, FRAMES = 30 };

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> gather_pipe;

typedef struct {
    double make_ms, set_ms, encode_ms, encode_max_ms, gpu_ms, frame_ms;
    uint32_t bad_reads, bad_writes, failed;
    char err[160];
} Result;

static Result run(int mode, uint32_t n) {
    Result r = {0};
    size_t len = WORDS * 4;
    uint8_t *mem = mmap(NULL, len * n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (mem == MAP_FAILED) { r.failed = 1; snprintf(r.err, sizeof r.err, "mmap failed"); return r; }
    double t0 = now_ms();
    NSMutableArray<id<MTLBuffer>> *bufs = [NSMutableArray arrayWithCapacity:n];
    id<MTLBuffer> table = [dev newBufferWithLength:n * 8 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    uint64_t *addr = table.contents;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t *w = (uint32_t *)(mem + (size_t)i * len);
        w[0] = i; w[WORDS - 1] = i * 3; w[1] = 0xFFFFFFFFu;
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:w length:len
                                                options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                            deallocator:nil];
        [bufs addObject:b];
        addr[i] = b.gpuAddress;
    }
    r.make_ms = now_ms() - t0;
    id<MTLResidencySet> set = nil;
    if (mode == 2) {
        if (@available(macOS 15.0, *)) {
            t0 = now_ms();
            MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
            d.initialCapacity = n + 1;
            NSError *err = nil;
            set = [dev newResidencySetWithDescriptor:d error:&err];
            if (!set) { r.failed = 1; snprintf(r.err, sizeof r.err, "%s", err.localizedDescription.UTF8String); return r; }
            id<MTLAllocation> __unsafe_unretained *allocs = (id<MTLAllocation> __unsafe_unretained *)calloc(n, sizeof(id));
            for (uint32_t i = 0; i < n; i++) allocs[i] = bufs[i];
            [set addAllocations:allocs count:n];
            free(allocs);
            [set commit];
            [set requestResidency];
            [queue addResidencySet:set];
            r.set_ms = now_ms() - t0;
        }
    }
    id<MTLBuffer> out = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
    id<MTLResource> __unsafe_unretained *res = (id<MTLResource> __unsafe_unretained *)calloc(n, sizeof(id));
    for (uint32_t i = 0; i < n; i++) res[i] = bufs[i];
    uint32_t words = WORDS;
    double gpu = 0, frame_total = 0;
    for (uint32_t f = 1; f <= FRAMES; f++) {
        memset(out.contents, 0, n * 4);
        double fs = now_ms();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        double es = now_ms();
        if (mode == 1) [e useResources:res count:n usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [e setComputePipelineState:gather_pipe];
        [e setBuffer:table offset:0 atIndex:0];
        [e setBuffer:out offset:0 atIndex:1];
        [e setBytes:&words length:4 atIndex:2];
        [e setBytes:&n length:4 atIndex:3];
        [e setBytes:&f length:4 atIndex:4];
        [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding];
        double enc = now_ms() - es;
        r.encode_ms += enc;
        if (enc > r.encode_max_ms) r.encode_max_ms = enc;
        [cb commit];
        [cb waitUntilCompleted];
        frame_total += now_ms() - fs;
        if (cb.status != MTLCommandBufferStatusCompleted) {
            r.failed++;
            if (!r.err[0]) snprintf(r.err, sizeof r.err, "%s", cb.error.localizedDescription.UTF8String);
            continue;
        }
        gpu += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        const uint32_t *o = out.contents;
        for (uint32_t i = 0; i < n; i++) {
            r.bad_reads += o[i] != i * 4;
            r.bad_writes += ((uint32_t *)(mem + (size_t)i * len))[1] != (i ^ f);
        }
    }
    free(res);
    r.encode_ms /= FRAMES;
    r.gpu_ms = gpu / FRAMES;
    r.frame_ms = frame_total / FRAMES;
    if (set) {
        if (@available(macOS 15.0, *)) { [queue removeResidencySet:set]; [set endResidency]; }
    }
    bufs = nil;
    munmap(mem, len * n);
    return r;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:KERNEL options:nil error:&err];
        if (!lib) { fprintf(stderr, "%s\n", err.description.UTF8String); return 1; }
        gather_pipe = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gather"] error:&err];
        int translated = 0;
        size_t sz = sizeof translated;
        sysctlbyname("sysctl.proc_translated", &translated, &sz, NULL, 0);
        printf("bindless_residency on %s, %s, 256 KiB NoCopy buffers over anonymous memory, %d frames each\n",
               dev.name.UTF8String, translated ? "x86_64 under Rosetta" : "native arm64", FRAMES);
        uint32_t ns[16] = {1024, 4096, 8192};
        int count = 3;
        if (argc > 1) { count = 0; for (int i = 1; i < argc && count < 16; i++) ns[count++] = (uint32_t)atoi(argv[i]); }
        const char *names[] = {"none", "use", "set"};
        printf("%6s %5s %9s %8s %10s %10s %8s %9s %6s %7s %6s\n", "N", "mode", "make ms", "set ms", "encode ms",
               "enc max", "GPU ms", "frame ms", "bad rd", "bad wr", "fail");
        for (int k = 0; k < count; k++) {
            for (int mode = 0; mode < 3; mode++) {
                @autoreleasepool {
                    Result r = run(mode, ns[k]);
                    printf("%6u %5s %9.1f %8.2f %10.3f %10.3f %8.3f %9.3f %6u %7u %6u %s\n", ns[k], names[mode], r.make_ms,
                           r.set_ms, r.encode_ms, r.encode_max_ms, r.gpu_ms, r.frame_ms, r.bad_reads, r.bad_writes,
                           r.failed, r.err);
                }
            }
        }
    }
    return 0;
}
