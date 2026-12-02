// Residency microbenchmark for the native Metal plan (cherrypicker-ottco-native,
// "[native] Residency microbenchmark on 16/24/32 GB").
//
// Question: can title memory the size of the game's physical sections
// (0.71 + 0.185 + 6.09 GB) live in NoCopy Metal buffers on a 16 GB Mac,
// stay resident (not wired), and what do the GPU and the CPU pay when the
// rest of the machine needs memory too?
//
// Memory is made the two ways the title's is under Wine: private anonymous
// memory (VirtualAlloc) and a shared file mapping (sections, MapViewOfFile3:
// Wine backs them with a MAP_SHARED file). One NoCopy buffer per section, as
// the branch's "one canonical buffer per physical section" rule says.
//
// Build: clang -O2 -fobjc-arc -framework Metal -framework Foundation residency.m -o residency
//   (add -arch x86_64 for the Rosetta form victory.exe's dylib runs as)
// Run:   ./residency [--kind shared|private] [--sections 0.71,0.185,6.09]
//                    [--ballast GB] [--residency none|use|set] [--passes N]
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <mach/mach.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const size_t PAGE = 16384;

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

typedef struct {
    double footprint_gb, wired_gb, compressed_gb, free_gb, swap_gb;
    uint64_t swapouts, pageins, faults;
} Mem;

static Mem mem(void) {
    Mem m = {0};
    task_vm_info_data_t info;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &n) == KERN_SUCCESS)
        m.footprint_gb = info.phys_footprint / 1e9;
    vm_statistics64_data_t vs;
    n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vs, &n) == KERN_SUCCESS) {
        vm_size_t ps;
        host_page_size(mach_host_self(), &ps);
        m.wired_gb = vs.wire_count * (double)ps / 1e9;
        m.compressed_gb = vs.compressor_page_count * (double)ps / 1e9;
        m.free_gb = vs.free_count * (double)ps / 1e9;
        m.swapouts = vs.swapouts;
        m.pageins = vs.pageins;
        m.faults = vs.faults;
    }
    struct xsw_usage sw;
    size_t len = sizeof sw;
    if (sysctlbyname("vm.swapusage", &sw, &len, NULL, 0) == 0) m.swap_gb = sw.xsu_used / 1e9;
    return m;
}

static Mem base;
static void row(const char *phase, double ms) {
    Mem m = mem();
    printf("| %-28s | %9.1f | %6.2f | %+6.2f | %6.2f | %6.2f | %+6.2f | %8llu |\n", phase, ms,
           m.footprint_gb, m.wired_gb - base.wired_gb, m.compressed_gb, m.free_gb,
           m.swap_gb - base.swap_gb, (unsigned long long)(m.swapouts - base.swapouts));
    fflush(stdout);
}

// One thread per 16 KiB page: reads the CPU's word, writes it back + 1.
static NSString *const KERNEL =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void touch(device uint *b [[buffer(0)]], constant uint &words [[buffer(1)]],\n"
     "                  device atomic_uint *bad [[buffer(2)]], constant uint &expect [[buffer(3)]],\n"
     "                  uint i [[thread_position_in_grid]]) {\n"
     "  ulong w = ulong(i) * words;\n"
     "  uint v = b[w];\n"
     "  if (v != expect + uint(i)) atomic_fetch_add_explicit(bad, 1u, memory_order_relaxed);\n"
     "  b[w] = v + 1u;\n"
     "}\n";

static void *make(const char *kind, size_t len) {
    void *p;
    if (!strcmp(kind, "shared")) {
        char path[] = "/tmp/victory-residency-XXXXXX";
        int fd = mkstemp(path);
        if (fd < 0) { perror("mkstemp"); exit(1); }
        unlink(path);
        if (ftruncate(fd, (off_t)len) != 0) { perror("ftruncate"); exit(1); }
        p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
    } else {
        p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    }
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    return p;
}

// The CPU writes the page index into each page's first word, `add` on top.
static void cpu_fill(void *p, size_t len, uint32_t add) {
    for (size_t off = 0, i = 0; off < len; off += PAGE, i++) *(uint32_t *)((char *)p + off) = (uint32_t)i + add;
}
static size_t cpu_check(void *p, size_t len, uint32_t expect) {
    size_t bad = 0;
    for (size_t off = 0, i = 0; off < len; off += PAGE, i++)
        if (*(uint32_t *)((char *)p + off) != (uint32_t)i + expect) bad++;
    return bad;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *kind = "shared", *res = "none";
        char sections_arg[256] = "0.71,0.185,6.09";
        double ballast = 0;
        int passes = 3;
        for (int i = 1; i + 1 < argc; i += 2) {
            if (!strcmp(argv[i], "--kind")) kind = argv[i + 1];
            else if (!strcmp(argv[i], "--sections")) strncpy(sections_arg, argv[i + 1], sizeof sections_arg - 1);
            else if (!strcmp(argv[i], "--ballast")) ballast = atof(argv[i + 1]);
            else if (!strcmp(argv[i], "--residency")) res = argv[i + 1];
            else if (!strcmp(argv[i], "--passes")) passes = atoi(argv[i + 1]);
        }
        size_t lens[8];
        int count = 0;
        for (char *s = strtok(sections_arg, ","); s && count < 8; s = strtok(NULL, ","))
            lens[count++] = ((size_t)(atof(s) * 1e9) + PAGE - 1) / PAGE * PAGE;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        uint64_t memsize = 0;
        size_t ml = sizeof memsize;
        sysctlbyname("hw.memsize", &memsize, &ml, NULL, 0);
        double total = 0;
        for (int i = 0; i < count; i++) total += lens[i] / 1e9;
        printf("device %s, RAM %.0f GB, arch %s, kind %s, residency %s, sections %d = %.2f GB, ballast %.1f GB\n",
               dev.name.UTF8String, memsize / 1e9,
#if defined(__x86_64__)
               "x86_64 (Rosetta)",
#else
               "arm64",
#endif
               kind, res, count, total, ballast);
        printf("maxBufferLength %.2f GB, recommendedMaxWorkingSetSize %.2f GB\n\n", dev.maxBufferLength / 1e9,
               dev.recommendedMaxWorkingSetSize / 1e9);
        printf("| %-28s | %9s | %6s | %6s | %6s | %6s | %6s | %8s |\n", "phase", "ms", "foot", "wired", "compr",
               "free", "swap", "swapouts");
        printf("|------------------------------|-----------|--------|--------|--------|--------|--------|----------|\n");
        base = mem();
        row("start", 0);

        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:KERNEL options:nil error:&err];
        if (!lib) { fprintf(stderr, "kernel: %s\n", err.description.UTF8String); return 1; }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"touch"] error:&err];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> bad = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];

        void *mem_[8];
        double t = now_ms();
        for (int i = 0; i < count; i++) mem_[i] = make(kind, lens[i]);
        row("reserve", now_ms() - t);
        t = now_ms();
        for (int i = 0; i < count; i++) cpu_fill(mem_[i], lens[i], 0);
        row("CPU writes every page", now_ms() - t);

        id<MTLBuffer> bufs[8];
        t = now_ms();
        for (int i = 0; i < count; i++) {
            bufs[i] = [dev newBufferWithBytesNoCopy:mem_[i] length:lens[i]
                                            options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                        deallocator:nil];
            if (!bufs[i]) { fprintf(stderr, "NoCopy buffer %d (%.2f GB) refused\n", i, lens[i] / 1e9); return 1; }
        }
        row("NoCopy buffers made", now_ms() - t);

        id<MTLResidencySet> set = nil;
        if (!strcmp(res, "set")) {
            MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
            d.initialCapacity = count;
            set = [dev newResidencySetWithDescriptor:d error:&err];
            for (int i = 0; i < count; i++) [set addAllocation:bufs[i]];
            t = now_ms();
            [set commit];
            [set requestResidency];
            [q addResidencySet:set];
            row("residency set requested", now_ms() - t);
        }

        __block uint32_t expect = 0;
        NSMutableArray<id<MTLBuffer>> *all = [NSMutableArray new];
        for (int i = 0; i < count; i++) [all addObject:bufs[i]];
        size_t *lensp = lens;
        // One command buffer touching every page of every section.
        double (^gpu)(void) = ^double {
            *(uint32_t *)bad.contents = 0;
            double t0 = now_ms();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pso];
            uint32_t words = PAGE / 4;
            [e setBytes:&words length:4 atIndex:1];
            [e setBuffer:bad offset:0 atIndex:2];
            [e setBytes:&expect length:4 atIndex:3];
            for (int i = 0; i < count; i++) {
                if (!strcmp(res, "use")) [e useResource:all[i] usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [e setBuffer:all[i] offset:0 atIndex:0];
                NSUInteger pages = lensp[i] / PAGE;
                [e dispatchThreads:MTLSizeMake(pages, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) fprintf(stderr, "GPU error: %s\n", cb.error.description.UTF8String);
            double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
            double wall = now_ms() - t0;
            uint32_t b = *(uint32_t *)bad.contents;
            if (b) printf("  !! GPU saw %u pages with the wrong value\n", b);
            expect += 1;
            printf("  (GPU busy %.1f ms of %.1f ms)\n", gpu_ms, wall);
            return wall;
        };

        for (int p = 0; p < passes; p++) {
            char name[64];
            snprintf(name, sizeof name, "GPU pass %d", p + 1);
            row(name, gpu());
        }
        t = now_ms();
        size_t wrong = 0;
        for (int i = 0; i < count; i++) wrong += cpu_check(mem_[i], lens[i], expect);
        row(wrong ? "CPU check: WRONG" : "CPU sees GPU writes", now_ms() - t);

        if (ballast > 0) {
            // Another program's memory: the CPU writes all of it, so the system
            // must find room by compressing or swapping something.
            size_t blen = (size_t)(ballast * 1e9) / PAGE * PAGE;
            t = now_ms();
            char *b = mmap(NULL, blen, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            for (size_t off = 0; off < blen; off += 4096) b[off] = (char)off | 1;
            row("ballast written", now_ms() - t);
            for (int p = 0; p < passes; p++) {
                char name[64];
                snprintf(name, sizeof name, "GPU pass %d under pressure", p + 1);
                row(name, gpu());
            }
            t = now_ms();
            wrong = 0;
            for (int i = 0; i < count; i++) wrong += cpu_check(mem_[i], lens[i], expect);
            row(wrong ? "CPU check: WRONG" : "CPU check under pressure", now_ms() - t);
            t = now_ms();
            for (size_t off = 0; off < blen; off += 4096) b[off] ^= 1;
            row("ballast written again", now_ms() - t);
            row("GPU pass after ballast", gpu());
            munmap(b, blen);
        }
        printf("\nfoot = this process's footprint, wired/swap = change since start (GB), compr/free = whole system (GB)\n");
    }
    return 0;
}
