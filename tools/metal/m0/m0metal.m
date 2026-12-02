// M0: our own Metal code inside the Wine process. Loaded with DYLD_INSERT_LIBRARIES.
// Active only when VICTORY_M0_BOX names a file; the PE side writes "<addr> <token>" there.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include "m0.h"

static uint64_t now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static int readable(uint64_t addr, uint64_t len) {
    mach_vm_address_t a = addr; mach_vm_size_t sz = 0; natural_t depth = 0;
    vm_region_submap_info_data_64_t info; mach_msg_type_number_t n = VM_REGION_SUBMAP_INFO_COUNT_64;
    if (mach_vm_region_recurse(mach_task_self(), &a, &sz, &depth, (vm_region_recurse_info_t)&info, &n) != KERN_SUCCESS) return 0;
    return a <= addr && addr + len <= a + sz && (info.protection & VM_PROT_READ) && (info.protection & VM_PROT_WRITE);
}

static const char *SRC =
    "#include <metal_stdlib>\nusing namespace metal;\n"
    "kernel void k(device uint *b [[buffer(0)]], device atomic_uint *bad [[buffer(1)]],\n"
    "              constant uint &seed [[buffer(2)]], constant uint &n [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n"
    "  if (i >= n) return;\n"
    "  uint e = (i * 2654435761u) ^ seed;\n"
    "  if (b[i] != e) atomic_fetch_add_explicit(bad, 1u, memory_order_relaxed);\n"
    "  b[i] = e * 3u + 1u;\n}\n";

static void serve(struct m0_box *box) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(SRC) options:nil error:&err];
        id<MTLComputePipelineState> pso = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:&err] : nil;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> bad = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        NSMutableDictionary<NSNumber *, id<MTLBuffer>> *bufs = [NSMutableDictionary new];
        uint32_t next = 1;
        fprintf(stderr, "m0metal: serving box %p on %s, pipeline %s\n", (void *)box, dev.name.UTF8String, pso ? "ok" : err.localizedDescription.UTF8String);
        uint32_t seen = box->ack;
        for (;;) {
            while (box->req == seen) { /* spin briefly, then nap */
                for (int s = 0; s < 2000 && box->req == seen; s++) __asm__ volatile("pause");
                if (box->req == seen) usleep(50);
            }
            seen = box->req;
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            @autoreleasepool {
                uint64_t t = now();
                box->result = 0; box->msg[0] = 0;
                switch (box->op) {
                case M0_PING: break;
                case M0_MAKE: {
                    id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void *)box->addr length:box->len
                                                           options:MTLResourceStorageModeShared deallocator:nil];
                    if (!b) { box->result = -1; snprintf(box->msg, sizeof box->msg, "newBufferWithBytesNoCopy returned nil"); break; }
                    if ((uint64_t)b.contents != box->addr) { box->result = -2; snprintf(box->msg, sizeof box->msg, "contents %p != addr", b.contents); }
                    box->id = next; bufs[@(next++)] = b;
                    break;
                }
                case M0_RUN: {
                    id<MTLBuffer> b = bufs[@(box->id)];
                    if (!b || !pso) { box->result = -1; snprintf(box->msg, sizeof box->msg, "no buffer or pipeline"); break; }
                    uint32_t n = (uint32_t)((box->len ? box->len : b.length) / 4), seed = box->seed;
                    *(uint32_t *)bad.contents = 0;
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:pso];
                    [e setBuffer:b offset:0 atIndex:0]; [e setBuffer:bad offset:0 atIndex:1];
                    [e setBytes:&seed length:4 atIndex:2]; [e setBytes:&n length:4 atIndex:3];
                    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (cb.error) { box->result = -3; snprintf(box->msg, sizeof box->msg, "%s", cb.error.localizedDescription.UTF8String); }
                    box->bad = *(uint32_t *)bad.contents;
                    break;
                }
                case M0_FREE: [bufs removeObjectForKey:@(box->id)]; break;
                default: box->result = -9; snprintf(box->msg, sizeof box->msg, "unknown op %u", box->op);
                }
                box->ns = now() - t;
            }
            __atomic_thread_fence(__ATOMIC_RELEASE);
            box->ack = seen;
        }
    }
}

static void *watch(void *path) {
    for (int tries = 0; tries < 20 * 600; tries++) { /* up to 10 minutes */
        FILE *f = fopen(path, "r");
        if (f) {
            unsigned long long a = 0, tok = 0;
            int ok = fscanf(f, "%llx %llx", &a, &tok) == 2;
            fclose(f);
            if (ok && tok == M0_TOKEN && readable(a, sizeof(struct m0_box)) && ((struct m0_box *)a)->token == M0_TOKEN) {
                char claimed[1100]; snprintf(claimed, sizeof claimed, "%s.claimed", (char *)path);
                rename(path, claimed);
                serve((struct m0_box *)a);
            }
        }
        usleep(50000);
    }
    return NULL;
}

__attribute__((constructor)) static void start(void) {
    const char *path = getenv("VICTORY_M0_BOX");
    const char *prog = getprogname();
    if (!path || (prog && strstr(prog, "wineserver"))) return;
    pthread_t t;
    pthread_create(&t, NULL, watch, strdup(path));
    pthread_detach(t);
}
