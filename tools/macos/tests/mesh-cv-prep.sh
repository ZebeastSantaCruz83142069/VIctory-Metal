#!/bin/sh
# Exercise the bridge's scratch allocator under contention on a native Metal device.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/victory-mesh-cv.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

awk '
  /^struct cv_job \{/ { abi = 1 }
  abi {
    print
    if (/^_Static_assert\(sizeof\(struct cv_pool_info\)/) { abi = 0; found_abi = 1 }
    next
  }
  /^static const char \*CV_SOURCE =/ { source = 1 }
  source {
    print
    if (/";$/) { source = 0; found_source = 1 }
  }
  END { if (!found_abi || !found_source) exit 1 }
' "$here/../metal-bridge.sh" > "$tmp/cv-source.h"

xcrun clang -x objective-c -O2 -Wall -Wextra -Werror -fobjc-arc -mmacosx-version-min=15.0 \
  -framework Foundation -framework Metal -I"$tmp" -o "$tmp/mesh-cv-prep" - <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef unsigned long long u64;
#include "cv-source.h"

enum { JOBS = 513, RECORDS = 16 * JOBS, JOB_BUFFER = (RECORDS + 255) & ~255, OUTPUT = JOB_BUFFER + 64 * JOBS };

static unsigned groups(unsigned job)
{
    return job % 17 == 0 ? 0 : 1 + job % 23;
}

static unsigned stride(unsigned job)
{
    return job == 15 ? 0x100000 : 96 + (job % 5) * 68;
}

static BOOL check(id<MTLCommandQueue> queue, id<MTLComputePipelineState> prep, unsigned cap)
{
    id<MTLDevice> device = queue.device;
    id<MTLBuffer> scratch = [device newBufferWithLength:OUTPUT + JOBS * 64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> pool = [device newBufferWithLength:cap * 256 options:MTLResourceStorageModeShared];
    id<MTLBuffer> counters = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
    if (!scratch || !pool || !counters) return NO;
    memset(scratch.contents, 0, scratch.length);
    memset(counters.contents, 0, counters.length);
    uint8_t *bytes = scratch.contents;
    struct cv_job *jobs = (struct cv_job *)(bytes + JOB_BUFFER);
    for (unsigned i = 0; i < JOBS; ++i) {
        uint32_t *grid = (uint32_t *)(bytes + i * 16);
        grid[0] = groups(i);
        grid[1] = 1;
        grid[2] = 1;
        uint32_t out = OUTPUT + 64 * i;
        jobs[i] = (struct cv_job){
            .rec_gpu = scratch.gpuAddress + i * 16,
            .cargs_gpu = scratch.gpuAddress + out + 48,
            .vslot_gpu = scratch.gpuAddress + out + 40,
            .block = stride(i),
            .group_vertices = 6,
            .disp_off = out,
            .draw_off = out + 16,
        };
    }

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [encoder setComputePipelineState:prep];
    [encoder useResource:pool usage:MTLResourceUsageWrite];
    [encoder setBuffer:counters offset:0 atIndex:1];
    [encoder setBuffer:scratch offset:0 atIndex:2];
    for (unsigned first = 0; first < JOBS; first += 257) {
        unsigned count = MIN(257, JOBS - first);
        struct cv_pool_info info = {pool.gpuAddress, pool.length, count, {0}};
        [encoder setBuffer:scratch offset:JOB_BUFFER + first * sizeof(*jobs) atIndex:0];
        [encoder setBytes:&info length:sizeof(info) atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake((count + 63) / 64, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [encoder endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "Metal execution failed: %s\n", cb.error.localizedDescription.UTF8String ?: "unknown error");
        return NO;
    }

    BOOL occupied[8192] = {0};
    unsigned expected = 0, drawn = 0, rejected = 0, used = 0;
    for (unsigned i = 0; i < JOBS; ++i) {
        const uint32_t *out = (const uint32_t *)(bytes + jobs[i].disp_off);
        unsigned group_count = groups(i);
        if (group_count && i != 15) expected++;
        if (!out[0]) {
            if (out[4]) return NO;
            rejected += group_count != 0;
            continue;
        }
        const uint64_t *addresses = (const uint64_t *)(out + 10);
        unsigned units = (16 + group_count * stride(i) + 255) / 256;
        uint64_t offset = addresses[0] - pool.gpuAddress;
        if (out[0] != group_count || out[1] != 1 || out[2] != 1 || out[4] != group_count * 6 ||
            offset % 256 || offset >= pool.length || 256ull * units > pool.length - offset ||
            addresses[0] != addresses[1]) return NO;
        unsigned at = (unsigned)(offset / 256);
        for (unsigned unit = at; unit < at + units; ++unit) {
            if (occupied[unit]) return NO;
            occupied[unit] = YES;
        }
        const uint32_t *header = (const uint32_t *)((const uint8_t *)pool.contents + offset);
        if (header[0] != group_count || header[1] != 1 || header[2] != 1 || header[3] != 0) return NO;
        drawn++;
        used += units;
    }
    const uint32_t *ctr = counters.contents;
    return ctr[0] >= used && ctr[0] <= cap && ctr[1] == rejected && drawn > 0 &&
        (cap == 8192 ? drawn == expected && rejected == 1 : rejected > 1);
}

int main(void)
{
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@(CV_SOURCE) options:nil error:&error];
        id<MTLFunction> fn = [lib newFunctionWithName:@"cv_prep"];
        id<MTLComputePipelineState> prep = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (!queue || !prep) {
            fprintf(stderr, "Metal setup failed: %s\n", error.localizedDescription.UTF8String ?: "no device");
            return 1;
        }
        if (!check(queue, prep, 8192)) {
            fputs("Mesh prep lost a record that fit\n", stderr);
            return 1;
        }
        for (unsigned cap = 127; cap < 160; ++cap) {
            if (!check(queue, prep, cap)) {
                fprintf(stderr, "Invalid or overlapping mesh reservation at capacity %u\n", cap);
                return 1;
            }
        }
        printf("Mesh prep kept all regions disjoint at 34 capacities on %s\n", device.name.UTF8String);
    }
}
OBJC
"$tmp/mesh-cv-prep"
