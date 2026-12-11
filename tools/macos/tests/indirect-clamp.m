// Run with indirect-clamp.sh on a Mac with Metal.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint64_t u64;
#include "clamp.h"

enum { limit = 1 << 27, max_jobs = 75, jobs_offset = 256, output_stride = 64 };

struct sample {
    uint32_t kind;
    int count; // -1: no count buffer
    uint32_t widest, vertices;
    uint32_t input[5], expected[8], cost;
};

static const struct sample cases[] = {
    {0, -1, 0, 0, {12, 2, 5, 7}, {12, 2, 5, 7, 0}, 24},
    {1, 1, 0, 0, {11, 3, 5, 0xfffffffc, 7}, {11, 3, 5, 0xfffffffc, 7}, 33},
    {2, 1, 80000, 0, {80000, 1, 1}, {80000, 1, 1}, 80000 * 64},
    {2, -1, 80000, 0, {80001, 1, 1}, {65535, 1, 1}, 65535 * 64},
    {2, 1, 65535, 0, {65535, 17, 1}, {0}, 0},
    {3, 1, 0, 0, {3, 2, 4}, {3, 1, 1}, 3 * 128},
    {4, -1, 0, 4, {11, 3, 6, 9}, {11, 3, 6, 9, 0, 3, 3, 1}, 33},
    {5, 3, 0, 8, {18, 2, 12, 0xfffffffa, 8}, {18, 2, 12, 0xfffffffa, 8, 3, 2, 1}, 36},
    {5, 0, 0, 8, {18, 2, 12, 15, 8}, {0}, 0},
    {2, 0, 10, 0, {8, 3, 1}, {0}, 0},
    {4, 1, 0, 0, {8, 1, 2, 3}, {8, 1, 2, 3, 0, 0, 0, 0}, 8},
    {5, 1, 0, 4, {10, 0, 3, 4, 5}, {10, 0, 3, 4, 5, 0, 0, 0}, 0},
    {0, -1, 0, 0, {0xffffffff, 0xffffffff, 3, 4}, {1 << 24, 4, 3, 4, 0}, 1 << 26},
};

static const struct sample *sample_at(unsigned index)
{
    // Cross two 32-lane execution widths, ending in a partial group. The
    // expensive limit fixtures occur only once, so all normal jobs fit.
    return index < sizeof(cases) / sizeof(cases[0]) ? &cases[index] : &cases[index % 2];
}

static void check_words(const char *kernel, const char *test, BOOL stats, const char *buffer,
                        const uint32_t *got, const uint32_t *want, NSUInteger bytes)
{
    for (NSUInteger i = 0; i < bytes / sizeof(*got); i++) {
        if (got[i] != want[i]) {
            fprintf(stderr, "%s [%s, stats %s]: %s byte %zu got %#x, expected %#x\n",
                    kernel, test, stats ? "on" : "off", buffer, (size_t)(i * 4), got[i], want[i]);
            exit(1);
        }
    }
}

static void run(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline,
                BOOL single, BOOL stats, unsigned n, uint32_t start, const char *test)
{
    const unsigned output_base = jobs_offset + n * sizeof(struct clamp_job) + 64;
    const unsigned length = output_base + n * output_stride + 64;
    id<MTLBuffer> scratch = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
    id<MTLBuffer> counts = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> input = [device newBufferWithLength:n * 64 options:MTLResourceStorageModeShared];
    if (!scratch || !counts || !input) abort();
    memset(scratch.contents, 0xa5, length);
    memset(counts.contents, 0xa5, counts.length);
    memset(input.contents, 0xa5, input.length);
    *(uint32_t *)scratch.contents = start;
    uint8_t *bytes = scratch.contents;
    struct clamp_job *jobs = (struct clamp_job *)(bytes + jobs_offset);
    const uint32_t stats_seed = 0xa5a5a5a5;
    uint32_t want_stats[16];
    for (unsigned k = 0; k < 16; k++) want_stats[k] = stats_seed;

    for (unsigned j = 0; j < n; j++) {
        const struct sample *s = sample_at(j);
        unsigned slot = 64 * j;
        uint8_t *arg = (uint8_t *)input.contents + slot;
        memcpy(arg + 8, s->input, sizeof(s->input));
        *(uint32_t *)(arg + 48) = (uint32_t)s->count;
        jobs[j] = (struct clamp_job){
            .in_gpu = input.gpuAddress + slot + 8,
            .count_gpu = s->count < 0 ? 0 : input.gpuAddress + slot + 48,
            .out_off = output_base + output_stride * j,
            .kind = s->kind, .stride = 32, .records = 1,
            .counted = s->count >= 0, .widest = s->widest, .vertices = s->vertices,
        };
    }
    // The whole scratch allocation is compared: budget, jobs, output words,
    // padding between jobs and both end guards.
    NSMutableData *expected = [NSMutableData dataWithBytes:bytes length:length];
    uint32_t *budget = expected.mutableBytes;
    for (unsigned j = 0; j < n; j++) {
        const struct sample *s = sample_at(j);
        uint32_t *out = (uint32_t *)((uint8_t *)expected.mutableBytes + jobs[j].out_off);
        memcpy(out, s->expected, (s->kind >= 4 ? 8 : 5) * sizeof(*out));
        // Each multi-job scenario has enough remaining budget for all jobs or
        // none. Only single-job scenarios test the exact admission boundary.
        BOOL reject = s->cost > limit - MIN(*budget, (uint32_t)limit);
        if (reject) {
            out[0] = 0;
            if (s->kind >= 4) out[5] = out[6] = out[7] = 0;
        } else {
            *budget += s->cost;
        }
        if (stats) {
            want_stats[2 * s->kind]++;
            want_stats[2 * s->kind + 1] += reject || !s->cost;
        }
    }
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    [e setComputePipelineState:pipeline];
    [e setBuffer:scratch offset:jobs_offset atIndex:0];
    [e setBuffer:scratch offset:0 atIndex:1];
    [e setBuffer:scratch offset:0 atIndex:2];
    if (stats) [e setBuffer:counts offset:0 atIndex:3];
    [e useResource:input usage:MTLResourceUsageRead];
    MTLSize grid = MTLSizeMake(n, 1, 1);
    if (single) {
        [e dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
    } else {
        [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    [e endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "GPU failed: %s\n", cmd.error.localizedDescription.UTF8String);
        exit(1);
    }
    const char *name = single ? "clamp_single" : "clamp_batch";
    check_words(name, test, stats, "scratch", scratch.contents, expected.bytes, length);
    check_words(name, test, stats, "stats", counts.contents, want_stats, counts.length);
}

int main(void)
{
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) { fprintf(stderr, "A Metal device is required\n"); return 1; }
        for (unsigned stats = 0; stats <= 1; stats++) {
            NSError *error = nil;
            MTLCompileOptions *options = [MTLCompileOptions new];
            if (stats) options.preprocessorMacros = @{@"CLAMP_STATS": @"1"};
            id<MTLLibrary> library = [device newLibraryWithSource:@(CLAMP_SOURCE) options:options error:&error];
            if (!library) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
            for (unsigned single = 0; single <= 1; single++) {
                NSString *name = single ? @"clamp_single" : @"clamp_batch";
                id<MTLFunction> fn = [library newFunctionWithName:name];
                if (!fn) { fprintf(stderr, "%s is missing\n", name.UTF8String); return 1; }
                id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
                if (!pipeline) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
                run(device, queue, pipeline, single, stats, max_jobs, 64, "mixed");
                run(device, queue, pipeline, single, stats, max_jobs, limit + 1, "exhausted");
                run(device, queue, pipeline, single, stats, 1, limit - cases[0].cost, "exact fit");
                run(device, queue, pipeline, single, stats, 1, limit - cases[0].cost + 1, "one short");
            }
        }
        printf("Indirect clamp kernels matched expected commands, budgets, stats and scratch guards on %s\n",
               device.name.UTF8String);
    }
    return 0;
}
