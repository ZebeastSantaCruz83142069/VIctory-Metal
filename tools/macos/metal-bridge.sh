#!/bin/sh
# Builds the bridge to Metal for VICTORY_GPU=metal (crates/victory-gpu/src/metal):
#   tools/macos/metal-bridge.sh OUTPUT_DIR WINDOWS_CC
# It writes OUTPUT_DIR/x86_64-unix/victory_metal.so, an x86_64 macOS library
# that calls Metal, and OUTPUT_DIR/x86_64-windows/victory_metal.dll, a PE stub
# marked as a Wine builtin DLL. Wine loads the stub with the library as its
# unix side when OUTPUT_DIR is on WINEDLLPATH. VIctory loads the stub by its
# full path (VICTORY_METAL_DLL) or from beside victory.exe; Wine then loads
# the WINEDLLPATH copy and binds the library to it.
#
# WINDOWS_CC is the llvm-mingw clang for x86_64-w64-mingw32. The sources are
# kept here because the repository's asset policy allows shell scripts but
# not C or Objective-C files. The library is x86_64 because victory.exe runs
# under Rosetta: one process, one architecture. macOS 15 is the floor: the
# backend keeps all its memory resident through one MTLResidencySet.
set -e
out="$1"
cc="$2"
[ -n "$out" ] && [ -n "$cc" ] || { echo "usage: $0 OUTPUT_DIR WINDOWS_CC" >&2; exit 2; }
mkdir -p "$out/x86_64-unix" "$out/x86_64-windows"
so="$out/x86_64-unix/victory_metal.so"
dll="$out/x86_64-windows/victory_metal.dll"

/usr/bin/clang -arch x86_64 -mmacosx-version-min=15.0 -O2 -g -fobjc-arc -fvisibility=hidden \
    -Wall -Wno-unused-function -dynamiclib -install_name @rpath/victory_metal.so -o "$so" \
    -x objective-c - -framework Metal -framework MetalFX -framework QuartzCore -framework Foundation -framework AppKit <<'OBJC'
// The unix side of VIctory's Metal backend. Wine calls these entries from
// victory.exe through ntdll's __wine_unix_call with one argument pointer, on
// the calling thread's unix stack (1 MiB). Every argument struct holds only
// 64-bit words and byte arrays, so Win64 and SysV lay it out alike; the Rust
// side (crates/victory-gpu/src/metal/bridge.rs) declares the same structs.
//
// Objects are handed to the PE side as handles: a retained pointer as a
// 64-bit word, released by the release entry. Both halves share one address
// space, so the PE side's memory (command streams, argument bytes, uploads)
// is read here in place.
#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
#define VICTORY_HAVE_MFX_FG 1
#else
#define VICTORY_HAVE_MFX_FG 0
#endif
#import <objc/message.h>
#import <QuartzCore/QuartzCore.h>
#import <QuartzCore/CAMetalLayer.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <math.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

typedef uint32_t NTSTATUS;
typedef uint64_t u64;

// Raised whenever an entry, an argument struct or a stream command changes.
#define ABI 28

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLSharedEvent> event;
// Every resource is untracked, so Metal orders nothing by itself: every
// encoder waits for this fence when it starts and updates it when it ends,
// which keeps all work on the queue in order (to be relaxed later).
static id<MTLFence> fence;
// VICTORY_METALFX_FG: MetalFX frame interpolation is on and this Mac has it.
static int mfx_fg_enabled;
static id<MTLResidencySet> residency;
static os_unfair_lock residency_lock = OS_UNFAIR_LOCK_INIT;
static int residency_dirty;
// Metal IR (converted MTLLibrary + reflection) and MTLBinaryArchive disk cache.
static NSString *ir_cache_dir;
static NSString *archive_path;
static NSMutableDictionary<NSString *, NSArray *> *ir_cache;
static os_unfair_lock ir_cache_lock = OS_UNFAIR_LOCK_INIT;
static id<MTLBinaryArchive> binary_archive;
static pthread_rwlock_t archive_lock = PTHREAD_RWLOCK_INITIALIZER;
static dispatch_queue_t archive_save_queue;
static _Atomic u64 archive_dirty_count, archive_save_scheduled;
static int gpu_family;
static id<MTLBuffer> ambient_cells, ambient_points;

static void init_cache(void)
{
    for (gpu_family = 1010; gpu_family > 1001 && ![device supportsFamily:(MTLGPUFamily)gpu_family]; gpu_family--) {}
    ir_cache = [NSMutableDictionary new];
    if (getenv("VICTORY_METAL_NO_CACHE")) return;
    const char *raw = getenv("VICTORY_METAL_CACHE");
    if (!raw || !raw[0]) raw = getenv("VICTORY_CACHE_DIR");
    if (!raw || !raw[0]) return;
    // Convert Wine Z:\... paths to POSIX /...
    char buf[1024];
    size_t i = 0, o = 0;
    if ((raw[0] == 'Z' || raw[0] == 'z') && raw[1] == ':') i = 2;
    for (; raw[i] && o + 1 < sizeof(buf); i++) buf[o++] = raw[i] == '\\' ? '/' : raw[i];
    buf[o] = 0;
    if (buf[0] != '/') return;
    NSString *base = [NSString stringWithUTF8String:buf];
    NSString *tag = [NSString stringWithFormat:@"metal-cache-v1-f%d", gpu_family];
    NSString *root = [base stringByAppendingPathComponent:tag];
    ir_cache_dir = [root stringByAppendingPathComponent:@"ir"];
    archive_path = [root stringByAppendingPathComponent:@"pipelines.metallib"];
    NSError *err = nil;
    if (![[NSFileManager defaultManager] createDirectoryAtPath:ir_cache_dir withIntermediateDirectories:YES attributes:nil error:&err]) {
        ir_cache_dir = nil;
        archive_path = nil;
        return;
    }
    archive_save_queue = dispatch_queue_create("victory.metal.archive_save", DISPATCH_QUEUE_SERIAL);
    MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
    if ([[NSFileManager defaultManager] fileExistsAtPath:archive_path]) {
        bd.url = [NSURL fileURLWithPath:archive_path];
        binary_archive = [device newBinaryArchiveWithDescriptor:bd error:&err];
        if (!binary_archive) {
            fprintf(stderr, "victory_metal: binary archive reload failed (%s), starting fresh\n",
                    err.localizedDescription.UTF8String ?: "?");
            bd.url = nil;
            binary_archive = [device newBinaryArchiveWithDescriptor:bd error:&err];
        }
    } else {
        binary_archive = [device newBinaryArchiveWithDescriptor:bd error:&err];
    }
}

static void save_archive_now(void)
{
    if (!binary_archive || !archive_path) return;
    u64 dirty = atomic_exchange(&archive_dirty_count, 0);
    if (!dirty) return;
    NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d", archive_path, (int)getpid()];
    NSURL *tmp_url = [NSURL fileURLWithPath:tmp];
    NSError *err = nil;
    pthread_rwlock_wrlock(&archive_lock);
    BOOL ok = [binary_archive serializeToURL:tmp_url error:&err];
    pthread_rwlock_unlock(&archive_lock);
    if (ok) {
        rename(tmp.UTF8String, archive_path.UTF8String);
    } else {
        unlink(tmp.UTF8String);
    }
}

static void mark_archive_dirty(void)
{
    u64 n = atomic_fetch_add(&archive_dirty_count, 1) + 1;
    if (!archive_save_queue) return;
    if (n >= 128 && atomic_exchange(&archive_save_scheduled, 1) == 0) {
        dispatch_async(archive_save_queue, ^{
            save_archive_now();
            atomic_store(&archive_save_scheduled, 0);
        });
    } else if (atomic_exchange(&archive_save_scheduled, 1) == 0) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 8LL * NSEC_PER_SEC), archive_save_queue, ^{
            save_archive_now();
            atomic_store(&archive_save_scheduled, 0);
        });
    }
}
// Serials are taken and committed under this lock, so they rise in the
// queue's order.
static pthread_mutex_t submit_lock = PTHREAD_MUTEX_INITIALIZER;
static u64 last_serial;
// PE memory: the last serial the GPU finished, and how many command buffers
// ended in an error.
static _Atomic u64 *completion_word;
// VICTORY_METAL_CPU_TIMES=1: GPU busy time and the idle gaps between one command buffer's end and the next one's start.
static os_unfair_lock gap_lock = OS_UNFAIR_LOCK_INIT;
static double gap_last_end;
static _Atomic u64 gap_busy_ns, gap_idle_ns, gap_big_ns, gap_big_n, gap_cbs;
// Barriers the title asked for inside compute encoders: sent / left out (VICTORY_METAL_SERIAL_NO_BARRIER), and dispatches.
static _Atomic u64 bar_sent, bar_skipped, disp_n;
// Barriers the bridge sent of itself at a change of pipeline (VICTORY_METAL_SERIAL_COMPUTE=pipeline or direct).
static _Atomic u64 bar_auto;
// Indirect compute dispatches run from the title's own arguments (VICTORY_METAL_DIRECT_INDIRECT_COMPUTE), those run from
// clamped copies, the clamp dispatches made for them, and the encoders ended for a direct one (`=2`).
static _Atomic u64 ind_direct, ind_clamped, ind_clamp_batches, ind_direct_splits;
// Render passes that follow one another with nothing between: all / same targets / same targets and no clear (one pass would do).
static _Atomic u64 bp_pairs, bp_same, bp_merge, bp_bar, bp_passes;
// Of the pairs with only barriers between: same targets / same targets and no clear.
static _Atomic u64 bp_bar_same, bp_bar_merge;
// Encoders made, and the blit-type commands behind the blit ones.
static _Atomic u64 enc_compute, enc_blit, cmd_copy, cmd_fill, cmd_upload, cmd_copytex, cmd_download, cmd_clearuav;
// VICTORY_METAL_TIMELINE=1: every 20 s the last 40 command buffers (commit, GPU start and end, completed handler) and the
// presents between them, in ms from the first commit: where a frame waits.
struct tl_ev { u64 serial; double commit, gs, ge, hdl; unsigned ne_c, nd, ne_r, ndraw; };
static struct tl_ev tl_ring[64];
static unsigned tl_head;
static double tl_pres[32];
static unsigned tl_phead;
static os_unfair_lock tl_lock = OS_UNFAIR_LOCK_INIT;
static double tl_last_dump;
static int tl_slow;      // a present came more than 45 ms after the one before: dump at the next completed buffer
static double tl_slow_at;
static double tl_now(void)
{
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return (double)mach_absolute_time() * base.numer / base.denom / 1e9;
}
static int tl_on(void)
{
    static int on = -1;
    if (on < 0) on = getenv("VICTORY_METAL_TIMELINE") != NULL;
    return on;
}
static void tl_dump(void)
{
    unsigned n = tl_head < 40 ? tl_head : 40, first = tl_head - n;
    double t0 = tl_ring[first % 64].commit;
    for (unsigned i = 0; i < n; i++) {
        struct tl_ev *e = &tl_ring[(first + i) % 64];
        double prev = i ? tl_ring[(first + i - 1) % 64].commit : t0 - 1;
        for (unsigned k = 0; k < 32 && k < tl_phead; k++) {
            double pt = tl_pres[k];
            if (pt > prev && pt <= e->commit) fprintf(stderr, "victory_metal: timeline PRESENT +%.2f\n", (pt - t0) * 1e3);
        }
        fprintf(stderr, "victory_metal: timeline s%llu commit +%.2f gpu +%.2f..+%.2f (%.2f ms) handler +%.2f | %u compute enc %u dispatches, %u passes %u draws\n", e->serial,
                (e->commit - t0) * 1e3, (e->gs - t0) * 1e3, (e->ge - t0) * 1e3, (e->ge - e->gs) * 1e3, (e->hdl - t0) * 1e3, e->ne_c, e->nd, e->ne_r, e->ndraw);
    }
}
static _Atomic u64 *error_word;
// Nanoseconds the GPU spent running command buffers, summed.
static _Atomic u64 *gpu_word;

static u64 now_ns(void)
{
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return mach_absolute_time() * base.numer / base.denom;
}

#define SAY(field, ...) snprintf(field, sizeof(field), __VA_ARGS__)
#define OBJ(handle) ((__bridge id)(void *)(uintptr_t)(handle))

static u64 hand_out(id object) { return (u64)(uintptr_t)(__bridge_retained void *)object; }

// Bytes held outside the heap pools, by kind: wrapped title memory, standalone
// buffers and standalone textures. Printed by say_memory.
static _Atomic long long mem_wrap, mem_buf, mem_tex;
static NSMutableArray<id<MTLHeap>> *tex_heaps, *rt_heaps, *buf_heaps;
static double pool_used;
static double pool_gib(NSMutableArray<id<MTLHeap>> *pool, int *n)
{
    double t = 0, u = 0;
    *n = (int)pool.count;
    for (id<MTLHeap> h in pool) { t += h.size; u += h.usedSize; }
    pool_used = u / 1073741824.0;
    return t / 1073741824.0;
}

// GPU memory and residency summary, reported on GPU errors and refused wraps.
// The alias pool's placement heaps alive now and their bytes (entry 21; VICTORY_METAL_ALIAS_SHARE).
static _Atomic long long placed_heaps, placed_heap_bytes;
static void say_memory(const char *when)
{
    int nt = 0, nr = 0, nb = 0;
    double gt = pool_gib(tex_heaps, &nt), ut = pool_used, gr = pool_gib(rt_heaps, &nr), ur = pool_used, gb = pool_gib(buf_heaps, &nb), ub = pool_used;
    fprintf(stderr, "victory_metal: by kind: wraps %.2f GiB, buffers %.2f GiB, textures %.2f GiB, tex heaps %d (%.2f GiB, %.2f used), rt heaps %d (%.2f GiB, %.2f used), buf heaps %d (%.2f GiB, %.2f used)\n",
            mem_wrap / 1073741824.0, mem_buf / 1073741824.0, mem_tex / 1073741824.0, nt, gt, ut, nr, gr, ur, nb, gb, ub);
    if (atomic_load(&placed_heaps))
        fprintf(stderr, "victory_metal: alias pool heaps %lld (%.2f GiB)\n", atomic_load(&placed_heaps), atomic_load(&placed_heap_bytes) / 1073741824.0);
    os_unfair_lock_lock(&residency_lock);
    u64 resident = residency.allocatedSize, count = residency.allocationCount;
    os_unfair_lock_unlock(&residency_lock);
    fprintf(stderr, "victory_metal: memory at %s: device %.1f GiB allocated of %.1f GiB working set; residency set %.1f GiB in %llu allocations\n",
            when, device.currentAllocatedSize / 1073741824.0, device.recommendedMaxWorkingSetSize / 1073741824.0,
            resident / 1073741824.0, count);
}

// VICTORY_METAL_CPU_TIMES=1: time spent waiting for the residency lock and adding in make_resident, and committing the set in submit.
static _Atomic u64 rs_ns[4], rs_n[4];
static int rs_on(void)
{
    static int on = -1;
    if (on < 0) on = getenv("VICTORY_METAL_CPU_TIMES") != NULL;
    return on;
}
// VICTORY_METAL_ASYNC_RESIDENCY=1: new allocations are committed to the residency set by a background thread about 2 ms after
// they were added (several adds share one commit), so submit usually finds the set committed. A commit costs per added
// allocation (about 0.35 ms for wrapped memory in the 160-185 s scene change of the boat run) and ran on the submit
// thread with the residency lock held. Off by default.
// VICTORY_METAL_RESIDENCY_QUEUE=1: threads that add or remove an allocation put it on a pending list under a lock of
// its own instead of taking the residency lock, which a commit holds for as long as it runs. In the city streaming
// bursts of a 24 GB M5 Pro, commits held it 775 ms in 5 s and the threads mapping new title memory waited 692 ms on
// it (46 ms in smooth windows). Whoever commits (submit, or the worker with VICTORY_METAL_ASYNC_RESIDENCY=1) moves
// the pending changes into the set first, with the residency lock held, so a submission still finds every allocation
// added before it. An allocation removed before its add was moved is simply dropped from the list. Off by default.
static os_unfair_lock pend_lock = OS_UNFAIR_LOCK_INIT;
static NSMutableSet *pend_add;
static NSMutableArray *pend_remove;
static int res_queue_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_RESIDENCY_QUEUE"); on = e && strcmp(e, "1") == 0; }
    return on;
}
// VICTORY_METAL_HITCH_MS set: what the commit that follows a drain takes in (allocations added, their bytes,
// allocations removed), for the line a commit of 20 ms or more writes (commit_took).
static unsigned long drained_adds, drained_removes; static unsigned long long drained_bytes;
// With VICTORY_METAL_COMMIT_LOG=1 too: the submissions the GPU has not finished, and when the last was handed over and
// the last finished, as a commit begins (whether the long commits are the ones that meet GPU work).
static _Atomic int cb_inflight; static _Atomic u64 cb_last_commit_ns, cb_last_done_ns;
static int began_inflight; static u64 began_since_commit, began_since_done;
static int commit_lines_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_HITCH_MS"); on = e && atoi(e) > 0; }
    return on;
}
// VICTORY_METAL_RESIDENCY_KEEP=1: the set is asked to be resident again after each commit, and with a number of
// milliseconds above 1 also by a thread of its own that often. The one request at init was made of an empty set.
// macOS's GPU driver has a collector of wired memory (sysctl iogpu.disable_wired_collector, iogpu.wired_lwm_mb): above
// its low water mark each submission's prepare tries to free wired memory (the kernel log's "FAILED To Free" lines,
// one a submission here), and when nothing in flight holds the set it does: 8 to 12 GiB unwired, which the next
// submission wires again for 100 to 240 ms with the GPU idle, and a commit of the set waits for that. Off by default.
static int keep_ms(void)
{
    static int ms = -1;
    if (ms < 0) { const char *e = getenv("VICTORY_METAL_RESIDENCY_KEEP"); ms = e ? atoi(e) : 0; if (ms < 0) ms = 0; }
    return ms;
}
// VICTORY_METAL_RESIDENCY_DETACH=1: the set is not attached to the queue; it is asked to be resident after each of
// its commits instead. The driver's prepare of a submission tries to free wired memory when what is wired plus what
// the submission requires passes its limit (17.8 GiB on a 24 GB Mac), and with the set attached every submission
// requires all of it, wired or not: from 8.9 GiB in the set on, that is every submission. Off by default.
static int detach_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_RESIDENCY_DETACH"); on = e && strcmp(e, "0") != 0; }
    return on;
}
static _Atomic u64 keep_ns, keep_n, keep_worst;
// Called with residency_lock held.
static void keep_resident(void)
{
    u64 t = now_ns();
    [residency requestResidency];
    u64 d = now_ns() - t;
    atomic_fetch_add(&keep_ns, d); atomic_fetch_add(&keep_n, 1);
    u64 w = atomic_load(&keep_worst);
    while (d > w && !atomic_compare_exchange_weak(&keep_worst, &w, d)) {}
    if (commit_lines_on() && d >= 20000000ull) fprintf(stderr, "victory_metal: residency request %.0f ms\n", d / 1e6);
}
static void *keep_worker(void *arg)
{
    (void)arg;
    pthread_setname_np("victory-resident");
    u64 said = now_ns();
    for (;;) {
        usleep((useconds_t)keep_ms() * 1000);
        @autoreleasepool {
            os_unfair_lock_lock(&residency_lock);
            keep_resident();
            os_unfair_lock_unlock(&residency_lock);
        }
        if (commit_lines_on() && now_ns() - said > 5000000000ull) {
            said = now_ns();
            u64 n = atomic_exchange(&keep_n, 0), ns = atomic_exchange(&keep_ns, 0), w = atomic_exchange(&keep_worst, 0);
            fprintf(stderr, "victory_metal: residency requests (5 s): %llu, %.1f ms in all, longest %.1f ms\n", n, ns / 1e6, w / 1e6);
        }
    }
    return NULL;
}
// Called with residency_lock held, before a commit: when it began (0 with the lines off).
static u64 commit_begin(void)
{
    if (!commit_lines_on()) return 0;
    u64 now = now_ns();
    began_inflight = atomic_load(&cb_inflight);
    began_since_commit = now - atomic_load(&cb_last_commit_ns);
    began_since_done = now - atomic_load(&cb_last_done_ns);
    return now;
}
// Called with residency_lock held, after a commit that began at `began`: a line for a long one.
static void commit_took(u64 began, const char *where)
{
    if (!commit_lines_on()) return;
    u64 ns = now_ns() - began;
    // VICTORY_METAL_COMMIT_LOG=1: every commit, in a short form (ms, added, their KiB, removed, in the set, s or b).
    static int all = -1;
    if (all < 0) all = getenv("VICTORY_METAL_COMMIT_LOG") != NULL;
    if (all)
        fprintf(stderr, "victory_metal: rc %.2f %lu %llu %lu %lu %c %d %.1f %.1f %d %.2f\n", ns / 1e6, drained_adds, drained_bytes >> 10, drained_removes,
                (unsigned long)residency.allocationCount, where[0], began_inflight, began_since_commit / 1e6, began_since_done / 1e6,
                atomic_load(&cb_inflight), tl_now() * 1e3);
    if (ns >= 20000000ull)
        fprintf(stderr, "victory_metal: residency commit %.0f ms (%s): %lu added (%.1f MiB), %lu removed, %lu in the set\n", ns / 1e6, where,
                drained_adds, drained_bytes / 1048576.0, drained_removes, (unsigned long)residency.allocationCount);
    drained_adds = drained_removes = 0; drained_bytes = 0;
}
// Called with residency_lock held: applies the pending changes to the set.
static void drain_pending_residency(void)
{
    if (!res_queue_on()) return;
    NSMutableSet *adds; NSMutableArray *removes;
    os_unfair_lock_lock(&pend_lock);
    adds = pend_add; removes = pend_remove;
    pend_add = nil; pend_remove = nil;
    os_unfair_lock_unlock(&pend_lock);
    for (id<MTLAllocation> a in removes) [residency removeAllocation:a];
    for (id<MTLAllocation> a in adds) [residency addAllocation:a];
    if (adds.count || removes.count) residency_dirty = 1;
    if (commit_lines_on()) {
        drained_adds += adds.count; drained_removes += removes.count;
        for (id<MTLAllocation> a in adds) drained_bytes += a.allocatedSize;
    }
}
// Takes `allocation` out of the residency set (or out of the pending adds).
static void unresident(id<MTLAllocation> allocation)
{
    if (res_queue_on()) {
        os_unfair_lock_lock(&pend_lock);
        if ([pend_add containsObject:allocation]) {
            [pend_add removeObject:allocation];
        } else {
            if (!pend_remove) pend_remove = [NSMutableArray new];
            [pend_remove addObject:allocation];
        }
        os_unfair_lock_unlock(&pend_lock);
        return;
    }
    os_unfair_lock_lock(&residency_lock);
    [residency removeAllocation:allocation];
    residency_dirty = 1;
    os_unfair_lock_unlock(&residency_lock);
}
static dispatch_semaphore_t res_sem;
static _Atomic int res_pending, res_ready;
static void *res_worker(void *arg)
{
    (void)arg;
    pthread_setname_np("victory-residency");
    for (;;) {
        dispatch_semaphore_wait(res_sem, DISPATCH_TIME_FOREVER);
        usleep(2000);
        atomic_store(&res_pending, 0);
        @autoreleasepool {
            os_unfair_lock_lock(&residency_lock);
            drain_pending_residency();
            if (residency_dirty) {
                u64 rc0 = rs_on() ? now_ns() : 0;
                u64 began = commit_begin();
                [residency commit];
                if (keep_ms() || detach_on()) keep_resident();
                residency_dirty = 0;
                if (rc0) { atomic_fetch_add(&rs_ns[3], now_ns() - rc0); atomic_fetch_add(&rs_n[3], 1); }
                commit_took(began, "background");
            }
            os_unfair_lock_unlock(&residency_lock);
        }
    }
    return NULL;
}
static void res_kick(void)
{
    static int async = -1;
    if (async < 0) { const char *e = getenv("VICTORY_METAL_ASYNC_RESIDENCY"); async = e && strcmp(e, "0") != 0; }
    if (!async) return;
    if (atomic_exchange(&res_pending, 1)) return;
    static _Atomic int started;
    if (!atomic_exchange(&started, 1)) {
        res_sem = dispatch_semaphore_create(0);
        atomic_store(&res_ready, 1);
        pthread_t th;
        pthread_create(&th, NULL, res_worker, NULL);
        pthread_detach(th);
    }
    while (!atomic_load(&res_ready)) sched_yield();
    dispatch_semaphore_signal(res_sem);
}
static void make_resident(id<MTLAllocation> allocation)
{
    u64 t0 = rs_on() ? now_ns() : 0;
    if (res_queue_on()) {
        os_unfair_lock_lock(&pend_lock);
        u64 t1 = t0 ? now_ns() : 0;
        if (!pend_add) pend_add = [NSMutableSet new];
        [pend_add addObject:allocation];
        os_unfair_lock_unlock(&pend_lock);
        if (t0) {
            atomic_fetch_add(&rs_ns[0], t1 - t0); atomic_fetch_add(&rs_n[0], 1);
            atomic_fetch_add(&rs_ns[1], now_ns() - t1); atomic_fetch_add(&rs_n[1], 1);
        }
        res_kick();
        return;
    }
    os_unfair_lock_lock(&residency_lock);
    u64 t1 = t0 ? now_ns() : 0;
    [residency addAllocation:allocation];
    residency_dirty = 1;
    os_unfair_lock_unlock(&residency_lock);
    if (t0) {
        atomic_fetch_add(&rs_ns[0], t1 - t0); atomic_fetch_add(&rs_n[0], 1);
        atomic_fetch_add(&rs_ns[1], now_ns() - t1); atomic_fetch_add(&rs_n[1], 1);
    }
    res_kick();
}

// 0: the device, its queue, the completion event and the residency set,
// made once. `completion` and `errors` are PE words this library writes.
struct init_args { u64 abi, ok, completion, errors, gpu_ns, max_buffer, working_set, unified, max_samplers; char name[64]; char err[128]; };
static NTSTATUS init(void *p)
{
    struct init_args *a = p;
    @autoreleasepool {
        if (a->abi != ABI) {
            SAY(a->err, "the library has ABI %d and the caller %llu: rebuild both", ABI, a->abi);
            a->abi = ABI;
            return 0;
        }
        // VICTORY_METAL_NO_APP_NAP=1: a process activity for the game's process (App Nap off for it alone, not a system
        // setting): macOS logs "Set AppNap state ... cpu:Y" for wine in the runs that fall into the slow state
        // (docs/SLOW-RUNS.md). The activity lives as long as the process. play-main-mac.sh sets it for the native backend.
        static id nap_activity;
        if (!nap_activity && getenv("VICTORY_METAL_NO_APP_NAP") && strcmp(getenv("VICTORY_METAL_NO_APP_NAP"), "0")) {
            nap_activity = [[NSProcessInfo processInfo] beginActivityWithOptions:NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical reason:@"VIctory frame loop"];
            fprintf(stderr, "victory_metal: App Nap off for this process (VICTORY_METAL_NO_APP_NAP)\n");
        }
        if (!device) {
            device = MTLCreateSystemDefaultDevice();
            queue = [device newCommandQueueWithMaxCommandBufferCount:256];
            event = [device newSharedEvent];
            fence = [device newFence];
            MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
            rd.label = @"victory";
            rd.initialCapacity = 4096;
            NSError *e = nil;
            residency = [device newResidencySetWithDescriptor:rd error:&e];
            if (residency) {
                [residency requestResidency];
                if (!detach_on()) [queue addResidencySet:residency];
                if (keep_ms() > 1) { pthread_t th; if (!pthread_create(&th, NULL, keep_worker, NULL)) pthread_detach(th); }
            }
            init_cache();
        }
        if (!device || !queue || !event || !fence || !residency) {
            SAY(a->err, "no Metal device, queue, event or residency set");
            return 0;
        }
        completion_word = (_Atomic u64 *)(uintptr_t)a->completion;
        error_word = (_Atomic u64 *)(uintptr_t)a->errors;
        gpu_word = (_Atomic u64 *)(uintptr_t)a->gpu_ns;
        a->max_buffer = device.maxBufferLength;
        a->working_set = device.recommendedMaxWorkingSetSize;
        a->unified = device.hasUnifiedMemory;
        a->max_samplers = device.maxArgumentBufferSamplerCount;
        strncpy(a->name, device.name.UTF8String, sizeof(a->name) - 1);
        a->ok = 1;
    }
    return 0;
}

// 1: nothing; the cost of a call.
static NTSTATUS nop(void *p)
{
    (void)p;
    return 0;
}

// winemac's table for D3DMetal (winemac.drv/d3dmetal.c): its first ten
// entries. client_cocoa_view is at offset 24 of the window data.
struct macdrv_functions {
    void (*init_display_devices)(int);
    void *(*get_win_data)(void *hwnd);
    void (*release_win_data)(void *data);
    void *(*get_cocoa_window)(void *hwnd, int require_on_screen);
    void *(*create_metal_device)(void);
    void (*release_metal_device)(void *device);
    void *(*view_create_metal_view)(void *view, void *device);
    void *(*view_get_metal_layer)(void *metal_view);
    void (*view_release_metal_view)(void *metal_view);
    void (*on_main_thread)(dispatch_block_t block);
};
static struct macdrv_functions *macdrv;
static CAMetalLayer *layer;
static void *metal_view;

// VICTORY_METAL_RETINA=1 (off unless set). The backing scale of the screen the layer's window
// is on (2 on Retina displays). winemac leaves the Metal layer at its default scale of 1, so on a 2x display the drawable
// had half the window's pixels in each direction and the system scaled the presented picture up a second time, which
// made it soft. On the main thread.
static CGFloat window_scale(void)
{
    static int retina = -1;
    if (retina < 0) {
        const char *v = getenv("VICTORY_METAL_RETINA");
        retina = v && *v && strcmp(v, "0");
    }
    if (!retina) return layer.contentsScale;
    NSView *view = (__bridge NSView *)metal_view;
    NSWindow *window = [view isKindOfClass:[NSView class]] ? view.window : nil;
    CGFloat scale = window ? window.backingScaleFactor : NSScreen.mainScreen.backingScaleFactor;
    return scale >= 1 ? scale : layer.contentsScale;
}

// The layer's size in pixels from its bounds and its window's scale, on the main thread; set as its drawable size when
// it differs (the window was resized, or moved to a screen of another scale).
static CGSize fit_layer(void)
{
    __block CGSize size;
    macdrv->on_main_thread(^{
        // Frame interpolation holds two drawables at a time.
        if (mfx_fg_enabled && layer.maximumDrawableCount < 3)
            layer.maximumDrawableCount = 3;
        CGSize points = layer.bounds.size;
        CGFloat scale = window_scale();
        if (layer.contentsScale != scale) layer.contentsScale = scale;
        CGSize pixels = CGSizeMake(points.width * scale, points.height * scale);
        // VICTORY_METAL_DRAWABLE=<W>x<H>: a probe that forces the drawable size (the window system scales it to the window), to
        // measure the cost of the present filters at the size of a bigger display.
        static int forced_w = -1, forced_h;
        if (forced_w < 0) { forced_w = 0; const char *e = getenv("VICTORY_METAL_DRAWABLE"); int w, h; if (e && sscanf(e, "%dx%d", &w, &h) == 2 && w > 0 && h > 0) { forced_w = w; forced_h = h; } }
        if (forced_w > 0) pixels = CGSizeMake(forced_w, forced_h);
        if (pixels.width >= 1 && pixels.height >= 1 && !CGSizeEqualToSize(pixels, layer.drawableSize))
            layer.drawableSize = pixels;
        size = layer.drawableSize;
    });
    return size;
}

// Mouse look through AppKit (`VICTORY_MOUSE_PAD`, on unless 0): clicking inside the game window hides the cursor and
// frees it from the pointer
// (CGAssociateMouseAndMouseCursorPosition), so event.deltaX/deltaY give relative motion with no screen edge; F8,
// Option+Esc or the window losing the focus give it back. Plain Esc goes to the title (its pause menu). Buttons while
// captured: bit 0 left, bit 1 right, bit 2 middle (entry 23 hands them out).
//
// `VICTORY_TRACKPAD_PRESSURE=1` (original Mac work): the Force Touch trackpad's click pressure as well. AppKit sends
// NSEventTypePressure events between a click's mouse down and up on a Force Touch trackpad, with `pressure` 0..1 and
// `stage` (1 the click, 2 the force click); a plain mouse sends none. The monitor keeps the last pressure and stage of
// the click held and whether this click had any. `VICTORY_TRACKPAD_BEHAVIOR` picks the views' pressure configuration:
// `generic` (the default: one stage, no force-click step, pressure across the whole range), `default` (the system's:
// stage 2 at the force click, with its haptic step), `accelerator`.
static os_unfair_lock mouse_lock = OS_UNFAIR_LOCK_INIT;
static double mouse_dx, mouse_dy, mouse_scroll_y;
static uint32_t mouse_held, mouse_pressed;
static int mouse_captured, mouse_cursor_hidden, mouse_monitor_installed;
static __weak NSWindow *mouse_window;
// The click held now: its last pressure (0..1), stage, and whether a pressure event came since its mouse down.
// `press_capable`: the click's mouse down came from a pressure device (its associatedEventsMask has
// NSEventMaskPressure; a plain mouse's has not).
static double press_pressure;
static int press_stage, press_seen, press_capable;
static u64 press_downs;
static u64 press_events;

static int env_off(const char *name)
{
    const char *v = getenv(name);
    return v && (!strcmp(v, "0") || !strcmp(v, "off") || !strcmp(v, "false"));
}

static int mouse_pad_enabled(void)
{
    static int on = -1;
    if (on < 0) on = !env_off("VICTORY_MOUSE_PAD");
    return on;
}

static int trackpad_pressure_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("VICTORY_TRACKPAD_PRESSURE");
        on = v && *v && !env_off("VICTORY_TRACKPAD_PRESSURE");
    }
    return on;
}

static NSPressureConfiguration *pressure_config(void)
{
    static NSPressureConfiguration *config;
    if (!config) {
        const char *b = getenv("VICTORY_TRACKPAD_BEHAVIOR");
        NSPressureBehavior behavior = NSPressureBehaviorPrimaryGeneric;
        if (b && !strcmp(b, "default")) behavior = NSPressureBehaviorPrimaryDefault;
        else if (b && !strcmp(b, "accelerator")) behavior = NSPressureBehaviorPrimaryAccelerator;
        else if (b && !strcmp(b, "click")) behavior = NSPressureBehaviorPrimaryClick;
        config = [[NSPressureConfiguration alloc] initWithPressureBehavior:behavior];
        fprintf(stderr, "victory_metal: trackpad pressure on (VICTORY_TRACKPAD_PRESSURE=1), behavior %s\n", b && *b ? b : "generic");
    }
    return config;
}

// On the main thread: the pressure configuration on every view of the window, so whichever takes the click has it.
static void set_pressure_config_main(NSView *view)
{
    if (!view) return;
    view.pressureConfiguration = pressure_config();
    for (NSView *sub in view.subviews) set_pressure_config_main(sub);
}

static void set_mouse_captured_main(int on)
{
    if (on && !mouse_captured) {
        mouse_captured = 1;
        CGAssociateMouseAndMouseCursorPosition(false);
        if (!mouse_cursor_hidden) {
            [NSCursor hide];
            mouse_cursor_hidden = 1;
        }
    } else if (!on && mouse_captured) {
        mouse_captured = 0;
        CGAssociateMouseAndMouseCursorPosition(true);
        if (mouse_cursor_hidden) {
            [NSCursor unhide];
            mouse_cursor_hidden = 0;
        }
        os_unfair_lock_lock(&mouse_lock);
        mouse_dx = 0.0;
        mouse_dy = 0.0;
        mouse_scroll_y = 0.0;
        mouse_held = 0;
        mouse_pressed = 0;
        press_pressure = 0.0;
        press_stage = 0;
        press_seen = 0;
        press_capable = 0;
        os_unfair_lock_unlock(&mouse_lock);
    }
}

// A captured click's mouse down: a new press unless the other trigger's button is held already.
static void press_down(NSEvent *event, uint32_t bit, int pressure)
{
    int capable = pressure && (event.associatedEventsMask & NSEventMaskPressure) != 0;
    os_unfair_lock_lock(&mouse_lock);
    if (bit != 4u && !(mouse_held & 3u)) {
        press_pressure = 0.0;
        press_stage = 0;
        press_seen = 0;
        press_capable = capable;
    }
    mouse_held |= bit;
    mouse_pressed |= bit;
    u64 n = bit != 4u ? ++press_downs : 0;
    os_unfair_lock_unlock(&mouse_lock);
    if (pressure && n && n <= 5)
        fprintf(stderr, "victory_metal: click %llu (button %u): associatedEventsMask 0x%llx, pressure device %d\n",
            (unsigned long long)n, bit, (unsigned long long)event.associatedEventsMask, capable);
}

static void install_mouse_monitor_main(void)
{
    if (mouse_monitor_installed || !mouse_pad_enabled()) return;
    mouse_monitor_installed = 1;
    NSView *view = (__bridge NSView *)metal_view;
    NSWindow *win = [view isKindOfClass:[NSView class]] ? view.window : nil;
    mouse_window = win;
    int pressure = trackpad_pressure_enabled();
    if (pressure && win) set_pressure_config_main(win.contentView);
    NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
    [nc addObserverForName:NSApplicationDidResignActiveNotification
                    object:nil
                     queue:[NSOperationQueue mainQueue]
                usingBlock:^(__unused NSNotification *note) {
                    set_mouse_captured_main(0);
                }];
    if (win) {
        [nc addObserverForName:NSWindowDidResignKeyNotification
                        object:win
                         queue:[NSOperationQueue mainQueue]
                    usingBlock:^(__unused NSNotification *note) {
                        set_mouse_captured_main(0);
                    }];
    }
    NSEventMask mask = NSEventMaskMouseMoved
        | NSEventMaskLeftMouseDragged
        | NSEventMaskRightMouseDragged
        | NSEventMaskOtherMouseDragged
        | NSEventMaskLeftMouseDown
        | NSEventMaskLeftMouseUp
        | NSEventMaskRightMouseDown
        | NSEventMaskRightMouseUp
        | NSEventMaskOtherMouseDown
        | NSEventMaskOtherMouseUp
        | NSEventMaskScrollWheel
        | NSEventMaskKeyDown;
    if (pressure) mask |= NSEventMaskPressure;
    fprintf(stderr, "victory_metal: mouse look monitor on (window %s, pressure %d)\n", win ? "found" : "not yet", pressure);
    [NSEvent addLocalMonitorForEventsMatchingMask:mask handler:^NSEvent *(NSEvent *event) {
        NSWindow *gw = mouse_window;
        if (!gw && metal_view) {
            NSView *v = (__bridge NSView *)metal_view;
            if ([v isKindOfClass:[NSView class]]) {
                gw = v.window;
                mouse_window = gw;
                if (gw && pressure) set_pressure_config_main(gw.contentView);
            }
        }
        NSEventType type = event.type;
        if (type == NSEventTypePressure) {
            double pr = event.pressure;
            int stage = (int)event.stage;
            os_unfair_lock_lock(&mouse_lock);
            int first = !press_seen;
            if (mouse_captured && (mouse_held & 3u)) {
                if (isfinite(pr)) press_pressure = pr < 0 ? 0 : pr > 1 ? 1 : pr;
                press_stage = stage;
                press_seen = 1;
            }
            u64 n = ++press_events;
            os_unfair_lock_unlock(&mouse_lock);
            if (n <= 3 || (first && mouse_captured)) fprintf(stderr, "victory_metal: pressure event %llu: pressure %.3f stage %d captured %d held %u\n",
                (unsigned long long)n, pr, stage, mouse_captured, mouse_held);
            return event;
        }
        if (type == NSEventTypeKeyDown) {
            unsigned short kc = event.keyCode;
            if (kc == 53 && (event.modifierFlags & NSEventModifierFlagOption)) { // Option+Esc releases capture (plain Esc opens pause menu)
                if (mouse_captured) set_mouse_captured_main(0);
            } else if (kc == 100) { // F8 toggles capture
                if (mouse_captured) {
                    set_mouse_captured_main(0);
                } else if (gw && gw.isKeyWindow && NSApp.isActive) {
                    set_mouse_captured_main(1);
                }
            }
            return event;
        }
        if (type == NSEventTypeLeftMouseUp || type == NSEventTypeRightMouseUp || type == NSEventTypeOtherMouseUp) {
            uint32_t bit = type == NSEventTypeLeftMouseUp ? 1u : type == NSEventTypeRightMouseUp ? 2u : 4u;
            os_unfair_lock_lock(&mouse_lock);
            mouse_held &= ~bit;
            if (!(mouse_held & 3u)) {
                press_pressure = 0.0;
                press_stage = 0;
                press_seen = 0;
                press_capable = 0;
            }
            os_unfair_lock_unlock(&mouse_lock);
            return event;
        }
        if (type == NSEventTypeLeftMouseDown) {
            if (mouse_captured) {
                if (pressure) [pressure_config() set];
                press_down(event, 1u, pressure);
            } else if (gw && event.window == gw && gw.isKeyWindow && NSApp.isActive) {
                NSView *cv = gw.contentView;
                NSPoint pt = cv ? [cv convertPoint:event.locationInWindow fromView:nil] : NSZeroPoint;
                if (cv && NSPointInRect(pt, cv.bounds)) {
                    set_mouse_captured_main(1);
                }
            }
            return event;
        }
        if (type == NSEventTypeRightMouseDown || type == NSEventTypeOtherMouseDown) {
            if (mouse_captured) {
                uint32_t bit = type == NSEventTypeRightMouseDown ? 2u : 4u;
                if (pressure && bit == 2u) [pressure_config() set];
                press_down(event, bit, pressure);
            }
            return event;
        }
        if (!mouse_captured) return event;
        if (gw && (!gw.isKeyWindow || !NSApp.isActive)) {
            set_mouse_captured_main(0);
            return event;
        }
        if (type == NSEventTypeScrollWheel) {
            if (event.momentumPhase == NSEventPhaseNone) {
                double sy = event.scrollingDeltaY;
                if (isfinite(sy) && sy != 0.0) {
                    os_unfair_lock_lock(&mouse_lock);
                    mouse_scroll_y += sy;
                    os_unfair_lock_unlock(&mouse_lock);
                }
            }
            return event;
        }
        double dx = event.deltaX;
        double dy = event.deltaY;
        if (isfinite(dx) && isfinite(dy) && (dx != 0.0 || dy != 0.0)) {
            os_unfair_lock_lock(&mouse_lock);
            mouse_dx += dx;
            mouse_dy += dy;
            os_unfair_lock_unlock(&mouse_lock);
        }
        return event;
    }];
}

// 2: a Metal layer on window `hwnd`'s client area, through winemac.
struct layer_args { u64 hwnd, ok, width, height; char err[128]; };
static NTSTATUS make_layer(void *p)
{
    struct layer_args *a = p;
    @autoreleasepool {
        if (!device) {
            SAY(a->err, "no device yet");
            return 0;
        }
        if (!macdrv) macdrv = dlsym(RTLD_DEFAULT, "macdrv_functions");
        if (!macdrv) {
            SAY(a->err, "winemac's macdrv_functions not found");
            return 0;
        }
        if (!layer) {
            void *data = macdrv->get_win_data((void *)a->hwnd);
            if (!data) {
                SAY(a->err, "no winemac data for the window");
                return 0;
            }
            void *view = *(void **)((char *)data + 24);
            metal_view = view ? macdrv->view_create_metal_view(view, (__bridge void *)device) : NULL;
            layer = metal_view ? (__bridge CAMetalLayer *)macdrv->view_get_metal_layer(metal_view) : nil;
            macdrv->release_win_data(data);
            if (!layer) {
                SAY(a->err, view ? "no Metal layer on the window's view" : "the window has no view yet");
                return 0;
            }
            macdrv->on_main_thread(^{
                layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
                // `VICTORY_METAL_DISPLAY_SYNC=0` presents without waiting for the display's refresh,
                // lifting the cap at the display rate (tearing possible). Default: on, as before.
                const char *ds = getenv("VICTORY_METAL_DISPLAY_SYNC");
                if (ds && strcmp(ds, "0") == 0) layer.displaySyncEnabled = NO;
                install_mouse_monitor_main();
            });
        }
        CGSize size = fit_layer();
        a->width = size.width;
        a->height = size.height;
        a->ok = 1;
    }
    return 0;
}

// The present pass: a full-screen triangle that samples the plane at the
// nearest texel centre for each drawable pixel (composite.rs's rule), plus
// an optional live FPS HUD pill (disable with VICTORY_METAL_FPS_OVERLAY=0).
static id<MTLRenderPipelineState> present_pipeline, present_linear_pipeline, overlay_pipeline, fps_hud_pipeline, panel_pipeline;
// The counter's rows: 0 the frame rate and time,
// 1 the Mac's CPU and the program's memory, 2 and 3 the shader queue while pipelines are being made, with a bar under
// them. 32 glyphs a row; a glyph's top bit marks it dim (labels, units), the next one marks it on a chip of its own
// (VIctory's: frame generation making frames).
struct fps_hud_uniform {
    float rect[4];
    float inv_target[4];
    float color[4];
    uint32_t count0, fps_chars, count1, count2;
    uint32_t count3, bar_on;
    float bar_frac, bar_w;
    uint8_t chars[128];
};
static NSString *const PRESENT_SOURCE = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct V { float4 position [[position]]; float2 uv; };\n"
    "vertex V present_vertex(uint id [[vertex_id]]) {\n"
    "    float2 uv = float2((id << 1) & 2, id & 2);\n"
    "    V v; v.position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); v.uv = uv; return v;\n"
    "}\n"
    "fragment float4 present_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    uint2 size = uint2(plane.get_width(), plane.get_height());\n"
    "    uint2 at = min(uint2(v.uv * float2(size)), size - 1);\n"
    "    return float4(plane.read(at).rgb, 1);\n"
    "}\n"
    "fragment float4 present_linear_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
    "    return float4(plane.sample(s, v.uv).rgb, 1);\n"
    "}\n"
    "fragment float4 overlay_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    uint2 size = uint2(plane.get_width(), plane.get_height());\n"
    "    uint2 at = min(uint2(v.uv * float2(size)), size - 1);\n"
    "    return plane.read(at);\n"
    "}\n"
    "struct FpsHud {\n"
    "    float4 rect;\n"
    "    float4 inv_target;\n"
    "    float4 color;\n"
    "    uint count0, fps_chars, count1, count2;\n"
    "    uint count3, bar_on;\n"
    "    float bar_frac, bar_w;\n"
    "    uchar chars[128];\n"
    "};\n"
    "constant uchar kHudGlyphs[44][7] = {\n"
    "    {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},\n" // 0
    "    {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},\n" // 1
    "    {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F},\n" // 2
    "    {0x0E,0x11,0x01,0x06,0x01,0x11,0x0E},\n" // 3
    "    {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},\n" // 4
    "    {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},\n" // 5
    "    {0x0E,0x10,0x1E,0x11,0x11,0x11,0x0E},\n" // 6
    "    {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},\n" // 7
    "    {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},\n" // 8
    "    {0x0E,0x11,0x11,0x0F,0x01,0x01,0x0E},\n" // 9
    "    {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C},\n" // 10: .
    "    {0x00,0x00,0x00,0x00,0x00,0x00,0x00},\n" // 11: space
    "    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},\n" // 12: F
    "    {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},\n" // 13: P
    "    {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E},\n" // 14: S
    "    {0x00,0x00,0x1A,0x15,0x15,0x11,0x11},\n" // 15: m
    "    {0x00,0x00,0x0F,0x10,0x0E,0x01,0x1E},\n" // 16: s
    "    {0x00,0x00,0x00,0x1F,0x00,0x00,0x00},\n" // 17: -
    "    {0x00,0x00,0x00,0x04,0x00,0x00,0x00},\n" // 18: dot sep
    "    {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E},\n" // 19: C
    "    {0x11,0x11,0x11,0x11,0x11,0x11,0x0E},\n" // 20: U
    "    {0x18,0x19,0x02,0x04,0x08,0x13,0x03},\n" // 21: %
    "    {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},\n" // 22: R
    "    {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11},\n" // 23: A
    "    {0x11,0x1B,0x15,0x15,0x11,0x11,0x11},\n" // 24: M
    "    {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F},\n" // 25: G
    "    {0x00,0x00,0x0E,0x11,0x11,0x11,0x0E},\n" // 26: o
    "    {0x00,0x00,0x1E,0x11,0x1E,0x10,0x10},\n" // 27: p
    "    {0x04,0x00,0x0C,0x04,0x04,0x04,0x0E},\n" // 28: i
    "    {0x0C,0x04,0x04,0x04,0x04,0x04,0x0E},\n" // 29: l
    "    {0x00,0x00,0x1E,0x11,0x11,0x11,0x11},\n" // 30: n
    "    {0x00,0x00,0x0F,0x11,0x0F,0x01,0x0E},\n" // 31: g
    "    {0x1F,0x04,0x04,0x04,0x04,0x04,0x04},\n" // 32: T
    "    {0x00,0x00,0x0E,0x11,0x1F,0x10,0x0E},\n" // 33: e
    "    {0x00,0x00,0x11,0x0A,0x04,0x0A,0x11},\n" // 34: x
    "    {0x04,0x04,0x0E,0x04,0x04,0x05,0x02},\n" // 35: t
    "    {0x00,0x00,0x11,0x11,0x11,0x11,0x0F},\n" // 36: u
    "    {0x00,0x00,0x16,0x19,0x10,0x10,0x10},\n" // 37: r
    "    {0x10,0x10,0x16,0x19,0x11,0x11,0x11},\n" // 38: h
    "    {0x00,0x00,0x0E,0x01,0x0F,0x11,0x0F},\n" // 39: a
    "    {0x01,0x01,0x0D,0x13,0x11,0x11,0x0F},\n" // 40: d
    "    {0x06,0x09,0x08,0x1C,0x08,0x08,0x08},\n" // 41: f
    "    {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00},\n" // 42: :
    "    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F},\n" // 43: E
    "};\n"
    // The glyph cell at `gp` (glyph pixels from the text's corner): its row (10 glyph pixels apart), its index in the
    // row and its raw code, with `ry` the cell's line (-1 to 8: a chip reaches a pixel above and below the glyph).
    "static inline bool hud_cell(int2 gp, constant FpsHud &h, thread uint &row_out, thread uint &ci_out, thread int &ry_out, thread uchar &raw_out) {\n"
    "    if (gp.x < 0 || gp.y < -1) return false;\n"
    "    uint yy = uint(gp.y + 1);\n"
    "    uint row = yy / 10u;\n"
    "    int ry = int(yy % 10u) - 1;\n"
    "    if (row > 3u) return false;\n"
    "    uint cnt = row == 0u ? h.count0 : row == 1u ? h.count1 : row == 2u ? h.count2 : h.count3;\n"
    "    uint ci = uint(gp.x) / 6u;\n"
    "    if (ci >= cnt) return false;\n"
    "    row_out = row; ci_out = ci; ry_out = ry;\n"
    "    raw_out = h.chars[row * 32u + ci];\n"
    "    return true;\n"
    "}\n"
    "static inline bool hud_lit(int2 gp, int ry, uchar raw) {\n"
    "    uint gx = uint(gp.x) % 6u;\n"
    "    uchar g = raw & 0x3Fu;\n"
    "    if (ry < 0 || ry >= 7 || gx >= 5u || g >= 44u) return false;\n"
    "    return ((kHudGlyphs[g][ry] >> (4u - gx)) & 1u) != 0u;\n"
    "}\n"
    "vertex V fps_hud_vertex(uint id [[vertex_id]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    const float2 c[6] = { float2(0,0), float2(1,0), float2(0,1), float2(1,0), float2(1,1), float2(0,1) };\n"
    "    float2 k = c[id];\n"
    "    float2 px = h.rect.xy + k * h.rect.zw;\n"
    "    float2 ndc = float2(px.x * h.inv_target.x * 2.0 - 1.0, 1.0 - px.y * h.inv_target.y * 2.0);\n"
    "    V o; o.position = float4(ndc, 0.0, 1.0); o.uv = k * h.rect.zw; return o;\n"
    "}\n"
    "fragment float4 fps_hud_fragment(V v [[stage_in]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    float sc = h.inv_target.z;\n"
    "    float radius = 3.5 * sc;\n"
    "    float2 half_sz = h.rect.zw * 0.5;\n"
    "    float2 q = abs(v.uv - half_sz) - (half_sz - radius);\n"
    "    float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;\n"
    "    if (d > 0.5) discard_fragment();\n"
    "    float edge_a = clamp(0.5 - d, 0.0, 1.0);\n"
    "    float border = smoothstep(-1.5, -0.5, d);\n"
    "    float4 bg = mix(float4(0.05, 0.07, 0.10, 0.76), float4(1.0, 1.0, 1.0, 0.24), border);\n"
    "    bg.a *= edge_a;\n"
    "    int2 gp = int2(floor((v.uv - float2(5.0 * sc, 3.0 * sc)) / sc));\n"
    "    uint row = 0, ci = 0; int ry = 0; uchar raw = 0;\n"
    "    if (hud_cell(gp, h, row, ci, ry, raw)) {\n"
    // Frame generation's chip: dark glyphs on a bright cyan cell, a pixel taller than the glyphs each way.
    "        if ((raw & 0x40u) != 0u && ry <= 7) {\n"
    "            return hud_lit(gp, ry, raw) ? float4(0.02, 0.05, 0.08, edge_a) : float4(0.25, 0.86, 1.00, 0.97 * edge_a);\n"
    "        }\n"
    "        if (hud_lit(gp, ry, raw)) {\n"
    "            bool dim = (raw & 0x80u) != 0u;\n"
    "            float3 fg = (row == 0u && ci < h.fps_chars) ? h.color.rgb\n"
    "                      : (row >= 2u) ? float3(1.00, 0.80, 0.30) : float3(0.93, 0.95, 0.98);\n"
    "            if (dim) fg = (row >= 2u) ? float3(0.72, 0.62, 0.42) : float3(0.52, 0.57, 0.65);\n"
    "            return float4(fg, 0.98 * edge_a);\n"
    "        }\n"
    "    }\n"
    // The shader queue's progress: a thin bar under the last row.
    "    if (h.bar_on != 0u && gp.y >= 39 && gp.y < 41 && gp.x >= 0 && float(gp.x) < h.bar_w) {\n"
    "        bool full = float(gp.x) < h.bar_w * h.bar_frac;\n"
    "        return full ? float4(1.00, 0.80, 0.30, 0.95 * edge_a) : float4(1.0, 1.0, 1.0, 0.14 * edge_a);\n"
    "    }\n"
    "    int2 sp = gp - int2(1, 1);\n"
    "    uint srow = 0, sci = 0; int sry = 0; uchar sraw = 0;\n"
    "    if (hud_cell(sp, h, srow, sci, sry, sraw) && (sraw & 0x40u) == 0u && hud_lit(sp, sry, sraw)) {\n"
    "        return float4(0.0, 0.0, 0.0, 0.85 * edge_a);\n"
    "    }\n"
    "    return bg;\n"
    "}\n"
    // A panel of the layer's own (entry 18): its texels as they are, one to a pixel of the drawable.
    "fragment float4 panel_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    uint2 size = uint2(plane.get_width(), plane.get_height());\n"
    "    uint2 at = min(uint2(v.uv), size - 1);\n"
    "    return float4(plane.read(at).rgb, 1);\n"
    "}\n";

// What the environment asks for; the settings menu changes `fps_overlay_on` while the title runs (entry 18).
static int fps_overlay_env(void)
{
    const char *e = getenv("VICTORY_METAL_FPS_OVERLAY");
    return (!e || strcmp(e, "0") != 0) ? 1 : 0;
}
static int fps_overlay_on = -1;
static int fps_overlay_enabled(void)
{
    if (fps_overlay_on < 0) fps_overlay_on = fps_overlay_env();
    return fps_overlay_on;
}

static uint8_t hud_char_code(char ch)
{
    if (ch >= '0' && ch <= '9') return (uint8_t)(ch - '0');
    switch (ch) {
    case '.': return 10;
    case ' ': return 11;
    case 'F': return 12;
    case 'P': return 13;
    case 'S': return 14;
    case 'm': return 15;
    case 's': return 16;
    case '-': return 17;
    case '|': return 18;
    case 'C': return 19;
    case 'U': return 20;
    case '%': return 21;
    case 'R': return 22;
    case 'A': return 23;
    case 'M': return 24;
    case 'G': return 25;
    case 'o': return 26;
    case 'p': return 27;
    case 'i': return 28;
    case 'l': return 29;
    case 'n': return 30;
    case 'g': return 31;
    case 'T': return 32;
    case 'e': return 33;
    case 'x': return 34;
    case 't': return 35;
    case 'u': return 36;
    case 'r': return 37;
    case 'h': return 38;
    case 'a': return 39;
    case 'd': return 40;
    case 'f': return 41;
    case ':': return 42;
    case 'E': return 43;
    default:  return 11;
    }
}

// When frame generation presented each of its last made frames, for the counter (to show the rate frame generation
// presents at beside the title's). Written and read on the presenting thread.
static u64 fg_shown_ts[64];
static unsigned fg_shown_head;
static void fg_note_shown(void)
{
    fg_shown_ts[fg_shown_head++ & 63] = now_ns();
}

// The shader queue as the PE side last told it (each present): pipelines queued and not made yet, and made so far.
static _Atomic u64 hud_pipes_left, hud_pipes_done;

// The counter of a real frame. `fg_armed`: frame generation is on and this Mac has it (whether or not it made frames).
static void fill_fps_hud(struct fps_hud_uniform *hud, float target_w, float target_h, int fg_armed)
{
    static u64 ts[64];
    static int head = 0, count = 0;
    static double disp_fps = -1.0, disp_ms = -1.0, disp_shown = -1.0;
    static u64 last_update = 0;
    static double disp_cpu = -1.0, disp_ram_gb = -1.0;
    static u64 last_sys_update = 0;
    static int have_cpu = 0;
    static u64 prev_active = 0, prev_total = 0;

    u64 now = now_ns();
    ts[head] = now;
    head = (head + 1) & 63;
    if (count < 64) count++;

    if (count >= 2 && (last_update == 0 || now - last_update >= 200000000ull)) {
        // Walk back up to ~500 ms (at least 2 samples) for a smooth live reading.
        int n = 1;
        u64 oldest = now;
        for (int i = 1; i < count; i++) {
            u64 t = ts[(head - 1 - i) & 63];
            if (now - t > 500000000ull && n >= 2) break;
            oldest = t;
            n++;
        }
        if (n >= 2 && now > oldest) {
            double dt = (double)(now - oldest) * 1e-9;
            disp_fps = (double)(n - 1) / dt;
            disp_ms = (disp_fps > 0.01) ? (1000.0 / disp_fps) : 999.9;
            // The pictures shown in the same stretch: the title's and the ones frame generation made between them.
            int made = 0;
            for (int i = 0; i < 64; i++) if (fg_shown_ts[i] > oldest && fg_shown_ts[i] <= now) made++;
            disp_shown = made ? (double)(n - 1 + made) / dt : -1.0;
            last_update = now;
        }
    }

    // The Mac's CPU (all cores, from the host's tick counts) and the program's memory (its physical footprint, the
    // figure Activity Monitor shows, Metal's buffers and textures in it), twice a second: two kernel calls.
    if (last_sys_update == 0 || now - last_sys_update >= 500000000ull) {
        last_sys_update = now;
        host_cpu_load_info_data_t cpu;
        mach_msg_type_number_t ccnt = HOST_CPU_LOAD_INFO_COUNT;
        if (host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO, (host_info_t)&cpu, &ccnt) == KERN_SUCCESS) {
            u64 active = (u64)cpu.cpu_ticks[CPU_STATE_USER]
                       + (u64)cpu.cpu_ticks[CPU_STATE_SYSTEM]
                       + (u64)cpu.cpu_ticks[CPU_STATE_NICE];
            u64 total = active + (u64)cpu.cpu_ticks[CPU_STATE_IDLE];
            if (have_cpu && total > prev_total) {
                double pct = 100.0 * (double)(active - prev_active) / (double)(total - prev_total);
                if (pct < 0.0) pct = 0.0;
                if (pct > 100.0) pct = 100.0;
                disp_cpu = pct;
            }
            prev_active = active;
            prev_total = total;
            have_cpu = 1;
        }
        task_vm_info_data_t vm;
        mach_msg_type_number_t vcnt = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &vcnt) == KERN_SUCCESS) {
            u64 bytes = vm.phys_footprint ? (u64)vm.phys_footprint : (u64)vm.resident_size;
            disp_ram_gb = (double)bytes / 1073741824.0;
        }
    }

    // Rows are text with '\x01' switching dim (labels, units) on and off and '\x02' frame generation's chip.
    char row0[64], row1[48], row2[48], row3[48];
    int fps_len = 4;
    if (disp_fps >= 0.0) {
        double f = disp_fps > 999.9 ? 999.9 : disp_fps;
        double m = disp_ms > 999.9 ? 999.9 : disp_ms;
        fps_len = snprintf(row0, sizeof(row0), "%4.1f", f);
        if (fps_len < 0 || fps_len > 8) fps_len = 5;
        if (disp_shown >= 0.0) {
            // Frame generation making frames ("40 FG", not "20 FPS 40 FG"): the rate the window
            // shows, on its chip in place of the title's rate, then the title's frame time.
            double g = disp_shown > 999.9 ? 999.9 : disp_shown;
            fps_len = 0;
            snprintf(row0, sizeof(row0), "\x02 %4.1f FG \x02\x01 | \x01%4.1f\x01 ms", g, m);
        } else if (fg_armed) {
            // On, but no frame made in the last half second (a menu, a loading screen, a history starting over).
            snprintf(row0 + fps_len, sizeof(row0) - (size_t)fps_len, "\x01 FPS | \x01%4.1f\x01 ms | FG idle", m);
        } else {
            snprintf(row0 + fps_len, sizeof(row0) - (size_t)fps_len, "\x01 FPS | \x01%4.1f\x01 ms", m);
        }
    } else {
        snprintf(row0, sizeof(row0), "--.-\x01 FPS | \x01--.-\x01 ms");
    }
    char cpu[8], ram[8];
    if (disp_cpu >= 0.0) snprintf(cpu, sizeof(cpu), "%3.0f%%", disp_cpu); else snprintf(cpu, sizeof(cpu), " --%%");
    if (disp_ram_gb >= 0.0) snprintf(ram, sizeof(ram), "%4.1fG", disp_ram_gb > 99.9 ? 99.9 : disp_ram_gb);
    else snprintf(ram, sizeof(ram), "--.-G");
    snprintf(row1, sizeof(row1), "\x01" "CPU\x01 %s\x01 | RAM\x01 %s", cpu, ram);

    // The shader queue: a session runs from the first queued pipeline until the queue has been empty for 3 s. Its rows
    // are shown while pipelines are queued and 0.75 s after (so a queue emptied and filled again does not blink). ETA
    // from the last 20 s of progress.
    static u64 sess_start = 0, sess_done0 = 0, empty_since = 0, last_busy = 0;
    static u64 rate_t[48], rate_d[48];
    static int rate_head = 0, rate_n = 0;
    static u64 rate_last = 0;
    u64 pipes_left = atomic_load_explicit(&hud_pipes_left, memory_order_relaxed);
    u64 pipes_done = atomic_load_explicit(&hud_pipes_done, memory_order_relaxed);
    if (pipes_left > 0) last_busy = now;
    int compiling = pipes_left > 0 || (last_busy > 0 && now - last_busy < 750000000ull);
    if (compiling) {
        empty_since = 0;
        if (sess_start == 0) { sess_start = now; sess_done0 = pipes_done; rate_n = 0; }
    } else if (sess_start != 0) {
        if (empty_since == 0) empty_since = now;
        else if (now - empty_since > 3000000000ull) sess_start = 0;
    }
    if (sess_start != 0 && (rate_last == 0 || now - rate_last >= 500000000ull)) {
        rate_last = now;
        rate_t[rate_head] = now; rate_d[rate_head] = pipes_done;
        rate_head = (rate_head + 1) % 48;
        if (rate_n < 48) rate_n++;
    }
    row2[0] = row3[0] = 0;
    float bar_frac = 0.0f;
    if (compiling && sess_start != 0) {
        u64 done_s = pipes_done > sess_done0 ? pipes_done - sess_done0 : 0;
        snprintf(row2, sizeof(row2), "Shaders %llu\x01 left | \x01%llu\x01 done",
                 (unsigned long long)pipes_left, (unsigned long long)done_s);
        u64 spent = (now - sess_start) / 1000000000ull;
        double rate = 0.0;
        if (rate_n >= 4) {
            int newest = (rate_head + 47) % 48, oldest = (rate_head + 48 - rate_n) % 48;
            double dt = (double)(rate_t[newest] - rate_t[oldest]) * 1e-9;
            if (dt > 0.5 && rate_d[newest] >= rate_d[oldest]) rate = (double)(rate_d[newest] - rate_d[oldest]) / dt;
        }
        char eta[16];
        if (pipes_left == 0) snprintf(eta, sizeof(eta), "0:00");
        else if (rate > 0.01) {
            u64 s = (u64)((double)pipes_left / rate);
            if (s >= 6000) snprintf(eta, sizeof(eta), "%llu:%02llu:%02llu", s / 3600, s / 60 % 60, s % 60);
            else snprintf(eta, sizeof(eta), "%llu:%02llu", s / 60, s % 60);
        } else snprintf(eta, sizeof(eta), "--:--");
        snprintf(row3, sizeof(row3), "\x01" "spent\x01 %llu:%02llu\x01 | ETA\x01 %s",
                 (unsigned long long)(spent / 60), (unsigned long long)(spent % 60), eta);
        u64 all = done_s + pipes_left;
        bar_frac = all ? (float)((double)done_s / (double)all) : 1.0f;
    }

    memset(hud, 0, sizeof(*hud));
    const char *rows[4] = { row0, row1, row2, row3 };
    uint32_t lens[4] = { 0, 0, 0, 0 };
    for (int r = 0; r < 4; r++) {
        int dim = 0, chip = 0;
        for (const char *c = rows[r]; *c && lens[r] < 32; c++) {
            if (*c == '\x01') { dim = !dim; continue; }
            if (*c == '\x02') { chip = !chip; continue; }
            uint8_t g = hud_char_code(*c);
            if (chip) g |= 0x40;
            else if (dim || *c == '|') g |= 0x80;
            hud->chars[32u * (uint32_t)r + lens[r]++] = g;
        }
    }
    hud->count0 = lens[0];
    hud->fps_chars = (uint32_t)fps_len;
    hud->count1 = lens[1];
    hud->count2 = lens[2];
    hud->count3 = lens[3];

    uint32_t max_len = 1;
    for (int r = 0; r < 4; r++) if (lens[r] > max_len) max_len = lens[r];
    // Drawable pixels a glyph pixel: 2 (small; 4 suits a Retina window, 3 a 1080p one).
    // VICTORY_METAL_HUD_SCALE=1 to 6 sets it.
    static float sc_env = -1.0f;
    if (sc_env < 0.0f) {
        const char *e = getenv("VICTORY_METAL_HUD_SCALE");
        int v = e ? atoi(e) : 0;
        sc_env = (v >= 1 && v <= 6) ? (float)v : 0.0f;
    }
    float sc =sc_env > 0.0f ? sc_env : 2.0f;
    float text_w = (float)(max_len * 6u - 1u);
    hud->bar_on = lens[2] > 0 ? 1u : 0u;
    hud->bar_frac = bar_frac;
    hud->bar_w = text_w;
    // Padding 5 x 3 glyph pixels; rows 10 apart; the bar ends at 41.
    float box_w = (text_w + 10.0f) * sc;
    float box_h = ((lens[2] > 0 ? 41.0f : 17.0f) + 6.0f) * sc;
    float margin = 6.0f * sc;
    hud->rect[0] = margin;
    hud->rect[1] = margin;
    hud->rect[2] = box_w;
    hud->rect[3] = box_h;
    hud->inv_target[0] = target_w > 0.0f ? (1.0f / target_w) : 0.0f;
    hud->inv_target[1] = target_h > 0.0f ? (1.0f / target_h) : 0.0f;
    hud->inv_target[2] = sc;
    hud->inv_target[3] = 0.0f;

    if (disp_fps < 0.0 || disp_fps >= 28.0) {
        hud->color[0] = 0.35f; hud->color[1] = 0.96f; hud->color[2] = 0.55f; hud->color[3] = 1.0f;
    } else if (disp_fps >= 20.0) {
        hud->color[0] = 1.00f; hud->color[1] = 0.82f; hud->color[2] = 0.25f; hud->color[3] = 1.0f;
    } else {
        hud->color[0] = 1.00f; hud->color[1] = 0.38f; hud->color[2] = 0.35f; hud->color[3] = 1.0f;
    }
}

static id<MTLRenderPipelineState> make_present_pipeline(void)
{
    if (present_pipeline) return present_pipeline;
    NSError *e = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:PRESENT_SOURCE options:nil error:&e];
    if (!library) {
        fprintf(stderr, "victory_metal: present shader failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"present_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"present_fragment"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    present_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    d.fragmentFunction = [library newFunctionWithName:@"present_linear_fragment"];
    present_linear_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // The overlay plane over it: lerp by the overlay's alpha (composite.rs).
    d.fragmentFunction = [library newFunctionWithName:@"overlay_fragment"];
    d.colorAttachments[0].blendingEnabled = YES;
    d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
    d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    overlay_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // Live FPS HUD overlay (drawn on top of game & UI overlay).
    d.vertexFunction = [library newFunctionWithName:@"fps_hud_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"fps_hud_fragment"];
    fps_hud_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // The layer's own panels (entry 18): the counter's rectangle, a texture's texels in it.
    d.fragmentFunction = [library newFunctionWithName:@"panel_fragment"];
    d.colorAttachments[0].blendingEnabled = NO;
    panel_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    return present_pipeline;
}

// 3: presents frame `frame`: texture `texture` scaled to the drawable, or a
// clear to a colour that moves with the frame number when it is 0. The
// present is committed behind everything submitted before it. `cpu_ns` is
// the time in this call, `waited_ns` the part of it spent waiting for a
// drawable. Every `refit` frames the drawable size follows the window.
// VICTORY_METAL_PRESENT_FILTER=nearest (default) | linear | metalfx: how the title's output plane is scaled to the drawable.
// metalfx is Apple's spatial scaler (MTLFXSpatialScaler), used only when the drawable is at least as big as the plane in both
// directions (it cannot shrink); otherwise the present stays nearest. The plane is copied into the scaler's own tracked texture
// first, behind the title's fence, because the scaler's encoder cannot wait on a fence.
// What the environment asks for; the settings menu changes `present_filter_mode` while the title runs (entry 18).
static int present_filter_env(void)
{
    const char *e = getenv("VICTORY_METAL_PRESENT_FILTER");
    return !e ? 0 : !strcmp(e, "linear") ? 1 : !strcmp(e, "metalfx") ? 2 : 0;
}
static int present_filter_mode = -1;
static int present_filter(void)
{
    if (present_filter_mode < 0) {
        present_filter_mode = present_filter_env();
        if (present_filter_mode) fprintf(stderr, "victory_metal: present filter %s\n", present_filter_mode == 1 ? "linear" : "metalfx");
    }
    return present_filter_mode;
}
static id<MTLFXSpatialScaler> fx_scaler;
static id<MTLTexture> fx_in, fx_out;
static NSUInteger fx_iw, fx_ih, fx_ow, fx_oh;
static MTLPixelFormat fx_ifmt, fx_ofmt;
static int fx_failed;
static id<MTLTexture> fx_prepare(id<MTLTexture> plane, id<MTLTexture> target)
{
    if (fx_failed || plane.width > target.width || plane.height > target.height) return nil;
    if (fx_scaler && fx_iw == plane.width && fx_ih == plane.height && fx_ow == target.width && fx_oh == target.height &&
        fx_ifmt == plane.pixelFormat && fx_ofmt == target.pixelFormat)
        return fx_out;
    fx_scaler = nil; fx_in = nil; fx_out = nil;
    if (![MTLFXSpatialScalerDescriptor supportsDevice:device]) { fx_failed = 1; fprintf(stderr, "victory_metal: MetalFX spatial scaler not supported here\n"); return nil; }
    MTLFXSpatialScalerDescriptor *d = [MTLFXSpatialScalerDescriptor new];
    d.inputWidth = plane.width; d.inputHeight = plane.height;
    d.outputWidth = target.width; d.outputHeight = target.height;
    d.colorTextureFormat = plane.pixelFormat; d.outputTextureFormat = target.pixelFormat;
    d.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
    id<MTLFXSpatialScaler> s = [d newSpatialScalerWithDevice:device];
    if (!s) { fx_failed = 1; fprintf(stderr, "victory_metal: MetalFX spatial scaler refused %lux%lu format %lu -> %lux%lu format %lu\n", (unsigned long)plane.width, (unsigned long)plane.height, (unsigned long)plane.pixelFormat, (unsigned long)target.width, (unsigned long)target.height, (unsigned long)target.pixelFormat); return nil; }
    MTLTextureDescriptor *ti = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:plane.pixelFormat width:plane.width height:plane.height mipmapped:NO];
    ti.storageMode = MTLStorageModePrivate; ti.usage = s.colorTextureUsage | MTLTextureUsageShaderRead;
    MTLTextureDescriptor *to = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:target.pixelFormat width:target.width height:target.height mipmapped:NO];
    to.storageMode = MTLStorageModePrivate; to.usage = s.outputTextureUsage | MTLTextureUsageShaderRead;
    fx_in = [device newTextureWithDescriptor:ti]; fx_out = [device newTextureWithDescriptor:to];
    if (!fx_in || !fx_out) { fx_failed = 1; fx_in = nil; fx_out = nil; return nil; }
    fx_scaler = s; fx_iw = plane.width; fx_ih = plane.height; fx_ow = target.width; fx_oh = target.height; fx_ifmt = plane.pixelFormat; fx_ofmt = target.pixelFormat;
    fprintf(stderr, "victory_metal: MetalFX spatial scaler %lux%lu -> %lux%lu\n", (unsigned long)fx_iw, (unsigned long)fx_ih, (unsigned long)fx_ow, (unsigned long)fx_oh);
    return fx_out;
}

// `VICTORY_METALFX_FG=1`: a frame between every two the title presents, made by
// MTLFXFrameInterpolator from the depth and motion vectors of the temporal upscale.
// MetalFX Frame Interpolation (`MTLFXFrameInterpolator`, macOS 26+).
// Live presentation FG (`VICTORY_METALFX_FG=1`) consumes the exact depth and
// motion-vector snapshots captured by `K_TEMPORAL_UPSCALE`, generates an
// intermediate frame with `MTLFXFrameInterpolator`, composites the crisp UI
// overlay onto both frames independently, and paces the real frame via
// non-blocking `presentDrawable:afterMinimumDuration:`.
static int mfx_fg_ok;
// The environment asks for it, whether or not this Mac has it (the settings menu's "default", entry 18).
static int mfx_fg_env;
static int mfx_fg_mtl4_ok;
static int fg_mv_scale_custom;
static float fg_mv_sx = 1.0f, fg_mv_sy = 1.0f;

#if VICTORY_HAVE_MFX_FG
struct mfx_fg_entry {
    int used;
    int failed;
    u64 color_fmt, depth_fmt, motion_fmt, ui_fmt, output_fmt;
    u64 in_w, in_h, out_w, out_h;
    u64 last_use;
    __strong id interp; // id<MTLFXFrameInterpolator> on macOS 26+
};
#define MFX_FG_CACHE_CAP 4
static struct mfx_fg_entry mfx_fg_cache[MFX_FG_CACHE_CAP];
static u64 mfx_fg_use_clock;
#endif

// Guarded by `submit_lock`; `fg_snap_valid` and `fg_prev_ready` are atomic for
// lock-free pre-checks before `[layer nextDrawable]`.
static _Atomic int fg_snap_valid;
static _Atomic int fg_prev_ready;
static id<MTLTexture> fg_depth_r32f;
static u64 fg_depth_w, fg_depth_h, fg_depth_fmt, fg_depth_usage;
static id<MTLTexture> fg_motion_snap;
static u64 fg_mv_w, fg_mv_h, fg_mv_fmt, fg_mv_usage;
static id<MTLTexture> fg_prev_color;
static u64 fg_prev_w, fg_prev_h, fg_prev_fmt, fg_prev_usage;
static id<MTLTexture> fg_curr_color;
static u64 fg_curr_w, fg_curr_h, fg_curr_fmt, fg_curr_usage;
static id<MTLTexture> fg_interp_out;
static u64 fg_out_w, fg_out_h, fg_out_fmt, fg_out_usage;
static NSUInteger fg_snap_w, fg_snap_h;
static float fg_snap_mv_sx = 1.0f, fg_snap_mv_sy = 1.0f;
static float fg_snap_near = 0.1f, fg_snap_far = 1000.0f, fg_snap_fov = 60.0f, fg_snap_dt = 0.0f;
static int fg_snap_depth_rev = 1;
static int fg_snap_reset = 0;
static u64 fg_prev_time_ns;
static double fg_ema_dt = 1.0 / 30.0;
static int fg_need_reset = 1;
static u64 fg_interp_count;
static id<MTLComputePipelineState> fg_snap_pso[2]; // 0 = depth2d, 1 = r32f
static int fg_snap_pso_failed;

static int mfx_is_depth_format(MTLPixelFormat f)
{
    return f == MTLPixelFormatDepth32Float
        || f == MTLPixelFormatDepth32Float_Stencil8
        || f == MTLPixelFormatDepth16Unorm
        || f == MTLPixelFormatDepth24Unorm_Stencil8;
}

static void mfx_fg_init_once(void)
{
#if VICTORY_HAVE_MFX_FG
    if (@available(macOS 26.0, *)) {
        if ([MTLFXFrameInterpolatorDescriptor class]) {
            mfx_fg_ok = [MTLFXFrameInterpolatorDescriptor supportsDevice:device] ? 1 : 0;
            mfx_fg_mtl4_ok = [MTLFXFrameInterpolatorDescriptor supportsMetal4FX:device] ? 1 : 0;
        }
    }
#endif
    const char *fg = getenv("VICTORY_METALFX_FG");
    if (fg && fg[0] && strcmp(fg, "0") != 0 && strcasecmp(fg, "false") != 0 && strcasecmp(fg, "off") != 0) {
        mfx_fg_env = 1;
        if (mfx_fg_ok) {
            mfx_fg_enabled = 1;
            const char *mvs = getenv("VICTORY_METALFX_FG_MV_SCALE");
            if (mvs && mvs[0]) {
                float sx = 0.0f, sy = 0.0f;
                if (sscanf(mvs, "%f,%f", &sx, &sy) == 2) {
                    fg_mv_scale_custom = 1;
                    fg_mv_sx = sx;
                    fg_mv_sy = sy;
                }
            }
            fprintf(stderr, "victory_metal: MetalFX Frame Interpolation enabled (fg=1, metal4fx=%d, mv_scale=%s)\n",
                    mfx_fg_mtl4_ok, fg_mv_scale_custom ? mvs : "temporal-input-px");
        } else {
            fprintf(stderr, "victory_metal: VICTORY_METALFX_FG=1 requested but MTLFXFrameInterpolator is unavailable on this OS/GPU; falling back\n");
        }
    }
}

// Read once, at the first present or temporal upscale.
static void mfx_fg_init(void)
{
    static dispatch_once_t once;
    dispatch_once(&once, ^{ mfx_fg_init_once(); });
}

struct fg_snap_args { uint32_t w, h; float mv_sx, mv_sy; uint32_t depth_rev, clean; };

// VICTORY_METALFX_FG_CLEAN (a switch so that the two can be compared; the settings menu changes it while the title
// runs, entry 18): frame interpolation gets the motion
// vectors mended by the pass below and the title's own camera planes, field of view and frame time. Off, it gets the
// motion vectors as the title wrote them and the fixed camera it had before (near 0.1, far 1000, 60 degrees).
static int fg_clean_env(void)
{
    const char *e = getenv("VICTORY_METALFX_FG_CLEAN");
    return e && e[0] && strcmp(e, "0") != 0;
}
static int fg_clean_on = -1;
static int fg_clean(void)
{
    if (fg_clean_on < 0) fg_clean_on = fg_clean_env();
    return fg_clean_on;
}

// Gated by `clean`, the switch above. There is no explicit interpolate command; only the interpolation at the
// present.
// Combined single-pass compute pipeline for MetalFX Frame Interpolation:
// converts/copies active-rect depth into R32Float, inpaints non-finite and
// out-of-screen sentinel motion vectors (e.g. -10000.0) from the closest-depth
// valid neighbor (7x7) instead of zeroing moving objects, and applies 3x3
// closest-depth velocity dilation so moving silhouettes and light coronas keep
// foreground motion vectors without corrupting depth.
static id<MTLComputePipelineState> mfx_fg_snap_pipeline(int depth_is_r32f)
{
    int idx = depth_is_r32f ? 1 : 0;
    if (fg_snap_pso[idx] || fg_snap_pso_failed || !device) return fg_snap_pso[idx];
    static NSString *const src =
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"struct FgSnapArgs { uint w; uint h; float mv_sx; float mv_sy; uint depth_rev; uint clean; };\n"
        @"static inline bool mv_is_bad(float4 mv, FgSnapArgs a) {\n"
        @"    float2 px = mv.xy * float2(a.mv_sx, a.mv_sy);\n"
        @"    return !isfinite(mv.x) || !isfinite(mv.y)\n"
        @"        || fabs(mv.x) > 4096.0f || fabs(mv.y) > 4096.0f\n"
        @"        || fabs(px.x) > float(a.w) || fabs(px.y) > float(a.h);\n"
        @"}\n"
        @"static inline bool depth_is_closer(float cand, float cur, uint depth_rev) {\n"
        @"    return depth_rev != 0u ? (cand > cur) : (cand < cur);\n"
        @"}\n"
        @"kernel void fg_snap_depth_mv(\n"
        @"    depth2d<float, access::read> src_d [[texture(0)]],\n"
        @"    texture2d<float, access::read> src_m [[texture(1)]],\n"
        @"    texture2d<float, access::write> dst_d [[texture(2)]],\n"
        @"    texture2d<float, access::write> dst_m [[texture(3)]],\n"
        @"    constant FgSnapArgs &a [[buffer(0)]],\n"
        @"    uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    if (gid.x >= a.w || gid.y >= a.h) return;\n"
        @"    float d0 = src_d.read(gid);\n"
        @"    float d_clean = isfinite(d0) ? d0 : (a.depth_rev != 0u ? 0.0f : 1.0f);\n"
        @"    dst_d.write(float4(d_clean, 0.0f, 0.0f, 1.0f), gid);\n"
        @"    float4 m0 = src_m.read(gid);\n"
        @"    if (a.clean == 0u) { dst_m.write(m0, gid); return; }\n"
        @"    bool bad = mv_is_bad(m0, a);\n"
        @"    float4 best_m = bad ? float4(0.0f) : m0;\n"
        @"    float best_d = bad ? (a.depth_rev != 0u ? -1.0f : 2.0f) : d_clean;\n"
        @"    int rad = bad ? 3 : 1;\n"
        @"    int x0 = max(0, int(gid.x) - rad);\n"
        @"    int x1 = min(int(a.w) - 1, int(gid.x) + rad);\n"
        @"    int y0 = max(0, int(gid.y) - rad);\n"
        @"    int y1 = min(int(a.h) - 1, int(gid.y) + rad);\n"
        @"    for (int ny = y0; ny <= y1; ny++) {\n"
        @"        for (int nx = x0; nx <= x1; nx++) {\n"
        @"            uint2 np = uint2(uint(nx), uint(ny));\n"
        @"            float4 nm = src_m.read(np);\n"
        @"            if (mv_is_bad(nm, a)) continue;\n"
        @"            float nd = src_d.read(np);\n"
        @"            if (!isfinite(nd)) continue;\n"
        @"            if (depth_is_closer(nd, best_d, a.depth_rev)) {\n"
        @"                best_d = nd;\n"
        @"                best_m = nm;\n"
        @"            }\n"
        @"        }\n"
        @"    }\n"
        @"    dst_m.write(best_m, gid);\n"
        @"}\n"
        @"kernel void fg_snap_r32f_mv(\n"
        @"    texture2d<float, access::read> src_d [[texture(0)]],\n"
        @"    texture2d<float, access::read> src_m [[texture(1)]],\n"
        @"    texture2d<float, access::write> dst_d [[texture(2)]],\n"
        @"    texture2d<float, access::write> dst_m [[texture(3)]],\n"
        @"    constant FgSnapArgs &a [[buffer(0)]],\n"
        @"    uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    if (gid.x >= a.w || gid.y >= a.h) return;\n"
        @"    float d0 = src_d.read(gid).r;\n"
        @"    float d_clean = isfinite(d0) ? d0 : (a.depth_rev != 0u ? 0.0f : 1.0f);\n"
        @"    dst_d.write(float4(d_clean, 0.0f, 0.0f, 1.0f), gid);\n"
        @"    float4 m0 = src_m.read(gid);\n"
        @"    if (a.clean == 0u) { dst_m.write(m0, gid); return; }\n"
        @"    bool bad = mv_is_bad(m0, a);\n"
        @"    float4 best_m = bad ? float4(0.0f) : m0;\n"
        @"    float best_d = bad ? (a.depth_rev != 0u ? -1.0f : 2.0f) : d_clean;\n"
        @"    int rad = bad ? 3 : 1;\n"
        @"    int x0 = max(0, int(gid.x) - rad);\n"
        @"    int x1 = min(int(a.w) - 1, int(gid.x) + rad);\n"
        @"    int y0 = max(0, int(gid.y) - rad);\n"
        @"    int y1 = min(int(a.h) - 1, int(gid.y) + rad);\n"
        @"    for (int ny = y0; ny <= y1; ny++) {\n"
        @"        for (int nx = x0; nx <= x1; nx++) {\n"
        @"            uint2 np = uint2(uint(nx), uint(ny));\n"
        @"            float4 nm = src_m.read(np);\n"
        @"            if (mv_is_bad(nm, a)) continue;\n"
        @"            float nd = src_d.read(np).r;\n"
        @"            if (!isfinite(nd)) continue;\n"
        @"            if (depth_is_closer(nd, best_d, a.depth_rev)) {\n"
        @"                best_d = nd;\n"
        @"                best_m = nm;\n"
        @"            }\n"
        @"        }\n"
        @"    }\n"
        @"    dst_m.write(best_m, gid);\n"
        @"}\n";
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    NSString *names[2] = { @"fg_snap_depth_mv", @"fg_snap_r32f_mv" };
    for (int i = 0; i < 2; i++) {
        id<MTLFunction> fn = lib ? [lib newFunctionWithName:names[i]] : nil;
        fg_snap_pso[i] = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
    }
    if (!fg_snap_pso[0] || !fg_snap_pso[1]) {
        fg_snap_pso_failed = 1;
        fprintf(stderr, "victory_metal: fg_snap pipeline failed: %s\n",
                err.localizedDescription.UTF8String ?: "?");
    }
    return fg_snap_pso[idx];
}

static id<MTLTexture> mfx_ensure_private_tex(
    __strong id<MTLTexture> *slot, u64 *sw, u64 *sh, u64 *sfmt, u64 *susage,
    NSUInteger w, NSUInteger h, MTLPixelFormat fmt, MTLTextureUsage usage,
    NSMutableArray *cb_retain)
{
    if (*slot && *sw == (u64)w && *sh == (u64)h && *sfmt == (u64)fmt
        && ((*susage & (u64)usage) == (u64)usage)) {
        return *slot;
    }
    if (*slot) {
        if (cb_retain) [cb_retain addObject:*slot];
        os_unfair_lock_lock(&residency_lock);
        [residency removeAllocation:*slot];
        os_unfair_lock_unlock(&residency_lock);
        *slot = nil;
    }
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                  width:w
                                                                                 height:h
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    td.usage = usage;
    id<MTLTexture> t = [device newTextureWithDescriptor:td];
    if (!t) return nil;
    make_resident(t);
    *slot = t;
    *sw = (u64)w;
    *sh = (u64)h;
    *sfmt = (u64)fmt;
    *susage = (u64)usage;
    return t;
}

#if VICTORY_HAVE_MFX_FG
API_AVAILABLE(macos(26.0))
static id<MTLFXFrameInterpolator> mfx_get_frame_interpolator(
    MTLPixelFormat color_fmt, MTLPixelFormat depth_fmt, MTLPixelFormat motion_fmt,
    MTLPixelFormat ui_fmt, MTLPixelFormat output_fmt,
    NSUInteger in_w, NSUInteger in_h, NSUInteger out_w, NSUInteger out_h)
{
    if (!mfx_fg_ok || !in_w || !in_h || !out_w || !out_h) return nil;
    int victim = 0;
    u64 oldest = ~0ull;
    for (int i = 0; i < MFX_FG_CACHE_CAP; i++) {
        struct mfx_fg_entry *e = &mfx_fg_cache[i];
        if (e->used && e->color_fmt == (u64)color_fmt && e->depth_fmt == (u64)depth_fmt
            && e->motion_fmt == (u64)motion_fmt && e->ui_fmt == (u64)ui_fmt
            && e->output_fmt == (u64)output_fmt
            && e->in_w == (u64)in_w && e->in_h == (u64)in_h
            && e->out_w == (u64)out_w && e->out_h == (u64)out_h) {
            e->last_use = ++mfx_fg_use_clock;
            return e->failed ? nil : (id<MTLFXFrameInterpolator>)e->interp;
        }
        if (!e->used) { victim = i; oldest = 0; }
        else if (e->last_use < oldest) { oldest = e->last_use; victim = i; }
    }
    MTLFXFrameInterpolatorDescriptor *d = [MTLFXFrameInterpolatorDescriptor new];
    d.colorTextureFormat = color_fmt;
    d.outputTextureFormat = output_fmt;
    d.depthTextureFormat = depth_fmt;
    d.motionTextureFormat = motion_fmt;
    if (ui_fmt != MTLPixelFormatInvalid) d.uiTextureFormat = ui_fmt;
    d.inputWidth = in_w;
    d.inputHeight = in_h;
    d.outputWidth = out_w;
    d.outputHeight = out_h;
    id<MTLFXFrameInterpolator> fg = [d newFrameInterpolatorWithDevice:device];
    struct mfx_fg_entry *slot = &mfx_fg_cache[victim];
    slot->used = 1;
    slot->failed = (fg == nil) ? 1 : 0;
    slot->color_fmt = (u64)color_fmt;
    slot->depth_fmt = (u64)depth_fmt;
    slot->motion_fmt = (u64)motion_fmt;
    slot->ui_fmt = (u64)ui_fmt;
    slot->output_fmt = (u64)output_fmt;
    slot->in_w = (u64)in_w;
    slot->in_h = (u64)in_h;
    slot->out_w = (u64)out_w;
    slot->out_h = (u64)out_h;
    slot->last_use = ++mfx_fg_use_clock;
    slot->interp = fg;
    if (!fg) {
        static _Atomic u64 fg_fail;
        if (atomic_fetch_add(&fg_fail, 1) < 4)
            fprintf(stderr, "victory_metal: MTLFXFrameInterpolator creation failed (%lux%lu c=%lu d=%lu mv=%lu ui=%lu -> %lux%lu o=%lu)\n",
                    (unsigned long)in_w, (unsigned long)in_h, (unsigned long)color_fmt,
                    (unsigned long)depth_fmt, (unsigned long)motion_fmt, (unsigned long)ui_fmt,
                    (unsigned long)out_w, (unsigned long)out_h, (unsigned long)output_fmt);
        return nil;
    }
    return fg;
}
#endif

// 18: the layer's own panels and what its settings menu changes while the title runs (crates/victory-gpu/src/overlay.rs
// and live.rs; on the D3D12 path panels are copied into the back buffer instead). A panel is a picture the PE side drew on
// the processor, BGRA8, as large in the drawable's pixels as it is; each place has one, drawn last over every picture
// presented, the made frames too. Called on the presenting thread, ahead of the present.
//   op 0: the picture of place `slot` (`width` x `height`, rows `pitch` bytes apart at `pixels`), put at `place` (0 the
//         middle, 1 the top left corner, 2 the middle of the top), `inset` pixels in from the edges there.
//   op 1: place `slot` shows nothing.
//   op 2: option `slot` becomes `value`; `value` returns what it is now and `ok` whether this Mac has it.
//         0: MetalFX frame interpolation (0 off, 1 on, 2 as VICTORY_METALFX_FG says);
//         1: the frame-rate counter (0 off, 1 on, 2 as VICTORY_METAL_FPS_OVERLAY says);
//         2: the present filter (0 nearest, 1 linear, 2 MetalFX spatial, 3 as VICTORY_METAL_PRESENT_FILTER says);
//         3: frame interpolation's mended motion vectors and real camera (0 off, 1 on, 2 as VICTORY_METALFX_FG_CLEAN says).
#define PANELS 3
static id<MTLTexture> panel_tex[PANELS];
static u64 panel_place[PANELS], panel_inset[PANELS];
static int panels_shown;
// VICTORY_METAL_RT_VIEW: the map the structure view traces (K_RT_VIEW), drawn in the top left corner; nil until a view ran.
static id<MTLTexture> rt_view_tex;
struct panel_args { u64 op, slot, width, height, pitch, pixels, place, inset, value, ok; };
static NTSTATUS panel(void *p)
{
    struct panel_args *a = p;
    a->ok = 0;
    @autoreleasepool {
        if (a->op == 0 && a->slot < PANELS && device && a->width && a->height && a->pixels && a->pitch >= a->width * 4) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:a->width height:a->height mipmapped:NO];
            d.usage = MTLTextureUsageShaderRead;
            d.storageMode = MTLStorageModeShared;
            // A new texture for a changed picture: a present still on its way keeps the one before.
            id<MTLTexture> t = [device newTextureWithDescriptor:d];
            if (!t) return 0;
            [t replaceRegion:MTLRegionMake2D(0, 0, a->width, a->height) mipmapLevel:0
                   withBytes:(const void *)(uintptr_t)a->pixels bytesPerRow:a->pitch];
            if (!panel_tex[a->slot]) panels_shown++;
            panel_tex[a->slot] = t;
            panel_place[a->slot] = a->place;
            panel_inset[a->slot] = a->inset;
            a->ok = 1;
        } else if (a->op == 1 && a->slot < PANELS) {
            if (panel_tex[a->slot]) panels_shown--;
            panel_tex[a->slot] = nil;
            a->ok = 1;
        } else if (a->op == 2 && a->slot == 0) {
            mfx_fg_init();
            int want = a->value == 2 ? mfx_fg_env : a->value != 0;
            pthread_mutex_lock(&submit_lock);
            int was = mfx_fg_enabled;
            mfx_fg_enabled = want && mfx_fg_ok;
            if (was != mfx_fg_enabled) {
                // A history starts over; turned off, the snapshots of the frame in hand are not used.
                atomic_store_explicit(&fg_snap_valid, 0, memory_order_release);
                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                fg_need_reset = 1;
                fprintf(stderr, "victory_metal: MetalFX frame interpolation %s (the settings)\n", mfx_fg_enabled ? "on" : "off");
            }
            pthread_mutex_unlock(&submit_lock);
            a->value = mfx_fg_enabled;
            a->ok = mfx_fg_ok;
        } else if (a->op == 2 && a->slot == 1) {
            fps_overlay_on = a->value == 2 ? fps_overlay_env() : a->value != 0;
            a->value = fps_overlay_on;
            a->ok = 1;
        } else if (a->op == 2 && a->slot == 2) {
            present_filter_mode = a->value >= 3 ? present_filter_env() : (int)a->value;
            a->value = present_filter_mode;
            a->ok = 1;
        } else if (a->op == 2 && a->slot == 3) {
            fg_clean_on = a->value >= 2 ? fg_clean_env() : a->value != 0;
            a->value = fg_clean_on;
            a->ok = 1;
        }
    }
    return 0;
}

// The panels shown, over the picture in `target`: the counter's vertex program places each by its rectangle.
static void draw_panels(id<MTLRenderCommandEncoder> encoder, id<MTLTexture> target)
{
    if ((!panels_shown && !rt_view_tex) || !panel_pipeline) return;
    for (int i = 0; i <= PANELS; i++) {
        // After the panels, the structure view's map: top left, 16 pixels in.
        id<MTLTexture> t = i < PANELS ? panel_tex[i] : rt_view_tex;
        if (!t) continue;
        float tw = (float)target.width, th = (float)target.height, w = (float)t.width, h = (float)t.height;
        float inset = i < PANELS ? (float)panel_inset[i] : 16.0f;
        struct fps_hud_uniform u;
        memset(&u, 0, sizeof u);
        u64 place = i < PANELS ? panel_place[i] : 1;
        u.rect[0] = place == 1 ? inset : floorf((tw - w) * 0.5f);
        u.rect[1] = place == 0 ? floorf((th - h) * 0.5f) : inset;
        u.rect[2] = w;
        u.rect[3] = h;
        u.inv_target[0] = tw > 0.0f ? 1.0f / tw : 0.0f;
        u.inv_target[1] = th > 0.0f ? 1.0f / th : 0.0f;
        [encoder setRenderPipelineState:panel_pipeline];
        [encoder setVertexBytes:&u length:sizeof u atIndex:0];
        [encoder setFragmentTexture:t atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    }
}

// The frame-rate overlay of the last real frame, for the interpolated one.
static struct fps_hud_uniform fg_hud_last;
static int fg_hud_saved;

// mac: VICTORY_METAL_FRAME_LEVELS=1, a measure: each presented frame's picture (the title's plane, without the
// counter or panels) is drawn at 320x180 and read back; its mean grey level (0 to 255, x10) and its count of pixels
// at 250 or over (a lamp's bloom) go to the log, 60 frames a line:
//   victory_metal: frame levels t=<unix s of the line> n=60 m=<mean,...> w=<white,...>
// so flashing can be counted from the game's own frames whatever is in front of the window. With
// VICTORY_METAL_FRAME_SHOTS=<folder> every 250th of those small pictures is also written there (levels-<n>.ppm).
enum { LV_W = 320, LV_H = 180, LV_RING = 4, LV_LINE = 60 };
static id<MTLTexture> lv_tex[LV_RING];
static id<MTLBuffer> lv_buf[LV_RING];
static u64 lv_next;
static os_unfair_lock lv_lock = OS_UNFAIR_LOCK_INIT;
static unsigned lv_mean[LV_LINE], lv_white[LV_LINE];
static u64 lv_done;

// mac: VICTORY_METAL_FRAME_SHOTS_AT=<unix s>:<seconds>[,...] (with VICTORY_METAL_FRAME_SHOTS): every small picture
// presented inside one of those windows is written too, so local flicker (shadows, light edges) can be counted from
// The title's own frames whatever window is in front. Up to 8 windows.
static int lv_shot_window(long now)
{
    static long from[8], len[8];
    static int count = -1;
    if (count < 0) {
        count = 0;
        const char *e = getenv("VICTORY_METAL_FRAME_SHOTS_AT");
        while (e && *e && count < 8) {
            char *end;
            long t = strtol(e, &end, 10);
            if (end == e || *end != ':') break;
            long s = strtol(end + 1, &end, 10);
            from[count] = t; len[count] = s; count++;
            if (*end != ',') break;
            e = end + 1;
        }
    }
    for (int i = 0; i < count; i++)
        if (now >= from[i] && now < from[i] + len[i]) return 1;
    return 0;
}

static int frame_levels_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_FRAME_LEVELS"); on = e && e[0] ? atoi(e) : 0; if (on < 0) on = 0; }
    return on;
}

// VICTORY_METAL_FRAME_LEVELS=2: also, per frame, the draws of each render pipeline and the dispatches of each compute
// pipeline (by the handle the layer logs as "metal: render/compute pipeline made"), counted as encoded under the submit
// lock; every 60 frames, one line for each pipeline whose count on even frames and on odd frames differs (by 2 or more
// and a fifth of the larger):
//   victory_metal: frame pipes from=<frame> <handle>=<count,...>
// on the frame numbering of the level lines (from=), so a pass that runs on one frame of two shows against the bloom.
// Blits are counted too, by their destination with a tag in the low bits: 1 buffer copy, 2 fill, 3 upload (to the
// texture), 4 texture copy (to the texture), 5 download (from the texture), 6 UAV clear.
enum { FP_SLOTS = 8192 };
static struct { u64 h; uint16_t c[LV_LINE]; } fp[FP_SLOTS];
static unsigned fp_col;
static u64 fp_rp;
static void fp_count(u64 h)
{
    if (!h) return;
    unsigned at = (unsigned)((h >> 4) * 0x9E3779B1u) & (FP_SLOTS - 1);
    for (int j = 0; j < FP_SLOTS; j++, at = (at + 1) & (FP_SLOTS - 1)) {
        if (fp[at].h == h) { if (fp[at].c[fp_col] < 65535) fp[at].c[fp_col]++; return; }
        if (!fp[at].h) { fp[at].h = h; fp[at].c[fp_col] = 1; return; }
    }
}
// Each render pipeline's instances (or a mesh draw's threadgroups) are summed too, under the handle with 7 in its low bits
// (capped at 65535 a frame); indirect draws add nothing there (their counts are on the GPU).
static void fp_add(u64 h, u64 n)
{
    if (!h || !n) return;
    h |= 7;
    unsigned at = (unsigned)((h >> 4) * 0x9E3779B1u) & (FP_SLOTS - 1);
    for (int j = 0; j < FP_SLOTS; j++, at = (at + 1) & (FP_SLOTS - 1)) {
        if (fp[at].h == h || !fp[at].h) {
            fp[at].h = h;
            u64 v = fp[at].c[fp_col] + n;
            fp[at].c[fp_col] = v > 65535 ? 65535 : (uint16_t)v;
            return;
        }
    }
}
#define FP_COUNT(h) do { if (frame_levels_on() == 2) fp_count(h); } while (0)
#define FP_ADD(h, n) do { if (frame_levels_on() == 2) fp_add(h, n); } while (0)
// At a present, under the submit lock: the work counted since the last is frame `seq`'s.
static void fp_frame(u64 seq)
{
    if (++fp_col < LV_LINE) return;
    char line[LV_LINE * 6 + 96];
    for (int i = 0; i < FP_SLOTS; i++) {
        if (!fp[i].h) continue;
        // Only a pipeline whose even frames and odd frames differ: by 2 or more and a fifth of the larger.
        u64 even = 0, odd = 0;
        for (int j = 0; j < LV_LINE; j++) { if (j & 1) odd += fp[i].c[j]; else even += fp[i].c[j]; }
        u64 big = even > odd ? even : odd, diff = even > odd ? even - odd : odd - even;
        if (diff >= 2 && diff * 5 >= big) {
            int k = snprintf(line, sizeof line, "victory_metal: frame pipes from=%llu %#llx=", (unsigned long long)(seq + 1 - LV_LINE), (unsigned long long)fp[i].h);
            for (int j = 0; j < LV_LINE; j++) k += snprintf(line + k, sizeof line - k, j ? ",%u" : "%u", fp[i].c[j]);
            fprintf(stderr, "%s\n", line);
        }
    }
    memset(fp, 0, sizeof fp);
    fp_col = 0;
}

// mac: VICTORY_METAL_CAPTURE=<folder> (with VICTORY_METAL_FRAME_LEVELS, and MTL_CAPTURE_ENABLED=1 in the environment):
// once, when the frame levels see the lamps' bloom alternating (eight frames in a row, every other one with under half
// the near-white pixels of the frames beside it), the next two frames are captured as a GPU trace
// (<folder>/burst-<frame>.gputrace) for Xcode: one lit frame and one dark one, every pass of both.
static _Atomic int cap_state; // 0 waiting, 1 wanted, 2 capturing, 3 done
static u64 cap_from;
static unsigned cap_w[8];
static void cap_note(u64 seq, unsigned white)
{
    static const char *dir = (const char *)1;
    if (dir == (const char *)1) dir = getenv("VICTORY_METAL_CAPTURE");
    if (!dir || dir[0] != '/' || atomic_load(&cap_state) != 0) return;
    cap_w[seq % 8] = white;
    if (seq < 8) return;
    unsigned lo[2] = {~0u, ~0u}, hi[2] = {0, 0};
    for (int i = 0; i < 8; i++) {
        unsigned w = cap_w[(seq - i) % 8];
        if (w < lo[i & 1]) lo[i & 1] = w;
        if (w > hi[i & 1]) hi[i & 1] = w;
    }
    int alt = (lo[0] >= 20 && 2 * hi[1] < lo[0]) || (lo[1] >= 20 && 2 * hi[0] < lo[1]);
    if (alt) { int z = 0; atomic_compare_exchange_strong(&cap_state, &z, 1); }
}
// At the end of a present (frame `seq` presented): starts the capture when wanted, stops it two frames later.
static void cap_present(u64 seq)
{
    int st = atomic_load(&cap_state);
    if (st == 1) {
        const char *dir = getenv("VICTORY_METAL_CAPTURE");
        MTLCaptureManager *m = [MTLCaptureManager sharedCaptureManager];
        if (![m supportsDestination:MTLCaptureDestinationGPUTraceDocument]) {
            fprintf(stderr, "victory_metal: VICTORY_METAL_CAPTURE: no GPU trace capture here (MTL_CAPTURE_ENABLED=1 unset?)\n");
            atomic_store(&cap_state, 3);
            return;
        }
        MTLCaptureDescriptor *d = [MTLCaptureDescriptor new];
        d.captureObject = device;
        d.destination = MTLCaptureDestinationGPUTraceDocument;
        d.outputURL = [NSURL fileURLWithPath:[NSString stringWithFormat:@"%s/burst-%llu.gputrace", dir, (unsigned long long)seq + 1]];
        NSError *e = nil;
        if ([m startCaptureWithDescriptor:d error:&e]) {
            cap_from = seq;
            atomic_store(&cap_state, 2);
            fprintf(stderr, "victory_metal: VICTORY_METAL_CAPTURE: the lamps alternate; frames %llu and %llu are captured to %s\n",
                    (unsigned long long)seq + 1, (unsigned long long)seq + 2, d.outputURL.path.UTF8String);
        } else {
            fprintf(stderr, "victory_metal: VICTORY_METAL_CAPTURE: the capture did not start: %s\n", e.localizedDescription.UTF8String ?: "?");
            atomic_store(&cap_state, 3);
        }
    } else if (st == 2 && seq >= cap_from + 2) {
        [[MTLCaptureManager sharedCaptureManager] stopCapture];
        atomic_store(&cap_state, 3);
        fprintf(stderr, "victory_metal: VICTORY_METAL_CAPTURE: the capture ended after frame %llu\n", (unsigned long long)seq);
    }
}

static void frame_levels(id<MTLCommandBuffer> commands, id<MTLTexture> plane)
{
    id<MTLRenderPipelineState> pipe = present_linear_pipeline ?: present_pipeline;
    if (!pipe || !plane) return;
    u64 seq = lv_next++;
    unsigned slot = (unsigned)(seq % LV_RING);
    if (frame_levels_on() == 2) fp_frame(seq);
    if (!lv_tex[slot]) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                     width:LV_W height:LV_H mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget;
        d.storageMode = MTLStorageModePrivate;
        d.hazardTrackingMode = MTLHazardTrackingModeTracked;
        lv_tex[slot] = [device newTextureWithDescriptor:d];
        lv_buf[slot] = [device newBufferWithLength:LV_W * LV_H * 4 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked];
        if (!lv_tex[slot] || !lv_buf[slot]) return;
    }
    id<MTLTexture> small = lv_tex[slot];
    id<MTLBuffer> out = lv_buf[slot];
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = small;
    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [commands renderCommandEncoderWithDescriptor:pass];
    [enc waitForFence:fence beforeStages:MTLRenderStageFragment];
    [enc setRenderPipelineState:pipe];
    [enc setFragmentTexture:plane atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc updateFence:fence afterStages:MTLRenderStageFragment];
    [enc endEncoding];
    id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
    [blit copyFromTexture:small sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(LV_W, LV_H, 1) toBuffer:out destinationOffset:0
      destinationBytesPerRow:LV_W * 4 destinationBytesPerImage:LV_W * LV_H * 4];
    [blit endEncoding];
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status != MTLCommandBufferStatusCompleted) return;
        const uint8_t *px = out.contents;
        u64 sum = 0;
        unsigned white = 0;
        for (int i = 0; i < LV_W * LV_H; i++) {
            const uint8_t *p = px + i * 4; // B, G, R, A
            unsigned y = (77u * p[2] + 150u * p[1] + 29u * p[0]) >> 8;
            sum += y;
            white += y >= 250;
        }
        os_unfair_lock_lock(&lv_lock);
        cap_note(seq, white);
        u64 n = seq;
        lv_done++;
        const char *dir = getenv("VICTORY_METAL_FRAME_SHOTS");
        if (dir && dir[0] == '/' && (n % 250 == 0 || lv_shot_window(time(NULL)))) {
            char path[1024];
            snprintf(path, sizeof path, "%s/levels-%llu.ppm", dir, (unsigned long long)n);
            FILE *f = fopen(path, "wb");
            if (f) {
                fprintf(f, "P6 %d %d 255\n", LV_W, LV_H);
                for (int i = 0; i < LV_W * LV_H; i++) { uint8_t rgb[3] = {px[i * 4 + 2], px[i * 4 + 1], px[i * 4]}; fwrite(rgb, 1, 3, f); }
                fclose(f);
            }
        }
        lv_mean[seq % LV_LINE] = (unsigned)(sum * 10 / (LV_W * LV_H));
        lv_white[seq % LV_LINE] = white;
        if (seq % LV_LINE == LV_LINE - 1) {
            char line[LV_LINE * 24 + 128];
            int k = snprintf(line, sizeof line, "victory_metal: frame levels t=%ld n=%d from=%llu m=", (long)time(NULL), LV_LINE,
                             (unsigned long long)(seq + 1 - LV_LINE));
            for (int i = 0; i < LV_LINE; i++) k += snprintf(line + k, sizeof line - k, i ? ",%u" : "%u", lv_mean[i]);
            k += snprintf(line + k, sizeof line - k, " w=");
            for (int i = 0; i < LV_LINE; i++) k += snprintf(line + k, sizeof line - k, i ? ",%u" : "%u", lv_white[i]);
            fprintf(stderr, "%s\n", line);
        }
        os_unfair_lock_unlock(&lv_lock);
    }];
}

// `pipes_left` and `pipes_done`: the PE side's pipeline queue, for the counter's shader rows.
struct present_args { u64 frame, refit, texture, overlay, ok, width, height, cpu_ns, waited_ns, pipes_left, pipes_done; };
static NTSTATUS present(void *p)
{
    if (tl_on()) { os_unfair_lock_lock(&tl_lock); double nowt = tl_now();
        if (tl_phead && nowt - tl_pres[(tl_phead - 1) % 32] > 0.045 && nowt - tl_slow_at > 6.0 && nowt - tl_last_dump > 2.0) { tl_slow = 1; tl_slow_at = nowt; }
        tl_pres[tl_phead++ % 32] = nowt; os_unfair_lock_unlock(&tl_lock); }
    struct present_args *a = p;
    atomic_store_explicit(&hud_pipes_left, a->pipes_left, memory_order_relaxed);
    atomic_store_explicit(&hud_pipes_done, a->pipes_done, memory_order_relaxed);
    @autoreleasepool {
        if (!layer) return 0;
        u64 start = now_ns();
        if (a->refit) fit_layer();
        u64 asked = now_ns();
        mfx_fg_init();
        int want_fg = (mfx_fg_enabled && mfx_fg_ok && a->texture
                       && atomic_load_explicit(&fg_snap_valid, memory_order_acquire)
                       && atomic_load_explicit(&fg_prev_ready, memory_order_acquire));
        id<CAMetalDrawable> drawable_interp = want_fg ? [layer nextDrawable] : nil;
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        a->waited_ns = now_ns() - asked;
        if (!drawable) {
            drawable_interp = nil;
            a->cpu_ns = now_ns() - start;
            return 0;
        }
        id<MTLTexture> target = drawable.texture;
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderPipelineState> pipeline = a->texture ? make_present_pipeline() : nil;
        if (!pipeline && (fps_overlay_enabled() || panels_shown)) make_present_pipeline();
        if (pipeline) {
            pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        } else {
            double f = (double)(a->frame % 240) / 240.0;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0.1 + 0.5 * f, 0.25, 0.6 - 0.5 * f, 1.0);
        }
        // Encoded and committed under the submit lock: Metal orders a fence's
        // waits and updates as they are encoded, so a command buffer must
        // be committed in the order its fence waits were encoded, or one
        // waits for an update committed after it and the queue stalls.
        pthread_mutex_lock(&submit_lock);
        id<MTLTexture> src = a->texture ? OBJ(a->texture) : nil;
        int filter = pipeline ? present_filter() : 0;
        id<MTLTexture> present_src = src;
        int fg_seeded_this_frame = 0;
        int fg_paced_real = 0;
        double fg_pace_dt = 0.0;
        id<MTLTexture> fg_seed_dst = nil;
        if (__builtin_expect(mfx_fg_enabled && mfx_fg_ok, 0)) {
            int has_snap = atomic_exchange_explicit(&fg_snap_valid, 0, memory_order_acq_rel);
            NSUInteger snap_w = fg_snap_w, snap_h = fg_snap_h;
            fg_snap_w = 0;
            fg_snap_h = 0;
            if (has_snap && src && pipeline && fg_depth_r32f && fg_motion_snap) {
#if VICTORY_HAVE_MFX_FG
                if (@available(macOS 26.0, *)) {
                    NSUInteger in_w = snap_w, in_h = snap_h;
                    NSUInteger out_w = src.width, out_h = src.height;
                    id<MTLFXFrameInterpolator> fg = mfx_get_frame_interpolator(
                        src.pixelFormat, MTLPixelFormatR32Float, fg_motion_snap.pixelFormat,
                        MTLPixelFormatInvalid, src.pixelFormat,
                        in_w, in_h, out_w, out_h);
                    if (fg
                        && (fg_depth_r32f.usage & fg.depthTextureUsage) == fg.depthTextureUsage
                        && (fg_motion_snap.usage & fg.motionTextureUsage) == fg.motionTextureUsage) {
                        MTLTextureUsage col_u = MTLTextureUsageShaderRead | fg.colorTextureUsage;
                        MTLTextureUsage out_u = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | fg.outputTextureUsage;
                        int prev_matches = atomic_load_explicit(&fg_prev_ready, memory_order_acquire)
                            && fg_prev_color != nil
                            && fg_prev_w == (u64)out_w && fg_prev_h == (u64)out_h
                            && fg_prev_fmt == (u64)src.pixelFormat
                            && (fg_prev_usage & (u64)col_u) == (u64)col_u;
                        if (!prev_matches || !drawable_interp) {
                            id<MTLTexture> seed = mfx_ensure_private_tex(
                                &fg_prev_color, &fg_prev_w, &fg_prev_h, &fg_prev_fmt, &fg_prev_usage,
                                out_w, out_h, src.pixelFormat, col_u, nil);
                            if (seed) {
                                fg_seed_dst = seed;
                                fg_seeded_this_frame = 1;
                                atomic_store_explicit(&fg_prev_ready, 1, memory_order_release);
                                fg_need_reset = 1;
                                fg_prev_time_ns = now_ns();
                            } else {
                                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                                fg_need_reset = 1;
                            }
                            drawable_interp = nil;
                        } else {
                            NSMutableArray *fg_retain = [NSMutableArray new];
                            id<MTLTexture> cur_c = mfx_ensure_private_tex(
                                &fg_curr_color, &fg_curr_w, &fg_curr_h, &fg_curr_fmt, &fg_curr_usage,
                                out_w, out_h, src.pixelFormat, col_u, fg_retain);
                            id<MTLTexture> out_c = mfx_ensure_private_tex(
                                &fg_interp_out, &fg_out_w, &fg_out_h, &fg_out_fmt, &fg_out_usage,
                                out_w, out_h, src.pixelFormat, out_u, fg_retain);
                            if (cur_c && out_c) {
                                os_unfair_lock_lock(&residency_lock);
                                drain_pending_residency();
                                if (residency_dirty) { [residency commit]; if (keep_ms() || detach_on()) keep_resident(); residency_dirty = 0; }
                                os_unfair_lock_unlock(&residency_lock);

                                u64 now_fg = now_ns();
                                double elapsed_s = (fg_prev_time_ns > 0 && now_fg > fg_prev_time_ns)
                                    ? (double)(now_fg - fg_prev_time_ns) * 1e-9 : (1.0 / 30.0);
                                fg_prev_time_ns = now_fg;
                                if (elapsed_s > 0.25) {
                                    fg_need_reset = 1;
                                    fg_ema_dt = 1.0 / 30.0;
                                } else {
                                    double clamped_e = elapsed_s < 0.008 ? 0.008 : (elapsed_s > 0.125 ? 0.125 : elapsed_s);
                                    fg_ema_dt = 0.85 * fg_ema_dt + 0.15 * clamped_e;
                                }
                                int clean = fg_clean();
                                float dt = (clean && fg_snap_dt > 0.0f && isfinite(fg_snap_dt)) ? fg_snap_dt : (float)elapsed_s;
                                if (dt < 0.004f) dt = 0.004f;
                                if (dt > 0.25f) dt = 0.25f;
                                double half_dt = fg_ema_dt * 0.35;
                                if (half_dt < 0.004) half_dt = 0.004;
                                if (half_dt > 0.014) half_dt = 0.014;

                                // MTLFXFrameInterpolator expects motionVectorScale in inputWidth x inputHeight
                                // pixel units and internally scales to outputWidth x outputHeight.
                                float mv_sx = fg_mv_scale_custom ? fg_mv_sx : fg_snap_mv_sx;
                                float mv_sy = fg_mv_scale_custom ? fg_mv_sy : fg_snap_mv_sy;
                                float near_p = (clean && isfinite(fg_snap_near) && fg_snap_near > 0.0f) ? fg_snap_near : 0.1f;
                                float far_p = (clean && isfinite(fg_snap_far) && fg_snap_far > near_p) ? fg_snap_far : 1000.0f;
                                float fov_d = (clean && isfinite(fg_snap_fov) && fg_snap_fov > 0.0f && fg_snap_fov < 180.0f) ? fg_snap_fov : 60.0f;

                                id<MTLCommandBuffer> cb_interp = [queue commandBuffer];
                                id<MTLBlitCommandEncoder> fg_blit = [cb_interp blitCommandEncoder];
                                [fg_blit waitForFence:fence];
                                [fg_blit copyFromTexture:src sourceSlice:0 sourceLevel:0
                                            sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(out_w, out_h, 1)
                                               toTexture:cur_c destinationSlice:0 destinationLevel:0
                                       destinationOrigin:MTLOriginMake(0, 0, 0)];
                                [fg_blit updateFence:fence];
                                [fg_blit endEncoding];

                                fg.colorTexture = cur_c;
                                fg.prevColorTexture = fg_prev_color;
                                fg.depthTexture = fg_depth_r32f;
                                fg.motionTexture = fg_motion_snap;
                                fg.uiTexture = nil;
                                fg.uiTextureComposited = NO;
                                fg.outputTexture = out_c;
                                fg.motionVectorScaleX = mv_sx;
                                fg.motionVectorScaleY = mv_sy;
                                // `src` at present() has already been de-jittered by K_TEMPORAL_UPSCALE
                                // (MTLFXTemporalScaler), so pass 0 jitter to MTLFXFrameInterpolator.
                                fg.jitterOffsetX = 0.0f;
                                fg.jitterOffsetY = 0.0f;
                                fg.deltaTime = dt;
                                fg.nearPlane = near_p;
                                fg.farPlane = far_p;
                                fg.fieldOfView = fov_d;
                                fg.aspectRatio = (float)out_w / (float)out_h;
                                fg.shouldResetHistory = (fg_need_reset || fg_snap_reset) ? YES : NO;
                                fg.depthReversed = fg_snap_depth_rev ? YES : NO;
                                fg.fence = fence;
                                [fg encodeToCommandBuffer:cb_interp];
                                fg.colorTexture = nil;
                                fg.prevColorTexture = nil;
                                fg.depthTexture = nil;
                                fg.motionTexture = nil;
                                fg.uiTexture = nil;
                                fg.outputTexture = nil;
                                fg_need_reset = 0;

                                u64 fg_seq = ++fg_interp_count;
                                if (fg_seq == 1) {
                                    fprintf(stderr,
                                            "victory_metal: MetalFX Frame Generation active (world=%lux%lu fmt=%lu, mv/depth=%lux%lu, mv_scale=%.2f,%.2f, near=%.3f far=%.1f fov=%.1f dt=%.4f, drawable=%lux%lu)\n",
                                            (unsigned long)out_w, (unsigned long)out_h, (unsigned long)src.pixelFormat,
                                            (unsigned long)in_w, (unsigned long)in_h, mv_sx, mv_sy,
                                            near_p, far_p, fov_d, dt,
                                            (unsigned long)drawable_interp.texture.width, (unsigned long)drawable_interp.texture.height);
                                }

                                id<MTLTexture> itarget = drawable_interp.texture;
                                MTLRenderPassDescriptor *ipass = [MTLRenderPassDescriptor renderPassDescriptor];
                                ipass.colorAttachments[0].texture = itarget;
                                ipass.colorAttachments[0].storeAction = MTLStoreActionStore;
                                ipass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                                id<MTLRenderCommandEncoder> ienc = [cb_interp renderCommandEncoderWithDescriptor:ipass];
                                [ienc waitForFence:fence beforeStages:MTLRenderStageFragment];
                                [ienc setRenderPipelineState:(filter == 1 && present_linear_pipeline) ? present_linear_pipeline : pipeline];
                                [ienc setFragmentTexture:out_c atIndex:0];
                                [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                if (a->overlay && overlay_pipeline) {
                                    [ienc setRenderPipelineState:overlay_pipeline];
                                    [ienc setFragmentTexture:OBJ(a->overlay) atIndex:0];
                                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                }
                                // The frame-rate overlay as the last real frame had it (its samples are the real frames').
                                if (fps_overlay_enabled() && fps_hud_pipeline && fg_hud_saved) {
                                    [ienc setRenderPipelineState:fps_hud_pipeline];
                                    [ienc setVertexBytes:&fg_hud_last length:sizeof(fg_hud_last) atIndex:0];
                                    [ienc setFragmentBytes:&fg_hud_last length:sizeof(fg_hud_last) atIndex:0];
                                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                                }
                                draw_panels(ienc, itarget);
                                [ienc updateFence:fence afterStages:MTLRenderStageFragment];
                                [ienc endEncoding];

                                [fg_retain addObject:fg];
                                [cb_interp addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                    (void)fg_retain;
                                    if (done.status == MTLCommandBufferStatusError) {
                                        if (error_word) atomic_fetch_add(error_word, 1);
                                        static _Atomic u64 fgsaid;
                                        if (atomic_fetch_add(&fgsaid, 1) < 4)
                                            fprintf(stderr, "victory_metal: fg interp command buffer failed: code %ld, %s\n",
                                                    (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                               && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                        u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                        atomic_fetch_add(gpu_word, cb_ns);
                                    }
                                }];
                                [cb_interp presentDrawable:drawable_interp];
                                [cb_interp commit];
                                fg_note_shown();

                                // Swap fg_prev_color <-> fg_curr_color for O(1) history handoff
                                // and present the already-copied `cur_c` as the paced real frame.
                                present_src = cur_c;
                                id<MTLTexture> tmp_t = fg_prev_color; fg_prev_color = fg_curr_color; fg_curr_color = tmp_t;
                                u64 tmp_u;
                                tmp_u = fg_prev_w; fg_prev_w = fg_curr_w; fg_curr_w = tmp_u;
                                tmp_u = fg_prev_h; fg_prev_h = fg_curr_h; fg_curr_h = tmp_u;
                                tmp_u = fg_prev_fmt; fg_prev_fmt = fg_curr_fmt; fg_curr_fmt = tmp_u;
                                tmp_u = fg_prev_usage; fg_prev_usage = fg_curr_usage; fg_curr_usage = tmp_u;

                                fg_paced_real = 1;
                                fg_pace_dt = half_dt;
                                drawable_interp = nil;
                            } else {
                                drawable_interp = nil;
                            }
                        }
                    } else {
                        drawable_interp = nil;
                    }
                } else {
                    drawable_interp = nil;
                }
#else
                (void)snap_w; (void)snap_h;
                drawable_interp = nil;
#endif
            } else {
                // Frames without a temporal depth/MV snapshot (e.g. menus): reset history.
                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                fg_need_reset = 1;
                drawable_interp = nil;
            }
        }
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        // The first frame of a history: the presented picture is kept as the frame before the next.
        if (__builtin_expect(fg_seeded_this_frame && fg_seed_dst != nil && present_src != nil, 0)) {
            os_unfair_lock_lock(&residency_lock);
            drain_pending_residency();
            if (residency_dirty) { [residency commit]; if (keep_ms() || detach_on()) keep_resident(); residency_dirty = 0; }
            os_unfair_lock_unlock(&residency_lock);
            id<MTLBlitCommandEncoder> sblit = [commands blitCommandEncoder];
            [sblit waitForFence:fence];
            [sblit copyFromTexture:present_src sourceSlice:0 sourceLevel:0
                      sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(present_src.width, present_src.height, 1)
                         toTexture:fg_seed_dst destinationSlice:0 destinationLevel:0
                 destinationOrigin:MTLOriginMake(0, 0, 0)];
            [sblit updateFence:fence];
            [sblit endEncoding];
        }
        id<MTLTexture> plane = pipeline ? present_src : nil;
        id<MTLTexture> scaled = (filter == 2 && plane) ? fx_prepare(plane, target) : nil;
        if (scaled) {
            id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
            [blit waitForFence:fence];
            [blit copyFromTexture:plane toTexture:fx_in];
            [blit endEncoding];
            fx_scaler.colorTexture = fx_in;
            fx_scaler.outputTexture = fx_out;
            fx_scaler.inputContentWidth = fx_iw; fx_scaler.inputContentHeight = fx_ih;
            [fx_scaler encodeToCommandBuffer:commands];
        }
        id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
        // After every encoder submitted before it, and before the next frame
        // overwrites the presented texture (all untracked).
        [encoder waitForFence:fence beforeStages:MTLRenderStageFragment];
        if (pipeline) {
            [encoder setRenderPipelineState:(filter == 1 && present_linear_pipeline && !scaled) ? present_linear_pipeline : pipeline];
            [encoder setFragmentTexture:scaled ?: plane atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            if (a->overlay && overlay_pipeline) {
                [encoder setRenderPipelineState:overlay_pipeline];
                [encoder setFragmentTexture:OBJ(a->overlay) atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
        }
        if (fps_overlay_enabled() && fps_hud_pipeline) {
            struct fps_hud_uniform hud;
            fill_fps_hud(&hud, (float)target.width, (float)target.height, mfx_fg_enabled && mfx_fg_ok);
            fg_hud_last = hud; fg_hud_saved = 1;
            [encoder setRenderPipelineState:fps_hud_pipeline];
            [encoder setVertexBytes:&hud length:sizeof(hud) atIndex:0];
            [encoder setFragmentBytes:&hud length:sizeof(hud) atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        }
        draw_panels(encoder, target);
        [encoder updateFence:fence afterStages:MTLRenderStageFragment];
        [encoder endEncoding];
        int lv_frame = frame_levels_on() && pipeline && plane;
        if (lv_frame) frame_levels(commands, plane);
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusError) {
                static _Atomic u64 psaid;
                if (atomic_fetch_add(&psaid, 1) < 4)
                    fprintf(stderr, "victory_metal: present command buffer failed: code %ld, %s\n",
                            (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
            }
        }];
        // With a frame made in between, the real one follows it by half a frame's time.
        if (fg_paced_real) [commands presentDrawable:drawable afterMinimumDuration:fg_pace_dt];
        else [commands presentDrawable:drawable];
        [commands commit];
        if (lv_frame) cap_present(lv_next - 1);
        pthread_mutex_unlock(&submit_lock);
        a->width = target.width;
        a->height = target.height;
        a->cpu_ns = now_ns() - start;
        a->ok = 1;
    }
    return 0;
}

// Wine implements MEM_WRITE_WATCH by keeping untouched pages at Mach
// VM_PROT_READ while VirtualQuery reports PAGE_READWRITE (and
// VirtualProtect(PAGE_READWRITE) leaves VPROT_WRITEWATCH pages
// VM_PROT_READ). On Apple Silicon, newBufferWithBytesNoCopy maps
// VM_PROT_READ pages read-only in the GPU MMU, so a GPU write there
// faults. Lift any writable-max read-only Mach subregions before
// wrapping so every page receives a read-write GPU mapping.
// Returns how many subregions it lifted.
static int lift_readonly(u64 va, u64 len)
{
    int lifted = 0;
    mach_vm_address_t cur = (mach_vm_address_t)va;
    mach_vm_address_t end = cur + (mach_vm_address_t)len;
    natural_t depth = 0;
    while (cur < end) {
        mach_vm_address_t reg_addr = cur;
        mach_vm_size_t reg_size = 0;
        vm_region_submap_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
        kern_return_t kr = mach_vm_region_recurse(mach_task_self(), &reg_addr, &reg_size, &depth,
                                                  (vm_region_recurse_info_t)&info, &count);
        if (kr != KERN_SUCCESS || reg_size == 0) break;
        if (info.is_submap) {
            depth++;
            continue;
        }
        if (reg_addr >= end) break;
        mach_vm_address_t seg_start = reg_addr > cur ? reg_addr : cur;
        mach_vm_address_t seg_end = reg_addr + reg_size;
        if (seg_end > end) seg_end = end;
        if (seg_end <= cur) break;
        if ((info.protection & VM_PROT_READ) && !(info.protection & VM_PROT_WRITE)
            && (info.max_protection & VM_PROT_WRITE)) {
            if (mach_vm_protect(mach_task_self(), seg_start, seg_end - seg_start, FALSE,
                                info.protection | VM_PROT_WRITE) == KERN_SUCCESS)
                lifted++;
        }
        cur = seg_end;
        depth = 0;
    }
    return lifted;
}

// 4: wraps PE memory [va, va + len) as a shared, untracked Metal buffer with
// no copy, and makes it resident. Both ends must be page-aligned. Called with
// `ok` 2 the buffer is made and not made resident: call 17 does that, before
// the first submission whose work reaches it (VICTORY_METAL_LAZY_RESIDENCY).
struct wrap_args { u64 va, len, ok, handle, gpu; };
enum { WRAP_RETRIES = 2 };
// VICTORY_METAL_CPU_TIMES=1: where a wrap's time goes (lifting the Mach protections, creating the buffer, making it resident).
static _Atomic u64 wrap_split_ns[3];
static NTSTATUS wrap(void *p)
{
    struct wrap_args *a = p;
    int deferred = a->ok == 2;
    a->ok = 0;
    static int split_on = -1;
    if (split_on < 0) split_on = getenv("VICTORY_METAL_CPU_TIMES") != NULL;
    u64 wt0 = split_on ? now_ns() : 0, wt1 = 0, wt2 = 0;
    @autoreleasepool {
        lift_readonly(a->va, a->len);
        if (split_on) wt1 = now_ns();
        id<MTLBuffer> b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                deallocator:nil];
        // VICTORY_METAL_WRAP_RETRY=1: Wine's write watch can set pages read-only
        // again on another thread between the lift and the wrap, and newBufferWithBytesNoCopy then refuses the range,
        // whose views read nothing from then on. Lift again and retry, up to WRAP_RETRIES times, while a lift changes
        // something.
        static int retry_on = -1;
        if (retry_on < 0) { const char *e = getenv("VICTORY_METAL_WRAP_RETRY"); retry_on = e && atoi(e); }
        for (int k = 1; retry_on && !b && k <= WRAP_RETRIES; k++) {
            int lifted = lift_readonly(a->va, a->len);
            b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                         options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                     deallocator:nil];
            static _Atomic u64 retry_said;
            if (atomic_fetch_add(&retry_said, 1) < 16) {
                fprintf(stderr, "victory_metal: wrap retry %d of %d (%d read-only subregions lifted again): %s\n",
                        k, WRAP_RETRIES, lifted, b ? "made" : "still refused");
            }
            if (!b && lifted == 0) break;
        }
        if (split_on) wt2 = now_ns();
        if (!b) {
            static _Atomic u64 refused;
            if (atomic_fetch_add(&refused, 1) < 4) say_memory("a refused wrap");
            return 0;
        }
        b.label = @"w";
        atomic_fetch_add(&mem_wrap, (long long)a->len);
        if (!deferred) make_resident(b);
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->ok = 1;
        if (split_on) {
            u64 wt3 = now_ns();
            atomic_fetch_add(&wrap_split_ns[0], wt1 - wt0);
            atomic_fetch_add(&wrap_split_ns[1], wt2 - wt1);
            atomic_fetch_add(&wrap_split_ns[2], wt3 - wt2);
        }
    }
    return 0;
}

// 17: makes a buffer wrapped without it (call 4 with `ok` 2) resident, and is back only when it is: the set is
// committed and asked to be resident here, not at the next submission. Work the GPU already has can reach the
// buffer the moment the caller names it (a page table entry is written in place), and one such submission failed
// with "Invalid Resource" when the buffer was only on the pending list. Making one resident that is already
// does nothing but that commit.
struct resident_args { u64 handle; };
static NTSTATUS resident(void *p)
{
    struct resident_args *a = p;
    @autoreleasepool {
        if (!a->handle) return 0;
        make_resident((id<MTLAllocation>)OBJ(a->handle));
        os_unfair_lock_lock(&residency_lock);
        drain_pending_residency();
        if (residency_dirty) {
            u64 began = commit_begin();
            [residency commit];
            residency_dirty = 0;
            commit_took(began, "resident");
        }
        // Attached to the queue or not: what is in flight was prepared before this buffer was in the set.
        keep_resident();
        os_unfair_lock_unlock(&residency_lock);
    }
    return 0;
}

// 5: releases a handle (any object this library handed out); a buffer or
// texture also leaves the residency set.
static void prune_empty_tex_heaps(void);
static void keep_heaps(NSUInteger out[3]);
struct release_args { u64 handle; };
static void conc_drop(u64 handle);
static NTSTATUS release_handle(void *p)
{
    struct release_args *a = p;
    conc_drop(a->handle);
    @autoreleasepool {
        id object = (__bridge_transfer id)(void *)(uintptr_t)a->handle;
        // Heap-backed resources stay resident via their owning MTLHeap and are
        // never added to or removed from the residency set individually.
        int from_heap = [object conformsToProtocol:@protocol(MTLResource)] && [(id<MTLResource>)object heap] != nil;
        if (!from_heap && [object conformsToProtocol:@protocol(MTLAllocation)]) {
            unresident(object);
        }
        if ([object conformsToProtocol:@protocol(MTLHeap)] && ((id<MTLHeap>)object).type == MTLHeapTypePlacement) {
            atomic_fetch_sub(&placed_heaps, 1);
            atomic_fetch_sub(&placed_heap_bytes, (long long)((id<MTLHeap>)object).size);
        }
        if (!from_heap) {
            if ([object conformsToProtocol:@protocol(MTLBuffer)]) {
                u64 n = ((id<MTLBuffer>)object).length;
                atomic_fetch_sub([((id<MTLBuffer>)object).label isEqualToString:@"w"] ? &mem_wrap : &mem_buf, (long long)n);
            } else if ([object conformsToProtocol:@protocol(MTLTexture)] && ((id<MTLTexture>)object).parentTexture == nil && ((id<MTLTexture>)object).buffer == nil) {
                atomic_fetch_sub(&mem_tex, (long long)((id<MTLTexture>)object).allocatedSize);
            }
        }
        object = nil;
        if (from_heap) {
            static _Atomic u64 heap_releases = 0;
            static _Atomic u64 last_prune_ns = 0;
            u64 now = now_ns(), last = atomic_load(&last_prune_ns);
            if ((atomic_fetch_add(&heap_releases, 1) & 255) == 255 || now - last > 1000000000ull) {
                atomic_store(&last_prune_ns, now);
                prune_empty_tex_heaps();
            }
        }
    }
    return 0;
}

// The converter's C API (Apple's Metal shader converter), loaded at run time
// from VICTORY_MSC_LIB. The shader's DXIL container carries its root
// signature, which the converter honours.
typedef struct IRCompiler IRCompiler;
typedef struct IRObject IRObject;
typedef struct IRError IRError;
typedef struct IRMetalLibBinary IRMetalLibBinary;
typedef struct IRShaderReflection IRShaderReflection;
static struct {
    IRCompiler *(*CompilerCreate)(void);
    void (*CompilerDestroy)(IRCompiler *);
    IRObject *(*ObjectCreateFromDXIL)(const uint8_t *, size_t, int);
    IRObject *(*CompileAndLink)(IRCompiler *, const char *, const IRObject *, IRError **);
    int (*ObjectStage)(const IRObject *);
    IRMetalLibBinary *(*LibCreate)(void);
    bool (*ObjectLib)(const IRObject *, int, IRMetalLibBinary *);
    size_t (*LibSize)(const IRMetalLibBinary *);
    size_t (*LibBytes)(const IRMetalLibBinary *, uint8_t *);
    void (*LibDestroy)(IRMetalLibBinary *);
    uint32_t (*ErrorCode)(const IRError *);
    void (*ErrorDestroy)(IRError *);
    IRShaderReflection *(*ReflCreate)(void);
    bool (*ObjectRefl)(const IRObject *, int, IRShaderReflection *);
    const char *(*ReflEntry)(const IRShaderReflection *);
    const char *(*ReflJSON)(const IRShaderReflection *);
    void (*ReflReleaseString)(const char *);
    void (*ReflDestroy)(IRShaderReflection *);
    void (*ObjectDestroy)(IRObject *);
    // Geometry emulation; may be missing (then kind 3 pipelines are refused).
    void (*EnableEmulation)(IRCompiler *, bool);
    void (*HasGeometryShader)(IRCompiler *, bool);
    void (*InputTopology)(IRCompiler *, int);
    // Dual-source blending (IRDualSourceBlendingConfiguration); may be missing.
    void (*DualSource)(IRCompiler *, int);
    // The settings D3DMetal makes (`configure`); each may be missing.
    void (*CompatibilityFlags)(IRCompiler *, uint64_t);
    void (*MinimumFamily)(IRCompiler *, int);
    void (*Yield)(IRCompiler *, bool, int, uint16_t, uint16_t);
    void (*GloballyCoherent)(IRCompiler *, bool);
    void (*FP64Emulation)(IRCompiler *, bool);
    void (*FloatToUnorm)(IRCompiler *, bool);
    void (*PayloadReadWA)(IRCompiler *, bool);
    void (*ShaderDetection)(IRCompiler *, bool);
} ir;
static pthread_mutex_t converter_lock = PTHREAD_MUTEX_INITIALIZER;

static int load_converter(char *err, size_t errlen)
{
    pthread_mutex_lock(&converter_lock);
    int ok = ir.CompilerCreate != NULL;
    if (!ok) {
        const char *path = getenv("VICTORY_MSC_LIB");
        void *h = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
        ok = h != NULL;
        if (!h) snprintf(err, errlen, "dlopen %s: %s", path ? path : "(VICTORY_MSC_LIB unset)", dlerror());
#define SYM(field, name) if (ok && !(*(void **)&ir.field = dlsym(h, name))) { snprintf(err, errlen, "missing %s", name); ok = 0; }
        SYM(CompilerDestroy, "IRCompilerDestroy")
        SYM(ObjectCreateFromDXIL, "IRObjectCreateFromDXIL") SYM(CompileAndLink, "IRCompilerAllocCompileAndLink")
        SYM(ObjectStage, "IRObjectGetMetalIRShaderStage") SYM(LibCreate, "IRMetalLibBinaryCreate")
        SYM(ObjectLib, "IRObjectGetMetalLibBinary") SYM(LibSize, "IRMetalLibGetBytecodeSize")
        SYM(LibBytes, "IRMetalLibGetBytecode") SYM(LibDestroy, "IRMetalLibBinaryDestroy")
        SYM(ErrorCode, "IRErrorGetCode") SYM(ErrorDestroy, "IRErrorDestroy")
        SYM(ReflCreate, "IRShaderReflectionCreate") SYM(ObjectRefl, "IRObjectGetReflection")
        SYM(ReflEntry, "IRShaderReflectionGetEntryPointFunctionName") SYM(ReflDestroy, "IRShaderReflectionDestroy")
        SYM(ReflJSON, "IRShaderReflectionCopyJSONString") SYM(ReflReleaseString, "IRShaderReflectionReleaseString")
        SYM(ObjectDestroy, "IRObjectDestroy")
        if (ok) {
            *(void **)&ir.EnableEmulation = dlsym(h, "IRCompilerEnableGeometryAndTessellationEmulation");
            *(void **)&ir.HasGeometryShader = dlsym(h, "IRCompilerSetHasGeometryShader");
            *(void **)&ir.InputTopology = dlsym(h, "IRCompilerSetInputTopology");
            *(void **)&ir.DualSource = dlsym(h, "IRCompilerSetDualSourceBlendingConfiguration");
            *(void **)&ir.CompatibilityFlags = dlsym(h, "IRCompilerSetCompatibilityFlags");
            *(void **)&ir.MinimumFamily = dlsym(h, "IRCompilerSetMinimumGPUFamily");
            // C++ entries of the converter D3DMetal ships, by their mangled names.
            *(void **)&ir.Yield = dlsym(h, "_Z21IRCompilerEnableYieldP10IRCompilerb17DXIL2AIRYieldModett");
            *(void **)&ir.GloballyCoherent = dlsym(h, "_Z33IRCompilerSupportGloballyCoherentP10IRCompilerb");
            *(void **)&ir.FP64Emulation = dlsym(h, "_Z29IRCompilerEnableFP64EmulationP10IRCompilerb");
            *(void **)&ir.FloatToUnorm = dlsym(h, "_Z27IRCompilerPatchFloatToUnormP10IRCompilerb");
            *(void **)&ir.PayloadReadWA = dlsym(h, "_Z32IRCompilerEnableGOSPayloadReadWAP10IRCompilerb");
            *(void **)&ir.ShaderDetection = dlsym(h, "_Z31IRCompilerEnableShaderDetectionP10IRCompilerb");
        }
        // Last: the other calls test this one to know the table is whole.
        SYM(CompilerCreate, "IRCompilerCreate")
#undef SYM
    }
    pthread_mutex_unlock(&converter_lock);
    return ok;
}

// The converter's compatibility flags. Bounds check 1, positions inf to NaN 2,
// minimum LOD clamp 4, LOD bias 8 (below Apple 10), position invariance 16,
// sample NaN to zero 32 (below Apple 10), D3DMetal's 0x80 and 0x100 (below
// Apple 10), and 0x600.
// mac: VICTORY_METAL_NATIVE_SAMPLES=1 keeps sample NaN
// to zero (32) on Apple 10 too (the layer then also leaves biased compute
// samples to the converter); off until measured. VICTORY_METAL_IR_FLAGS (a
// number, 0x... allowed) replaces the whole set, for diagnostics. The IR cache
// keys on the flags (ir_cache_key).
static uint64_t ir_compat_flags(void)
{
    static int native_samples = -1;
    if (native_samples < 0) {
        const char *e = getenv("VICTORY_METAL_NATIVE_SAMPLES");
        native_samples = e && strcmp(e, "1") == 0;
    }
    const char *forced = getenv("VICTORY_METAL_IR_FLAGS");
    if (forced && forced[0]) return (uint64_t)strtoull(forced, NULL, 0);
    int family = gpu_family;
    uint64_t flags = 1 | 2 | 4 | 16 | 0x80 | 0x600;
    // 0x100 stays off on Apple 7/8/9: there it gave flat-colour panels and a
    // black world (zeroed deferred lighting) on an M3 Max.
    if (family < 1010) flags |= 8 | 32;
    if (native_samples) flags |= 32;
    return flags;
}

// Configure the shader converter with bounds checks, loop yield on Apple 9/10,
// globally coherent views, FP64 emulation, and family workarounds for the
// highest GPU family supported by the device (up to Apple 10).
static void configure(IRCompiler *compiler)
{
    int family = gpu_family;
    int yield = (family == 1009 || family == 1010);
    uint64_t flags = ir_compat_flags();
    if (ir.CompatibilityFlags) ir.CompatibilityFlags(compiler, flags);
    if (ir.MinimumFamily) ir.MinimumFamily(compiler, family);
    if (ir.Yield) ir.Yield(compiler, yield, yield ? 3 : 0, yield ? 128 : 0, yield ? 2048 : 0);
    if (ir.GloballyCoherent) ir.GloballyCoherent(compiler, 1);
    if (ir.FP64Emulation) ir.FP64Emulation(compiler, 1);
    if (ir.FloatToUnorm) ir.FloatToUnorm(compiler, 1);
    if (ir.PayloadReadWA) ir.PayloadReadWA(compiler, 1);
    if (ir.ShaderDetection) ir.ShaderDetection(compiler, family >= 1008);
}

// How convert() takes a program: by itself, or as one of the converter's
// geometry emulation: a vertex program feeding a geometry program (its
// object function) or the geometry program (a mesh function).
enum { PLAIN = 0, EMULATED_VERTEX = 1, EMULATED_GEOMETRY = 2 };

// The attribute index the converter gave vertex input `name` (its
// "vertex_inputs" entry's "index"), or -1 if the program reads no such input.
static long vertex_input_index(NSString *json, const char *name)
{
    const char *text = json.UTF8String;
    const char *start = text ? strstr(text, "\"vertex_inputs\":[") : NULL;
    if (!start) return -1;
    const char *end = strchr(start, ']');
    char key[64];
    snprintf(key, sizeof(key), "\"name\":\"%s\"", name);
    const char *at = strstr(start, key);
    if (!at || (end && at > end)) return -1;
    const char *object = at;
    while (object > start && *object != '{') object--;
    const char *index = strstr(object, "\"index\":");
    return index && index < at ? strtol(index + 8, NULL, 10) : -1;
}

// "name":number in a reflection's text, else `otherwise`.
static long number(NSString *json, const char *name, long otherwise)
{
    const char *text = json.UTF8String;
    char key[96];
    snprintf(key, sizeof(key), "\"%s\":", name);
    const char *at = text ? strstr(text, key) : NULL;
    long value;
    return at && sscanf(at + strlen(key), "%ld", &value) == 1 ? value : otherwise;
}

static NSString *ir_cache_key(u64 dxil, u64 len, int mode, int dual)
{
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    // The converter's flags too: a library converted with other flags is another library.
    uint64_t flags = ir_compat_flags();
    uint32_t hdr[5] = {(uint32_t)mode, (uint32_t)dual, (uint32_t)gpu_family, (uint32_t)flags, (uint32_t)(flags >> 32)};
    CC_SHA256_Update(&ctx, hdr, sizeof(hdr));
    CC_SHA256_Update(&ctx, (const void *)(uintptr_t)dxil, (CC_LONG)len);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    static const char d[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        hex[i * 2] = d[digest[i] >> 4];
        hex[i * 2 + 1] = d[digest[i] & 15];
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2] = 0;
    return [NSString stringWithUTF8String:hex];
}

static void on_big_stack(void (^body)(void));

// Converts one DXIL container (carrying its root signature) to a Metal
// function; with `json`, the converter's reflection as text. The emulated
// programs are specialized with the vertex program's output size,
// `*vertex_output` (the vertex program sets it). A pixel program for
// dual-source blending (`dual`) writes its second target as the first
// target's second source. Uses an in-memory and on-disk IR cache; only
// cache misses invoke `libmetalirconverter` (on a big stack).
static id<MTLFunction> convert_as(u64 dxil, u64 len, int mode, long *vertex_output, int dual, char *err, size_t errlen, NSString **json)
{
    static const uint32_t IR_MAGIC = 0x564D4952u; // "VMIR"
    NSString *key = ir_cache_key(dxil, len, mode, dual);
    id<MTLLibrary> library = nil;
    NSString *entry = nil, *reflected = nil;

    // 1. In-memory IR cache lookup.
    os_unfair_lock_lock(&ir_cache_lock);
    NSArray *cached = ir_cache[key];
    os_unfair_lock_unlock(&ir_cache_lock);
    if (cached) {
        library = cached[0];
        entry = cached[1];
        NSString *r = cached[2];
        reflected = r.length ? r : nil;
    }

    // 2. On-disk IR cache lookup.
    NSString *file_path = (!library && ir_cache_dir) ? [ir_cache_dir stringByAppendingPathComponent:[key stringByAppendingString:@".ir"]] : nil;
    if (!library && file_path) {
        NSData *blob = [NSData dataWithContentsOfFile:file_path];
        if (blob.length >= 16) {
            const uint8_t *p = (const uint8_t *)blob.bytes;
            uint32_t h[4];
            memcpy(h, p, 16);
            if (h[0] == IR_MAGIC && (size_t)16 + h[1] + h[2] + h[3] == blob.length && h[1] > 0 && h[3] > 0) {
                NSString *e_str = [[NSString alloc] initWithBytes:p + 16 length:h[1] encoding:NSUTF8StringEncoding];
                NSString *j_str = h[2] ? [[NSString alloc] initWithBytes:p + 16 + h[1] length:h[2] encoding:NSUTF8StringEncoding] : nil;
                dispatch_data_t data = dispatch_data_create(p + 16 + h[1] + h[2], h[3], NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                NSError *lib_err = nil;
                id<MTLLibrary> lib = [device newLibraryWithData:data error:&lib_err];
                if (lib && e_str) {
                    library = lib;
                    entry = e_str;
                    reflected = j_str;
                    os_unfair_lock_lock(&ir_cache_lock);
                    ir_cache[key] = @[library, entry, reflected ?: @""];
                    os_unfair_lock_unlock(&ir_cache_lock);
                }
            }
        }
    }

    // 3. Cache miss: run Apple's DXIL-to-Metal-IR converter.
    if (!library) {
        if (!load_converter(err, errlen)) return nil;
        IRCompiler *compiler = ir.CompilerCreate();
        configure(compiler);
        if (dual) {
            if (!ir.DualSource) {
                snprintf(err, errlen, "this converter has no dual-source blending");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            // IRDualSourceBlendingConfigurationForceEnabled.
            ir.DualSource(compiler, 1);
        }
        if (mode != PLAIN) {
            if (!ir.EnableEmulation || !ir.HasGeometryShader || !ir.InputTopology) {
                snprintf(err, errlen, "this converter has no geometry emulation");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            ir.EnableEmulation(compiler, true);
            if (mode == EMULATED_VERTEX) {
                ir.HasGeometryShader(compiler, true);
                // Triangles: the only input the recorder feeds a geometry program.
                ir.InputTopology(compiler, 3);
            }
        }
        IRObject *in = ir.ObjectCreateFromDXIL((const uint8_t *)(uintptr_t)dxil, len, 0);
        __block IRError *e = NULL;
        __block IRObject *out = NULL;
        if (in) {
            on_big_stack(^{
                out = ir.CompileAndLink(compiler, NULL, in, &e);
            });
        }
        if (!out) {
            snprintf(err, errlen, "the converter refused it (error %u)", e ? ir.ErrorCode(e) : 0);
            if (e) ir.ErrorDestroy(e);
            if (in) ir.ObjectDestroy(in);
            ir.CompilerDestroy(compiler);
            return nil;
        }
        int stage = ir.ObjectStage(out);
        IRMetalLibBinary *lib = ir.LibCreate();
        NSMutableData *bytes = nil;
        if (ir.ObjectLib(out, stage, lib)) {
            bytes = [NSMutableData dataWithLength:ir.LibSize(lib)];
            ir.LibBytes(lib, bytes.mutableBytes);
        }
        entry = @"main";
        IRShaderReflection *r = ir.ReflCreate();
        if (ir.ObjectRefl(out, stage, r)) {
            if (ir.ReflEntry(r)) entry = [NSString stringWithUTF8String:ir.ReflEntry(r)];
            // Always capture reflection JSON so cache hits serve any caller needing it.
            const char *text = ir.ReflJSON(r);
            if (text) {
                reflected = [NSString stringWithUTF8String:text];
                ir.ReflReleaseString(text);
            }
        }
        ir.ReflDestroy(r);
        ir.LibDestroy(lib);
        ir.ObjectDestroy(out);
        ir.ObjectDestroy(in);
        ir.CompilerDestroy(compiler);
        if (!bytes) {
            snprintf(err, errlen, "no metallib for stage %d", stage);
            return nil;
        }
        NSError *lib_err = nil;
        dispatch_data_t data = dispatch_data_create(bytes.bytes, bytes.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        library = [device newLibraryWithData:data error:&lib_err];
        if (!library) {
            snprintf(err, errlen, "newLibraryWithData: %s", lib_err.localizedDescription.UTF8String ?: "?");
            return nil;
        }
        os_unfair_lock_lock(&ir_cache_lock);
        ir_cache[key] = @[library, entry, reflected ?: @""];
        os_unfair_lock_unlock(&ir_cache_lock);
        if (file_path) {
            NSData *e_data = [entry dataUsingEncoding:NSUTF8StringEncoding];
            NSData *j_data = reflected ? [reflected dataUsingEncoding:NSUTF8StringEncoding] : [NSData data];
            uint32_t h[4] = {IR_MAGIC, (uint32_t)e_data.length, (uint32_t)j_data.length, (uint32_t)bytes.length};
            NSMutableData *out_blob = [NSMutableData dataWithCapacity:16 + e_data.length + j_data.length + bytes.length];
            [out_blob appendBytes:h length:16];
            [out_blob appendData:e_data];
            [out_blob appendData:j_data];
            [out_blob appendData:bytes];
            NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d.%llu", file_path, (int)getpid(), (u64)(uintptr_t)pthread_self()];
            if ([out_blob writeToFile:tmp atomically:NO]) {
                rename(tmp.UTF8String, file_path.UTF8String);
            } else {
                unlink(tmp.UTF8String);
            }
        }
    }

    if (json) *json = reflected;
    NSError *error = nil;
    if (mode == PLAIN) {
        id<MTLFunction> function = [library newFunctionWithName:entry];
        if (!function) snprintf(err, errlen, "no function: %s", error.localizedDescription.UTF8String ?: "");
        return function;
    }
    if (mode == EMULATED_VERTEX) {
        *vertex_output = number(reflected, "vertex_output_size_in_bytes", 0);
        entry = [entry stringByAppendingString:@".dxil_irconverter_object_shader"];
    }
    MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
    bool tessellation = false;
    int size = (int)*vertex_output;
    [constants setConstantValue:&tessellation type:MTLDataTypeBool withName:@"tessellationEnabled"];
    [constants setConstantValue:&size type:MTLDataTypeInt withName:@"vertex_shader_output_size_fc"];
    id<MTLFunction> function = [library newFunctionWithName:entry constantValues:constants error:&error];
    if (!function) snprintf(err, errlen, "no %s: %s", entry.UTF8String, error.localizedDescription.UTF8String ?: "");
    return function;
}

static id<MTLFunction> convert(u64 dxil, u64 len, char *err, size_t errlen, NSString **json)
{
    return convert_as(dxil, len, PLAIN, NULL, 0, err, errlen, json);
}

// "name":[x,y,z] in a reflection's text, into `out`.
static void three(NSString *json, const char *name, u64 *out)
{
    const char *text = json.UTF8String;
    char key[64];
    snprintf(key, sizeof(key), "\"%s\":[", name);
    const char *at = text ? strstr(text, key) : NULL;
    unsigned x = 0, y = 0, z = 0;
    if (at && sscanf(at + strlen(key), "%u,%u,%u", &x, &y, &z) == 3) {
        out[0] = x;
        out[1] = y;
        out[2] = z;
    }
}

// Runs `body` on a thread with a 16 MiB stack (the converter recurses
// deeply; the unix-call stack is 1 MiB).
static void *run_block(void *p)
{
    void (^body)(void) = (__bridge void (^)(void))p;
    body();
    return NULL;
}
static void on_big_stack(void (^body)(void))
{
    pthread_attr_t attr;
    pthread_t thread;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 16 << 20);
    if (pthread_create(&thread, &attr, run_block, (__bridge void *)body) == 0) pthread_join(thread, NULL);
}

// 6: a compute pipeline from a DXIL container that carries its root
// signature; `threads` is its thread-group size.
struct pipeline_args { u64 kind, dxil, len, ok, handle, threads_x, threads_y, threads_z, convert_us, build_us; char err[256]; };
// The blit option that moves a combined depth-stencil texture's depth plane
// to or from a buffer (Metal refuses such a blit without one); none for any
// other texture (VICTORY_METAL_DEPTH_PLANE_COPY).
static MTLBlitOption depth_plane_option(id<MTLTexture> t)
{
    switch (t.pixelFormat) {
    case MTLPixelFormatDepth32Float_Stencil8:
    case MTLPixelFormatDepth24Unorm_Stencil8:
        return MTLBlitOptionDepthFromDepthStencil;
    default:
        return MTLBlitOptionNone;
    }
}

// VICTORY_METAL_COMPILE_RETRY=1: Apple's compiler service (MTLCompilerService, over XPC)
// is sometimes interrupted or restarted while it makes a pipeline. The failure is then the service's, not the
// pipeline's, and without a second try the pipeline stays missing for the whole run (its draws are dropped).
static int is_transient_compiler_error(NSError *error)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_COMPILE_RETRY"); on = e && atoi(e); }
    if (!on || !error) return 0;
    NSString *desc = error.localizedDescription;
    if (!desc) return 0;
    return ([desc rangeOfString:@"interrupt" options:NSCaseInsensitiveSearch].location != NSNotFound
            || [desc rangeOfString:@"compiler service" options:NSCaseInsensitiveSearch].location != NSNotFound
            || [desc rangeOfString:@"XPC" options:NSCaseInsensitiveSearch].location != NSNotFound);
}
// Runs `make` (an expression that assigns `pipeline` and sets `error`) once more, 50 ms later, after such a failure.
#define RETRY_COMPILE(what, make) do { \
        if (!pipeline && is_transient_compiler_error(error)) { \
            fprintf(stderr, "victory_metal: compiler service interrupted; retrying " what " pipeline once\n"); \
            usleep(50000); \
            error = nil; \
            make; \
        } \
    } while (0)

static int use_binary_archive(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("MTL_SHADER_VALIDATION");
    return on && binary_archive != nil;
}

// VICTORY_METAL_CONCURRENT_PIPES=<fnv,fnv,...> (the FNV-1a hashes `VICTORY_METAL_GPU_TIMES=1` logs for each
// compute pipeline): runs of dispatches of these pipelines go to a concurrent encoder instead of the serial one
// (their dispatches may overlap; the title's own barriers still apply, and the encoders stay ordered by fences).
// Only for pipelines whose dispatches write independent cells; off by default.
// A released handle's address is reused by later objects, so release drops it from the list.
static u64 conc_handles[64];
static int conc_n;
static os_unfair_lock conc_lock = OS_UNFAIR_LOCK_INIT;
static int conc_pipe(u64 handle)
{
    int found = 0;
    os_unfair_lock_lock(&conc_lock);
    for (int i = 0; i < conc_n; i++) if (conc_handles[i] == handle) found = 1;
    os_unfair_lock_unlock(&conc_lock);
    return found;
}
static void conc_drop(u64 handle)
{
    if (!conc_n) return;
    os_unfair_lock_lock(&conc_lock);
    for (int i = 0; i < conc_n; i++) if (conc_handles[i] == handle) { conc_handles[i] = conc_handles[--conc_n]; break; }
    os_unfair_lock_unlock(&conc_lock);
}

static NTSTATUS make_pipeline(void *p)
{
    struct pipeline_args *a = p;
    if (a->kind != 0) {
        SAY(a->err, "pipeline kind %llu: use the graphics entry", a->kind);
        return 0;
    }
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        id<MTLFunction> function = convert(a->dxil, a->len, a->err, sizeof(a->err), &json);
        a->convert_us = (now_ns() - t) / 1000;
        if (!function) return 0;
        three(json, "tg_size", &a->threads_x);
        t = now_ns();
        NSError *error = nil;
        id<MTLComputePipelineState> pipeline = nil;
        if (use_binary_archive()) {
            MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
            cd.computeFunction = function;
            cd.binaryArchives = @[binary_archive];
            pthread_rwlock_rdlock(&archive_lock);
            pipeline = [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
            pthread_rwlock_unlock(&archive_lock);
            if (!pipeline) {
                cd.binaryArchives = nil;
                pipeline = [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:&error];
                RETRY_COMPILE("compute", pipeline = [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:&error]);
                if (pipeline) {
                    pthread_rwlock_wrlock(&archive_lock);
                    [binary_archive addComputePipelineFunctionsWithDescriptor:cd error:nil];
                    pthread_rwlock_unlock(&archive_lock);
                    mark_archive_dirty();
                }
            }
        } else {
            pipeline = [device newComputePipelineStateWithFunction:function error:&error];
            RETRY_COMPILE("compute", pipeline = [device newComputePipelineStateWithFunction:function error:&error]);
        }
        a->build_us = (now_ns() - t) / 1000;
        if (!pipeline) {
            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
            return 0;
        }
        a->handle = hand_out(pipeline);
        const char *conc_list = getenv("VICTORY_METAL_CONCURRENT_PIPES");
        if (conc_list || getenv("VICTORY_METAL_GPU_TIMES")) {
            u64 h = 1469598103934665603ull;
            for (u64 i = 0; i < a->len; i++) h = (h ^ ((const unsigned char *)(uintptr_t)a->dxil)[i]) * 1099511628211ull;
            if (getenv("VICTORY_METAL_GPU_TIMES"))
                fprintf(stderr, "victory_metal: compute pipeline %#llx dxil %llu bytes fnv %016llx\n", a->handle, a->len, h);
            char hex[17];
            snprintf(hex, sizeof hex, "%016llx", h);
            if (conc_list && strcasestr(conc_list, hex) && conc_n < 64) {
                os_unfair_lock_lock(&conc_lock);
                conc_handles[conc_n++] = a->handle;
                os_unfair_lock_unlock(&conc_lock);
                fprintf(stderr, "victory_metal: pipeline %#llx (fnv %s) dispatches concurrently (VICTORY_METAL_CONCURRENT_PIPES)\n", a->handle, hex);
            }
        }
        a->ok = 1;
    }
    return 0;
}

// 12: a render pipeline: kind 1, a vertex and a fragment program; kind 2, a
// mesh and a fragment program (no object stage); kind 3, a vertex, a
// geometry and a fragment program, through the converter's geometry
// emulation (the vertex program as an object function, the geometry
// program as a mesh function). `fragment` may be 0 (depth only). Formats are MTLPixelFormat values; each `blend` word packs
// one target's state: enabled (bit 0), source and destination factors and
// operation for colour (bits 1-5, 6-10, 11-13) and alpha (14-18, 19-23,
// 24-26), and the MTLColorWriteMask (27-30). `topology` is the input
// MTLPrimitiveTopologyClass of a vertex pipeline. `threads` returns a mesh
// program's thread-group size; for kind 3, the vertices an object thread
// group runs (whole triangles whose outputs fit the payload), the input
// triangles a mesh thread group takes and the geometry program's instances.
// A vertex input of an input layout: the converter's name for it (the
// semantic in lower case and its index), MTLVertexFormat, byte offset, the
// title's vertex buffer slot, per instance, instance step rate.
struct vertex_input { char name[40]; u64 format, offset, slot, instanced, step_rate; };
struct graphics_args {
    u64 kind, first, first_len, geometry, geometry_len, fragment, fragment_len;
    u64 colors[8], depth, stencil, samples, alpha_to_coverage, topology, blend[8];
    u64 inputs;
    struct vertex_input input[16];
    u64 ok, handle, threads[3], convert_us, build_us;
    char err[256];
};
static NTSTATUS make_graphics(void *p)
{
    struct graphics_args *a = p;
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        long vertex_output = 0;
        id<MTLFunction> first = a->kind == 3
            ? convert_as(a->first, a->first_len, EMULATED_VERTEX, &vertex_output, 0, a->err, sizeof(a->err), NULL)
            : convert(a->first, a->first_len, a->err, sizeof(a->err), &json);
        id<MTLFunction> geometry = first && a->kind == 3
            ? convert_as(a->geometry, a->geometry_len, EMULATED_GEOMETRY, &vertex_output, 0, a->err, sizeof(a->err), &json)
            : nil;
        // Dual-source blending: the first target's blending reads the
        // second source (MTLBlendFactorSource1Color to
        // OneMinusSource1Alpha, 15 to 18).
        static const int factors_at[] = {1, 6, 14, 19};
        int dual = 0;
        for (int i = 0; i < 4 && (a->blend[0] & 1); i++) {
            u64 factor = a->blend[0] >> factors_at[i] & 31;
            dual |= factor >= 15 && factor <= 18;
        }
        id<MTLFunction> fragment = first && (a->kind != 3 || geometry) && a->fragment
            ? convert_as(a->fragment, a->fragment_len, PLAIN, NULL, dual, a->err, sizeof(a->err), NULL) : nil;
        a->convert_us = (now_ns() - t) / 1000;
        if (!first || (a->kind == 3 && !geometry) || (a->fragment && !fragment)) return 0;
            t = now_ns();
            NSError *error = nil;
            id<MTLRenderPipelineState> pipeline = nil;
            void (^targets)(MTLRenderPipelineColorAttachmentDescriptorArray *) = ^(MTLRenderPipelineColorAttachmentDescriptorArray *colors) {
                for (int i = 0; i < 8; i++) {
                    if (!a->colors[i]) continue;
                    MTLRenderPipelineColorAttachmentDescriptor *c = colors[i];
                    u64 b = a->blend[i];
                    c.pixelFormat = (MTLPixelFormat)a->colors[i];
                    c.blendingEnabled = b & 1;
                    c.sourceRGBBlendFactor = (MTLBlendFactor)(b >> 1 & 31);
                    c.destinationRGBBlendFactor = (MTLBlendFactor)(b >> 6 & 31);
                    c.rgbBlendOperation = (MTLBlendOperation)(b >> 11 & 7);
                    c.sourceAlphaBlendFactor = (MTLBlendFactor)(b >> 14 & 31);
                    c.destinationAlphaBlendFactor = (MTLBlendFactor)(b >> 19 & 31);
                    c.alphaBlendOperation = (MTLBlendOperation)(b >> 24 & 7);
                    c.writeMask = (MTLColorWriteMask)(b >> 27 & 15);
                }
            };
            if (a->kind == 1) {
                MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                d.vertexFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                d.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)a->topology;
                // An input layout: Metal's vertex fetch, the converter's
                // stage-in attributes from 11, the title's slot s at buffer
                // 6 + s, strides given with each draw's buffers.
                if (a->inputs) {
                    MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
                    for (u64 i = 0; i < a->inputs && i < 16; i++) {
                        const struct vertex_input *e = &a->input[i];
                        char name[41];
                        memcpy(name, e->name, 40);
                        name[40] = 0;
                        long index = vertex_input_index(json, name);
                        if (index < 0) continue;
                        MTLVertexAttributeDescriptor *at = v.attributes[11 + index];
                        at.format = (MTLVertexFormat)e->format;
                        at.offset = e->offset;
                        at.bufferIndex = 6 + e->slot;
                        MTLVertexBufferLayoutDescriptor *l = v.layouts[6 + e->slot];
                        l.stride = MTLBufferLayoutStrideDynamic;
                        if (!e->instanced) {
                            l.stepFunction = MTLVertexStepFunctionPerVertex;
                        } else if (e->step_rate) {
                            l.stepFunction = MTLVertexStepFunctionPerInstance;
                            l.stepRate = e->step_rate;
                        } else {
                            l.stepFunction = MTLVertexStepFunctionConstant;
                            l.stepRate = 0;
                        }
                    }
                    d.vertexDescriptor = v;
                }
                if (use_binary_archive()) {
                    d.binaryArchives = @[binary_archive];
                    pthread_rwlock_rdlock(&archive_lock);
                    pipeline = [device newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                    pthread_rwlock_unlock(&archive_lock);
                    if (!pipeline) {
                        d.binaryArchives = nil;
                        pipeline = [device newRenderPipelineStateWithDescriptor:d error:&error];
                        RETRY_COMPILE("render", pipeline = [device newRenderPipelineStateWithDescriptor:d error:&error]);
                        if (pipeline) {
                            pthread_rwlock_wrlock(&archive_lock);
                            [binary_archive addRenderPipelineFunctionsWithDescriptor:d error:nil];
                            pthread_rwlock_unlock(&archive_lock);
                            mark_archive_dirty();
                        }
                    }
                } else {
                    pipeline = [device newRenderPipelineStateWithDescriptor:d error:&error];
                    RETRY_COMPILE("render", pipeline = [device newRenderPipelineStateWithDescriptor:d error:&error]);
                }
            } else if (a->kind == 2) {
                three(json, "num_threads", a->threads);
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                d.meshFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                u64 threads = a->threads[0] * (a->threads[1] ? a->threads[1] : 1) * (a->threads[2] ? a->threads[2] : 1);
                if (threads) d.maxTotalThreadsPerMeshThreadgroup = threads;
                if (use_binary_archive()) {
                    d.binaryArchives = @[binary_archive];
                    pthread_rwlock_rdlock(&archive_lock);
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                    pthread_rwlock_unlock(&archive_lock);
                    if (!pipeline) {
                        d.binaryArchives = nil;
                        pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
                        RETRY_COMPILE("mesh", pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error]);
                        if (pipeline) {
                            pthread_rwlock_wrlock(&archive_lock);
                            [binary_archive addMeshRenderPipelineFunctionsWithDescriptor:d error:nil];
                            pthread_rwlock_unlock(&archive_lock);
                            mark_archive_dirty();
                        }
                    }
                } else {
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
                    RETRY_COMPILE("mesh", pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error]);
                }
            } else if (a->kind == 3) {
                long payload = number(json, "max_payload_size_in_bytes", 0);
                long prims = number(json, "max_input_primitives_per_mesh_threadgroup", 0);
                if (vertex_output <= 0 || payload <= 0 || prims <= 0) {
                    SAY(a->err, "geometry emulation sizes: vertex output %ld, payload %ld, primitives %ld", vertex_output, payload, prims);
                    return 0;
                }
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                d.objectFunction = first;
                d.meshFunction = geometry;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                if (use_binary_archive()) {
                    d.binaryArchives = @[binary_archive];
                    pthread_rwlock_rdlock(&archive_lock);
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                    pthread_rwlock_unlock(&archive_lock);
                    if (!pipeline) {
                        d.binaryArchives = nil;
                        pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
                        RETRY_COMPILE("mesh", pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error]);
                        if (pipeline) {
                            pthread_rwlock_wrlock(&archive_lock);
                            [binary_archive addMeshRenderPipelineFunctionsWithDescriptor:d error:nil];
                            pthread_rwlock_unlock(&archive_lock);
                            mark_archive_dirty();
                        }
                    }
                } else {
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
                    RETRY_COMPILE("mesh", pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error]);
                }
                // Whole triangles: as many as the payload holds and an
                // object thread group runs.
                long most = pipeline ? (long)pipeline.maxTotalThreadsPerObjectThreadgroup : 0;
                long vertices = payload / vertex_output / 3 * 3;
                if (vertices > most / 3 * 3) vertices = most / 3 * 3;
                if (pipeline && vertices < 3) {
                    SAY(a->err, "geometry emulation: a %ld-byte vertex leaves no triangle in %ld payload bytes", vertex_output, payload);
                    return 0;
                }
                a->threads[0] = (u64)vertices;
                a->threads[1] = (u64)prims;
                a->threads[2] = (u64)number(json, "instance_count", 1);
            } else {
                SAY(a->err, "graphics kind %llu unknown", a->kind);
                return 0;
            }
            a->build_us = (now_ns() - t) / 1000;
            if (!pipeline) {
                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                return 0;
            }
            a->handle = hand_out(pipeline);
            a->ok = 1;
        }
    return 0;
}

// 13: a depth-stencil state. Compares are MTLCompareFunction values, the
// stencil operations MTLStencilOperation values (front, then back face:
// fail, depth fail, pass, compare).
struct depth_args { u64 compare, write, stencil, front[4], back[4], read_mask, write_mask, ok, handle; };
static NTSTATUS make_depth(void *p)
{
    struct depth_args *a = p;
    @autoreleasepool {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = (MTLCompareFunction)a->compare;
        d.depthWriteEnabled = a->write != 0;
        if (a->stencil) {
            MTLStencilDescriptor *faces[2] = {[MTLStencilDescriptor new], [MTLStencilDescriptor new]};
            const u64 *ops[2] = {a->front, a->back};
            for (int f = 0; f < 2; f++) {
                faces[f].stencilFailureOperation = (MTLStencilOperation)ops[f][0];
                faces[f].depthFailureOperation = (MTLStencilOperation)ops[f][1];
                faces[f].depthStencilPassOperation = (MTLStencilOperation)ops[f][2];
                faces[f].stencilCompareFunction = (MTLCompareFunction)ops[f][3];
                faces[f].readMask = (uint32_t)a->read_mask;
                faces[f].writeMask = (uint32_t)a->write_mask;
            }
            d.frontFaceStencil = faces[0];
            d.backFaceStencil = faces[1];
        }
        id<MTLDepthStencilState> state = [device newDepthStencilStateWithDescriptor:d];
        if (!state) return 0;
        a->handle = hand_out(state);
        a->ok = 1;
    }
    return 0;
}

// The command stream: 64-bit words, each command a header word (kind in
// bits 0-15, its length in words, header included, in bits 16-31) and its
// operands. Kinds (crates/victory-gpu/src/metal/stream.rs keeps the same):
enum {
    K_DISPATCH = 1,  // pipeline, resource heap, sampler heap, tlab address, tlab bytes, groups x y z, threads x y z
    K_BARRIER = 2,   // (nothing): earlier writes are visible to later commands
    K_COPY = 3,      // source buffer, source offset, destination buffer, destination offset, bytes
    K_FILL = 4,      // buffer, offset, bytes, byte value
    K_PASS = 5,      // a render pass: 8 colours (texture, level | slice << 16, load | store << 8,
                     // clear red | green << 32, clear blue | alpha << 32, as float bits), depth
                     // (texture, level | slice << 16, load | store << 8, clear depth bits), stencil
                     // (texture, level | slice << 16, load | store << 8, clear value), width,
                     // height, samples, layers. Load: 0 load, 1 clear, 2 don't care. Store: 0
                     // store, 1 don't care.
    K_END_PASS = 6,  // (nothing)
    K_RENDER_PIPELINE = 7, // pipeline, depth-stencil state (0: none)
    K_RASTER = 8,    // cull, winding, fill, depth bias, slope, clamp (float bits), depth clip mode
    K_VIEWPORTS = 9, // count, then x | y << 32, width | height << 32, near | far << 32 (float bits) each
    K_SCISSORS = 10, // count, then x | y << 32, width | height << 32 each
    K_BLEND_COLOR = 11, // red | green << 32, blue | alpha << 32 (float bits)
    K_STENCIL_REF = 12, // front, back
    K_ARGS = 13,     // stage (0 vertex, 1 fragment, 2 mesh, 3 object), tlab address, tlab bytes, resource heap, sampler heap
    K_DRAW = 14,     // primitive, vertex start, vertex count, instances, base instance
    K_DRAW_INDEXED = 15, // primitive, index count, index type (0 16-bit, 1 32-bit), index buffer,
                     // index offset, instances, base vertex, base instance
    K_DRAW_MESH = 16, // groups x y z, threads per mesh group x y z
    K_UPLOAD = 17,   // buffer, offset, row bytes, image bytes, texture, level, slice, x, y, z, width, height, depth
    K_DOWNLOAD = 18, // texture, level, slice, x, y, z, width, height, depth, buffer, offset, row bytes, image bytes
    K_DRAW_GEOMETRY = 19, // through a kind 3 pipeline: index type (0 none, 1 16-bit, 2 32-bit), index
                     // buffer GPU address, count, instances, first vertex or index, base vertex,
                     // base instance, vertices per object group, triangles per mesh group, instances
                     // of the geometry program
    K_COPY_TEXTURE = 20, // source texture, slice, level, x, y, z, width, height, depth, destination
                     // texture, slice, level, x, y, z
    K_VERTEX_BUFFERS = 22, // count, then per buffer: the title's slot, buffer, offset, stride
    K_INDIRECT = 21, // ExecuteIndirect of one argument: kind (0 draw, 1 indexed draw, 2 dispatch, 3 mesh
                     // dispatch), records buffer, offset, stride, most records, count buffer (0: none),
                     // offset, the most groups in x; then a draw's primitive, an indexed draw's primitive,
                     // index type (0 16-bit, 1 32-bit), index buffer and offset, a dispatch's pipeline,
                     // resource heap, sampler heap, tlab address, tlab bytes, threads x y z, a mesh
                     // dispatch's threads x y z (16 operands in all)
    K_SYNC_DEPTH = 23, // mode (0 u16->d, 1 d->u16, 2 u32->d, 3 d->u32, 4 u8->s, 5 s->u8), src tex, dst tex, w, h
    K_AMBIENT = 24, // pass (0 keep..6 hold), uav tex, srv tex, sky tex, gx, gy, gz, const_ptr, const_len
    K_CLEAR_UAV = 25, // mode (0 buf, 1..9 tex), handle, p2, p3, p4, v0|v1, v2|v3
    K_EXPAND_RECTS_INDIRECT = 26,
    K_SPATIAL_UPSCALE = 27, // src tex, dst tex, in w, in h, out w, out h
    K_TEMPORAL_UPSCALE = 28, // color, depth, motion, exposure, reactive, dst, in w|h, out w|h, max render w|h, jitter x|y, mv scale x|y, pre-exposure|sharpness, flags, 0
    // VICTORY_METAL_RT (crates/victory-gpu/src/metal/rt.rs): Metal acceleration structures, built in list order.
    K_BUILD_BOTTOM = 29, // (usage bit 8: a refit in place, its scratch the refit's) structure, usage, scratch bytes, geometry count, the buffer unmapped title memory resolves to (0: none),
                         // then per geometry 13 words (rt_bottom)
    K_BUILD_TOP = 30, // structure, usage, scratch bytes, instance buffer, offset, count buffer, offset, most instances
    K_RT_VIEW = 31, // top-level structure, counts buffer (0: none), offset, width | height << 32, centre x | y, half span | top z,
                    // low z | high z (float bits): the map of VICTORY_METAL_RT_VIEW into the view texture
    K_RT_DECODE = 32, // pass (0: packed indices, 1: quantised positions), source buffer, offset, output buffer, offset,
                      // count (triangles, vertices), argument (corner swap, stride), most (the vertices an index may name; 0: any),
                      // the buffer unmapped title memory resolves to (0: none; from such a source every read is 0):
                      // a console input format decoded for the build that follows (rt_decode)
    K_RT_COPY = 34, // structure to, structure from, compact (0: a clone of the same size; 1: copied and compacted): Stage 3's copies
    K_RT_SIZE = 35, // structure, buffer, offset: the structure's compacted size as a dword into the buffer, once it is built
    K_RT_POSITIONS = 33, // the pool's buffer, a copy's offset in it, the bytes of its header, the geometry's first triangle
                         // in the copy, its vertices, the buffer unmapped title memory resolves to (0: none), then the
                         // geometry's 13 words as the build has them (rt_bottom): its triangles' positions into the copy
    K_DRAIN = 42,    // VICTORY_DRAIN_BEFORE: commit the command buffer here; 1: and wait until the GPU has run it
 // slot, src_buf, src_off, stride, max_rects, elems_len, elems...
};

// Indirect records are clamped on the GPU before they run, as the D3D12
// path clamps them (src/indirect-clamp.hlsl, the same rules): vertex and
// index counts to 2^24, instances to 2^26 vertex instances, groups to
// 65,535 a dimension (x up to `widest`) and 2^20 a dispatch, mesh
// dispatches one-dimensional, and a budget of 2^27 vertex instances or
// threads per command buffer past which records run empty. Records past
// the count run empty too. The clamped records go to the command buffer's
// scratch, 20 bytes each (a budget word first); indirect draws are clamped
// before their render pass, so that nothing comes between its draws.
static const char *CLAMP_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "static uint clamped(device const uint *a, device uint *d, uint kind, uint widest, uint vertices) {\n"
    "    if (kind <= 1 || kind >= 4) {\n"
    "        uint indexed = (kind == 1 || kind == 5) ? 1u : 0u;\n"
    "        uint count = min(a[0], 1u << 24);\n"
    "        uint instances = min(a[1], (1u << 26) / max(count, 1u));\n"
    "        d[0] = count; d[1] = instances; d[2] = a[2]; d[3] = a[3]; d[4] = indexed ? a[4] : 0;\n"
    "        if (kind >= 4) {\n"
    "            uint gx = (count && instances && vertices) ? (count + vertices - 1u) / vertices : 0u;\n"
    "            d[5] = gx; d[6] = gx ? instances : 0u; d[7] = gx ? 1u : 0u;\n"
    "        }\n"
    "        return count * instances;\n"
    "    }\n"
    "    uint3 g = uint3(a[0], a[1], a[2]);\n"
    "    if (kind == 2) {\n"
    "        g = uint3(g.x <= widest ? g.x : 65535u, min(g.y, 65535u), min(g.z, 65535u));\n"
    "        if ((g.y != 0 && g.x > (1u << 20) / g.y) || (g.z != 0 && g.x * g.y > (1u << 20) / g.z)) g = uint3(0);\n"
    "    } else {\n"
    "#ifdef MESH_N00\n"
    "        g = uint3(min(g.x, 65535u), g.x ? 1u : min(g.y, 1u), g.x ? 1u : min(g.z, 1u));\n"
    "#else\n"
    "        g = uint3(min(g.x, 65535u), min(g.y, 1u), min(g.z, 1u));\n"
    "#endif\n"
    "    }\n"
    "    d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = 0; d[4] = 0;\n"
    "    return g.x * g.y * g.z * (kind == 2 ? 64u : 128u);\n"
    "}\n"
    "struct ClampJob {\n"
    "    ulong in_gpu;\n"
    "    ulong count_gpu;\n"
    "    uint out_off, kind, stride, records, counted, widest, vertices, _pad;\n"
    "};\n"
    "kernel void clamp_batch(device const ClampJob *jobs [[buffer(0)]], device atomic_uint *budget [[buffer(1)]],\n"
    "                        device uchar *dest_base [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],\n"
    "                        uint lane [[thread_index_in_threadgroup]]) {\n"
    "    ClampJob r = jobs[tg];\n"
    "    device const uchar *args = (device const uchar *)r.in_gpu;\n"
    "    device const uint *count = (device const uint *)r.count_gpu;\n"
    "    device uint *dest = (device uint *)(dest_base + r.out_off);\n"
    "    threadgroup uint costs[64];\n"
    "    uint walked = r.counted ? min(r.records, count[0]) : r.records;\n"
    "    uint words = r.kind >= 4 ? 8u : 5u;\n"
    "    for (uint tile = 0; tile < (r.records + 63) / 64; tile++) {\n"
    "        uint record = tile * 64 + lane;\n"
    "        device uint *d = dest + record * words;\n"
    "        uint cost = 0;\n"
    "        if (record < walked) cost = clamped((device const uint *)(args + record * r.stride), d, r.kind, r.widest, r.vertices);\n"
    "        else if (record < r.records) {\n"
    "            for (uint j = 0; j < words; j++) d[j] = 0;\n"
    "        }\n"
    "        costs[lane] = cost;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lane == 0 && tile * 64 < walked) {\n"
    "            uint used = atomic_load_explicit(budget, memory_order_relaxed);\n"
    "            uint left = (1u << 27) - min(used, 1u << 27);\n"
    "            uint spent = 0;\n"
    "            for (uint i = 0; i < 64; i++) {\n"
    "                if (costs[i] > left) { costs[i] = 0xffffffffu; left = 0; } else { left -= costs[i]; spent += costs[i]; }\n"
    "            }\n"
    "            if (spent) atomic_fetch_add_explicit(budget, spent, memory_order_relaxed);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (costs[lane] == 0xffffffffu) {\n"
    "            d[0] = 0;\n"
    "            if (r.kind >= 4) { d[5] = 0; d[6] = 0; d[7] = 0; }\n"
    "        }\n"
    "    }\n"
    "}\n";

// Compute kernels that sync a depth/stencil texture with its compute-writable twin
// (matching crates/victory-gpu/src/twin.rs, including the 16-bit 0x37800080 scale).
// Apple Silicon forbids compute `access::write` on depth/stencil pixel formats, so
// twin -> depth/stencil copies go through a scratch buffer + MTLBlitCommandEncoder
// (with `u16_to_f32_buf` converting R16_UINT -> float32 for upgraded D16 -> Depth32Float).
static const char *SYNC_DEPTH_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void u16_to_f32_buf(texture2d<uint, access::read> s [[texture(0)]], device float *d [[buffer(0)]], constant uint &stride [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < s.get_width() && p.y < s.get_height()) d[p.y * stride + p.x] = float(s.read(p).x) * as_type<float>(0x37800080u);\n"
    "}\n"
    "kernel void depth_to_u16(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(uint(saturate(s.read(p).x) * 65535.0f + 0.5f), 0, 0, 0), p);\n"
    "}\n"
    "kernel void depth_to_u32(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(as_type<uint>(s.read(p).x), 0, 0, 0), p);\n"
    "}\n"
    "kernel void u8_copy(texture2d<uint, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(s.read(p).x, 0, 0, 0), p);\n"
    "}\n";

static id<MTLComputePipelineState> sync_depth_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[4];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:SYNC_DEPTH_SOURCE] options:nil error:&e];
        static NSString *names[4] = {@"u16_to_f32_buf", @"depth_to_u16", @"depth_to_u32", @"u8_copy"};
        for (int i = 0; i < 4; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "victory_metal: sync_depth[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 4 ? made[mode] : nil;
}

// The buffer is replaced by a larger one when a copy needs more. Command buffers do not retain what they name, and
// work encoded earlier (in this submission or one still in flight) may name the old buffer: it is kept in `keep`,
// which the submission's completion handler holds, so it is released only after all of that has run. (Until
// 8 Dec 2026 the old buffer was released at once: a GPU address fault in the blit that read it.)
static id<MTLBuffer> sync_depth_scratch_buf(u64 bytes, NSMutableArray * __strong *keep)
{
    static id<MTLBuffer> buf;
    static u64 cap;
    if (bytes <= cap && buf) return buf;
    u64 want = (bytes + 65535ull) & ~65535ull;
    if (want < (1ull << 20)) want = 1ull << 20;
    id<MTLBuffer> next = [device newBufferWithLength:want options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!next) return nil;
    if (buf) {
        if (!*keep) *keep = [NSMutableArray new];
        [*keep addObject:buf];
        fprintf(stderr, "victory_metal: the sync depth scratch buffer grows from %llu to %llu bytes; the old one is kept until this submission has run\n", cap, want);
    }
    buf = next;
    cap = want;
    return buf;
}

// As sync_depth_scratch_buf: the old buffer is kept until the submission has run.
static id<MTLBuffer> rect_expand_scratch_buf(u64 bytes, NSMutableArray * __strong *keep)
{
    static id<MTLBuffer> buf;
    static u64 cap;
    if (bytes <= cap && buf) return buf;
    u64 want = (bytes + 65535ull) & ~65535ull;
    if (want < (1ull << 20)) want = 1ull << 20;
    id<MTLBuffer> next = [device newBufferWithLength:want options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!next) return nil;
    if (buf) {
        if (!*keep) *keep = [NSMutableArray new];
        [*keep addObject:buf];
        fprintf(stderr, "victory_metal: the rect expand scratch buffer grows from %llu to %llu bytes; the old one is kept until this submission has run\n", cap, want);
    }
    buf = next;
    cap = want;
    return buf;
}

// Compute kernels for ClearUnorderedAccessViewUint / Float (buffers & 2D/2DArray/3D textures).
static const char *CLEAR_UAV_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct ClearUavArgs { uint4 v; uint x0; uint y0; uint w; uint h; uint slices; uint channels; };\n"
    "kernel void clear_buf_u32(device uint *dst [[buffer(0)]], constant ClearUavArgs &a [[buffer(1)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < a.w) { uint ch = max(a.channels, 1u); dst[id] = a.v[id % ch]; }\n"
    "}\n"
    "kernel void clear_tex2d_f(texture2d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_u(texture2d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_i(texture2d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2da_f(texture2d_array<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_u(texture2d_array<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_i(texture2d_array<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex3d_f(texture3d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, p.z));\n"
    "}\n"
    "kernel void clear_tex3d_u(texture3d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint3(a.x0 + p.x, a.y0 + p.y, p.z));\n"
    "}\n"
    "kernel void clear_tex3d_i(texture3d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, p.z));\n"
    "}\n"
    "kernel void scale_tex3d_f(texture3d<float, access::read_write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) { uint3 c = uint3(a.x0 + p.x, a.y0 + p.y, p.z); d.write(d.read(c) * as_type<float>(a.v.x), c); }\n"
    "}\n";

// The upscales the FidelityFX stand-in records
// (`VICTORY_FIDELITYFX_METALFX`): a bilinear compute upscale, and Apple's MetalFX temporal and spatial scalers with a
// pass that copies, sharpens and packs their output into the title's target.
static id<MTLComputePipelineState> spatial_upscale_pipeline(int dst_rgb9e5)
{
    static id<MTLComputePipelineState> pipelines[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "static inline uint pack_rgb9e5(float3 v) {"
            "float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));"
            "float max_c = max(c.r, max(c.g, c.b));"
            "int exp_shared = max(-16, (max_c > 0.0f) ? int(floor(log2(max_c))) : -16) + 16;"
            "float denom = exp2(float(exp_shared - 24));"
            "int max_m = int(floor(max_c / denom + 0.5f));"
            "if (max_m == 512) { denom *= 2.0f; exp_shared += 1; }"
            "uint r = min(511u, uint(floor(c.r / denom + 0.5f)));"
            "uint g = min(511u, uint(floor(c.g / denom + 0.5f)));"
            "uint b = min(511u, uint(floor(c.b / denom + 0.5f)));"
            "return r | (g << 9u) | (b << 18u) | (uint(clamp(exp_shared, 0, 31)) << 27u); }\n"
            "kernel void upscale(texture2d<float,access::sample> src [[texture(0)]],"
            "texture2d<float,access::write> dst [[texture(1)]],constant uint4 &size [[buffer(0)]],"
            "uint2 p [[thread_position_in_grid]]) {"
            "if (any(p >= size.zw)) return;"
            "constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);"
            "float2 uv = clamp((float2(p)+0.5f)*float2(size.xy)/float2(size.zw), float2(0.5f), float2(size.xy)-0.5f);"
            "dst.write(src.sample(s, uv), p); }\n"
            "kernel void upscale_rgb9e5(texture2d<float,access::sample> src [[texture(0)]],"
            "texture2d<uint,access::write> dst [[texture(1)]],constant uint4 &size [[buffer(0)]],"
            "uint2 p [[thread_position_in_grid]]) {"
            "if (any(p >= size.zw)) return;"
            "constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);"
            "float2 uv = clamp((float2(p)+0.5f)*float2(size.xy)/float2(size.zw), float2(0.5f), float2(size.xy)-0.5f);"
            "dst.write(uint4(pack_rgb9e5(src.sample(s, uv).rgb), 0u, 0u, 0u), p); }";
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
        NSString *names[2] = { @"upscale", @"upscale_rgb9e5" };
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pipelines[i] = [device newComputePipelineStateWithFunction:f error:&error];
            if (!pipelines[i]) fprintf(stderr, "victory_metal: spatial upscaler (%s): %s\n",
                names[i].UTF8String, error.localizedDescription.UTF8String ?: "?");
        }
    });
    return pipelines[dst_rgb9e5 ? 1 : 0];
}

struct mfx_finish_args { uint32_t w, h; float sharpness, pad; };

static id<MTLComputePipelineState> mfx_finish_pipeline(int idx)
{
    static id<MTLComputePipelineState> pipelines[3];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "struct Args { uint w; uint h; float sharpness; float pad; };\n"
            "static inline uint pack_rgb9e5(float3 v) {\n"
            "    float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));\n"
            "    float max_c = max(c.r, max(c.g, c.b));\n"
            "    int exp_shared = max(-16, (max_c > 0.0f) ? int(floor(log2(max_c))) : -16) + 16;\n"
            "    float denom = exp2(float(exp_shared - 24));\n"
            "    int max_m = int(floor(max_c / denom + 0.5f));\n"
            "    if (max_m == 512) { denom *= 2.0f; exp_shared += 1; }\n"
            "    uint r = min(511u, uint(floor(c.r / denom + 0.5f)));\n"
            "    uint g = min(511u, uint(floor(c.g / denom + 0.5f)));\n"
            "    uint b = min(511u, uint(floor(c.b / denom + 0.5f)));\n"
            "    return r | (g << 9u) | (b << 18u) | (uint(clamp(exp_shared, 0, 31)) << 27u);\n"
            "}\n"
            "static inline float luma(float3 v) { return dot(max(v, 0.0f), float3(0.2126f, 0.7152f, 0.0722f)); }\n"
            "static inline float3 to_perceptual(float3 v) { float3 c = max(select(float3(0.0f), v, isfinite(v)), 0.0f); return c / (1.0f + luma(c)); }\n"
            "static inline float3 from_perceptual(float3 v) { return v / max(1.0f - luma(v), 1e-4f); }\n"
            "static inline float3 cas_sample(texture2d<float, access::read> src, uint2 p, Args a) {\n"
            "    float3 c = src.read(p).rgb;\n"
            "    if (a.sharpness <= 0.001f) return c;\n"
            "    uint2 hi = uint2(a.w - 1u, a.h - 1u);\n"
            "    float3 tc = to_perceptual(c);\n"
            "    float3 tn = to_perceptual(src.read(uint2(p.x, p.y > 0u ? p.y - 1u : 0u)).rgb);\n"
            "    float3 ts = to_perceptual(src.read(uint2(p.x, min(p.y + 1u, hi.y))).rgb);\n"
            "    float3 tw = to_perceptual(src.read(uint2(p.x > 0u ? p.x - 1u : 0u, p.y)).rgb);\n"
            "    float3 te = to_perceptual(src.read(uint2(min(p.x + 1u, hi.x), p.y)).rgb);\n"
            "    float3 mn = min(tc, min(min(tn, ts), min(tw, te)));\n"
            "    float3 mx = max(tc, max(max(tn, ts), max(tw, te)));\n"
            "    float3 amp = sqrt(clamp(min(mn, 1.0f - mx) / max(mx, 1e-5f), 0.0f, 1.0f));\n"
            "    float3 wt = amp * (-0.125f * clamp(a.sharpness, 0.0f, 1.0f));\n"
            "    float3 out_t = clamp((tc + (tn + ts + tw + te) * wt) / (1.0f + 4.0f * wt), mn, mx);\n"
            "    return max(from_perceptual(out_t), 0.0f);\n"
            "}\n"
            "kernel void mfx_finish(texture2d<float, access::read> src [[texture(0)]],\n"
            "                       texture2d<float, access::write> dst [[texture(1)]],\n"
            "                       constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x >= a.w || p.y >= a.h) return;\n"
            "    float4 c = src.read(p);\n"
            "    dst.write(float4(cas_sample(src, p, a), c.a), p);\n"
            "}\n"
            "kernel void mfx_finish_rgb9e5(texture2d<float, access::read> src [[texture(0)]],\n"
            "                              texture2d<uint, access::write> dst [[texture(1)]],\n"
            "                              constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x >= a.w || p.y >= a.h) return;\n"
            "    dst.write(uint4(pack_rgb9e5(cas_sample(src, p, a)), 0u, 0u, 0u), p);\n"
            "}\n"
            "kernel void mfx_copy_exposure(texture2d<float, access::read> src [[texture(0)]],\n"
            "                              texture2d<half, access::write> dst [[texture(1)]],\n"
            "                              uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x != 0u || p.y != 0u) return;\n"
            "    float e = src.read(uint2(0u, 0u)).r;\n"
            "    if (!isfinite(e) || e <= 0.0f) e = 1.0f;\n"
            "    dst.write(half4(half(clamp(e, 1e-4f, 65504.0f)), 0.0h, 0.0h, 1.0h), uint2(0u, 0u));\n"
            "}\n";
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
        NSString *names[3] = { @"mfx_finish", @"mfx_finish_rgb9e5", @"mfx_copy_exposure" };
        for (int i = 0; i < 3; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pipelines[i] = [device newComputePipelineStateWithFunction:f error:&error];
            if (!pipelines[i]) fprintf(stderr, "victory_metal: mfx finish (%s): %s\n",
                names[i].UTF8String, error.localizedDescription.UTF8String ?: "?");
        }
    });
    return (idx >= 0 && idx < 3) ? pipelines[idx] : nil;
}

// Cached MetalFX scaler + private intermediate textures (guarded by submit_lock).
struct mfx_temporal_key {
    MTLPixelFormat color_fmt, depth_fmt, motion_fmt, reactive_fmt;
    NSUInteger in_w, in_h, out_w, out_h;
    uint64_t cfg_flags;
};
struct mfx_spatial_key {
    MTLPixelFormat color_fmt;
    NSUInteger in_w, in_h, out_w, out_h;
    MTLFXSpatialScalerColorProcessingMode mode;
};
static id<MTLFXTemporalScaler> mfx_temporal;
static struct mfx_temporal_key mfx_temporal_k;
static id<MTLFXSpatialScaler> mfx_spatial;
static struct mfx_spatial_key mfx_spatial_k;
static id<MTLTexture> mfx_out;
static NSUInteger mfx_out_w, mfx_out_h;
static MTLTextureUsage mfx_out_usage;
static id<MTLTexture> mfx_exp;
static id<MTLTexture> mfx_unit_exp;

// MetalFX temporal upscaling needs a process with a valid code signature.
// Without one the Neural Engine refuses to compile the scaler's model. After
// that, under load, the scaler's command buffers have been seen to take about
// 4 s each and time out, and after a few such timeouts macOS ignores all of
// this process's work. Wine runs every program as its loader
// (lib/wine/x86_64-unix/wine), which tools/macos/victory.sh signs. csops has no public
// header: CS_OPS_STATUS is 0 and CS_VALID is 0x1.
extern int csops(pid_t pid, unsigned int ops, void *useraddr, size_t usersize);
static int mfx_temporal_allowed(void)
{
    static _Atomic int known = -1;
    int v = atomic_load(&known);
    if (v < 0) {
        uint32_t flags = 0;
        int ok = csops(getpid(), 0, &flags, sizeof(flags)) == 0 && (flags & 0x1u) != 0;
        int expect = -1;
        if (atomic_compare_exchange_strong(&known, &expect, ok) && !ok)
            fprintf(stderr, "victory_metal: MetalFX temporal upscaling is off and spatial is used: this process has no valid code signature, "
                            "so the Neural Engine refuses the temporal scaler and the GPU would time out. The title still jitters its frames for temporal, "
                            "so the image shimmers. Sign Wine's loader (codesign -f -s - target/wine-cx/lib/wine/x86_64-unix/wine), or set VICTORY_FIDELITYFX_METALFX=spatial for a steady image.\n");
        v = ok;
    }
    return v;
}

static id<MTLTexture> ensure_mfx_out(NSUInteger w, NSUInteger h, MTLTextureUsage req_usage, NSMutableArray *cb_retain)
{
    MTLTextureUsage need = req_usage | MTLTextureUsageShaderRead;
    if (mfx_out && mfx_out_w == w && mfx_out_h == h && (mfx_out_usage & need) == need) return mfx_out;
    if (mfx_out) {
        [cb_retain addObject:mfx_out];
        os_unfair_lock_lock(&residency_lock);
        [residency removeAllocation:mfx_out];
        os_unfair_lock_unlock(&residency_lock);
        mfx_out = nil;
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                 width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = need;
    mfx_out = [device newTextureWithDescriptor:d];
    if (mfx_out) {
        make_resident(mfx_out);
        mfx_out_w = w;
        mfx_out_h = h;
        mfx_out_usage = need;
    }
    return mfx_out;
}

static id<MTLTexture> ensure_mfx_exp(void)
{
    if (mfx_exp) return mfx_exp;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                 width:1 height:1 mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    mfx_exp = [device newTextureWithDescriptor:d];
    if (mfx_exp) make_resident(mfx_exp);
    return mfx_exp;
}

// A 1x1 R16Float exposure texture holding 1.0h. MetalFX's autoExposureEnabled
// writes an all-zero black frame whenever the HDR color input contains any
// +Inf texel; passing a constant 1.0 exposure texture avoids that blackout.
static id<MTLTexture> ensure_mfx_unit_exp(void)
{
    if (mfx_unit_exp) return mfx_unit_exp;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                 width:1 height:1 mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = MTLTextureUsageShaderRead;
    mfx_unit_exp = [device newTextureWithDescriptor:d];
    if (mfx_unit_exp) {
        uint16_t one = 0x3c00u; // 1.0 in IEEE-754 binary16
        [mfx_unit_exp replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&one bytesPerRow:2];
        make_resident(mfx_unit_exp);
    }
    return mfx_unit_exp;
}

struct clear_uav_args { uint32_t v[4]; uint32_t x0, y0, w, h, slices, channels; };

static id<MTLComputePipelineState> clear_uav_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[11];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLEAR_UAV_SOURCE] options:nil error:&e];
        static NSString *names[11] = {
            @"clear_buf_u32",
            @"clear_tex2d_f", @"clear_tex2d_u", @"clear_tex2d_i",
            @"clear_tex2da_f", @"clear_tex2da_u", @"clear_tex2da_i",
            @"clear_tex3d_f", @"clear_tex3d_u", @"clear_tex3d_i",
            @"scale_tex3d_f"
        };
        for (int i = 0; i < 11; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "victory_metal: clear_uav[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 11 ? made[mode] : nil;
}

// Compute kernels for GPU-side indirect RECTANGLE_LIST vertex expansion (3 corners -> 6 triangle vertices).
static const char *EXPAND_RECTS_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct RectExpandParams {\n"
    "    uint stride; uint max_rects; uint elems_len; uint indexed; uint src_verts;\n"
    "    uint elem_off[16]; uint elem_kind[16]; uint elem_n[16];\n"
    "};\n"
    "struct RectRewriteParams { uint max_rects; uint is_indexed; };\n"
    "static inline uint elem_bytes(uint k) { return k == 0 ? 4u : ((k == 1 || k == 2 || k == 4) ? 2u : 1u); }\n"
    "static inline float read_comp(const device uchar *p, uint k) {\n"
    "    if (k == 0) { uint u = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24); return as_type<float>(u); }\n"
    "    if (k == 1) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(as_type<half>(u)); }\n"
    "    if (k == 2) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(u) / 65535.0f; }\n"
    "    if (k == 3) { return float(p[0]) / 255.0f; }\n"
    "    if (k == 4) { short s = as_type<short>(ushort(uint(p[0]) | (uint(p[1]) << 8))); return max(float(s) / 32767.0f, -1.0f); }\n"
    "    char s = as_type<char>(p[0]); return max(float(s) / 127.0f, -1.0f);\n"
    "}\n"
    "static inline void write_comp(device uchar *p, uint k, float v) {\n"
    "    if (k == 0) { uint u = as_type<uint>(v); p[0]=u&255; p[1]=(u>>8)&255; p[2]=(u>>16)&255; p[3]=(u>>24)&255; }\n"
    "    else if (k == 1) { ushort u = as_type<ushort>(half(v)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 2) { ushort u = ushort(rint(clamp(v, 0.0f, 1.0f) * 65535.0f)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 3) { p[0] = uchar(rint(clamp(v, 0.0f, 1.0f) * 255.0f)); }\n"
    "    else if (k == 4) { ushort u = as_type<ushort>(short(rint(clamp(v, -1.0f, 1.0f) * 32767.0f))); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else { p[0] = as_type<uchar>(char(rint(clamp(v, -1.0f, 1.0f) * 127.0f))); }\n"
    "}\n"
    "static inline uint fetch_index(const device uchar *ib, uint idx, uint indexed, int base_v, uint max_v) {\n"
    "    uint raw = (indexed == 2u)\n"
    "        ? (uint(ib[idx*4u]) | (uint(ib[idx*4u+1u]) << 8) | (uint(ib[idx*4u+2u]) << 16) | (uint(ib[idx*4u+3u]) << 24))\n"
    "        : (uint(ib[idx*2u]) | (uint(ib[idx*2u+1u]) << 8));\n"
    "    int v = int(raw) + base_v;\n"
    "    return uint(clamp(v, 0, max(int(max_v) - 1, 0)));\n"
    "}\n"
    "kernel void expand_rects_indirect(\n"
    "    const device uint *args [[buffer(0)]],\n"
    "    const device uchar *src [[buffer(1)]],\n"
    "    device uchar *dst [[buffer(2)]],\n"
    "    constant RectExpandParams &p [[buffer(3)]],\n"
    "    const device uchar *ib [[buffer(4)]],\n"
    "    uint rid [[thread_position_in_grid]]\n"
    ") {\n"
    "    uint rects = min(args[0] / 3u, p.max_rects);\n"
    "    if (rid >= rects || p.stride == 0 || p.src_verts == 0) return;\n"
    "    uint start_i = args[2];\n"
    "    uint v0, v1, v2;\n"
    "    if (p.indexed == 0u) {\n"
    "        uint last = p.src_verts - 1u;\n"
    "        v0 = min(start_i + rid * 3u, last);\n"
    "        v1 = min(v0 + 1u, last);\n"
    "        v2 = min(v0 + 2u, last);\n"
    "    } else {\n"
    "        int bv = as_type<int>(args[3]);\n"
    "        v0 = fetch_index(ib, start_i + rid * 3u, p.indexed, bv, p.src_verts);\n"
    "        v1 = fetch_index(ib, start_i + rid * 3u + 1u, p.indexed, bv, p.src_verts);\n"
    "        v2 = fetch_index(ib, start_i + rid * 3u + 2u, p.indexed, bv, p.src_verts);\n"
    "    }\n"
    "    uint s0 = v0 * p.stride;\n"
    "    uint s1 = v1 * p.stride;\n"
    "    uint s2 = v2 * p.stride;\n"
    "    uint right = 1u;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        if (k <= 1u && n >= 2u && off + 2u * eb <= p.stride) {\n"
    "            float2 q0 = float2(read_comp(src + s0 + off, k), read_comp(src + s0 + off + eb, k));\n"
    "            float2 q1 = float2(read_comp(src + s1 + off, k), read_comp(src + s1 + off + eb, k));\n"
    "            float2 q2 = float2(read_comp(src + s2 + off, k), read_comp(src + s2 + off + eb, k));\n"
    "            float d0 = abs(dot(q1 - q0, q2 - q0));\n"
    "            float d1 = abs(dot(q0 - q1, q2 - q1));\n"
    "            float d2 = abs(dot(q0 - q2, q1 - q2));\n"
    "            right = (d0 <= d1 && d0 <= d2) ? 0u : ((d1 <= d2) ? 1u : 2u);\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "    uint a = (right + 2u) % 3u, b = (right + 1u) % 3u;\n"
    "    uint sv[3] = { s0, s1, s2 };\n"
    "    uint map[6] = { 0u, 1u, 2u, a, b, a };\n"
    "    uint db = rid * 6u * p.stride;\n"
    "    for (uint slot = 0; slot < 6u; slot++) {\n"
    "        uint sp = sv[map[slot]], dp = db + slot * p.stride;\n"
    "        for (uint i = 0; i < p.stride; i++) dst[dp + i] = src[sp + i];\n"
    "    }\n"
    "    uint d5 = db + 5u * p.stride;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        uint inside = (off < p.stride) ? ((p.stride - off) / eb) : 0u;\n"
    "        uint cnt = min(n, inside);\n"
    "        for (uint c = 0; c < cnt; c++) {\n"
    "            uint co = off + c * eb;\n"
    "            float va = read_comp(src + sv[a] + co, k);\n"
    "            float vb = read_comp(src + sv[b] + co, k);\n"
    "            float vr = read_comp(src + sv[right] + co, k);\n"
    "            write_comp(dst + d5 + co, k, va + vb - vr);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void rewrite_rect_indirect(device uint *args [[buffer(0)]], constant RectRewriteParams &rw [[buffer(1)]]) {\n"
    "    uint rects = min(args[0] / 3u, rw.max_rects);\n"
    "    args[0] = rects * 6u;\n"
    "    args[2] = 0u;\n"
    "    if (rw.is_indexed != 0u) args[3] = args[4];\n"
    "}\n";

struct rect_expand_params {
    uint32_t stride, max_rects, elems_len, indexed, src_verts;
    uint32_t elem_off[16], elem_kind[16], elem_n[16];
};
struct rect_rewrite_params { uint32_t max_rects, is_indexed; };

static id<MTLComputePipelineState> expand_rects_pipeline(int rewrite)
{
    static id<MTLComputePipelineState> made[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:EXPAND_RECTS_SOURCE] options:nil error:&e];
        static NSString *names[2] = {@"expand_rects_indirect", @"rewrite_rect_indirect"};
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "victory_metal: expand_rects[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return made[rewrite ? 1 : 0];
}

// Compute kernels for VICTORY_AMBIENT=estimate (exact MSL mirror of ambient_estimate_set.rs::SOURCE).
static const char *AMBIENT_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "constant uint CX = 64u, CY = 36u, CELLS = 2304u, PX = 160u, PY = 90u, FLOOR_AT = 2u * 2304u + 1u;\n"
    "struct AmbientSet {\n"
    "    float level; float strength; float radius; float near_z;\n"
    "    float tan_y; float follow; float most; uint width;\n"
    "    uint height; uint flat; float air; uint slices;\n"
    "    float jump; float fresh; float dt; float held;\n"
    "    float mean_part; float turn; float least_part; float most_part;\n"
    "    float sky_gain; float sky_least; float sky_power; float floor_r;\n"
    "    float floor_g; float floor_b; uint sky_width; uint sky_height;\n"
    "    float reflect_least;\n"
    "};\n"
    "static inline float luma(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }\n"
    "static inline float3 seen(texture2d<float, access::read> depth, int2 p, float2 size, float near_z, float tan_y) {\n"
    "    int2 c = clamp(p, int2(0, 0), int2(size) - 1);\n"
    "    float d = depth.read(uint2(c)).x;\n"
    "    float z = min(near_z / max(d, 1e-7f), 1000.0f);\n"
    "    float2 ndc = (float2(p) + 0.5f) / size * 2.0f - 1.0f;\n"
    "    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);\n"
    "}\n"
    "static inline float3 unpack9995(uint v) {\n"
    "    return float3(v & 511u, (v >> 9u) & 511u, (v >> 18u) & 511u) * exp2(float(v >> 27u) - 24.0f);\n"
    "}\n"
    "static inline uint pack9995(float3 c) {\n"
    "    c = clamp(c, 0.0f, 65408.0f);\n"
    "    float top = max(c.x, max(c.y, c.z));\n"
    "    int e = clamp(int(floor(log2(max(top, 1e-9f)))) + 16, 0, 31);\n"
    "    float scale = exp2(float(24 - e));\n"
    "    if (top * scale >= 511.5f) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }\n"
    "    uint3 m = min(uint3(c * scale + 0.5f), uint3(511u));\n"
    "    return m.x | (m.y << 9u) | (m.z << 18u) | (uint(e) << 27u);\n"
    "}\n"
    "kernel void ambient_keep(device float4 *cells [[buffer(0)]], constant AmbientSet &s [[buffer(2)]],\n"
    "                         texture2d<float, access::read> radiance [[texture(1)]], uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= CX || at.y >= CY) return;\n"
    "    float3 sum = float3(0.0f);\n"
    "    for (uint y = 0; y < 5; y++)\n"
    "        for (uint x = 0; x < 5; x++) {\n"
    "            uint2 p = uint2((float2(at) + (float2(x, y) + 0.5f) / 5.0f) * float2(s.width, s.height) / float2(CX, CY));\n"
    "            p = min(p, uint2(s.width - 1, s.height - 1));\n"
    "            float3 c = radiance.read(p).xyz;\n"
    "            bool sane = c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f && c.x < 65100.0f && c.y < 65100.0f && c.z < 65100.0f;\n"
    "            if (!sane) c = float3(0.0f);\n"
    "            sum += c / max(1.0f, luma(c) / 20.0f);\n"
    "        }\n"
    "    cells[at.y * CX + at.x] = float4(sum / 25.0f, 1.0f);\n"
    "}\n"
    "kernel void ambient_mean(device float4 *cells [[buffer(0)]], constant AmbientSet &s [[buffer(2)]],\n"
    "                         texture2d<float, access::read> sky [[texture(2)]]) {\n"
    "    float3 sum = float3(0.0f);\n"
    "    for (uint i = 0; i < CELLS; i++) sum += cells[i].xyz;\n"
    "    float4 was = cells[CELLS];\n"
    "    float3 mean = sum / float(CELLS);\n"
    "    float a = max(luma(mean), 1e-5f), b = max(luma(was.xyz), 1e-5f);\n"
    "    bool jumped = s.jump > 0.0f && max(a / b, b / a) > s.jump;\n"
    "    float age = 0.001f;\n"
    "    if (was.w > 0.0f && !jumped && all(isfinite(was.xyz))) { age = was.w + s.dt; mean = mix(was.xyz, mean, s.follow); }\n"
    "    if (!all(isfinite(mean))) { mean = float3(0.0f); age = 0.001f; }\n"
    "    cells[CELLS] = float4(mean, age);\n"
    "    float3 least_light = float3(s.floor_r, s.floor_g, s.floor_b);\n"
    "    if (s.sky_gain > 0.0f && s.sky_width > 0 && s.sky_height > 0) {\n"
    "        float3 all = float3(0.0f);\n"
    "        const uint N = 8u;\n"
    "        for (uint y = 0; y < N; y++)\n"
    "            for (uint x = 0; x < N; x++) {\n"
    "                uint2 sp = uint2((x * 2u + 1u) * s.sky_width / (N * 2u), (y * 2u + 1u) * s.sky_height / (N * 2u));\n"
    "                all += clamp(sky.read(sp).xyz, 0.0f, 8.0f);\n"
    "            }\n"
    "        float3 dome = all / float(N * N);\n"
    "        float m = luma(dome);\n"
    "        const float3 NIGHT = float3(0.6f, 0.75f, 1.0f);\n"
    "        float3 hue = mix(NIGHT, mix(float3(1.0f), dome / max(m, 1e-6f), 0.5f), saturate(m / 0.05f));\n"
    "        least_light = hue * (s.sky_gain * pow(max(m, 0.0f), s.sky_power) + s.sky_least);\n"
    "    }\n"
    "    cells[FLOOR_AT] = float4(least_light, 1.0f);\n"
    "}\n"
    "kernel void ambient_place(device float4 *cells [[buffer(0)]], constant AmbientSet &s [[buffer(2)]],\n"
    "                          texture2d<float, access::read> depth [[texture(1)]], uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= CX || at.y >= CY) return;\n"
    "    float2 size = float2(s.width, s.height);\n"
    "    float3 p = seen(depth, int2((float2(at) + 0.5f) * size / float2(CX, CY)), size, s.near_z, s.tan_y);\n"
    "    cells[CELLS + 1u + at.y * CX + at.x] = float4(p, p.z * p.z);\n"
    "}\n"
    "kernel void ambient_gather(device const float4 *cells [[buffer(0)]], device float4 *points [[buffer(1)]],\n"
    "                           constant AmbientSet &s [[buffer(2)]], texture2d<float, access::read> depth [[texture(1)]],\n"
    "                           uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= PX || at.y >= PY) return;\n"
    "    float2 size = float2(s.width, s.height);\n"
    "    float3 p = seen(depth, int2((float2(at) + 0.5f) * size / float2(PX, PY)), size, s.near_z, s.tan_y);\n"
    "    float r2 = 0.25f + 0.0025f * p.z * p.z;\n"
    "    float whole = 0.0f;\n"
    "    float3 toward = float3(0.0f), light = float3(0.0f), red = float3(0.0f), green = float3(0.0f), blue = float3(0.0f);\n"
    "    for (uint i = 0; i < CELLS; i++) {\n"
    "        float4 c = cells[CELLS + 1u + i];\n"
    "        float3 L = cells[i].xyz;\n"
    "        float3 d = c.xyz - p;\n"
    "        float dd = dot(d, d);\n"
    "        float w = c.w / (dd + r2);\n"
    "        float3 dir = d / sqrt(dd + 0.25f * r2);\n"
    "        whole += w; toward += w * dir; light += w * L;\n"
    "        red += w * L.x * dir; green += w * L.y * dir; blue += w * L.z * dir;\n"
    "    }\n"
    "    whole = max(whole, 1e-6f); light /= whole; toward /= whole;\n"
    "    uint at0 = (at.y * PX + at.x) * 3u;\n"
    "    points[at0]      = float4(red / whole - light.x * toward, light.x);\n"
    "    points[at0 + 1u] = float4(green / whole - light.y * toward, light.y);\n"
    "    points[at0 + 2u] = float4(blue / whole - light.z * toward, light.z);\n"
    "}\n"
    "kernel void ambient_raise(device const float4 *cells [[buffer(0)]], device const float4 *points [[buffer(1)]],\n"
    "                          constant AmbientSet &s [[buffer(2)]], texture2d<uint, access::read_write> light [[texture(0)]],\n"
    "                          texture2d<float, access::read> depth [[texture(1)]], uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= s.width || at.y >= s.height) return;\n"
    "    float2 size = float2(s.width, s.height);\n"
    "    int2 p = int2(at);\n"
    "    float4 around = cells[CELLS];\n"
    "    float3 found = around.xyz * s.level;\n"
    "    float open = 1.0f;\n"
    "    if (s.flat == 0u) {\n"
    "        float3 c = seen(depth, p, size, s.near_z, s.tan_y);\n"
    "        float3 l = seen(depth, p + int2(-1, 0), size, s.near_z, s.tan_y);\n"
    "        float3 r = seen(depth, p + int2(1, 0), size, s.near_z, s.tan_y);\n"
    "        float3 u = seen(depth, p + int2(0, -1), size, s.near_z, s.tan_y);\n"
    "        float3 d = seen(depth, p + int2(0, 1), size, s.near_z, s.tan_y);\n"
    "        float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;\n"
    "        float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;\n"
    "        float3 n = normalize(cross(dy, dx) + float3(0.0f, 0.0f, -1e-9f));\n"
    "        if (dot(n, c) > 0.0f) n = -n;\n"
    "        float px = min(s.radius * size.y / (2.0f * s.tan_y * c.z), 128.0f);\n"
    "        float noise = fract(52.9829189f * fract(dot(float2(p), float2(0.06711056f, 0.00583715f))));\n"
    "        if (s.strength > 0.0f && px >= 1.5f && c.z < 400.0f) {\n"
    "            float shut = 0.0f;\n"
    "            const int N = 12;\n"
    "            for (int i = 0; i < N; i++) {\n"
    "                float a = float(i) * 2.399963f + noise * 6.2831853f;\n"
    "                float2 o = float2(cos(a), sin(a)) * (sqrt((float(i) + 0.5f) / float(N)) * px);\n"
    "                float3 v = seen(depth, p + int2(round(o)), size, s.near_z, s.tan_y) - c;\n"
    "                float vv = dot(v, v);\n"
    "                float over = dot(v, n) - 0.004f * c.z - 0.005f;\n"
    "                shut += max(over, 0.0f) / sqrt(vv + 1e-6f) * saturate(1.0f - vv / (s.radius * s.radius));\n"
    "            }\n"
    "            open = saturate(1.0f - s.strength * 2.0f * shut / float(N));\n"
    "        }\n"
    "        float2 g = (float2(p) + 0.5f) / size * float2(PX, PY) - 0.5f + (noise - 0.5f) * 0.5f;\n"
    "        int2 g0 = int2(floor(g));\n"
    "        float2 f = g - float2(g0);\n"
    "        float4 sr = float4(0.0f), sg = float4(0.0f), sb = float4(0.0f);\n"
    "        float sum = 0.0f;\n"
    "        for (int k = 0; k < 4; k++) {\n"
    "            int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX - 1, PY - 1));\n"
    "            float z = seen(depth, int2((float2(q) + 0.5f) * size / float2(PX, PY)), size, s.near_z, s.tan_y).z;\n"
    "            float bx = (k & 1) != 0 ? f.x : 1.0f - f.x;\n"
    "            float by = (k >> 1) != 0 ? f.y : 1.0f - f.y;\n"
    "            float w = (bx * by + 1e-3f) / (0.02f + abs(z - c.z) / c.z);\n"
    "            uint at0 = uint(q.y * int(PX) + q.x) * 3u;\n"
    "            sr += w * points[at0]; sg += w * points[at0 + 1u]; sb += w * points[at0 + 2u]; sum += w;\n"
    "        }\n"
    "        float3 all = float3(sr.w, sg.w, sb.w) / sum;\n"
    "        float3 lit = all + s.turn * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;\n"
    "        lit = clamp(lit, s.least_part * all, s.most_part * all);\n"
    "        found = mix(lit, around.xyz, s.mean_part) * s.level * open;\n"
    "    }\n"
    "    found = max(found, cells[FLOOR_AT].xyz * open);\n"
    "    float3 written = found;\n"
    "    if (s.most > 0.0f) {\n"
    "        float3 was = unpack9995(light.read(at).x);\n"
    "        float bound = s.most;\n"
    "        if (s.fresh > 0.0f) bound = mix(1.0f, s.most, saturate(around.w / s.fresh));\n"
    "        float top = max(luma(found) * bound, 1e-6f);\n"
    "        was *= min(1.0f, top / max(luma(was), 1e-6f));\n"
    "        written = max(was, found);\n"
    "    }\n"
    "    light.write(uint4(pack9995(written), 0u, 0u, 0u), at);\n"
    "}\n"
    "kernel void ambient_air(device const float4 *cells [[buffer(0)]], device const float4 *points [[buffer(1)]],\n"
    "                        constant AmbientSet &s [[buffer(2)]], texture3d<float, access::read_write> scattered [[texture(0)]],\n"
    "                        uint3 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= s.width || at.y >= s.height || at.z >= s.slices) return;\n"
    "    uint2 q = min(uint2((float2(at.xy) + 0.5f) / float2(s.width, s.height) * float2(PX, PY)), uint2(PX - 1u, PY - 1u));\n"
    "    uint at0 = (q.y * PX + q.x) * 3u;\n"
    "    float3 seen_there = float3(points[at0].w, points[at0 + 1u].w, points[at0 + 2u].w);\n"
    "    float away = float(at.z) / float(s.slices);\n"
    "    float cap = s.air * max(mix(luma(cells[CELLS].xyz), luma(seen_there), away), luma(cells[FLOOR_AT].xyz));\n"
    "    float4 c = scattered.read(at);\n"
    "    float has = luma(c.xyz);\n"
    "    if (has > cap) scattered.write(float4(c.xyz * (cap / has), c.w), at);\n"
    "}\n"
    "kernel void ambient_hold(device const float4 *cells [[buffer(0)]], device const float4 *points [[buffer(1)]],\n"
    "                         constant AmbientSet &s [[buffer(2)]], texture2d<uint, access::read_write> light [[texture(0)]],\n"
    "                         uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= s.width || at.y >= s.height) return;\n"
    "    uint2 q = min(uint2((float2(at) + 0.5f) / float2(s.width, s.height) * float2(PX, PY)), uint2(PX - 1u, PY - 1u));\n"
    "    uint at0 = (q.y * PX + q.x) * 3u;\n"
    "    float3 seen_there = float3(points[at0].w, points[at0 + 1u].w, points[at0 + 2u].w);\n"
    "    float cap = max(luma(mix(seen_there, cells[CELLS].xyz, s.mean_part)) * s.level, luma(cells[FLOOR_AT].xyz)) * s.held;\n"
    "    float3 there = unpack9995(light.read(at).x);\n"
    "    float has = luma(there);\n"
    "    if (has > cap) {\n"
    "        light.write(uint4(pack9995(there * (cap / has)), 0u, 0u, 0u), at);\n"
    "    } else if (s.reflect_least > 0.0f) {\n"
    "        float3 around = mix(seen_there, cells[CELLS].xyz, s.mean_part) * s.level;\n"
    "        if (luma(around) < luma(cells[FLOOR_AT].xyz)) around = cells[FLOOR_AT].xyz;\n"
    "        float3 least = around * s.reflect_least;\n"
    "        if (has < luma(least)) light.write(uint4(pack9995(least), 0u, 0u, 0u), at);\n"
    "    }\n"
    "}\n";

static id<MTLComputePipelineState> ambient_pipeline(u64 pass)
{
    static id<MTLComputePipelineState> made[7];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        ambient_cells = [device newBufferWithLength:(2 * 2304 + 2) * 16 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        ambient_points = [device newBufferWithLength:160 * 90 * 48 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (ambient_cells) memset(ambient_cells.contents, 0, ambient_cells.length);
        if (ambient_points) memset(ambient_points.contents, 0, ambient_points.length);
        NSError *e = nil;
        // Safe math: the kernels' NaN checks (sane, clamp) must survive, or one NaN
        // from the title's images stays in the running mean and lights nothing.
        MTLCompileOptions *co = [MTLCompileOptions new];
        co.mathMode = MTLMathModeSafe;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:AMBIENT_SOURCE] options:co error:&e];
        if (!l) fprintf(stderr, "victory_metal: ambient library failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        static NSString *names[7] = {@"ambient_keep", @"ambient_mean", @"ambient_place", @"ambient_gather", @"ambient_raise", @"ambient_air", @"ambient_hold"};
        for (int i = 0; i < 7; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "victory_metal: ambient[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return pass < 7 ? made[pass] : nil;
}

static id<MTLComputePipelineState> clamp_batch_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        // VICTORY_METAL_MESH_N00=1: a mesh record whose first
        // count is not zero runs as (n, 1, 1). The title writes such records as (n, 0, 0), which the clamp of the other two
        // counts to at most 1 left at no groups at all: the sand next to the camera drew black. (0, y, z) stays empty.
        MTLCompileOptions *co = nil;
        const char *n00 = getenv("VICTORY_METAL_MESH_N00");
        if (n00 && atoi(n00)) {
            co = [MTLCompileOptions new];
            co.preprocessorMacros = @{ @"MESH_N00": @1 };
            fprintf(stderr, "victory_metal: mesh records (n, 0, 0) run as (n, 1, 1) (VICTORY_METAL_MESH_N00)\n");
        }
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLAMP_SOURCE] options:co error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"clamp_batch"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "victory_metal: indirect clamp did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return made;
}

struct clamp_job {
    u64 in_gpu;
    u64 count_gpu;
    uint32_t out_off, kind, stride, records, counted, widest, vertices, _pad;
};
_Static_assert(sizeof(struct clamp_job) == 48, "clamp_job must match MSL ClampJob (48 bytes)");

// Dispatches `n_jobs` clamp_job entries written at `scratch + jobs_off`.
static void dispatch_clamp_batch(id<MTLComputeCommandEncoder> compute, id<MTLBuffer> scratch, u64 jobs_off, u64 n_jobs)
{
    id<MTLComputePipelineState> p = clamp_batch_pipeline();
    if (!p || !scratch || !n_jobs) return;
    [compute setComputePipelineState:p];
    [compute setBuffer:scratch offset:jobs_off atIndex:0];
    [compute setBuffer:scratch offset:0 atIndex:1];
    [compute setBuffer:scratch offset:0 atIndex:2];
    [compute dispatchThreadgroups:MTLSizeMake(n_jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// What the converter's emulated stages read at buffer 5 (object and mesh).
struct __attribute__((packed)) draw_info {
    uint16_t index_type;
    uint8_t topology, threads_per_patch;
    uint16_t primitives_per_mesh_group, object_group_vertices, mesh_group_primitives;
    uint16_t geometry_instances, patches_per_object_group, control_points;
    uint64_t index_buffer;
};
_Static_assert(sizeof(struct draw_info) == 24, "the converter's draw info is 24 bytes");

static float as_float(u64 bits)
{
    uint32_t b = (uint32_t)bits;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

// The stages a fence or barrier waits for or covers in a render pass.
static const MTLRenderStages ALL_RENDER = MTLRenderStageVertex | MTLRenderStageFragment | MTLRenderStageObject | MTLRenderStageMesh;

// Report the first few command buffers that caused GPU errors (not the victims
// of an earlier fault, code 1).
// VICTORY_METAL_ERROR_ENCODERS=1 (a diagnostic, off unless set): command buffers keep each encoder's state for a
// failed one's error, encoders are labelled with a letter (C compute, D the structure inputs' decode passes, B blit,
// R render, A structure builds), the stream word that began them and that command's kind, and a failed command
// buffer's line is followed by its encoders that faulted or were affected, with what the bridge noted for them
// (`notes`: a structure encoder's builds, a decode encoder's passes).
static int error_encoders(void)
{
    static int on = -1;
    if (on < 0) { const char *v = getenv("VICTORY_METAL_ERROR_ENCODERS"); on = v && v[0] && strcmp(v, "0") != 0; }
    return on;
}
static void report_error(id<MTLCommandBuffer> done, u64 serial, NSDictionary<NSString *, NSString *> *notes)
{
    static _Atomic u64 said, said_code1;
    NSError *e = done.error;
    if (e.code == 1) {
        if (atomic_fetch_add(&said_code1, 1) >= 4) return;
    } else if (atomic_fetch_add(&said, 1) >= 10) {
        return;
    }
    say_memory("a GPU error");
    fprintf(stderr, "victory_metal: command buffer %llu failed: code %ld, %s\n", serial, (long)e.code,
            e.localizedDescription.UTF8String ?: "?");
    if (!error_encoders() || e.code == 1) return;
    NSArray<id<MTLCommandBufferEncoderInfo>> *infos = e.userInfo[MTLCommandBufferEncoderInfoErrorKey];
    u64 states[5] = {0};
    for (id<MTLCommandBufferEncoderInfo> info in infos) {
        MTLCommandEncoderErrorState st = info.errorState;
        if ((u64)st < 5) states[st]++;
        if (st != MTLCommandEncoderErrorStateFaulted && st != MTLCommandEncoderErrorStateAffected) continue;
        NSString *note = notes[info.label];
        fprintf(stderr, "victory_metal: command buffer %llu: encoder %s %s%s%s\n", serial, info.label.UTF8String ?: "(no label)",
                st == MTLCommandEncoderErrorStateFaulted ? "FAULTED" : "affected", note ? ": " : "", note ? note.UTF8String : "");
    }
    fprintf(stderr, "victory_metal: command buffer %llu: %lu encoders: %llu unknown, %llu completed, %llu affected, %llu pending, %llu faulted\n",
            serial, (unsigned long)infos.count, states[0], states[1], states[2], states[3], states[4]);
}

// VICTORY_METAL_RT: Metal acceleration structures beside the console's (crates/victory-gpu/src/metal/rt.rs). Unlike
// D3D12 structures, which live at card addresses, a Metal structure is an object, built here from stream commands in
// the order the title's list has them.
//
// A bottom level's geometry, 13 words: vertex buffer, offset, stride, MTLAttributeFormat, index buffer, offset, index
// type (0 none, 1 16-bit, 2 32-bit), triangles, opaque, transform buffer (0: none), offset (48 bytes, row-major), the
// bytes the build reads of the vertex buffer from its offset, and of the index buffer.
//
// A geometry's buffers are title memory, resolved when its list is submitted. Title memory that is no longer mapped by
// then resolves to the layer's 1 MiB scratch buffer (`unmapped`, its handle; 0 where none is told): a build would read
// a whole vertex range out of it, or whatever indices lie in it. Such a geometry, and one whose buffer is shorter than
// what the build reads, is built with no triangle (it keeps its place, and so its index) and counted.
#define RT_GEOMETRY_WORDS 13
static _Atomic u64 rt_emptied;
static MTLPrimitiveAccelerationStructureDescriptor *rt_bottom(const u64 *g, u64 n, u64 usage, u64 unmapped)
{
    NSMutableArray *list = [NSMutableArray arrayWithCapacity:n];
    for (u64 i = 0; i < n; i++, g += RT_GEOMETRY_WORDS) {
        MTLAccelerationStructureTriangleGeometryDescriptor *d = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        u64 triangles = g[7];
        if (triangles) {
            int gone = unmapped && (g[0] == unmapped || (g[6] && g[4] == unmapped));
            __unsafe_unretained id<MTLBuffer> vb = g[0] ? OBJ(g[0]) : nil, ib = (g[6] && g[4]) ? OBJ(g[4]) : nil;
            int vshort = !vb || g[1] + g[11] > vb.length, ishort = g[6] && (!ib || g[5] + g[12] > ib.length);
            // (Usage bit 9: the descriptor is for the device's sizes alone and may name no buffer.)
            if (!(usage & 0x200) && (gone || vshort || ishort)) {
                u64 k = atomic_fetch_add(&rt_emptied, 1);
                if (k < 20 || k % 1000 == 0)
                    fprintf(stderr, "victory_metal: a structure build's geometry is built with no triangle (%llu so far): %s (%llu triangles; "
                            "vertices: %llu bytes from %llu of %lu; indices: %llu bytes from %llu of %lu)\n", k + 1,
                            gone ? "its title memory is no longer mapped" : vshort ? "its vertex buffer is shorter than the build reads"
                            : "its index buffer is shorter than the build reads", triangles, g[11], g[1], (unsigned long)vb.length,
                            g[12], g[5], (unsigned long)ib.length);
                triangles = 0;
            }
        }
        d.vertexBuffer = g[0] ? OBJ(g[0]) : nil;
        d.vertexBufferOffset = g[1];
        d.vertexStride = g[2];
        d.vertexFormat = (MTLAttributeFormat)g[3];
        if (g[6]) {
            d.indexBuffer = g[4] ? OBJ(g[4]) : nil;
            d.indexBufferOffset = g[5];
            d.indexType = g[6] == 2 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
        }
        d.triangleCount = triangles;
        d.opaque = g[8] != 0;
        if (g[9]) {
            d.transformationMatrixBuffer = OBJ(g[9]);
            d.transformationMatrixBufferOffset = g[10];
            d.transformationMatrixLayout = MTLMatrixLayoutRowMajor;
        }
        [list addObject:d];
    }
    MTLPrimitiveAccelerationStructureDescriptor *p = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    p.geometryDescriptors = list;
    p.usage = (MTLAccelerationStructureUsage)(usage & 0xff);
    return p;
}
// A top level of indirect instances: 72-byte records that name their bottom level by resource ID, 3x4 transforms
// row-major as D3D12 has them, the count read from a buffer when the build runs.
static MTLIndirectInstanceAccelerationStructureDescriptor *rt_top(u64 instances, u64 instances_at, u64 count, u64 count_at, u64 most, u64 usage)
{
    MTLIndirectInstanceAccelerationStructureDescriptor *d = [MTLIndirectInstanceAccelerationStructureDescriptor descriptor];
    d.instanceDescriptorBuffer = instances ? OBJ(instances) : nil;
    d.instanceDescriptorBufferOffset = instances_at;
    d.instanceDescriptorStride = sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
    d.maxInstanceCount = most;
    d.instanceCountBuffer = count ? OBJ(count) : nil;
    d.instanceCountBufferOffset = count_at;
    d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
    d.instanceTransformationMatrixLayout = MTLMatrixLayoutRowMajor;
    d.usage = (MTLAccelerationStructureUsage)usage;
    return d;
}
// The builds of one submission take their scratch from one private buffer, each a range of its own (rounded to 256
// bytes); a submission that needs more than RT_SCRATCH_MOST ends its encoder (a fence) and starts at 0 again.
#define RT_SCRATCH_MOST (64ull << 20)

// VICTORY_METAL_RT_VIEW: a map of a top level. One ray a texel straight down (-z) from `top`, over a square
// of `span` to each side of the centre; a hit's colour is its instance's (a hash of the user ID) made brighter with
// its height between `low` and `high`, a miss is dark. `counts` gets the rays that hit and the sum of the hit
// instances' user IDs, for the test that compares them with a ray-triangle loop on the CPU.
struct rt_view_args { float cx, cy, span, top, low, high; uint32_t width, height; };
static const char *const RT_VIEW_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "using namespace raytracing;\n"
    "struct Args { float cx, cy, span, top, low, high; uint width, height; };\n"
    "kernel void rt_view(texture2d<float, access::write> out [[texture(0)]],\n"
    "                    instance_acceleration_structure scene [[buffer(0)]],\n"
    "                    constant Args &a [[buffer(1)]],\n"
    "                    device atomic_uint *counts [[buffer(2)]],\n"
    "                    uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= a.width || at.y >= a.height) return;\n"
    "    float2 uv = (float2(at) + 0.5f) / float2(a.width, a.height) * 2.0f - 1.0f;\n"
    "    ray r;\n"
    "    r.origin = float3(a.cx + uv.x * a.span, a.cy - uv.y * a.span, a.top);\n"
    "    r.direction = float3(0.0f, 0.0f, -1.0f);\n"
    "    r.min_distance = 0.0f;\n"
    "    r.max_distance = INFINITY;\n"
    "    intersection_params params;\n"
    "    params.assume_geometry_type(geometry_type::triangle);\n"
    "    params.force_opacity(forced_opacity::opaque);\n"
    "    params.accept_any_intersection(false);\n"
    "    intersection_query<instancing, triangle_data> q;\n"
    "    q.reset(r, scene, 0xFFu, params);\n"
    "    q.next();\n"
    "    float4 colour = float4(0.02f, 0.02f, 0.04f, 1.0f);\n"
    "    if (q.get_committed_intersection_type() == intersection_type::triangle) {\n"
    "        uint id = q.get_committed_user_instance_id();\n"
    "        float z = a.top - q.get_committed_distance();\n"
    "        float h = saturate((z - a.low) / max(a.high - a.low, 1e-3f));\n"
    "        uint x = id * 2654435761u + 0x9e3779b9u;\n"
    "        x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;\n"
    "        float3 tint = float3(float(x & 255u), float((x >> 8) & 255u), float((x >> 16) & 255u)) / 255.0f;\n"
    "        colour = float4((0.35f + 0.65f * tint) * (0.25f + 0.75f * h), 1.0f);\n"
    "        atomic_fetch_add_explicit(&counts[0], 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(&counts[1], id, memory_order_relaxed);\n"
    "    }\n"
    "    out.write(colour, at);\n"
    "}\n";
// Where a run of the view with no counts buffer counts (its texture, `rt_view_tex`, is drawn by `draw_panels`).
static id<MTLBuffer> rt_view_counts;
static id<MTLComputePipelineState> rt_view_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:RT_VIEW_SOURCE] options:nil error:&e];
        if (!l) fprintf(stderr, "victory_metal: the structure view's library failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        id<MTLFunction> f = [l newFunctionWithName:@"rt_view"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "victory_metal: the structure view's pipeline failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        rt_view_counts = [device newBufferWithLength:16 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    });
    return made;
}
// A view of another size replaces the texture; the old one is kept in `keep` (the submission's, held until it has
// run): work encoded earlier may still name it, and command buffers retain nothing. (The game asks one size; the
// tests ask two, and one's texture was released under another's trace: an Invalid Resource error.)
static id<MTLTexture> rt_view_texture(NSUInteger w, NSUInteger h, NSMutableArray * __strong *keep)
{
    if (rt_view_tex && rt_view_tex.width == w && rt_view_tex.height == h) return rt_view_tex;
    if (rt_view_tex) {
        if (!*keep) *keep = [NSMutableArray new];
        [*keep addObject:rt_view_tex];
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    rt_view_tex = [device newTextureWithDescriptor:d];
    return rt_view_tex;
}

// VICTORY_METAL_RT_DECODE: the console's two input formats no Metal build takes, decoded by a compute pass ahead of the
// build (K_RT_DECODE). The kernels are the HLSL passes DECODE and POSITIONS of a D3D12 builder in Metal shading
// language, thread for thread and store for store. Added here: a read past the source's `limit` words gives
// 0 (the source is title memory, and a block number or a count out of a damaged buffer must not read past its wrap),
// and an index of `most` or more makes its triangle 0 0 0 (the build must not read past the vertices; 0: none is).
//  - rt_indices: index format 53 as 16-bit indices, a pair of triangles a thread, 12 bytes a pair. At `bias` bytes:
//    a 12-byte header (dword 0 bits 16:0 the block records, dword 1 the triangle dwords), the 16-byte block records,
//    a dword a triangle (corners in bits 6:0, 13:7, 20:14, block in 31:21), then the 16-bit indices; a block's base
//    in indices is its record's dword 0 bit 14 << 16 | dword 1 bits 15:0. `arg`: corners 0 and 2 change places.
//  - rt_positions: vertex format 16 as packed float3, a vertex a thread. At `bias` bytes the 32-byte header (offset,
//    a mode dword, scale), then the vertices `arg` bytes apart: two dwords d0, d1; a = d0 >> 8, b = (d1 & 0xFFFF) << 8
//    | (d0 & 0xFF), c = d1 >> 16; p = (a, b, c) * scale + offset; the mode orders them: 0 (p2, p1, p0), 1 (p1, p2,
//    p0), any other (p0, p1, p2). The multiply and the add stay two operations, as the CPU reference has them.
struct rt_decode_args { uint32_t count, arg, bias, limit, most; };
static const char *const RT_DECODE_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#pragma METAL fp contract(off)\n"
    "struct Args { uint count, arg, bias, limit, most; };\n"
    "static inline uint word(const device uint *src, constant Args &a, uint byte) {\n"
    "    uint i = (a.bias + byte) >> 2;\n"
    "    return i < a.limit ? src[i] : 0u;\n"
    "}\n"
    "static inline uint u16at(const device uint *src, constant Args &a, uint o) {\n"
    "    return (word(src, a, o & ~3u) >> ((o & 2u) * 8u)) & 0xFFFFu;\n"
    "}\n"
    "static uint3 corners(const device uint *src, constant Args &a, uint t, uint first, uint words) {\n"
    "    if (t >= a.count || t >= words) return uint3(0u);\n"
    "    uint tri = word(src, a, first + 4u * t);\n"
    "    uint rec = 12u + 16u * (tri >> 21);\n"
    "    uint base = (((word(src, a, rec) >> 14) & 1u) << 16) | (word(src, a, rec + 4u) & 0xFFFFu);\n"
    "    uint at = first + 4u * words;\n"
    "    uint c0 = tri & 0x7Fu, c1 = (tri >> 7) & 0x7Fu, c2 = (tri >> 14) & 0x7Fu;\n"
    "    if (a.arg != 0u) { uint c = c0; c0 = c2; c2 = c; }\n"
    "    uint3 i = uint3(u16at(src, a, at + 2u * (base + c0)), u16at(src, a, at + 2u * (base + c1)), u16at(src, a, at + 2u * (base + c2)));\n"
    "    return (a.most != 0u && any(i >= uint3(a.most))) ? uint3(0u) : i;\n"
    "}\n"
    "kernel void rt_indices(const device uint *src [[buffer(0)]], device uint *out [[buffer(1)]],\n"
    "                       constant Args &a [[buffer(2)]], uint p [[thread_position_in_grid]]) {\n"
    "    if (2u * p >= a.count) return;\n"
    "    uint blocks = word(src, a, 0u) & 0x1FFFFu;\n"
    "    uint words = word(src, a, 4u);\n"
    "    uint first = 12u + 16u * blocks;\n"
    "    uint3 x = corners(src, a, 2u * p, first, words);\n"
    "    uint3 y = corners(src, a, 2u * p + 1u, first, words);\n"
    "    out[3u * p] = x.x | (x.y << 16);\n"
    "    out[3u * p + 1u] = x.z | (y.x << 16);\n"
    "    out[3u * p + 2u] = y.y | (y.z << 16);\n"
    "}\n"
    "kernel void rt_positions(const device uint *src [[buffer(0)]], device uint *out [[buffer(1)]],\n"
    "                         constant Args &a [[buffer(2)]], uint v [[thread_position_in_grid]]) {\n"
    "    if (v >= a.count) return;\n"
    "    float3 offset = float3(as_type<float>(word(src, a, 0u)), as_type<float>(word(src, a, 4u)), as_type<float>(word(src, a, 8u)));\n"
    "    uint mode = word(src, a, 12u);\n"
    "    float3 scale = float3(as_type<float>(word(src, a, 16u)), as_type<float>(word(src, a, 20u)), as_type<float>(word(src, a, 24u)));\n"
    "    uint d0 = word(src, a, 32u + a.arg * v), d1 = word(src, a, 36u + a.arg * v);\n"
    "    float3 q = float3(float(d0 >> 8), float(((d1 & 0xFFFFu) << 8) | (d0 & 0xFFu)), float(d1 >> 16));\n"
    "    float3 m = q * scale;\n"
    "    float3 p = m + offset;\n"
    "    float3 o = mode == 0u ? p.zyx : (mode == 1u ? p.yzx : p);\n"
    "    out[3u * v] = as_type<uint>(o.x);\n"
    "    out[3u * v + 1u] = as_type<uint>(o.y);\n"
    "    out[3u * v + 2u] = as_type<uint>(o.z);\n"
    "}\n";
static id<MTLComputePipelineState> rt_decode_pipeline(u64 pass)
{
    static id<MTLComputePipelineState> made[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:RT_DECODE_SOURCE] options:opts error:&e];
        if (!l) fprintf(stderr, "victory_metal: the structure inputs' decode library failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        static const char *const names[2] = { "rt_indices", "rt_positions" };
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [l newFunctionWithName:[NSString stringWithUTF8String:names[i]]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "victory_metal: the decode pipeline %s failed: %s\n", names[i], e.localizedDescription.UTF8String ?: "?");
        }
    });
    return pass < 2 ? made[pass] : nil;
}

// VICTORY_METAL_RT_POSITIONS_MB: a bottom level's copy of its triangles' positions for the replacements that read the
// hit triangle's vertices (K_RT_POSITIONS; crates/victory-gpu/src/metal/rt.rs, the positions' pool). The kernel is
// the HLSL pass TRIANGLES of a D3D12 builder in Metal shading language: a thread a triangle (the HLSL pass's
// threads step over them), 36 bytes each at `area` + 36 (`first` + t) of the copy: its three vertices' float3 in the
// order of its indices, after the geometry's 3x4 transform. A vertex is decoded as the build reads its format (here
// by MTLAttributeFormat, the number the build is given): UNORM n / (2^b - 1), SNORM max(n / (2^(b-1) - 1), -1), a
// two-component format's z 0. An index past the vertices reads the last vertex. Added here: the copy's header is
// written on the CPU by the caller, and a read past a source's `limit` words gives 0 (as rt_decode).
struct rt_positions_args { uint32_t triangles, first, area, format, stride, vertices, vbias, vlimit, index_size, ibias, ilimit, transform; };
static const char *const RT_POSITIONS_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#pragma METAL fp contract(off)\n"
    "struct Args { uint triangles, first, area, format, stride, vertices, vbias, vlimit, index_size, ibias, ilimit, transform; };\n"
    "static inline uint vword(const device uint *vb, constant Args &a, uint byte) {\n"
    "    uint i = (a.vbias + byte) >> 2;\n"
    "    return i < a.vlimit ? vb[i] : 0u;\n"
    "}\n"
    "static inline uint half_at(const device uint *vb, constant Args &a, uint b) { return (vword(vb, a, b & ~3u) >> ((b & 2u) * 8u)) & 0xFFFFu; }\n"
    "static inline uint byte_at(const device uint *vb, constant Args &a, uint b) { return (vword(vb, a, b & ~3u) >> ((b & 3u) * 8u)) & 0xFFu; }\n"
    "static inline float hf(uint h) { return float(as_type<half>(ushort(h))); }\n"
    "static inline float unorm16(uint h) { return float(h) / 65535.0f; }\n"
    "static inline float snorm16(uint h) { return max(float(int(h << 16) >> 16) / 32767.0f, -1.0f); }\n"
    "static inline float unorm8(uint b) { return float(b) / 255.0f; }\n"
    "static inline float snorm8(uint b) { return max(float(int(b << 24) >> 24) / 127.0f, -1.0f); }\n"
    "static float3 vertex_at(const device uint *vb, constant Args &a, uint v) {\n"
    "    uint b = a.stride * min(v, a.vertices - 1u);\n"
    "    switch (a.format) {\n"
    "    case 30u: return float3(as_type<float>(vword(vb, a, b)), as_type<float>(vword(vb, a, b + 4u)), as_type<float>(vword(vb, a, b + 8u)));\n"
    "    case 27u: return float3(hf(half_at(vb, a, b)), hf(half_at(vb, a, b + 2u)), hf(half_at(vb, a, b + 4u)));\n"
    "    case 25u: return float3(hf(half_at(vb, a, b)), hf(half_at(vb, a, b + 2u)), 0.0f);\n"
    "    case 24u: return float3(snorm16(half_at(vb, a, b)), snorm16(half_at(vb, a, b + 2u)), snorm16(half_at(vb, a, b + 4u)));\n"
    "    case 22u: return float3(snorm16(half_at(vb, a, b)), snorm16(half_at(vb, a, b + 2u)), 0.0f);\n"
    "    case 21u: return float3(unorm16(half_at(vb, a, b)), unorm16(half_at(vb, a, b + 2u)), unorm16(half_at(vb, a, b + 4u)));\n"
    "    case 19u: return float3(unorm16(half_at(vb, a, b)), unorm16(half_at(vb, a, b + 2u)), 0.0f);\n"
    "    case 41u: { uint w = vword(vb, a, b); return float3(float(w & 0x3FFu), float((w >> 10) & 0x3FFu), float((w >> 20) & 0x3FFu)) / 1023.0f; }\n"
    "    case 9u: return float3(unorm8(byte_at(vb, a, b)), unorm8(byte_at(vb, a, b + 1u)), unorm8(byte_at(vb, a, b + 2u)));\n"
    "    case 12u: return float3(snorm8(byte_at(vb, a, b)), snorm8(byte_at(vb, a, b + 1u)), snorm8(byte_at(vb, a, b + 2u)));\n"
    "    case 7u: return float3(unorm8(byte_at(vb, a, b)), unorm8(byte_at(vb, a, b + 1u)), 0.0f);\n"
    "    case 10u: return float3(snorm8(byte_at(vb, a, b)), snorm8(byte_at(vb, a, b + 1u)), 0.0f);\n"
    "    }\n"
    "    return float3(0.0f);\n"
    "}\n"
    "static uint index_of(const device uint *ib, constant Args &a, uint k) {\n"
    "    if (a.index_size == 0u) return k;\n"
    "    uint b = a.ibias + a.index_size * k, i = b >> 2;\n"
    "    uint w = i < a.ilimit ? ib[i] : 0u;\n"
    "    return a.index_size == 2u ? (w >> ((b & 2u) * 8u)) & 0xFFFFu : w;\n"
    "}\n"
    "kernel void rt_positions(const device uint *vb [[buffer(0)]], const device uint *ib [[buffer(1)]], const device float *tf [[buffer(2)]],\n"
    "                         device uint *out [[buffer(3)]], constant Args &a [[buffer(4)]], uint t [[thread_position_in_grid]]) {\n"
    "    if (t >= a.triangles) return;\n"
    "    uint at = (a.area + 36u * (a.first + t)) >> 2;\n"
    "    for (uint c = 0u; c < 3u; c++) {\n"
    "        float3 p = vertex_at(vb, a, index_of(ib, a, 3u * t + c));\n"
    "        if (a.transform != 0u) {\n"
    "            float3 q;\n"
    "            q.x = dot(float3(tf[0], tf[1], tf[2]), p) + tf[3];\n"
    "            q.y = dot(float3(tf[4], tf[5], tf[6]), p) + tf[7];\n"
    "            q.z = dot(float3(tf[8], tf[9], tf[10]), p) + tf[11];\n"
    "            p = q;\n"
    "        }\n"
    "        out[at + 3u * c] = as_type<uint>(p.x);\n"
    "        out[at + 3u * c + 1u] = as_type<uint>(p.y);\n"
    "        out[at + 3u * c + 2u] = as_type<uint>(p.z);\n"
    "    }\n"
    "}\n";
static id<MTLComputePipelineState> rt_positions_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:RT_POSITIONS_SOURCE] options:opts error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"rt_positions"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "victory_metal: the triangles' positions pipeline failed: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return made;
}

// 7: encodes one stream into one command buffer and commits it. `serial`
// gets the number the completion word reaches when the GPU has finished it.
// `bad` names the word where decoding stopped, when it did.
struct submit_args { u64 stream, words, ok, serial, bad; };
static id<MTLCounterSet> gt_set;
// VICTORY_METAL_GPU_TIMES=1: GPU timestamps at the start and end of every
// compute and render encoder, summed per kind and printed every 5 s with the
// five longest encoders (their dispatch or draw count, the first dispatch's
// groups and threads, a pass's size). For finding what the GPU time is spent
// on; off by default (a counter sample buffer is made for every submission).
#define GT_MAX 1024
struct gt_rec { uint32_t kind, calls, w, h, gx, gy, gz, tx, ty, tz; u64 pipe; uint32_t pipes; u64 last_pipe;
                // What was encoded untimed since the encoder ahead: buffer copies, fills, texture copies (uploads, downloads), and the buffers' bytes.
                uint32_t pre_copies, pre_fills, pre_tex; u64 pre_bytes; };
static int gt_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        on = 0;
        if (getenv("VICTORY_METAL_GPU_TIMES") && [device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            for (id<MTLCounterSet> cs in device.counterSets)
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) { gt_set = cs; on = 1; }
        }
        fprintf(stderr, "victory_metal: GPU timestamps per encoder %s\n", on ? "on" : "off (VICTORY_METAL_GPU_TIMES unset or not supported)");
    }
    return on;
}
static os_unfair_lock gt_lock = OS_UNFAIR_LOCK_INIT;
static struct {
    int clock_set; u64 cpu0, gpu0; double ns_per_tick;
    double ms[2]; u64 enc[2], calls[2], submits, last_ns;
    double top_ms[5]; struct gt_rec top[5];
    // Render passes summed per size (the top five hide how many small ones add up).
    struct { uint32_t w, h; u64 passes, draws; double ms; } sz[12];
    // Compute encoders summed by their first pipeline: encoders, dispatches, those with more than one pipeline, ms.
    struct { u64 pipe, enc, calls, mixed; double ms; uint32_t gx, gy, gz, tx, ty, tz; } pp[2048];
} gt;
static void gt_account(id<MTLCounterSampleBuffer> sb, const struct gt_rec *rec, int n)
{
    NSData *data = [sb resolveCounterRange:NSMakeRange(0, 2 * (NSUInteger)n)];
    if (!data || data.length < 16 * (NSUInteger)n) return;
    const uint64_t *t = data.bytes;
    MTLTimestamp cpu = 0, gpu = 0;
    [device sampleTimestamps:&cpu gpuTimestamp:&gpu];
    os_unfair_lock_lock(&gt_lock);
    if (!gt.clock_set) { gt.clock_set = 1; gt.cpu0 = cpu; gt.gpu0 = gpu; }
    else if (cpu > gt.cpu0 + 200000000ull && gpu > gt.gpu0) gt.ns_per_tick = (double)(cpu - gt.cpu0) / (double)(gpu - gt.gpu0);
    if (gt.ns_per_tick > 0) {
        // VICTORY_METAL_GPU_TIMES=4: every encoder of a submission with its start and length on the GPU's clock, in
        // the order encoded, and what was encoded untimed ahead of it, for four submissions of 60 encoders or more
        // (the 300th, 600th, 900th and 1,200th). For seeing whose time an interval is: the encoders run one after
        // another, each starting where the one ahead ended.
        { static int line_on = -1; static unsigned seen;
          if (line_on < 0) { const char *e = getenv("VICTORY_METAL_GPU_TIMES"); line_on = e && atoi(e) == 4; }
          if (line_on && n >= 60) {
              unsigned k = ++seen;
              if (k == 300 || k == 600 || k == 900 || k == 1200) {
                  uint64_t base = ~0ull;
                  double sum = 0, hi = 0;
                  for (int j = 0; j < n; j++) { uint64_t a = t[2 * j], b = t[2 * j + 1]; if (!a || a == ~0ull || b == ~0ull || b < a) continue;
                      sum += (double)(b - a); if (a < base) base = a; if ((double)b > hi) hi = (double)b; }
                  fprintf(stderr, "victory_metal: timeline %u: %d encoders in the submission, their times add up to %.2f ms, first start to last end %.2f ms\n",
                          k, n, sum * gt.ns_per_tick / 1e6, (hi - (double)base) * gt.ns_per_tick / 1e6);
                  for (int j = 0; j < n; j++) {
                      uint64_t a = t[2 * j], b = t[2 * j + 1];
                      if (rec[j].pre_copies || rec[j].pre_fills || rec[j].pre_tex)
                          fprintf(stderr, "victory_metal:     untimed ahead of %d: %u buffer copies, %u fills (%.2f MiB together), %u texture copies\n",
                                  j, rec[j].pre_copies, rec[j].pre_fills, (double)rec[j].pre_bytes / 1048576.0, rec[j].pre_tex);
                      if (!a || a == ~0ull || b == ~0ull) { fprintf(stderr, "victory_metal:   %d: no sample\n", j); continue; }
                      double at = ((double)a - (double)base) * gt.ns_per_tick / 1e3, len = ((double)b - (double)a) * gt.ns_per_tick / 1e3;
                      if (rec[j].kind == 0) fprintf(stderr, "victory_metal:   %d: compute start %.0f us, %.0f us long, %u dispatches, first %ux%ux%u of %ux%ux%u, pipeline %#llx\n",
                                                    j, at, len, rec[j].calls, rec[j].gx, rec[j].gy, rec[j].gz, rec[j].tx, rec[j].ty, rec[j].tz, rec[j].pipe);
                      else fprintf(stderr, "victory_metal:   %d: render %ux%u start %.0f us, %.0f us long, %u draws\n", j, rec[j].w, rec[j].h, at, len, rec[j].calls);
                  }
              }
          } }
        for (int i = 0; i < n; i++) {
            uint64_t a = t[2 * i], b = t[2 * i + 1];
            if (a == ~0ull || b == ~0ull || b < a) continue;
            double ms = (double)(b - a) * gt.ns_per_tick / 1e6;
            int k = rec[i].kind;
            gt.ms[k] += ms; gt.enc[k]++; gt.calls[k] += rec[i].calls;
            if (k == 1) {
                int b = -1;
                for (int j = 0; j < 12; j++) if (gt.sz[j].passes && gt.sz[j].w == rec[i].w && gt.sz[j].h == rec[i].h) { b = j; break; }
                if (b < 0) for (int j = 0; j < 12; j++) if (!gt.sz[j].passes) { b = j; gt.sz[j].w = rec[i].w; gt.sz[j].h = rec[i].h; break; }
                if (b >= 0) { gt.sz[b].passes++; gt.sz[b].draws += rec[i].calls; gt.sz[b].ms += ms; }
            }
            if (k == 0 && rec[i].pipe) {
                int b = -1;
                for (unsigned j = 0, at = (unsigned)((rec[i].pipe >> 4) * 0x9E3779B1u) & 2047; j < 2048; j++, at = (at + 1) & 2047) {
                    if (gt.pp[at].pipe == rec[i].pipe || !gt.pp[at].pipe) { b = (int)at; break; }
                }
                if (b >= 0) {
                    if (!gt.pp[b].pipe) { gt.pp[b].pipe = rec[i].pipe; gt.pp[b].gx = rec[i].gx; gt.pp[b].gy = rec[i].gy; gt.pp[b].gz = rec[i].gz;
                                          gt.pp[b].tx = rec[i].tx; gt.pp[b].ty = rec[i].ty; gt.pp[b].tz = rec[i].tz; }
                    gt.pp[b].enc++; gt.pp[b].calls += rec[i].calls; gt.pp[b].ms += ms; if (rec[i].pipes > 1) gt.pp[b].mixed++;
                }
            }
            int worst = 0;
            for (int j = 1; j < 5; j++) if (gt.top_ms[j] < gt.top_ms[worst]) worst = j;
            if (ms > gt.top_ms[worst]) { gt.top_ms[worst] = ms; gt.top[worst] = rec[i]; }
        }
    }
    gt.submits++;
    u64 now = now_ns();
    if (now - gt.last_ns > 5000000000ull) {
        if (gt.last_ns) {
            fprintf(stderr, "victory_metal: gpu times (5 s, %llu submits): compute %.0f ms in %llu encoders (%llu dispatches), render %.0f ms in %llu passes (%llu draws)\n",
                    gt.submits, gt.ms[0], gt.enc[0], gt.calls[0], gt.ms[1], gt.enc[1], gt.calls[1]);
            for (int j = 0; j < 5; j++) {
                const struct gt_rec *r = &gt.top[j];
                if (gt.top_ms[j] <= 0) continue;
                if (r->kind == 0) fprintf(stderr, "victory_metal:   %6.2f ms compute, %u dispatches, first %ux%ux%u groups of %ux%ux%u, first pipeline %#llx\n", gt.top_ms[j], r->calls, r->gx, r->gy, r->gz, r->tx, r->ty, r->tz, r->pipe);
                else fprintf(stderr, "victory_metal:   %6.2f ms render %ux%u, %u draws\n", gt.top_ms[j], r->w, r->h, r->calls);
            }
        }
        if (gt.last_ns) {
            char line[400]; int n = snprintf(line, sizeof line, "victory_metal: render passes by size (5 s):");
            for (int j = 0; j < 12; j++) if (gt.sz[j].passes && n < (int)sizeof line - 70)
                n += snprintf(line + n, sizeof line - n, " %ux%u %llu passes %llu draws %.0f ms;", gt.sz[j].w, gt.sz[j].h, gt.sz[j].passes, gt.sz[j].draws, gt.sz[j].ms);
            fprintf(stderr, "%s\n", line);
        }
        if (gt.last_ns) {
            // The forty first pipelines whose encoders took most, for telling which programs the compute time is
            // (VICTORY_METAL_GPU_TIMES_ROWS=<n>: that many, and tenths of a millisecond, for a program far down).
            static int gt_rows = 0;
            if (!gt_rows) { const char *v = getenv("VICTORY_METAL_GPU_TIMES_ROWS"); gt_rows = v && atoi(v) > 0 ? atoi(v) : 40; }
            for (int shown = 0; shown < gt_rows; shown++) {
                int best = -1;
                for (int j = 0; j < 2048; j++) if (gt.pp[j].pipe && (best < 0 || gt.pp[j].ms > gt.pp[best].ms)) best = j;
                if (best < 0 || gt.pp[best].ms <= 0) break;
                fprintf(stderr, "victory_metal:   by pipeline %#llx: %.*f ms in %llu encoders (%llu with other pipelines too), %llu dispatches, first %ux%ux%u groups of %ux%ux%u\n",
                        gt.pp[best].pipe, gt_rows == 40 ? 0 : 1, gt.pp[best].ms, gt.pp[best].enc, gt.pp[best].mixed, gt.pp[best].calls,
                        gt.pp[best].gx, gt.pp[best].gy, gt.pp[best].gz, gt.pp[best].tx, gt.pp[best].ty, gt.pp[best].tz);
                gt.pp[best].ms = 0;
            }
        }
        memset(gt.pp, 0, sizeof gt.pp);
        memset(gt.sz, 0, sizeof gt.sz);
        memset(gt.ms, 0, sizeof gt.ms); memset(gt.enc, 0, sizeof gt.enc); memset(gt.calls, 0, sizeof gt.calls);
        memset(gt.top_ms, 0, sizeof gt.top_ms); gt.submits = 0; gt.last_ns = now;
    }
    os_unfair_lock_unlock(&gt_lock);
}

static NTSTATUS submit(void *p)
{
    struct submit_args *a = p;
    @autoreleasepool {
        const u64 *w = (const u64 *)(uintptr_t)a->stream;
        // Encoded and committed under the submit lock, in one piece: fence
        // waits are ordered as encoded (see `present`).
        pthread_mutex_lock(&submit_lock);
        id<MTLCommandBuffer> commands = nil;
        // VICTORY_METAL_ERROR_ENCODERS: the encoders' states kept for an error, and what is noted for a labelled one.
        NSMutableDictionary<NSString *, NSMutableString *> *enc_notes = nil;
        NSMutableString *enc_note = nil;
        int enc_is_decode = 0;
        if (error_encoders()) {
            MTLCommandBufferDescriptor *cd = [MTLCommandBufferDescriptor new];
            cd.retainedReferences = NO;
            cd.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
            commands = [queue commandBufferWithDescriptor:cd];
            enc_notes = [NSMutableDictionary new];
        } else {
            commands = [queue commandBufferWithUnretainedReferences];
        }
#define ENC_LABEL(e, letter) if (enc_notes) { (e).label = [NSString stringWithFormat:@"%c%llu k%llu", letter, at, kind]; }
#define ENC_NOTED(e, letter) if (enc_notes) { ENC_LABEL(e, letter) enc_note = [NSMutableString new]; enc_notes[(e).label] = enc_note; }
        id<MTLCounterSampleBuffer> gt_sb = nil;
        struct gt_rec gt_rec[GT_MAX];
        int gt_n = 0;
        struct gt_rec *gt_cur = NULL;
        uint32_t gt_pre[3] = {0, 0, 0}; u64 gt_pre_bytes = 0;
#define GT_PRE() do { gt_cur->pre_copies = gt_pre[0]; gt_cur->pre_fills = gt_pre[1]; gt_cur->pre_tex = gt_pre[2]; gt_cur->pre_bytes = gt_pre_bytes; \
                      gt_pre[0] = gt_pre[1] = gt_pre[2] = 0; gt_pre_bytes = 0; } while (0)
        if (gt_enabled()) {
            MTLCounterSampleBufferDescriptor *sd = [MTLCounterSampleBufferDescriptor new];
            sd.counterSet = gt_set;
            sd.storageMode = MTLStorageModeShared;
            sd.sampleCount = 2 * GT_MAX;
            gt_sb = [device newCounterSampleBufferWithDescriptor:sd error:nil];
        }
        id<MTLComputeCommandEncoder> compute = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        id<MTLRenderCommandEncoder> render = nil;
        // VICTORY_METAL_RT: the encoder of a run of structure builds, ended with the run (END_ACCEL), and their scratch.
        id<MTLAccelerationStructureCommandEncoder> accel = nil;
        id<MTLBuffer> rt_scratch = nil;
        u64 rt_scratch_used = 0;
        int rt_scratch_slot = -1;
        u64 cur_cpipe = 0, cur_ch0 = 0, cur_ch1 = 0;
        int cur_ctlab = 0, cur_rtlab[4] = {0, 0, 0, 0};
        u64 cur_rpipe = 0, cur_rdstate = ~0ull, cur_rh[4][2] = {{0}};
        u64 cur_raster[7] = {0}, cur_blend[2] = {0}, cur_sref[2] = {0};
        int cur_has_raster = 0, cur_has_blend = 0, cur_has_sref = 0;
        int compute_dirty = 0, render_dirty = 0, rect_expanded_next = 0;
        int compute_conc = 0, want_conc = 0;
        // Serial compute encoders match D3DMetal (`[commands computeCommandEncoder]`)
        // and prevent races when a title dispatches back-to-back compute passes
        // on the same UAV without an intervening UAV barrier.
        // `VICTORY_METAL_SERIAL_COMPUTE` (unset is 1 here):
        // - `1`: `MTLDispatchTypeSerial`, each dispatch after the one before it.
        // - `pipeline` (2): concurrent encoders, and a memory barrier of the bridge's own wherever the
        //   compute pipeline changes, so dispatches of one pipeline overlap and passes stay ordered.
        // - `direct` (3): as `pipeline`, but only a direct dispatch (`K_DISPATCH`) of another pipeline
        //   gets that barrier; indirect dispatches overlap until the title's own barrier.
        // - `0`: concurrent encoders ordered by the title's barriers alone.
        static int serial_compute = -1;
        if (serial_compute < 0) {
            const char *v = getenv("VICTORY_METAL_SERIAL_COMPUTE");
            if (!v || !v[0]) serial_compute = 1;
            else if (strcmp(v, "pipeline") == 0) serial_compute = 2;
            else if (strcmp(v, "direct") == 0) serial_compute = 3;
            else if (strcmp(v, "0") == 0) serial_compute = 0;
            else serial_compute = 1;
            if (serial_compute != 1)
                fprintf(stderr, "victory_metal: compute encoders are concurrent (VICTORY_METAL_SERIAL_COMPUTE=%s): %s\n", v,
                        serial_compute == 2 ? "a barrier at every change of pipeline"
                        : serial_compute == 3 ? "a barrier where a direct dispatch changes the pipeline"
                        : "The title's barriers alone");
        }
        // VICTORY_METAL_DIRECT_INDIRECT_COMPUTE (unset is 0 here): an indirect compute
        // dispatch of one record and no count buffer runs from the title's own arguments, with no clamp dispatch
        // ahead of it and no encoder ended for one. `1`: always. `2`: the encoder is ended first (a fence) where
        // work of this encoder may have written the arguments: after a barrier, or where the pipeline changes.
        // The clamp it leaves out caps a record's groups; a title's record of garbage is the GPU's to run.
        static int direct_ind_c = -1;
        if (direct_ind_c < 0) {
            const char *v = getenv("VICTORY_METAL_DIRECT_INDIRECT_COMPUTE");
            direct_ind_c = (v && v[0]) ? atoi(v) : 0;
            if (direct_ind_c > 0)
                fprintf(stderr, "victory_metal: single uncounted indirect dispatches run from the title's arguments (VICTORY_METAL_DIRECT_INDIRECT_COMPUTE=%d)\n", direct_ind_c);
        }
        int compute_wrote_since_enc = 0, ind_c_saw_barrier = 0;
        static id<MTLDepthStencilState> default_depth = nil;
        if (!default_depth) {
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = MTLCompareFunctionAlways;
            dd.depthWriteEnabled = NO;
            default_depth = [device newDepthStencilStateWithDescriptor:dd];
        }
        u64 pass_w = 0, pass_h = 0;
#define RESET_COMPUTE_CACHE() do { cur_cpipe = 0; cur_ch0 = 0; cur_ch1 = 0; cur_ctlab = 0; } while (0)
#define RESET_RENDER_CACHE() do { cur_rpipe = 0; cur_rdstate = ~0ull; memset(cur_rh, 0, sizeof(cur_rh)); memset(cur_rtlab, 0, sizeof(cur_rtlab)); cur_has_raster = 0; cur_has_blend = 0; cur_has_sref = 0; } while (0)
#define END_COMPUTE if (compute) { [compute updateFence:fence]; [compute endEncoding]; compute = nil; enc_is_decode = 0; compute_dirty = 0; compute_conc = 0; compute_wrote_since_enc = 0; ind_c_saw_barrier = 0; RESET_COMPUTE_CACHE(); }
#define END_BLIT if (blit) { [blit updateFence:fence]; [blit endEncoding]; blit = nil; }
#define END_RENDER if (render) { [render updateFence:fence afterStages:ALL_RENDER]; [render endEncoding]; render = nil; render_dirty = 0; rect_expanded_next = 0; pass_w = 0; pass_h = 0; RESET_RENDER_CACHE(); }
#define COMPUTE if (compute && compute_conc != want_conc) { END_COMPUTE } \
        if (!compute) { END_BLIT END_RENDER compute_conc = want_conc; atomic_fetch_add(&enc_compute, 1); \
            if (gt_sb && gt_n < GT_MAX) { \
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor]; \
                cpd.dispatchType = (serial_compute == 1 && !want_conc) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent; \
                cpd.sampleBufferAttachments[0].sampleBuffer = gt_sb; \
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * gt_n; \
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * gt_n + 1; \
                compute = [commands computeCommandEncoderWithDescriptor:cpd]; \
                gt_cur = &gt_rec[gt_n++]; memset(gt_cur, 0, sizeof *gt_cur); GT_PRE(); \
            } else { \
                gt_cur = NULL; \
                compute = [commands computeCommandEncoderWithDispatchType:(serial_compute == 1 && !want_conc) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent]; \
            } \
            ENC_LABEL(compute, 'C') \
            [compute waitForFence:fence]; }
#define BLIT if (!blit) { END_COMPUTE END_RENDER \
            blit = [commands blitCommandEncoder]; atomic_fetch_add(&enc_blit, 1); \
            ENC_LABEL(blit, 'B') \
            [blit waitForFence:fence]; }
#define END_ACCEL if (accel) { [accel updateFence:fence]; [accel endEncoding]; accel = nil; gt_cur = NULL; }
// (VICTORY_METAL_GPU_TIMES: a structure encoder is timed as a compute encoder is, under the pipeline number GT_ACCEL;
// the bridge's own kernels under GT_DECODE + pass, GT_POSITIONS and GT_VIEW: GT_OWN marks an encoder for one.)
#define GT_ACCEL 0xACCE10ull
#define GT_DECODE 0xDEC0D0ull
#define GT_POSITIONS 0xC0B1E0ull
#define GT_VIEW 0x51E3E0ull
#define GT_OWN(tag) { static int gt_split = -1; \
            if (gt_split < 0) { const char *e = getenv("VICTORY_METAL_GPU_TIMES"); gt_split = e && atoi(e) >= 2; } \
            if (gt_split && compute && gt_cur && gt_cur->last_pipe != (tag)) { END_COMPUTE } }
#define GT_OWNED(tag) if (gt_cur && compute) { if (gt_cur->calls++ == 0) { gt_cur->pipe = (tag); gt_cur->pipes = 1; } \
            else if (gt_cur->last_pipe != (tag)) gt_cur->pipes++; \
            gt_cur->last_pipe = (tag); }
#define ACCEL if (!accel) { END_COMPUTE END_BLIT END_RENDER \
            if (gt_sb && gt_n < GT_MAX) { \
                MTLAccelerationStructurePassDescriptor *apd = [MTLAccelerationStructurePassDescriptor accelerationStructurePassDescriptor]; \
                apd.sampleBufferAttachments[0].sampleBuffer = gt_sb; \
                apd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * gt_n; \
                apd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * gt_n + 1; \
                accel = [commands accelerationStructureCommandEncoderWithDescriptor:apd]; \
                gt_cur = &gt_rec[gt_n++]; memset(gt_cur, 0, sizeof *gt_cur); GT_PRE(); \
                gt_cur->pipe = GT_ACCEL; gt_cur->pipes = 1; gt_cur->last_pipe = GT_ACCEL; \
            } else { \
                gt_cur = NULL; \
                accel = [commands accelerationStructureCommandEncoder]; \
            } \
            ENC_NOTED(accel, 'A') \
            [accel waitForFence:fence]; }
        // A build's scratch: `need` bytes of `rt_scratch` at `rt_at`; the encoder ends first where the buffer is used up.
#define RT_SCRATCH(need) u64 rt_need = ((need) + 255) & ~255ull, rt_at = 0; \
            if (rt_scratch && rt_scratch_used + rt_need > rt_scratch.length) { END_ACCEL rt_scratch_used = 0; } \
            rt_at = rt_scratch_used; rt_scratch_used += rt_need;
        // The builds that follow a build go into its encoder.
#define END_ACCEL_RUN { u64 nk = at + len < a->words ? (w[at + len] & 0xffff) : 0; \
            if (nk != K_BUILD_BOTTOM && nk != K_BUILD_TOP && nk != K_RT_COPY && nk != K_RT_SIZE) { END_ACCEL } }
        // A MetalFX scaler is encoded into a retained command buffer of its own. What was
        // encoded so far is committed ahead of it (its residency committed as at the submit's end), and the rest of
        // the submission goes on in a new command buffer; the queue runs the three in order.
        NSMutableArray *cb_retain = nil;
#define FLUSH_PRE_MFX() do { \
            END_COMPUTE END_BLIT END_RENDER \
            os_unfair_lock_lock(&residency_lock); \
            drain_pending_residency(); \
            if (residency_dirty) { [residency commit]; if (keep_ms() || detach_on()) keep_resident(); residency_dirty = 0; } \
            os_unfair_lock_unlock(&residency_lock); \
            id<MTLCommandBuffer> _pre_cb = commands; \
            [_pre_cb addCompletedHandler:^(id<MTLCommandBuffer> done) { \
                atomic_fetch_sub(&cb_inflight, 1); atomic_store(&cb_last_done_ns, now_ns()); \
                if (done.status == MTLCommandBufferStatusError && error_word) { atomic_fetch_add(error_word, 1); report_error(done, 0, nil); } \
                if (gpu_word && done.status == MTLCommandBufferStatusCompleted \
                    && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) \
                    atomic_fetch_add(gpu_word, (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9)); \
            }]; \
            atomic_fetch_add(&cb_inflight, 1); atomic_store(&cb_last_commit_ns, now_ns()); \
            [_pre_cb commit]; \
            commands = [queue commandBufferWithUnretainedReferences]; \
        } while (0)
        // Indirect commands + TLAB arguments: pre-size pooled scratch and TLAB
        // shared buffers in one pass so dispatches/draws use `setBufferOffset:`
        // instead of per-call `setBytes:`.
        u64 indirect = 0, scratch_bytes = 16, tlab_bytes = 0;
        u64 rect_expands = 0, rect_scratch_bytes = 0;
        u64 rt_scratch_bytes = 0, rt_scratch_one = 0, *rt_scratch_serial_slot = NULL;
        for (u64 i = 0; i < a->words;) {
            u64 h = w[i], k = h & 0xffff, l = (h >> 16) & 0xffff;
            if (l == 0) break;
            if (k == K_DISPATCH && l == 12) {
                tlab_bytes += (w[i + 5] + 15) & ~15ull;
            } else if (k == K_ARGS && l == 6) {
                tlab_bytes += (w[i + 3] + 15) & ~15ull;
            } else if (k == K_INDIRECT && l == 17) {
                indirect++;
                u64 rec_bytes = w[i + 1] >= 4 ? 32 : 20;
                scratch_bytes += ((w[i + 5] * rec_bytes + 15) & ~15ull) + sizeof(struct clamp_job);
                if (w[i + 1] == 2) tlab_bytes += (w[i + 13] + 15) & ~15ull;
            } else if (k == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                rect_expands++;
                u64 out_b = w[i + 5] * 6ull * (w[i + 4] & 0xffffffffu);
                rect_scratch_bytes += (out_b + 15) & ~15ull;
            } else if ((k == K_BUILD_BOTTOM && l >= 6) || (k == K_BUILD_TOP && l == 9)) {
                u64 need = (w[i + 3] + 255) & ~255ull;
                rt_scratch_bytes += need;
                if (need > rt_scratch_one) rt_scratch_one = need;
            }
            i += l;
        }
        if (rt_scratch_bytes) {
            // One private buffer for the submission's builds, reused once the GPU has finished the submission before.
            static u64 rt_serial[8];
            static __strong id<MTLBuffer> rt_buf[8];
            u64 want = rt_scratch_bytes < RT_SCRATCH_MOST ? rt_scratch_bytes : (rt_scratch_one > RT_SCRATCH_MOST ? rt_scratch_one : RT_SCRATCH_MOST);
            u64 rt_done = event.signaledValue;
            for (int i = 0; i < 8 && !rt_scratch; i++)
                if (rt_buf[i] && rt_serial[i] <= rt_done && rt_buf[i].length >= want) { rt_scratch = rt_buf[i]; rt_scratch_slot = i; }
            if (!rt_scratch) {
                rt_scratch = [device newBufferWithLength:(want + 65535) & ~65535ull options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
                for (int i = 0; i < 8 && rt_scratch && rt_scratch_slot < 0; i++)
                    if (!rt_buf[i] || rt_serial[i] <= rt_done) { rt_buf[i] = rt_scratch; rt_scratch_slot = i; }
            }
            // In use until this submission's serial is known and finished (set below).
            if (rt_scratch_slot >= 0) rt_serial[rt_scratch_slot] = ~0ull;
            rt_scratch_serial_slot = rt_scratch_slot >= 0 ? &rt_serial[rt_scratch_slot] : NULL;
        }
        id<MTLBuffer> rect_scratch = rect_scratch_bytes > 0 ? rect_expand_scratch_buf(rect_scratch_bytes, &cb_retain) : nil;
        u64 *rect_offs = rect_expands ? calloc(rect_expands, sizeof(u64)) : NULL;
        u64 rect_scratch_used = 0, rect_seen = 0, rect_prepped = 0;
        static u64 scratch_serial[32];
        static __strong id<MTLBuffer> scratch_buf[32];
        id<MTLBuffer> scratch = nil;
        int scratch_slot = -1;
        u64 *clamped_at = NULL, scratch_used = 16, indirect_seen = 0;
        u64 done_serial = (indirect || tlab_bytes) ? event.signaledValue : 0;
        if (indirect) {
            for (int i = 0; i < 32; i++) {
                if (scratch_buf[i] && scratch_serial[i] <= done_serial && scratch_buf[i].length >= scratch_bytes) {
                    scratch = scratch_buf[i];
                    scratch_slot = i;
                    break;
                }
            }
            if (!scratch) {
                u64 want = (scratch_bytes + 65535) & ~65535ull;
                scratch = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (scratch) {
                    for (int i = 0; i < 32; i++) {
                        if (!scratch_buf[i] || scratch_serial[i] <= done_serial) {
                            scratch_buf[i] = scratch;
                            scratch_slot = i;
                            break;
                        }
                    }
                }
            }
            if (scratch) memset(scratch.contents, 0, 16);
            clamped_at = calloc(indirect, sizeof(u64));
        }
        static u64 tlab_serial[32];
        static __strong id<MTLBuffer> tlab_buf[32];
        id<MTLBuffer> tlab = nil;
        uint8_t *tlab_ptr = NULL;
        u64 tlab_cap = 0, tlab_used = 0;
        int tlab_slot = -1;
        if (tlab_bytes) {
            for (int i = 0; i < 32; i++) {
                if (tlab_buf[i] && tlab_serial[i] <= done_serial && tlab_buf[i].length >= tlab_bytes) {
                    tlab = tlab_buf[i];
                    tlab_slot = i;
                    break;
                }
            }
            if (!tlab) {
                u64 want = (tlab_bytes + 262143) & ~262143ull;
                if (want < 1048576) want = 1048576;
                tlab = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (tlab) {
                    for (int i = 0; i < 32; i++) {
                        if (!tlab_buf[i] || tlab_serial[i] <= done_serial) {
                            tlab_buf[i] = tlab;
                            tlab_slot = i;
                            break;
                        }
                    }
                }
            }
            if (tlab) {
                tlab_ptr = (uint8_t *)tlab.contents;
                tlab_cap = tlab.length;
            }
        }
        u64 at = 0;
        int ok = 1;
        u64 cur_begin[52], prev_begin[52];
        int have_cur = 0, adj = 0, adj_bar = 0;
        while (at < a->words) {
            u64 header = w[at];
            u64 kind = header & 0xffff, len = (header >> 16) & 0xffff;
            if (len == 0 || at + len > a->words) { ok = 0; break; }
            const u64 *o = w + at + 1;
            if (kind != K_PASS && kind != K_END_PASS) {
                if (adj && kind == K_BARRIER) { if (!adj_bar) atomic_fetch_add(&bp_bar, 1); adj_bar = 1; }
                else { adj = 0; adj_bar = 0; }
            }
            if (gt_cur && gt_cur->kind == 1 && render
                && (kind == K_DRAW || kind == K_DRAW_INDEXED || kind == K_DRAW_MESH || kind == K_DRAW_GEOMETRY))
                gt_cur->calls++;
            switch (kind) {
            case K_INDIRECT: {
                if (len != 17) { ok = 0; break; }
                FP_COUNT(o[0] == 2 ? o[8] : fp_rp);
                u64 k = indirect_seen++, records = o[4];
                if (!records) break;
                u64 off = ~0ull;
                if (o[0] == 2) {
                    COMPUTE
                    int direct = direct_ind_c > 0 && o[5] == 0 && records == 1 && o[1];
                    if (direct) {
                        if (direct_ind_c == 2 && compute_wrote_since_enc && (ind_c_saw_barrier || (cur_cpipe && cur_cpipe != o[8]))) {
                            END_COMPUTE
                            COMPUTE
                            atomic_fetch_add(&ind_direct_splits, 1);
                        }
                        off = 0;
                    } else if (clamped_at && clamped_at[k]) {
                        off = clamped_at[k];
                    } else if (scratch && clamped_at) {
                        // Batch all consecutive kind-2 K_INDIRECTs up to the next barrier/non-compute command.
                        u64 n_jobs = 0;
                        for (u64 si = at, sk = k; si < a->words;) {
                            u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                            if (sl == 0) break;
                            if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                // One the direct path takes needs no clamped copy.
                                int sdirect = direct_ind_c > 0 && w[si + 6] == 0 && w[si + 5] == 1;
                                if (!clamped_at[sk] && w[si + 5] && w[si + 2] && !sdirect) n_jobs++;
                                sk++;
                            } else if (skind != K_DISPATCH) {
                                break;
                            }
                            si += sl;
                        }
                        if (n_jobs > 0) {
                            u64 jobs_off = scratch_used;
                            scratch_used += n_jobs * sizeof(struct clamp_job);
                            struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                            u64 ji = 0;
                            for (u64 si = at, sk = k; si < a->words && ji < n_jobs;) {
                                u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                                if (sl == 0) break;
                                if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                    const u64 *co = w + si + 1;
                                    int sdirect = direct_ind_c > 0 && co[5] == 0 && co[4] == 1;
                                    if (!clamped_at[sk] && co[4] && co[1] && !sdirect) {
                                        u64 out_off = scratch_used;
                                        scratch_used += (co[4] * 20 + 15) & ~15ull;
                                        __unsafe_unretained id<MTLBuffer> inb = OBJ(co[1]);
                                        __unsafe_unretained id<MTLBuffer> cntb = co[5] ? OBJ(co[5]) : nil;
                                        jobs[ji++] = (struct clamp_job){
                                            .in_gpu = inb.gpuAddress + co[2],
                                            .count_gpu = cntb ? (cntb.gpuAddress + co[6]) : 0,
                                            .out_off = (uint32_t)out_off,
                                            .kind = 2,
                                            .stride = (uint32_t)co[3],
                                            .records = (uint32_t)co[4],
                                            .counted = co[5] != 0,
                                            .widest = (uint32_t)co[7],
                                            .vertices = 0,
                                            ._pad = 0,
                                        };
                                        clamped_at[sk] = out_off;
                                    }
                                    sk++;
                                } else if (skind != K_DISPATCH) {
                                    break;
                                }
                                si += sl;
                            }
                            if (compute_dirty) {
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                compute_dirty = 0;
                            }
                            dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                            atomic_fetch_add(&ind_clamp_batches, 1);
                            // End and restart the compute encoder so the indirect command
                            // processor waits on the MTLFence before reading clamped args
                            // from `scratch` (`MTLBarrierScopeBuffers` only orders shader
                            // buffer reads, not indirect dispatch fetches).
                            END_COMPUTE
                            COMPUTE
                        }
                        off = clamped_at[k] ? clamped_at[k] : ~0ull;
                    }
                    if (off == ~0ull) break;
                    atomic_fetch_add(direct ? &ind_direct : &ind_clamped, 1);
                    // An indirect dispatch is counted for the GPU times as a dispatch is (its groups are the GPU's to know:
                    // shown as 0x0x0), and with VICTORY_METAL_GPU_TIMES at 2 or more its program has an encoder of its own.
                    // Uncounted, its time went to whichever dispatch came next in its encoder: an indirect dispatch of 3
                    // to 4.6 ms a frame was read as CS_SortRayTiles', which takes 12 us.
                    { static int gt_split = -1;
                      if (gt_split < 0) { const char *e = getenv("VICTORY_METAL_GPU_TIMES"); gt_split = e && atoi(e) >= 2; }
                      if (gt_split && compute && gt_cur && gt_cur->calls > 0 && gt_cur->last_pipe != o[8]) { END_COMPUTE COMPUTE } }
                    if (gt_cur) {
                        if (gt_cur->calls == 0) {
                            gt_cur->pipe = o[8]; gt_cur->pipes = 1; gt_cur->last_pipe = o[8];
                            gt_cur->tx = (uint32_t)o[13]; gt_cur->ty = (uint32_t)o[14]; gt_cur->tz = (uint32_t)o[15];
                        } else if (gt_cur->last_pipe != o[8]) { gt_cur->pipes++; gt_cur->last_pipe = o[8]; }
                        gt_cur->calls += (uint32_t)records;
                    }
                    if (compute_dirty && serial_compute == 2 && cur_cpipe && cur_cpipe != o[8]) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        atomic_fetch_add(&bar_auto, 1);
                        compute_dirty = 0;
                    }
                    if (cur_cpipe != o[8]) { [compute setComputePipelineState:OBJ(o[8])]; cur_cpipe = o[8]; }
                    if (o[9] && cur_ch0 != o[9]) { [compute setBuffer:OBJ(o[9]) offset:0 atIndex:0]; cur_ch0 = o[9]; }
                    if (o[10] && cur_ch1 != o[10]) { [compute setBuffer:OBJ(o[10]) offset:0 atIndex:1]; cur_ch1 = o[10]; }
                    if (tlab_ptr && o[12] && tlab_used + o[12] <= tlab_cap) {
                        u64 toff = tlab_used;
                        memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[11], o[12]);
                        tlab_used += (o[12] + 15) & ~15ull;
                        if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                        else [compute setBufferOffset:toff atIndex:2];
                    } else {
                        [compute setBytes:(const void *)(uintptr_t)o[11] length:o[12] atIndex:2];
                        cur_ctlab = 0;
                    }
                    if (direct)
                        [compute dispatchThreadgroupsWithIndirectBuffer:OBJ(o[1]) indirectBufferOffset:o[2]
                                                 threadsPerThreadgroup:MTLSizeMake(o[13], o[14], o[15])];
                    else for (u64 r = 0; r < records; r++)
                        [compute dispatchThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:off + 20 * r
                                                 threadsPerThreadgroup:MTLSizeMake(o[13], o[14], o[15])];
                    compute_dirty = 1;
                    compute_wrote_since_enc = 1;
                    break;
                }
                if (!render) { ok = 0; break; }
                off = clamped_at ? clamped_at[k] : 0;
                if (!off || off == ~0ull) break;
                render_dirty = 1;
                if (o[0] == 4 || o[0] == 5) {
                    uint32_t vertices = (uint32_t)o[8], prims = (uint32_t)o[9];
                    if (!vertices || !prims) break;
                    struct draw_info info = {
                        .index_type = (uint16_t)(o[0] == 5 ? o[11] : 0), .topology = 3,
                        .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                        .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[10] ? o[10] : 1),
                        .index_buffer = o[0] == 5 ? o[12] : 0,
                    };
                    [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                    [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                    for (u64 r = 0; r < records; r++) {
                        u64 rec = off + 32 * r;
                        [render setObjectBuffer:scratch offset:rec atIndex:4];
                        [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:rec + 20
                                           threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
                                             threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                    }
                    break;
                }
                for (u64 r = 0; r < records; r++) {
                    u64 rec = off + 20 * r;
                    if (o[0] == 0 || (o[0] == 1 && rect_expanded_next))
                        [render drawPrimitives:(MTLPrimitiveType)o[8] indirectBuffer:scratch indirectBufferOffset:rec];
                    else if (o[0] == 1)
                        [render drawIndexedPrimitives:(MTLPrimitiveType)o[8] indexType:o[9] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                                          indexBuffer:OBJ(o[10]) indexBufferOffset:o[11] indirectBuffer:scratch indirectBufferOffset:rec];
                    else
                        [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:rec
                                           threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                                             threadsPerMeshThreadgroup:MTLSizeMake(o[8], o[9], o[10])];
                }
                rect_expanded_next = 0;
                break;
            }
            case K_DISPATCH:
                if (len != 12) { ok = 0; break; }
                atomic_fetch_add(&disp_n, 1);
                FP_COUNT(o[0]);
                want_conc = serial_compute == 1 && conc_n && conc_pipe(o[0]);
                // VICTORY_METAL_CONCURRENT_RUN=<n>: a run of n or more dispatches (with barriers between, which are kept) that
                // would start a compute encoder goes to a concurrent one; shorter runs stay serial.
                static int run_min = -1;
                if (run_min < 0) { const char *e = getenv("VICTORY_METAL_CONCURRENT_RUN"); run_min = e ? atoi(e) : 0; }
                if (run_min > 0 && serial_compute == 1 && !want_conc) {
                    if (compute) want_conc = compute_conc;
                    else {
                        int nd = 0;
                        for (u64 j = at; j < a->words && nd < run_min; ) {
                            u64 hk = w[j] & 0xffff, hl = (w[j] >> 16) & 0xffff;
                            if (!hl) break;
                            if (hk == K_DISPATCH) nd++; else if (hk != K_BARRIER) break;
                            j += hl;
                        }
                        want_conc = nd >= run_min;
                    }
                }
                // VICTORY_METAL_GPU_TIMES=2: an encoder ends where the pipeline changes, so that each timed encoder is
                // one program's (the Apple GPU has no timestamps at dispatch boundaries). More encoders, each with
                // its fence: the frame is slower with it and the sums are an upper bound, but they name the program.
                { static int gt_split = -1;
                  if (gt_split < 0) { const char *e = getenv("VICTORY_METAL_GPU_TIMES"); gt_split = e && atoi(e) >= 2; }
                  if (gt_split && compute && gt_cur && gt_cur->calls > 0 && gt_cur->last_pipe != o[0]) { END_COMPUTE } }
                COMPUTE
                want_conc = 0;
                if (compute_dirty && serial_compute >= 2 && cur_cpipe && cur_cpipe != o[0]) {
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    atomic_fetch_add(&bar_auto, 1);
                    compute_dirty = 0;
                }
                if (gt_cur && gt_cur->kind == 0 && compute) {
                    if (gt_cur->calls++ == 0) {
                        gt_cur->gx = (uint32_t)o[5]; gt_cur->gy = (uint32_t)o[6]; gt_cur->gz = (uint32_t)o[7]; gt_cur->pipe = o[0];
                        gt_cur->tx = (uint32_t)o[8]; gt_cur->ty = (uint32_t)o[9]; gt_cur->tz = (uint32_t)o[10];
                        gt_cur->pipes = 1; gt_cur->last_pipe = o[0];
                    } else if (gt_cur->last_pipe != o[0]) { gt_cur->pipes++; gt_cur->last_pipe = o[0]; }
                }
                if (cur_cpipe != o[0]) { [compute setComputePipelineState:OBJ(o[0])]; cur_cpipe = o[0]; }
                if (o[1] && cur_ch0 != o[1]) { [compute setBuffer:OBJ(o[1]) offset:0 atIndex:0]; cur_ch0 = o[1]; }
                if (o[2] && cur_ch1 != o[2]) { [compute setBuffer:OBJ(o[2]) offset:0 atIndex:1]; cur_ch1 = o[2]; }
                if (tlab_ptr && o[4] && tlab_used + o[4] <= tlab_cap) {
                    u64 toff = tlab_used;
                    memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[3], o[4]);
                    tlab_used += (o[4] + 15) & ~15ull;
                    if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                    else [compute setBufferOffset:toff atIndex:2];
                } else {
                    [compute setBytes:(const void *)(uintptr_t)o[3] length:o[4] atIndex:2];
                    cur_ctlab = 0;
                }
                [compute dispatchThreadgroups:MTLSizeMake(o[5], o[6], o[7])
                        threadsPerThreadgroup:MTLSizeMake(o[8], o[9], o[10])];
                compute_dirty = 1;
                compute_wrote_since_enc = 1;
                break;
            case K_BARRIER:
                // Inside a compute encoder or a render pass, a memory barrier;
                // skip redundant barriers with no intervening work (new encoders
                // already synchronized via `waitForFence:`).
                if (compute && compute_dirty) {
                    // A serial encoder already runs each dispatch after the one before it, memory effects included,
                    // so VICTORY_METAL_SERIAL_NO_BARRIER=1 leaves the extra memory barrier out there (a concurrent
                    // encoder, for VICTORY_METAL_CONCURRENT_PIPES, keeps it).
                    static int no_bar = -1;
                    if (no_bar < 0) { const char *e = getenv("VICTORY_METAL_SERIAL_NO_BARRIER"); no_bar = e && strcmp(e, "0") != 0; }
                    if (no_bar && serial_compute == 1 && !compute_conc) atomic_fetch_add(&bar_skipped, 1);
                    else {
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        atomic_fetch_add(&bar_sent, 1);
                    }
                    compute_dirty = 0;
                }
                if (compute) ind_c_saw_barrier = 1;
                if (render && render_dirty) {
                    [render memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures
                                       afterStages:ALL_RENDER
                                      beforeStages:ALL_RENDER];
                    render_dirty = 0;
                }
                END_BLIT
                break;
            case K_SPATIAL_UPSCALE: {
                if (len != 7) { ok = 0; break; }
                id<MTLTexture> src_tex = OBJ(o[0]);
                id<MTLTexture> dst_tex = OBJ(o[1]);
                if (!src_tex || !dst_tex) { ok = 0; break; }
                int dst_rgb9e5 = (dst_tex.pixelFormat == MTLPixelFormatR32Uint);
                id<MTLTexture> src_view = (src_tex.pixelFormat == MTLPixelFormatR32Uint)
                    ? [src_tex newTextureViewWithPixelFormat:MTLPixelFormatRGB9E5Float]
                    : src_tex;
                if (!src_view) { ok = 0; break; }
                if (src_view != src_tex) {
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:src_view];
                }
                id<MTLComputePipelineState> pipeline = spatial_upscale_pipeline(dst_rgb9e5);
                if (!pipeline) { ok = 0; break; }
                uint32_t sizes[] = { (uint32_t)o[2], (uint32_t)o[3], (uint32_t)o[4], (uint32_t)o[5] };
                COMPUTE
                if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [compute setComputePipelineState:pipeline];
                RESET_COMPUTE_CACHE();
                [compute setTexture:src_view atIndex:0];
                [compute setTexture:dst_tex atIndex:1];
                [compute setBytes:sizes length:sizeof(sizes) atIndex:0];
                [compute dispatchThreadgroups:MTLSizeMake((sizes[2]+7)/8, (sizes[3]+7)/8, 1)
                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                compute_dirty = 0;
                break;
            }
            case K_TEMPORAL_UPSCALE: {
                if (len != 16) { ok = 0; break; }
                id<MTLTexture> color_tex = o[0] ? OBJ(o[0]) : nil;
                id<MTLTexture> depth_tex = o[1] ? OBJ(o[1]) : nil;
                id<MTLTexture> motion_tex = o[2] ? OBJ(o[2]) : nil;
                id<MTLTexture> exp_tex = o[3] ? OBJ(o[3]) : nil;
                id<MTLTexture> reactive_tex = o[4] ? OBJ(o[4]) : nil;
                id<MTLTexture> dst_tex = o[5] ? OBJ(o[5]) : nil;
                if (!color_tex || !dst_tex) { ok = 0; break; }
                uint32_t in_w = (uint32_t)(o[6] & 0xffffffffull);
                uint32_t in_h = (uint32_t)(o[6] >> 32);
                uint32_t out_w = (uint32_t)(o[7] & 0xffffffffull);
                uint32_t out_h = (uint32_t)(o[7] >> 32);
                float jx = as_float(o[9] & 0xffffffffull);
                float jy = as_float(o[9] >> 32);
                float mvx = as_float(o[10] & 0xffffffffull);
                float mvy = as_float(o[10] >> 32);
                float pre_exp = as_float(o[11] & 0xffffffffull);
                float sharpness = as_float(o[11] >> 32);
                u64 uflags = o[12];
                float cam_near = as_float(o[13] & 0xffffffffull);
                float cam_far = as_float(o[13] >> 32);
                float cam_fov = as_float(o[14] & 0xffffffffull);
                float cam_dt = as_float(o[14] >> 32);
                int umode = (int)((uflags >> 18) & 3ull); // 0=temporal, 1=spatial, 2=bilinear
                int reset = (uflags & (1ull << 16)) != 0;
                int enable_sharpen = (uflags & (1ull << 17)) != 0;
                static int env_init = 0;
                static float env_j_sign_x = 1.0f, env_j_sign_y = 1.0f;
                static float env_mv_sign_x = 1.0f, env_mv_sign_y = 1.0f;
                static float env_sharp = -1.0f;
                static int env_auto_exp = 0;
                if (!env_init) {
                    env_init = 1;
                    const char *s = getenv("VICTORY_METALFX_SHARPNESS");
                    if (s && s[0]) env_sharp = strtof(s, NULL);
                    const char *ae = getenv("VICTORY_METALFX_AUTO_EXPOSURE");
                    if (ae && strcmp(ae, "1") == 0) env_auto_exp = 1;
                    const char *js = getenv("VICTORY_METALFX_JITTER_SIGN");
                    if (js && js[0]) {
                        if (strcmp(js, "-1") == 0 || strcmp(js, "--") == 0) { env_j_sign_x = -1.0f; env_j_sign_y = -1.0f; }
                        else if (strcmp(js, "+-") == 0) { env_j_sign_x = 1.0f; env_j_sign_y = -1.0f; }
                        else if (strcmp(js, "-+") == 0) { env_j_sign_x = -1.0f; env_j_sign_y = 1.0f; }
                    }
                    const char *ms = getenv("VICTORY_METALFX_MV_SIGN");
                    if (ms && ms[0]) {
                        if (strcmp(ms, "-1") == 0 || strcmp(ms, "--") == 0) { env_mv_sign_x = -1.0f; env_mv_sign_y = -1.0f; }
                        else if (strcmp(ms, "+-") == 0) { env_mv_sign_x = 1.0f; env_mv_sign_y = -1.0f; }
                        else if (strcmp(ms, "-+") == 0) { env_mv_sign_x = -1.0f; env_mv_sign_y = 1.0f; }
                    }
                }
                float use_sharp = (env_sharp >= 0.0f) ? env_sharp : (enable_sharpen ? sharpness : 0.0f);
                if (!isfinite(use_sharp) || use_sharp < 0.0f) use_sharp = 0.0f;
                if (use_sharp > 1.0f) use_sharp = 1.0f;
                int dst_rgb9e5 = (dst_tex.pixelFormat == MTLPixelFormatR32Uint);
                id<MTLTexture> color_view = (color_tex.pixelFormat == MTLPixelFormatR32Uint)
                    ? [color_tex newTextureViewWithPixelFormat:MTLPixelFormatRGB9E5Float]
                    : color_tex;
                if (!color_view) { ok = 0; break; }
                if (color_view != color_tex) {
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:color_view];
                }
                int did_mfx = 0;
                // Prefer MetalFX Temporal when depth & motion vectors are supplied.
                if (umode == 0 && depth_tex && motion_tex && [MTLFXTemporalScalerDescriptor supportsDevice:device]
                    && mfx_temporal_allowed()) {
                    // Use explicit title exposure when supplied without AUTO_EXPOSURE;
                    // otherwise default to a 1x1 unit R16Float exposure (autoExposureEnabled=NO)
                    // because MetalFX auto-exposure blacks out frames containing any +Inf texel.
                    int title_wants_auto = ((uflags & 0x20ull) != 0) || !exp_tex;
                    id<MTLTexture> unit_exp = (!env_auto_exp && title_wants_auto) ? ensure_mfx_unit_exp() : nil;
                    int auto_exp = title_wants_auto && (env_auto_exp || !unit_exp);
                    int disp_mv = (uflags & 0x2ull) != 0;
                    int jit_mv = (uflags & 0x4ull) != 0;
                    int dyn_res = ((uflags & 0x40ull) != 0) || in_w != color_view.width || in_h != color_view.height;
                    int use_reactive = reactive_tex != nil && reactive_tex.width >= in_w && reactive_tex.height >= in_h;
                    struct mfx_temporal_key want;
                    memset(&want, 0, sizeof(want));
                    want.color_fmt = color_view.pixelFormat;
                    want.depth_fmt = depth_tex.pixelFormat;
                    want.motion_fmt = motion_tex.pixelFormat;
                    want.reactive_fmt = use_reactive ? reactive_tex.pixelFormat : MTLPixelFormatInvalid;
                    want.in_w = color_view.width;
                    want.in_h = color_view.height;
                    want.out_w = out_w;
                    want.out_h = out_h;
                    want.cfg_flags = (uint64_t)((auto_exp ? 1u : 0u) | (disp_mv ? 2u : 0u) | (jit_mv ? 4u : 0u) | (dyn_res ? 8u : 0u) | (use_reactive ? 16u : 0u));
                    int just_created = 0;
                    if (!mfx_temporal || memcmp(&mfx_temporal_k, &want, sizeof(want)) != 0) {
                        if (mfx_temporal) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:mfx_temporal];
                            mfx_temporal = nil;
                        }
                        MTLFXTemporalScalerDescriptor *md = [MTLFXTemporalScalerDescriptor new];
                        md.colorTextureFormat = want.color_fmt;
                        md.depthTextureFormat = want.depth_fmt;
                        md.motionTextureFormat = want.motion_fmt;
                        md.outputTextureFormat = MTLPixelFormatRGBA16Float;
                        md.inputWidth = want.in_w;
                        md.inputHeight = want.in_h;
                        md.outputWidth = want.out_w;
                        md.outputHeight = want.out_h;
                        md.autoExposureEnabled = auto_exp ? YES : NO;
                        md.requiresSynchronousInitialization = YES;
                        if (dyn_res) {
                            md.inputContentPropertiesEnabled = YES;
                            float min_s = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:device];
                            float max_s = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:device];
                            md.inputContentMinScale = min_s > 1.0f ? min_s : 1.0f;
                            md.inputContentMaxScale = max_s < 3.0f ? max_s : 3.0f;
                        }
                        if (use_reactive) {
                            md.reactiveMaskTextureEnabled = YES;
                            md.reactiveMaskTextureFormat = want.reactive_fmt;
                        }
                        if (disp_mv && [md respondsToSelector:@selector(setOutputResolutionMotionVectorsEnabled:)]) {
                            ((void (*)(id, SEL, BOOL))objc_msgSend)(md, @selector(setOutputResolutionMotionVectorsEnabled:), YES);
                        }
                        if (jit_mv && [md respondsToSelector:@selector(setJitteredMotionVectorsEnabled:)]) {
                            ((void (*)(id, SEL, BOOL))objc_msgSend)(md, @selector(setJitteredMotionVectorsEnabled:), YES);
                        }
                        mfx_temporal = [md newTemporalScalerWithDevice:device];
                        if (mfx_temporal) {
                            mfx_temporal_k = want;
                            just_created = 1;
                            fprintf(stderr, "victory_metal: MetalFX temporal scaler created %lux%lu -> %lux%lu (cfmt=%lu dfmt=%lu mfmt=%lu rfmt=%lu auto_exp=%d dyn=%d)\n",
                                    (unsigned long)want.in_w, (unsigned long)want.in_h, (unsigned long)want.out_w, (unsigned long)want.out_h,
                                    (unsigned long)want.color_fmt, (unsigned long)want.depth_fmt, (unsigned long)want.motion_fmt,
                                    (unsigned long)want.reactive_fmt, auto_exp, dyn_res);
                        } else {
                            fprintf(stderr, "victory_metal: MetalFX temporal scaler unsupported for cfmt=%lu dfmt=%lu mfmt=%lu %lux%lu->%lux%lu; falling back\n",
                                    (unsigned long)want.color_fmt, (unsigned long)want.depth_fmt, (unsigned long)want.motion_fmt,
                                    (unsigned long)want.in_w, (unsigned long)want.in_h, (unsigned long)want.out_w, (unsigned long)want.out_h);
                        }
                    }
                    if (mfx_temporal) {
                        MTLTextureUsage req_reactive = 0;
                        if (use_reactive) {
                            if ([mfx_temporal respondsToSelector:@selector(reactiveMaskTextureUsage)]) {
                                req_reactive = ((MTLTextureUsage (*)(id, SEL))objc_msgSend)(mfx_temporal, @selector(reactiveMaskTextureUsage));
                            } else if ([mfx_temporal respondsToSelector:@selector(reactiveTextureUsage)]) {
                                req_reactive = ((MTLTextureUsage (*)(id, SEL))objc_msgSend)(mfx_temporal, @selector(reactiveTextureUsage));
                            }
                        }
                        int usage_ok = ((color_view.usage & mfx_temporal.colorTextureUsage) == mfx_temporal.colorTextureUsage)
                            && ((depth_tex.usage & mfx_temporal.depthTextureUsage) == mfx_temporal.depthTextureUsage)
                            && ((motion_tex.usage & mfx_temporal.motionTextureUsage) == mfx_temporal.motionTextureUsage)
                            && (!use_reactive || (reactive_tex.usage & req_reactive) == req_reactive);
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> out_tex = usage_ok ? ensure_mfx_out(out_w, out_h, mfx_temporal.outputTextureUsage, cb_retain) : nil;
                        if (out_tex) {
                            id<MTLTexture> exp_r16 = nil;
                            if (!auto_exp) {
                                if (!title_wants_auto && exp_tex) {
                                    if (exp_tex.pixelFormat == MTLPixelFormatR16Float) {
                                        exp_r16 = exp_tex;
                                    } else {
                                        exp_r16 = ensure_mfx_exp();
                                        id<MTLComputePipelineState> ep = mfx_finish_pipeline(2);
                                        if (exp_r16 && ep) {
                                            COMPUTE
                                            if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                            [compute setComputePipelineState:ep];
                                            RESET_COMPUTE_CACHE();
                                            [compute setTexture:exp_tex atIndex:0];
                                            [compute setTexture:exp_r16 atIndex:1];
                                            [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                                            compute_dirty = 1;
                                        }
                                    }
                                } else {
                                    exp_r16 = unit_exp;
                                }
                            }
                            FLUSH_PRE_MFX();
                            mfx_temporal.colorTexture = color_view;
                            mfx_temporal.depthTexture = depth_tex;
                            mfx_temporal.motionTexture = motion_tex;
                            mfx_temporal.outputTexture = out_tex;
                            mfx_temporal.exposureTexture = auto_exp ? nil : exp_r16;
                            mfx_temporal.reactiveMaskTexture = use_reactive ? reactive_tex : nil;
                            mfx_temporal.inputContentWidth = in_w;
                            mfx_temporal.inputContentHeight = in_h;
                            mfx_temporal.jitterOffsetX = (isfinite(jx) ? jx : 0.0f) * env_j_sign_x;
                            mfx_temporal.jitterOffsetY = (isfinite(jy) ? jy : 0.0f) * env_j_sign_y;
                            mfx_temporal.motionVectorScaleX = (isfinite(mvx) ? mvx : 1.0f) * env_mv_sign_x;
                            mfx_temporal.motionVectorScaleY = (isfinite(mvy) ? mvy : 1.0f) * env_mv_sign_y;
                            mfx_temporal.depthReversed = (uflags & 0x8ull) != 0 ? YES : NO;
                            mfx_temporal.preExposure = (isfinite(pre_exp) && pre_exp > 0.0f) ? pre_exp : 1.0f;
                            mfx_temporal.reset = (reset || just_created) ? YES : NO;
                            mfx_temporal.fence = fence;
                            // Encode MetalFX into its own retained command buffer so MetalFX's
                            // internal resources, ANE handoff, and completion handler are isolated
                            // from the title's unretained multi-pass command buffers.
                            id<MTLCommandBuffer> mfx_cb = [queue commandBuffer];
                            [mfx_temporal encodeToCommandBuffer:mfx_cb];
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                atomic_fetch_sub(&cb_inflight, 1);
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    static _Atomic u64 mfx_err_said;
                                    if (atomic_fetch_add(&mfx_err_said, 1) < 8) {
                                        say_memory("a MetalFX temporal GPU error");
                                        fprintf(stderr, "victory_metal: MetalFX temporal command buffer failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    }
                                } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                           && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                    u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                    atomic_fetch_add(gpu_word, cb_ns);
                                }
                            }];
                            atomic_fetch_add(&cb_inflight, 1);
                            [mfx_cb commit];
                            // Copy / sharpen / RGB9E5-pack MetalFX output into the title's destination texture.
                            id<MTLComputePipelineState> fp = mfx_finish_pipeline(dst_rgb9e5 ? 1 : 0);
                            if (fp) {
                                struct mfx_finish_args fa = { out_w, out_h, use_sharp, 0.0f };
                                COMPUTE
                                [compute setComputePipelineState:fp];
                                RESET_COMPUTE_CACHE();
                                [compute setTexture:out_tex atIndex:0];
                                [compute setTexture:dst_tex atIndex:1];
                                [compute setBytes:&fa length:sizeof(fa) atIndex:0];
                                [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                                compute_dirty = 0;
                                did_mfx = 1;
                            }
                        }
                    }
                }
                mfx_fg_init();
                // Snapshot active-rect depth (as R32Float) and sanitized motion vectors
                // in a single compute pass for live MetalFX Frame Interpolation
                // (`VICTORY_METALFX_FG=1`) before later passes can reuse or clear those
                // transient textures. Crop to active `in_w x in_h` so dynamic resolution
                // stays aligned with `colorTexture`, zeroing non-finite / out-of-bounds
                // sentinel MVs (e.g. -10000.0). Keep the largest viewport snapshot per frame.
                if (mfx_fg_enabled && mfx_fg_ok && depth_tex && motion_tex
                    && depth_tex.width == motion_tex.width && depth_tex.height == motion_tex.height
                    && (depth_tex.usage & MTLTextureUsageShaderRead) != 0
                    && (motion_tex.usage & MTLTextureUsageShaderRead) != 0) {
                    NSUInteger sw = (in_w > 0 && (NSUInteger)in_w <= depth_tex.width) ? (NSUInteger)in_w : depth_tex.width;
                    NSUInteger sh = (in_h > 0 && (NSUInteger)in_h <= depth_tex.height) ? (NSUInteger)in_h : depth_tex.height;
                    int depth_is_r32f = (depth_tex.pixelFormat == MTLPixelFormatR32Float);
                    int depth_ok = depth_is_r32f || mfx_is_depth_format(depth_tex.pixelFormat);
                    int snap_active = atomic_load_explicit(&fg_snap_valid, memory_order_acquire);
                    if (depth_ok && sw >= 64 && sh >= 64
                        && (!snap_active || (u64)sw * (u64)sh >= (u64)fg_snap_w * (u64)fg_snap_h)) {
                        id<MTLComputePipelineState> spso = mfx_fg_snap_pipeline(depth_is_r32f);
                        if (spso) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            id<MTLTexture> snap_d = mfx_ensure_private_tex(
                                &fg_depth_r32f, &fg_depth_w, &fg_depth_h, &fg_depth_fmt, &fg_depth_usage,
                                sw, sh, MTLPixelFormatR32Float,
                                MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cb_retain);
                            id<MTLTexture> snap_m = mfx_ensure_private_tex(
                                &fg_motion_snap, &fg_mv_w, &fg_mv_h, &fg_mv_fmt, &fg_mv_usage,
                                sw, sh, motion_tex.pixelFormat,
                                MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cb_retain);
                            if (snap_d && snap_m) {
                                float smv_sx = (isfinite(mvx) ? mvx : 1.0f) * env_mv_sign_x;
                                float smv_sy = (isfinite(mvy) ? mvy : 1.0f) * env_mv_sign_y;
                                struct fg_snap_args sa = {
                                    (uint32_t)sw,
                                    (uint32_t)sh,
                                    fg_mv_scale_custom ? fg_mv_sx : smv_sx,
                                    fg_mv_scale_custom ? fg_mv_sy : smv_sy,
                                    (uflags & 0x8ull) != 0 ? 1u : 0u,
                                    fg_clean() ? 1u : 0u,
                                };
                                COMPUTE
                                if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                [compute setComputePipelineState:spso];
                                RESET_COMPUTE_CACHE();
                                [compute setTexture:depth_tex atIndex:0];
                                [compute setTexture:motion_tex atIndex:1];
                                [compute setTexture:snap_d atIndex:2];
                                [compute setTexture:snap_m atIndex:3];
                                [compute setBytes:&sa length:sizeof(sa) atIndex:0];
                                [compute dispatchThreadgroups:MTLSizeMake((sw + 15) / 16, (sh + 15) / 16, 1)
                                        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                                compute_dirty = 1;
                                fg_snap_w = sw;
                                fg_snap_h = sh;
                                fg_snap_mv_sx = smv_sx;
                                fg_snap_mv_sy = smv_sy;
                                fg_snap_near = cam_near;
                                fg_snap_far = cam_far;
                                fg_snap_fov = cam_fov;
                                fg_snap_dt = cam_dt;
                                fg_snap_depth_rev = (uflags & 0x8ull) != 0 ? 1 : 0;
                                fg_snap_reset = reset ? 1 : 0;
                                atomic_store_explicit(&fg_snap_valid, 1, memory_order_release);
                            }
                        }
                    }
                }
                // MetalFX Spatial fallback (when mode == 1 or temporal unavailable/unsupported).
                if (!did_mfx && umode != 2 && [MTLFXSpatialScalerDescriptor supportsDevice:device]) {
                    MTLFXSpatialScalerColorProcessingMode cm = (uflags & 1ull)
                        ? MTLFXSpatialScalerColorProcessingModeHDR
                        : MTLFXSpatialScalerColorProcessingModePerceptual;
                    struct mfx_spatial_key want;
                    memset(&want, 0, sizeof(want));
                    want.color_fmt = color_view.pixelFormat;
                    want.in_w = color_view.width;
                    want.in_h = color_view.height;
                    want.out_w = out_w;
                    want.out_h = out_h;
                    want.mode = cm;
                    if (!mfx_spatial || memcmp(&mfx_spatial_k, &want, sizeof(want)) != 0) {
                        if (mfx_spatial) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:mfx_spatial];
                            mfx_spatial = nil;
                        }
                        MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
                        sd.colorTextureFormat = want.color_fmt;
                        sd.outputTextureFormat = MTLPixelFormatRGBA16Float;
                        sd.inputWidth = want.in_w;
                        sd.inputHeight = want.in_h;
                        sd.outputWidth = want.out_w;
                        sd.outputHeight = want.out_h;
                        sd.colorProcessingMode = want.mode;
                        mfx_spatial = [sd newSpatialScalerWithDevice:device];
                        if (mfx_spatial) mfx_spatial_k = want;
                    }
                    if (mfx_spatial && (color_view.usage & mfx_spatial.colorTextureUsage) == mfx_spatial.colorTextureUsage) {
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> out_tex = ensure_mfx_out(out_w, out_h, mfx_spatial.outputTextureUsage, cb_retain);
                        if (out_tex) {
                            FLUSH_PRE_MFX();
                            mfx_spatial.colorTexture = color_view;
                            mfx_spatial.outputTexture = out_tex;
                            mfx_spatial.inputContentWidth = in_w;
                            mfx_spatial.inputContentHeight = in_h;
                            mfx_spatial.fence = fence;
                            id<MTLCommandBuffer> mfx_cb = [queue commandBuffer];
                            [mfx_spatial encodeToCommandBuffer:mfx_cb];
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                atomic_fetch_sub(&cb_inflight, 1);
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    static _Atomic u64 mfx_sp_err_said;
                                    if (atomic_fetch_add(&mfx_sp_err_said, 1) < 8) {
                                        say_memory("a MetalFX spatial GPU error");
                                        fprintf(stderr, "victory_metal: MetalFX spatial command buffer failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                    }
                                } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                           && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                    u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                    atomic_fetch_add(gpu_word, cb_ns);
                                }
                            }];
                            atomic_fetch_add(&cb_inflight, 1);
                            [mfx_cb commit];
                            id<MTLComputePipelineState> fp = mfx_finish_pipeline(dst_rgb9e5 ? 1 : 0);
                            if (fp) {
                                struct mfx_finish_args fa = { out_w, out_h, use_sharp, 0.0f };
                                COMPUTE
                                [compute setComputePipelineState:fp];
                                RESET_COMPUTE_CACHE();
                                [compute setTexture:out_tex atIndex:0];
                                [compute setTexture:dst_tex atIndex:1];
                                [compute setBytes:&fa length:sizeof(fa) atIndex:0];
                                [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                                compute_dirty = 0;
                                did_mfx = 1;
                            }
                        }
                    }
                }
                // Bilinear fallback if MetalFX could not run.
                if (!did_mfx) {
                    id<MTLComputePipelineState> pipeline = spatial_upscale_pipeline(dst_rgb9e5);
                    if (!pipeline) { ok = 0; break; }
                    uint32_t sizes[] = { in_w, in_h, out_w, out_h };
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:pipeline];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:color_view atIndex:0];
                    [compute setTexture:dst_tex atIndex:1];
                    [compute setBytes:sizes length:sizeof(sizes) atIndex:0];
                    [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                    compute_dirty = 0;
                }
                break;
            }
            case K_COPY:
                atomic_fetch_add(&cmd_copy, 1);
                if (len != 6) { ok = 0; break; }
                FP_COUNT(o[2] | 1);
                BLIT
                gt_pre[0]++; gt_pre_bytes += o[4];
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] toBuffer:OBJ(o[2]) destinationOffset:o[3] size:o[4]];
                break;
            case K_FILL:
                atomic_fetch_add(&cmd_fill, 1);
                if (len != 5) { ok = 0; break; }
                FP_COUNT(o[0] | 2);
                BLIT
                gt_pre[1]++; gt_pre_bytes += o[2];
                [blit fillBuffer:OBJ(o[0]) range:NSMakeRange(o[1], o[2]) value:(uint8_t)o[3]];
                break;
            case K_PASS: {
                if (len >= 53) {
                    atomic_fetch_add(&bp_passes, 1);
                    if (adj) {
                        if (!adj_bar) atomic_fetch_add(&bp_pairs, 1);
                        int same = 1, clear = 0;
                        for (int q = 0; q < 8; q++) {
                            if (o[5 * q] != prev_begin[5 * q] || o[5 * q + 1] != prev_begin[5 * q + 1]) same = 0;
                            if (o[5 * q] && (o[5 * q + 2] & 0xff) % 3 == 1) clear = 1;
                        }
                        if (o[40] != prev_begin[40] || o[41] != prev_begin[41] || o[44] != prev_begin[44] || o[45] != prev_begin[45]) same = 0;
                        if (o[48] != prev_begin[48] || o[49] != prev_begin[49] || o[50] != prev_begin[50] || o[51] != prev_begin[51]) same = 0;
                        if (o[40] && (o[42] & 0xff) % 3 == 1) clear = 1;
                        if (o[44] && (o[46] & 0xff) % 3 == 1) clear = 1;
                        if (same && !adj_bar) { atomic_fetch_add(&bp_same, 1); if (!clear) atomic_fetch_add(&bp_merge, 1); }
                        if (same && adj_bar) { atomic_fetch_add(&bp_bar_same, 1); if (!clear) atomic_fetch_add(&bp_bar_merge, 1); }
                    }
                    memcpy(cur_begin, o, 52 * sizeof(u64)); have_cur = 1; adj = 0; adj_bar = 0;
                }
                if (len != 53) { ok = 0; break; }
                // VICTORY_METAL_GPU_TIMES=3: what the first passes on targets 3000 texels wide or more are made of.
                { static int big = -1; static _Atomic int said;
                  if (big < 0) { const char *e = getenv("VICTORY_METAL_GPU_TIMES"); big = e && atoi(e) >= 3; }
                  if (big) {
                      __unsafe_unretained id<MTLTexture> t0 = o[0] ? OBJ(o[0]) : (o[40] ? OBJ(o[40]) : nil);
                      if (t0 && t0.width >= 3000 && atomic_fetch_add(&said, 1) < 24) {
                          char line[600]; int n = snprintf(line, sizeof line, "victory_metal: big pass %lux%lu:", (unsigned long)t0.width, (unsigned long)t0.height);
                          for (int q = 0; q < 8; q++) if (o[5 * q]) { __unsafe_unretained id<MTLTexture> t = OBJ(o[5 * q]);
                              n += snprintf(line + n, sizeof line - n, " c%d fmt %lu %lux%lu mips %lu samples %lu act %llx;", q, (unsigned long)t.pixelFormat, (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.mipmapLevelCount, (unsigned long)t.sampleCount, o[5 * q + 2]); }
                          if (o[40]) { __unsafe_unretained id<MTLTexture> t = OBJ(o[40]); n += snprintf(line + n, sizeof line - n, " depth fmt %lu %lux%lu act %llx;", (unsigned long)t.pixelFormat, (unsigned long)t.width, (unsigned long)t.height, o[42]); }
                          n += snprintf(line + n, sizeof line - n, " words 48..52: %llu %llu %llu %llu %llu; draws after:", o[48], o[49], o[50], o[51], o[52]);
                          unsigned draws = 0, kinds = 0;
                          for (u64 i = at + len; i < a->words;) { u64 h = w[i], l = (h >> 16) & 0xffff, k = h & 0xffff;
                              if (l == 0 || k == K_END_PASS || k == K_PASS) break;
                              if (k == K_DRAW || k == K_DRAW_INDEXED || k == K_DRAW_MESH || k == K_DRAW_GEOMETRY) { draws++; if (draws <= 4) n += snprintf(line + n, sizeof line - n, " [kind %llu: %llu %llu %llu %llu]", k, w[i + 1], w[i + 2], w[i + 3], w[i + 4]); }
                              kinds++; i += l; }
                          fprintf(stderr, "%s; %u draws, %u commands\n", line, draws, kinds);
                      }
                  } }
                END_BLIT
                END_RENDER
                // The pass's indirect draws, clamped in one batched compute dispatch before it starts.
                if (clamped_at && scratch) {
                    u64 n_jobs = 0;
                    for (u64 i = at + len; i < a->words;) {
                        u64 h = w[i], l = (h >> 16) & 0xffff;
                        if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                        if ((h & 0xffff) == K_INDIRECT && l == 17 && w[i + 1] != 2 && w[i + 5] && w[i + 2]) n_jobs++;
                        i += l;
                    }
                    if (n_jobs > 0) {
                        u64 jobs_off = scratch_used;
                        scratch_used += n_jobs * sizeof(struct clamp_job);
                        struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                        u64 ji = 0;
                        for (u64 i = at + len, k = indirect_seen; i < a->words && ji < n_jobs;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff;
                            if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                            if ((h & 0xffff) == K_INDIRECT && l == 17) {
                                const u64 *c = w + i + 1;
                                if (c[0] != 2 && c[4] && c[1]) {
                                    u64 rec_bytes = c[0] >= 4 ? 32 : 20;
                                    u64 out_off = scratch_used;
                                    scratch_used += (c[4] * rec_bytes + 15) & ~15ull;
                                    __unsafe_unretained id<MTLBuffer> inb = OBJ(c[1]);
                                    __unsafe_unretained id<MTLBuffer> cntb = c[5] ? OBJ(c[5]) : nil;
                                    jobs[ji++] = (struct clamp_job){
                                        .in_gpu = inb.gpuAddress + c[2],
                                        .count_gpu = cntb ? (cntb.gpuAddress + c[6]) : 0,
                                        .out_off = (uint32_t)out_off,
                                        .kind = (uint32_t)c[0],
                                        .stride = (uint32_t)c[3],
                                        .records = (uint32_t)c[4],
                                        .counted = c[5] != 0,
                                        .widest = (uint32_t)c[7],
                                        .vertices = (uint32_t)(c[0] >= 4 ? c[8] : 0),
                                        ._pad = 0,
                                    };
                                    clamped_at[k] = out_off;
                                }
                                k++;
                            }
                            i += l;
                        }
                        COMPUTE
                        if (compute_dirty) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                            compute_dirty = 0;
                        }
                        dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                        RESET_COMPUTE_CACHE();
                    }
                    // GPU-side indirect RECTANGLE_LIST vertex expansion right after clamping.
                    if (rect_scratch && rect_offs) {
                        u64 n_rects_pass = 0;
                        for (u64 i = at + len; i < a->words;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff;
                            if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                            if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) n_rects_pass++;
                            i += l;
                        }
                        if (n_rects_pass > 0) {
                            id<MTLComputePipelineState> ep = expand_rects_pipeline(0);
                            id<MTLComputePipelineState> rp = expand_rects_pipeline(1);
                            COMPUTE
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                                u64 h = w[i], l = (h >> 16) & 0xffff;
                                if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                                if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                                    // Find the immediately following K_INDIRECT's clamped slot `k` and rewrite once.
                                    u64 group_start = i, group_end = i;
                                    u64 min_max_rects = ~0ull;
                                    uint32_t group_indexed = 0;
                                    while (group_end < a->words) {
                                        u64 gh = w[group_end], gl = (gh >> 16) & 0xffff;
                                        if (gl == 0 || (gh & 0xffff) != K_EXPAND_RECTS_INDIRECT || gl < 9) break;
                                        if (w[group_end + 5] < min_max_rects) min_max_rects = w[group_end + 5];
                                        if ((w[group_end + 1] >> 33) & 1u) group_indexed = 1;
                                        group_end += gl;
                                    }
                                    u64 args_off = (k < indirect) ? clamped_at[k] : 0;
                                    for (u64 gi = group_start; gi < group_end;) {
                                        u64 gl = (w[gi] >> 16) & 0xffff;
                                        const u64 *ro = w + gi + 1;
                                        u64 stride = ro[3] & 0xffffffffu, src_verts = ro[3] >> 32;
                                        u64 max_rects = ro[4], elen = ro[5];
                                        uint32_t is_idx = (uint32_t)((ro[0] >> 33) & 1u);
                                        uint32_t wide_idx = (uint32_t)((ro[0] >> 32) & 1u);
                                        if (elen > 16) elen = 16;
                                        u64 out_b = (max_rects * 6ull * stride + 15) & ~15ull;
                                        u64 out_off = rect_scratch_used;
                                        rect_scratch_used += out_b;
                                        if (rect_prepped < rect_expands) rect_offs[rect_prepped++] = out_off;
                                        if (ep && args_off && ro[1] && (!is_idx || ro[6]) && max_rects > 0 && stride > 0) {
                                            struct rect_expand_params prm = {0};
                                            prm.stride = (uint32_t)stride;
                                            prm.max_rects = (uint32_t)max_rects;
                                            prm.elems_len = (uint32_t)elen;
                                            prm.indexed = is_idx ? (wide_idx ? 2u : 1u) : 0u;
                                            prm.src_verts = (uint32_t)src_verts;
                                            for (u64 ei = 0; ei < elen; ei++) {
                                                u64 ew = ro[8 + ei];
                                                prm.elem_off[ei] = (uint32_t)(ew & 0xffffffffu);
                                                prm.elem_kind[ei] = (uint32_t)((ew >> 32) & 0xffu);
                                                prm.elem_n[ei] = (uint32_t)((ew >> 40) & 0xffu);
                                            }
                                            [compute setComputePipelineState:ep];
                                            [compute setBuffer:scratch offset:args_off atIndex:0];
                                            [compute setBuffer:OBJ(ro[1]) offset:ro[2] atIndex:1];
                                            [compute setBuffer:rect_scratch offset:out_off atIndex:2];
                                            [compute setBytes:&prm length:sizeof(prm) atIndex:3];
                                            [compute setBuffer:(is_idx ? OBJ(ro[6]) : scratch) offset:(is_idx ? ro[7] : 0) atIndex:4];
                                            [compute dispatchThreadgroups:MTLSizeMake((max_rects + 63) / 64, 1, 1)
                                                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                        }
                                        gi += gl;
                                    }
                                    if (rp && args_off && min_max_rects != ~0ull) {
                                        struct rect_rewrite_params rw = { (uint32_t)min_max_rects, group_indexed };
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                        [compute setComputePipelineState:rp];
                                        [compute setBuffer:scratch offset:args_off atIndex:0];
                                        [compute setBytes:&rw length:sizeof(rw) atIndex:1];
                                        [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    }
                                    RESET_COMPUTE_CACHE();
                                    i = group_end;
                                    continue;
                                }
                                if ((h & 0xffff) == K_INDIRECT && l == 17) k++;
                                i += l;
                            }
                        }
                    }
                }
                END_COMPUTE
                MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
                static const MTLLoadAction loads[3] = {MTLLoadActionLoad, MTLLoadActionClear, MTLLoadActionDontCare};
                static const MTLStoreAction stores[2] = {MTLStoreActionStore, MTLStoreActionDontCare};
                for (int i = 0; i < 8; i++) {
                    const u64 *c = o + 5 * i;
                    if (!c[0]) continue;
                    __unsafe_unretained MTLRenderPassColorAttachmentDescriptor *d = pass.colorAttachments[i];
                    __unsafe_unretained id<MTLTexture> ct = OBJ(c[0]);
                    d.texture = ct;
                    d.level = c[1] & 0xffff;
                    // A 3D texture's slices are its depth planes.
                    if (ct.textureType == MTLTextureType3D) d.depthPlane = c[1] >> 16 & 0xffff;
                    else d.slice = c[1] >> 16 & 0xffff;
                    d.loadAction = loads[(c[2] & 0xff) % 3];
                    d.storeAction = stores[(c[2] >> 8 & 0xff) % 2];
                    d.clearColor = MTLClearColorMake(as_float(c[3]), as_float(c[3] >> 32), as_float(c[4]), as_float(c[4] >> 32));
                }
                const u64 *dp = o + 40, *st = o + 44;
                if (dp[0]) {
                    __unsafe_unretained MTLRenderPassDepthAttachmentDescriptor *da = pass.depthAttachment;
                    da.texture = OBJ(dp[0]);
                    da.level = dp[1] & 0xffff;
                    da.slice = dp[1] >> 16 & 0xffff;
                    da.loadAction = loads[(dp[2] & 0xff) % 3];
                    da.storeAction = stores[(dp[2] >> 8 & 0xff) % 2];
                    da.clearDepth = as_float(dp[3]);
                }
                if (st[0]) {
                    __unsafe_unretained MTLRenderPassStencilAttachmentDescriptor *sa = pass.stencilAttachment;
                    sa.texture = OBJ(st[0]);
                    sa.level = st[1] & 0xffff;
                    sa.slice = st[1] >> 16 & 0xffff;
                    sa.loadAction = loads[(st[2] & 0xff) % 3];
                    sa.storeAction = stores[(st[2] >> 8 & 0xff) % 2];
                    sa.clearStencil = (uint32_t)st[3];
                }
                // A pass with no attachment (rasterizing for its side effects)
                // needs its size and sample count given.
                pass.renderTargetWidth = o[48];
                pass.renderTargetHeight = o[49];
                pass.defaultRasterSampleCount = o[50] ? o[50] : 1;
                if (o[51] > 1) pass.renderTargetArrayLength = o[51];
                if (gt_sb && gt_n < GT_MAX) {
                    pass.sampleBufferAttachments[0].sampleBuffer = gt_sb;
                    pass.sampleBufferAttachments[0].startOfVertexSampleIndex = 2 * gt_n;
                    pass.sampleBufferAttachments[0].endOfFragmentSampleIndex = 2 * gt_n + 1;
                    gt_cur = &gt_rec[gt_n++]; memset(gt_cur, 0, sizeof *gt_cur); GT_PRE();
                    gt_cur->kind = 1; gt_cur->w = (uint32_t)o[48]; gt_cur->h = (uint32_t)o[49];
                } else {
                    gt_cur = NULL;
                }
                render = [commands renderCommandEncoderWithDescriptor:pass];
                ENC_LABEL(render, 'R')
                if (!render) { ok = 0; break; }
                RESET_RENDER_CACHE();
                [render waitForFence:fence beforeStages:ALL_RENDER];
                pass_w = o[48];
                pass_h = o[49];
                break;
            }
            case K_END_PASS:
                if (have_cur) { memcpy(prev_begin, cur_begin, sizeof prev_begin); adj = 1; }
                END_RENDER
                break;
            case K_RENDER_PIPELINE:
                if (len != 3 || !render) { ok = 0; break; }
                fp_rp = o[0];
                if (cur_rpipe != o[0]) { [render setRenderPipelineState:OBJ(o[0])]; cur_rpipe = o[0]; }
                if (cur_rdstate != o[1]) { [render setDepthStencilState:o[1] ? OBJ(o[1]) : default_depth]; cur_rdstate = o[1]; }
                break;
            case K_RASTER:
                if (len != 8 || !render) { ok = 0; break; }
                if (!cur_has_raster || memcmp(cur_raster, o, sizeof(cur_raster)) != 0) {
                    memcpy(cur_raster, o, sizeof(cur_raster));
                    cur_has_raster = 1;
                    [render setCullMode:(MTLCullMode)o[0]];
                    [render setFrontFacingWinding:(MTLWinding)o[1]];
                    [render setTriangleFillMode:(MTLTriangleFillMode)o[2]];
                    [render setDepthBias:as_float(o[3]) slopeScale:as_float(o[4]) clamp:as_float(o[5])];
                    [render setDepthClipMode:(MTLDepthClipMode)o[6]];
                }
                break;
            case K_VIEWPORTS: {
                if (len < 2 || !render || len != 2 + 3 * o[0] || o[0] > 16) { ok = 0; break; }
                MTLViewport v[16];
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *x = o + 1 + 3 * i;
                    v[i] = (MTLViewport){as_float(x[0]), as_float(x[0] >> 32), as_float(x[1]), as_float(x[1] >> 32),
                                         as_float(x[2]), as_float(x[2] >> 32)};
                }
                [render setViewports:v count:o[0]];
                break;
            }
            case K_SCISSORS: {
                if (len < 2 || !render || len != 2 + 2 * o[0] || o[0] > 16) { ok = 0; break; }
                MTLScissorRect r[16];
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *x = o + 1 + 2 * i;
                    NSUInteger sx = (NSUInteger)(x[0] & 0xffffffff), sy = (NSUInteger)(x[0] >> 32);
                    NSUInteger sw = (NSUInteger)(x[1] & 0xffffffff), sh = (NSUInteger)(x[1] >> 32);
                    if (pass_w && sx > pass_w) sx = pass_w;
                    if (pass_h && sy > pass_h) sy = pass_h;
                    if (pass_w && sx + sw > pass_w) sw = pass_w - sx;
                    if (pass_h && sy + sh > pass_h) sh = pass_h - sy;
                    r[i] = (MTLScissorRect){sx, sy, sw, sh};
                }
                [render setScissorRects:r count:o[0]];
                break;
            }
            case K_BLEND_COLOR:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_blend || cur_blend[0] != o[0] || cur_blend[1] != o[1]) {
                    cur_blend[0] = o[0]; cur_blend[1] = o[1]; cur_has_blend = 1;
                    [render setBlendColorRed:as_float(o[0]) green:as_float(o[0] >> 32) blue:as_float(o[1]) alpha:as_float(o[1] >> 32)];
                }
                break;
            case K_STENCIL_REF:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_sref || cur_sref[0] != o[0] || cur_sref[1] != o[1]) {
                    cur_sref[0] = o[0]; cur_sref[1] = o[1]; cur_has_sref = 1;
                    [render setStencilFrontReferenceValue:(uint32_t)o[0] backReferenceValue:(uint32_t)o[1]];
                }
                break;
            case K_ARGS: {
                if (len != 6 || !render) { ok = 0; break; }
                const void *bytes = (const void *)(uintptr_t)o[1];
                int use_tlab = (tlab_ptr && o[2] && tlab_used + o[2] <= tlab_cap);
                u64 toff = 0;
                if (use_tlab) {
                    toff = tlab_used;
                    memcpy(tlab_ptr + toff, bytes, o[2]);
                    tlab_used += (o[2] + 15) & ~15ull;
                }
                switch (o[0]) {
                case 0:
                    if (o[3] && cur_rh[0][0] != o[3]) { [render setVertexBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[0][0] = o[3]; }
                    if (o[4] && cur_rh[0][1] != o[4]) { [render setVertexBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[0][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[0]) { [render setVertexBuffer:tlab offset:toff atIndex:2]; cur_rtlab[0] = 1; }
                        else [render setVertexBufferOffset:toff atIndex:2];
                    } else { [render setVertexBytes:bytes length:o[2] atIndex:2]; cur_rtlab[0] = 0; }
                    break;
                case 1:
                    if (o[3] && cur_rh[1][0] != o[3]) { [render setFragmentBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[1][0] = o[3]; }
                    if (o[4] && cur_rh[1][1] != o[4]) { [render setFragmentBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[1][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[1]) { [render setFragmentBuffer:tlab offset:toff atIndex:2]; cur_rtlab[1] = 1; }
                        else [render setFragmentBufferOffset:toff atIndex:2];
                    } else { [render setFragmentBytes:bytes length:o[2] atIndex:2]; cur_rtlab[1] = 0; }
                    break;
                case 2:
                    if (o[3] && cur_rh[2][0] != o[3]) { [render setMeshBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[2][0] = o[3]; }
                    if (o[4] && cur_rh[2][1] != o[4]) { [render setMeshBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[2][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[2]) { [render setMeshBuffer:tlab offset:toff atIndex:2]; cur_rtlab[2] = 1; }
                        else [render setMeshBufferOffset:toff atIndex:2];
                    } else { [render setMeshBytes:bytes length:o[2] atIndex:2]; cur_rtlab[2] = 0; }
                    break;
                case 3:
                    if (o[3] && cur_rh[3][0] != o[3]) { [render setObjectBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[3][0] = o[3]; }
                    if (o[4] && cur_rh[3][1] != o[4]) { [render setObjectBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[3][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[3]) { [render setObjectBuffer:tlab offset:toff atIndex:2]; cur_rtlab[3] = 1; }
                        else [render setObjectBufferOffset:toff atIndex:2];
                    } else { [render setObjectBytes:bytes length:o[2] atIndex:2]; cur_rtlab[3] = 0; }
                    break;
                default:
                    ok = 0;
                }
                break;
            }
            case K_DRAW:
                if (len != 6 || !render) { ok = 0; break; }
                render_dirty = 1;
                FP_COUNT(fp_rp);
                FP_ADD(fp_rp, o[3]);
                [render drawPrimitives:(MTLPrimitiveType)o[0] vertexStart:o[1] vertexCount:o[2] instanceCount:o[3] baseInstance:o[4]];
                break;
            case K_DRAW_INDEXED:
                if (len != 9 || !render) { ok = 0; break; }
                render_dirty = 1;
                FP_COUNT(fp_rp);
                FP_ADD(fp_rp, o[5]);
                [render drawIndexedPrimitives:(MTLPrimitiveType)o[0] indexCount:o[1]
                                    indexType:o[2] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                                  indexBuffer:OBJ(o[3]) indexBufferOffset:o[4]
                                instanceCount:o[5] baseVertex:(NSInteger)o[6] baseInstance:o[7]];
                break;
            case K_UPLOAD:
                atomic_fetch_add(&cmd_upload, 1);
                if (len != 14) { ok = 0; break; }
                FP_COUNT(o[4] | 3);
                BLIT
                gt_pre[2]++;
                // A combined depth-stencil texture takes its depth plane (the plane D3D12 copies as subresource plane 0).
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] sourceBytesPerRow:o[2] sourceBytesPerImage:o[3]
                          sourceSize:MTLSizeMake(o[10], o[11], o[12]) toTexture:OBJ(o[4]) destinationSlice:o[6]
                    destinationLevel:o[5] destinationOrigin:MTLOriginMake(o[7], o[8], o[9])
                             options:depth_plane_option(OBJ(o[4]))];
                break;
            case K_COPY_TEXTURE:
                atomic_fetch_add(&cmd_copytex, 1);
                if (len != 16) { ok = 0; break; }
                FP_COUNT(o[9] | 4);
                BLIT
                gt_pre[2]++;
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[1] sourceLevel:o[2] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toTexture:OBJ(o[9]) destinationSlice:o[10]
                     destinationLevel:o[11] destinationOrigin:MTLOriginMake(o[12], o[13], o[14])];
                break;
            case K_DOWNLOAD:
                atomic_fetch_add(&cmd_download, 1);
                if (len != 14) { ok = 0; break; }
                FP_COUNT(o[0] | 5);
                BLIT
                gt_pre[2]++;
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[2] sourceLevel:o[1] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toBuffer:OBJ(o[9]) destinationOffset:o[10]
               destinationBytesPerRow:o[11] destinationBytesPerImage:o[12]
                              options:depth_plane_option(OBJ(o[0]))];
                break;
            case K_VERTEX_BUFFERS: {
                if (len < 2 || !render || len != 2 + 4 * o[0]) { ok = 0; break; }
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *b = o + 1 + 4 * i;
                    [render setVertexBuffer:OBJ(b[1]) offset:b[2] attributeStride:b[3] atIndex:6 + b[0]];
                }
                break;
            }
            case K_DRAW_GEOMETRY: {
                if (len != 11 || !render) { ok = 0; break; }
                FP_COUNT(fp_rp);
                uint32_t count = (uint32_t)o[2], instances = (uint32_t)o[3];
                uint32_t vertices = (uint32_t)o[7], prims = (uint32_t)o[8];
                if (!count || !instances || !vertices || !prims) break;
                // {count, instances, first, base instance} drawn, {count,
                // instances, first index, base vertex, base instance} indexed.
                uint32_t args[5] = {count, instances, (uint32_t)o[4], (uint32_t)(o[0] ? o[5] : o[6]), (uint32_t)(o[0] ? o[6] : 0)};
                struct draw_info info = {
                    .index_type = (uint16_t)o[0], .topology = 3,
                    .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                    .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[9] ? o[9] : 1),
                    .index_buffer = o[1],
                };
                [render setObjectBytes:args length:sizeof(args) atIndex:4];
                [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                render_dirty = 1;
                [render drawMeshThreadgroups:MTLSizeMake((count + vertices - 1) / vertices, instances, 1)
                 threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                break;
            }
            case K_DRAW_MESH:
                if (len != 7 || !render) { ok = 0; break; }
                FP_COUNT(fp_rp);
                FP_ADD(fp_rp, o[0] * o[1] * o[2]);
                render_dirty = 1;
                [render drawMeshThreadgroups:MTLSizeMake(o[0], o[1], o[2])
                 threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(o[3], o[4], o[5])];
                break;
            case K_SYNC_DEPTH: {
                if (len != 6) { ok = 0; break; }
                u64 mode = o[0], w = o[3], h = o[4];
                if (!o[1] || !o[2] || !w || !h) break;
                if (mode == 1 || mode == 3 || mode == 5) {
                    // Depth/stencil -> color uint twin: compute read of depth/stencil is valid on Metal.
                    u64 pidx = mode == 1 ? 1 : (mode == 3 ? 2 : 3);
                    __unsafe_unretained id<MTLComputePipelineState> sp = sync_depth_pipeline(pidx);
                    if (!sp) break;
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                    [compute setComputePipelineState:sp];
                    cur_cpipe = 0;
                    [compute setTexture:OBJ(o[1]) atIndex:0];
                    [compute setTexture:OBJ(o[2]) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((w + 7) / 8, (h + 7) / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                } else if (mode == 0 || mode == 2 || mode == 4) {
                    // Color uint twin -> depth/stencil: use blit via scratch buffer (Apple Silicon forbids
                    // compute shader writes directly to depth/stencil pixel formats).
                    __unsafe_unretained id<MTLTexture> sv = OBJ(o[1]);
                    __unsafe_unretained id<MTLTexture> dv = OBJ(o[2]);
                    __unsafe_unretained id<MTLTexture> st = sv.parentTexture ?: sv;
                    NSUInteger sl = sv.parentTexture ? sv.parentRelativeLevel : 0;
                    NSUInteger ss = sv.parentTexture ? sv.parentRelativeSlice : 0;
                    __unsafe_unretained id<MTLTexture> dt = dv.parentTexture ?: dv;
                    NSUInteger dl = dv.parentTexture ? dv.parentRelativeLevel : 0;
                    NSUInteger ds = dv.parentTexture ? dv.parentRelativeSlice : 0;
                    MTLPixelFormat dfmt = dt.pixelFormat;
                    MTLBlitOption bopt = MTLBlitOptionNone;
                    if (dfmt == MTLPixelFormatDepth32Float_Stencil8) {
                        bopt = (mode == 4) ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil;
                    }
                    if (mode == 0 && dfmt != MTLPixelFormatDepth16Unorm) {
                        // Upgraded D16 -> Depth32Float / Depth32Float_Stencil8: expand u16 to float32 in scratch.
                        __unsafe_unretained id<MTLComputePipelineState> sp = sync_depth_pipeline(0);
                        u64 bpr = ((w * 4) + 255ull) & ~255ull;
                        u64 bytes = bpr * h;
                        id<MTLBuffer> scratch = sp ? sync_depth_scratch_buf(bytes, &cb_retain) : nil;
                        if (!scratch) break;
                        uint32_t stride = (uint32_t)(bpr / 4);
                        COMPUTE
                        if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        [compute setComputePipelineState:sp];
                        RESET_COMPUTE_CACHE();
                        [compute setTexture:sv atIndex:0];
                        [compute setBuffer:scratch offset:0 atIndex:0];
                        [compute setBytes:&stride length:sizeof(stride) atIndex:1];
                        [compute dispatchThreadgroups:MTLSizeMake((w + 7) / 8, (h + 7) / 8, 1)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        BLIT
                        [blit copyFromBuffer:scratch sourceOffset:0 sourceBytesPerRow:bpr sourceBytesPerImage:bytes
                                  sourceSize:MTLSizeMake(w, h, 1)
                                   toTexture:dt destinationSlice:ds destinationLevel:dl
                           destinationOrigin:MTLOriginMake(0, 0, 0) options:bopt];
                    } else {
                        u64 bpp = (mode == 0) ? 2 : (mode == 2 ? 4 : 1);
                        u64 bpr = ((w * bpp) + 255ull) & ~255ull;
                        u64 bytes = bpr * h;
                        id<MTLBuffer> scratch = sync_depth_scratch_buf(bytes, &cb_retain);
                        if (!scratch) break;
                        BLIT
                        [blit copyFromTexture:st sourceSlice:ss sourceLevel:sl
                                 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                                     toBuffer:scratch destinationOffset:0
                         destinationBytesPerRow:bpr destinationBytesPerImage:bytes];
                        [blit copyFromBuffer:scratch sourceOffset:0 sourceBytesPerRow:bpr sourceBytesPerImage:bytes
                                  sourceSize:MTLSizeMake(w, h, 1)
                                   toTexture:dt destinationSlice:ds destinationLevel:dl
                           destinationOrigin:MTLOriginMake(0, 0, 0) options:bopt];
                    }
                }
                break;
            }
            case K_AMBIENT: {
                if (len != 10) { ok = 0; break; }
                __unsafe_unretained id<MTLComputePipelineState> ap = ambient_pipeline(o[0]);
                if (!ap || !ambient_cells || !ambient_points || !o[4] || !o[5] || !o[6]) break;
                static const MTLSize tgs[7] = {
                    {8, 4, 1}, {1, 1, 1}, {8, 4, 1}, {8, 2, 1}, {8, 8, 1}, {8, 8, 2}, {8, 8, 1}
                };
                COMPUTE
                if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [compute setComputePipelineState:ap];
                RESET_COMPUTE_CACHE();
                [compute setBuffer:ambient_cells offset:0 atIndex:0];
                [compute setBuffer:ambient_points offset:0 atIndex:1];
                [compute setBytes:(const void *)(uintptr_t)o[7] length:o[8] atIndex:2];
                if (o[1]) [compute setTexture:OBJ(o[1]) atIndex:0];
                if (o[2]) [compute setTexture:OBJ(o[2]) atIndex:1];
                if (o[3]) [compute setTexture:OBJ(o[3]) atIndex:2];
                [compute dispatchThreadgroups:MTLSizeMake(o[4], o[5], o[6])
                        threadsPerThreadgroup:tgs[o[0]]];
                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                compute_dirty = 0;
                break;
            }
            case K_CLEAR_UAV: {
                atomic_fetch_add(&cmd_clearuav, 1);
                if (len != 8) { ok = 0; break; }
                FP_COUNT(o[1] | 6);
                u64 mode = o[0];
                __unsafe_unretained id<MTLComputePipelineState> cp = clear_uav_pipeline(mode);
                if (!cp || !o[1]) break;
                struct clear_uav_args ca = {
                    .v = { (uint32_t)o[5], (uint32_t)(o[5] >> 32), (uint32_t)o[6], (uint32_t)(o[6] >> 32) },
                    .x0 = (uint32_t)o[2],
                    .y0 = (uint32_t)(o[2] >> 32),
                    .w = (uint32_t)o[3],
                    .h = (uint32_t)(o[3] >> 32),
                    .slices = (uint32_t)o[4],
                    .channels = (uint32_t)(o[3] >> 32),
                };
                if (mode == 0) {
                    if (!ca.w) break;
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setBuffer:OBJ(o[1]) offset:o[2] atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((ca.w + 63) / 64, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    compute_dirty = 1;
                } else if (mode <= 10) {
                    if (!ca.w || !ca.h) break;
                    u64 z = (mode >= 4) ? (ca.slices ? ca.slices : 1) : 1;
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:OBJ(o[1]) atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:0];
                    if (mode <= 3) {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, 1)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    } else {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, z)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    }
                    compute_dirty = 1;
                }
                break;
            }
            case K_BUILD_BOTTOM: {
                if (len < 6 || len != 6 + o[3] * RT_GEOMETRY_WORDS || !o[0] || !o[3] || !rt_scratch) { ok = 0; break; }
                RT_SCRATCH(o[2])
                ACCEL
                if (gt_cur) gt_cur->calls++;
                if (enc_note) {
                    [enc_note appendFormat:@" [bottom at %llu: %lu bytes, scratch %llu at %llu of %lu, %llu geometries:", at, (unsigned long)((id<MTLAccelerationStructure>)OBJ(o[0])).size, o[2], rt_at, (unsigned long)rt_scratch.length, o[3]];
                    for (u64 gi = 0; gi < o[3]; gi++) { const u64 *g = o + 5 + gi * RT_GEOMETRY_WORDS;
                        [enc_note appendFormat:@" (%llu triangles, vertices format %llu stride %llu, %llu bytes from %llu of %lu%s, indices type %llu, %llu bytes from %llu of %lu%s%s)", g[7], g[3], g[2], g[11], g[1],
                            (unsigned long)(g[0] ? ((id<MTLBuffer>)OBJ(g[0])).length : 0), g[0] == o[4] ? " UNMAPPED" : "", g[6], g[12], g[5],
                            (unsigned long)(g[6] && g[4] ? ((id<MTLBuffer>)OBJ(g[4])).length : 0), g[6] && g[4] == o[4] ? " UNMAPPED" : "", g[9] ? ", a transform" : ""]; }
                    [enc_note appendString:@"]"];
                }
                // Usage bit 8 (RT_REFIT): the structure is refitted where it stands from the same geometries moved.
                if (o[1] & 0x100)
                    [accel refitAccelerationStructure:OBJ(o[0]) descriptor:rt_bottom(o + 5, o[3], o[1], o[4]) destination:nil scratchBuffer:rt_scratch scratchBufferOffset:rt_at];
                else
                    [accel buildAccelerationStructure:OBJ(o[0]) descriptor:rt_bottom(o + 5, o[3], o[1], o[4]) scratchBuffer:rt_scratch scratchBufferOffset:rt_at];
                END_ACCEL_RUN
                break;
            }
            case K_BUILD_TOP: {
                if (len != 9 || !o[0] || !o[3] || !o[5] || !rt_scratch) { ok = 0; break; }
                RT_SCRATCH(o[2])
                ACCEL
                if (gt_cur) gt_cur->calls++;
                if (enc_note) [enc_note appendFormat:@" [top at %llu: %lu bytes, scratch %llu at %llu of %lu, at most %llu instances, records from %llu of %lu]", at, (unsigned long)((id<MTLAccelerationStructure>)OBJ(o[0])).size, o[2], rt_at, (unsigned long)rt_scratch.length, o[7], o[4], (unsigned long)((id<MTLBuffer>)OBJ(o[3])).length];
                [accel buildAccelerationStructure:OBJ(o[0]) descriptor:rt_top(o[3], o[4], o[5], o[6], o[7], o[1]) scratchBuffer:rt_scratch scratchBufferOffset:rt_at];
                END_ACCEL_RUN
                break;
            }
            case K_RT_VIEW: {
                if (len != 8 || !o[0]) { ok = 0; break; }
                id<MTLComputePipelineState> vp = rt_view_pipeline();
                uint32_t vw = (uint32_t)o[3], vh = (uint32_t)(o[3] >> 32);
                id<MTLTexture> vt = vp && vw && vh && vw <= 2048 && vh <= 2048 ? rt_view_texture(vw, vh, &cb_retain) : nil;
                if (!vt) break;
                struct rt_view_args va = { as_float(o[4]), as_float(o[4] >> 32), as_float(o[5]), as_float(o[5] >> 32),
                                           as_float(o[6]), as_float(o[6] >> 32), vw, vh };
                GT_OWN(GT_VIEW)
                COMPUTE
                GT_OWNED(GT_VIEW)
                if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [compute setComputePipelineState:vp];
                RESET_COMPUTE_CACHE();
                [compute setTexture:vt atIndex:0];
                [compute setAccelerationStructure:OBJ(o[0]) atBufferIndex:0];
                [compute setBytes:&va length:sizeof va atIndex:1];
                [compute setBuffer:o[1] ? OBJ(o[1]) : rt_view_counts offset:o[1] ? o[2] : 0 atIndex:2];
                [compute dispatchThreadgroups:MTLSizeMake((vw + 7) / 8, (vh + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                compute_dirty = 0;
                break;
            }
            case K_RT_DECODE: {
                if (len != 10 || o[0] > 1 || !o[1] || !o[3]) { ok = 0; break; }
                id<MTLComputePipelineState> dp = rt_decode_pipeline(o[0]);
                __unsafe_unretained id<MTLBuffer> dsrc = OBJ(o[1]), dout = OBJ(o[3]);
                // A pair of triangles is 12 bytes of output, and so is a vertex.
                u64 dthreads = o[0] == 0 ? (o[5] + 1) / 2 : o[5];
                if (!dp || !dthreads) break;
                // The source is bound on 16 bytes and the rest is the kernel's bias.
                u64 dat = o[2] & ~15ull;
                if (o[2] >= dsrc.length || o[4] % 4 || o[4] + 12 * dthreads > dout.length || o[5] > 0xffffffffull) { ok = 0; break; }
                // A source that is no longer mapped is read as zeros: indices 0 0 0, positions at one point.
                u64 dlimit = (o[8] && o[1] == o[8]) ? 0 : (dsrc.length - dat) / 4;
                if (!dlimit) { u64 k = atomic_fetch_add(&rt_emptied, 1);
                    if (k < 20 || k % 1000 == 0) fprintf(stderr, "victory_metal: a decode pass's title memory is no longer mapped: decoded as zeros (%llu so far)\n", k + 1); }
                struct rt_decode_args da = { (uint32_t)o[5], (uint32_t)o[6], (uint32_t)(o[2] & 15),
                                             (uint32_t)(dlimit > 0x3fffffffull ? 0x3fffffffull : dlimit), (uint32_t)o[7] };
                // VICTORY_METAL_ERROR_ENCODERS: a call's decode passes get an encoder of their own, noted.
                if (enc_notes && compute && !enc_is_decode) { END_COMPUTE }
                GT_OWN(GT_DECODE + o[0])
                COMPUTE
                GT_OWNED(GT_DECODE + o[0])
                if (enc_notes && !enc_is_decode) { ENC_NOTED(compute, 'D') enc_is_decode = 1; }
                if (enc_note && enc_is_decode) [enc_note appendFormat:@" [%s at %llu: %llu from %llu (bound at %llu, %llu words) of %lu%s, to %llu of %lu, argument %llu, most %llu]", o[0] ? "positions" : "indices", at, o[5], o[2], dat, dlimit, (unsigned long)dsrc.length, dlimit ? "" : " UNMAPPED", o[4], (unsigned long)dout.length, o[6], o[7]];
                if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [compute setComputePipelineState:dp];
                RESET_COMPUTE_CACHE();
                [compute setBuffer:dsrc offset:dat atIndex:0];
                [compute setBuffer:dout offset:o[4] atIndex:1];
                [compute setBytes:&da length:sizeof da atIndex:2];
                [compute dispatchThreadgroups:MTLSizeMake((dthreads + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                // The builds that follow read what this wrote: they are in an encoder of their own, which waits
                // for this one's fence (ACCEL ends it). Another decode pass writes elsewhere and needs no barrier.
                compute_dirty = 1;
                break;
            }
            case K_RT_COPY: {
                if (len != 4 || !o[0] || !o[1] || o[0] == o[1]) { ok = 0; break; }
                ACCEL
                if (o[2]) [accel copyAndCompactAccelerationStructure:OBJ(o[1]) toAccelerationStructure:OBJ(o[0])];
                else [accel copyAccelerationStructure:OBJ(o[1]) toAccelerationStructure:OBJ(o[0])];
                END_ACCEL_RUN
                break;
            }
            case K_DRAIN: {
                // An indirect dispatch whose group count GPU passes just before it fill
                // in ran with a stale count in the same command buffer; what was encoded is committed here first.
                if (len != 2) { ok = 0; break; }
                id<MTLCommandBuffer> drain_prev = commands;
                FLUSH_PRE_MFX();
                if (o[0] && drain_prev != commands) [drain_prev waitUntilCompleted];
                break;
            }
            case K_RT_SIZE: {
                if (len != 4 || !o[0] || !o[1] || o[2] % 4 || o[2] + 4 > ((id<MTLBuffer>)OBJ(o[1])).length) { ok = 0; break; }
                ACCEL
                [accel writeCompactedAccelerationStructureSize:OBJ(o[0]) toBuffer:OBJ(o[1]) offset:o[2] sizeDataType:MTLDataTypeUInt];
                END_ACCEL_RUN
                break;
            }
            case K_RT_POSITIONS: {
                if (len != 7 + RT_GEOMETRY_WORDS || !o[0]) { ok = 0; break; }
                const u64 *g = o + 6;
                id<MTLComputePipelineState> pp = rt_positions_pipeline();
                u64 ptriangles = g[7];
                if (!pp || !ptriangles || !g[0] || !o[4]) break;
                __unsafe_unretained id<MTLBuffer> pvb = OBJ(g[0]), pib = (g[6] && g[4]) ? OBJ(g[4]) : nil, ppool = OBJ(o[0]);
                if (o[1] % 16 || o[2] % 4 || o[1] + o[2] + 36 * (o[3] + ptriangles) > ppool.length || g[1] >= pvb.length || (pib && g[5] >= pib.length)) { ok = 0; break; }
                // Title memory that is no longer mapped is read as zeros, as a decode pass reads it.
                int pgone = o[5] && (g[0] == o[5] || (pib && g[4] == o[5]));
                u64 pvat = g[1] & ~15ull, piat = g[5] & ~15ull;
                u64 pvlimit = pgone ? 0 : (pvb.length - pvat) / 4, pilimit = (pgone || !pib) ? 0 : (pib.length - piat) / 4;
                struct rt_positions_args pa = { (uint32_t)ptriangles, (uint32_t)o[3], (uint32_t)o[2], (uint32_t)g[3], (uint32_t)g[2], (uint32_t)o[4],
                    (uint32_t)(g[1] & 15), (uint32_t)(pvlimit > 0x3fffffffull ? 0x3fffffffull : pvlimit), g[6] == 0 ? 0u : (g[6] == 2 ? 4u : 2u),
                    (uint32_t)(g[5] & 15), (uint32_t)(pilimit > 0x3fffffffull ? 0x3fffffffull : pilimit), g[9] != 0 };
                GT_OWN(GT_POSITIONS)
                COMPUTE
                GT_OWNED(GT_POSITIONS)
                if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [compute setComputePipelineState:pp];
                RESET_COMPUTE_CACHE();
                [compute setBuffer:pvb offset:pvat atIndex:0];
                [compute setBuffer:pib ? pib : pvb offset:pib ? piat : pvat atIndex:1];
                [compute setBuffer:g[9] ? OBJ(g[9]) : pvb offset:g[9] ? g[10] : pvat atIndex:2];
                [compute setBuffer:ppool offset:o[1] atIndex:3];
                [compute setBytes:&pa length:sizeof pa atIndex:4];
                [compute dispatchThreadgroups:MTLSizeMake((ptriangles + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                compute_dirty = 1;
                break;
            }
            case K_EXPAND_RECTS_INDIRECT: {
                if (len < 9 || !render) { ok = 0; break; }
                if (rect_scratch && rect_offs && rect_seen < rect_expands) {
                    [render setVertexBuffer:rect_scratch offset:rect_offs[rect_seen++] atIndex:6 + (o[0] & 0xffffffffu)];
                    rect_expanded_next = 1;
                }
                break;
            }
            default:
                ok = 0;
            }
            if (!ok) break;
            at += len;
        }
        END_COMPUTE
        END_BLIT
        END_RENDER
        END_ACCEL
        free(clamped_at);
        free(rect_offs);
#undef GT_OWN
#undef GT_OWNED
#undef ENC_LABEL
#undef ENC_NOTED
#undef END_ACCEL_RUN
#undef RT_SCRATCH
#undef ACCEL
#undef END_ACCEL
#undef RESET_COMPUTE_CACHE
#undef RESET_RENDER_CACHE
#undef END_COMPUTE
#undef END_BLIT
#undef END_RENDER
#undef COMPUTE
#undef BLIT
#undef FLUSH_PRE_MFX
        if (!ok) {
            a->bad = at;
            if (rt_scratch_serial_slot) *rt_scratch_serial_slot = 0;
            pthread_mutex_unlock(&submit_lock);
            return 0;
        }
        os_unfair_lock_lock(&residency_lock);
        drain_pending_residency();
        if (residency_dirty) {
            u64 rc0 = rs_on() ? now_ns() : 0;
            u64 began = commit_begin();
            [residency commit];
            if (keep_ms() || detach_on()) keep_resident();
            residency_dirty = 0;
            if (rc0) { atomic_fetch_add(&rs_ns[2], now_ns() - rc0); atomic_fetch_add(&rs_n[2], 1); }
            commit_took(began, "submit");
        }
        os_unfair_lock_unlock(&residency_lock);
        u64 serial = ++last_serial;
        if (scratch_slot >= 0) scratch_serial[scratch_slot] = serial;
        if (tlab_slot >= 0) tlab_serial[tlab_slot] = serial;
        if (rt_scratch_serial_slot) *rt_scratch_serial_slot = serial;
        [commands encodeSignalEvent:event value:serial];
        struct gt_rec *gt_copy = NULL;
        if (gt_sb && gt_n) { gt_copy = malloc(gt_n * sizeof *gt_copy); memcpy(gt_copy, gt_rec, gt_n * sizeof *gt_copy); }
        int gt_count = gt_n;
        double tl_commit = tl_on() ? tl_now() : 0;
        unsigned tl_nec = 0, tl_nd = 0, tl_ner = 0, tl_ndraw = 0;
        for (int q = 0; tl_commit > 0 && gt_copy && q < gt_count; q++) {
            if (gt_copy[q].kind == 0) { tl_nec++; tl_nd += gt_copy[q].calls; }
            else if (gt_copy[q].kind == 1) { tl_ner++; tl_ndraw += gt_copy[q].calls; }
        }
        static int cb_log = -1;
        if (cb_log < 0) cb_log = commit_lines_on() && getenv("VICTORY_METAL_COMMIT_LOG") != NULL;
        double cb_log_at = cb_log ? tl_now() : 0;
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            atomic_fetch_sub(&cb_inflight, 1); atomic_store(&cb_last_done_ns, now_ns());
            // VICTORY_METAL_COMMIT_LOG=1: each submission's times (handed over, kernel start and end, GPU start and end,
            // this handler), in ms of the clock the commits' lines end with.
            if (cb_log_at > 0)
                fprintf(stderr, "victory_metal: cb %llu %.2f %.2f %.2f %.2f %.2f %.2f\n", serial, cb_log_at * 1e3, done.kernelStartTime * 1e3,
                        done.kernelEndTime * 1e3, done.GPUStartTime * 1e3, done.GPUEndTime * 1e3, tl_now() * 1e3);
            // Keep pooled scratch and TLAB buffers alive until the GPU finishes.
            (void)scratch;
            (void)tlab;
            (void)rt_scratch;
            (void)cb_retain;
            if (gt_copy) {
                if (done.status == MTLCommandBufferStatusCompleted) gt_account(gt_sb, gt_copy, gt_count);
                free(gt_copy);
            }
            if (done.status == MTLCommandBufferStatusError && error_word) {
                atomic_fetch_add(error_word, 1);
                report_error(done, serial, enc_notes);
            }
            if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0)
                atomic_fetch_add(gpu_word, (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9));
            if (tl_commit > 0 && done.GPUEndTime > done.GPUStartTime) {
                double hdl = tl_now();
                os_unfair_lock_lock(&tl_lock);
                tl_ring[tl_head++ % 64] = (struct tl_ev){ serial, tl_commit, done.GPUStartTime, done.GPUEndTime, hdl, tl_nec, tl_nd, tl_ner, tl_ndraw };
                if (tl_slow && tl_head >= 40 && hdl - tl_slow_at > 0.12) { fprintf(stderr, "victory_metal: timeline SLOW FRAME (a present more than 45 ms after the one before)\n"); tl_dump(); tl_slow = 0; tl_last_dump = hdl; }
                else if (hdl - tl_last_dump > 60.0) { if (tl_last_dump > 0 && tl_head >= 40) tl_dump(); tl_last_dump = hdl; }
                os_unfair_lock_unlock(&tl_lock);
            }
            if (getenv("VICTORY_METAL_CPU_TIMES") && done.status == MTLCommandBufferStatusCompleted && done.GPUEndTime > done.GPUStartTime) {
                os_unfair_lock_lock(&gap_lock);
                double gap = gap_last_end > 0 ? done.GPUStartTime - gap_last_end : 0;
                if (done.GPUEndTime > gap_last_end) gap_last_end = done.GPUEndTime;
                os_unfair_lock_unlock(&gap_lock);
                atomic_fetch_add(&gap_busy_ns, (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9));
                atomic_fetch_add(&gap_cbs, 1);
                if (gap > 0 && gap < 1.0) {
                    atomic_fetch_add(&gap_idle_ns, (u64)(gap * 1e9));
                    if (gap > 0.001) { atomic_fetch_add(&gap_big_ns, (u64)(gap * 1e9)); atomic_fetch_add(&gap_big_n, 1); }
                }
            }
            if (!completion_word) return;
            u64 seen = atomic_load(completion_word);
            while (seen < serial && !atomic_compare_exchange_weak(completion_word, &seen, serial)) {}
        }];
        atomic_fetch_add(&cb_inflight, 1); atomic_store(&cb_last_commit_ns, now_ns());
        [commands commit];
        pthread_mutex_unlock(&submit_lock);
        a->serial = serial;
        a->ok = 1;
    }
    return 0;
}

// 8: waits until the GPU has finished serial `serial` or `timeout_ms` passed;
// `done` is the last serial finished.
struct wait_args { u64 serial, timeout_ms, done; };
static NTSTATUS wait_serial(void *p)
{
    struct wait_args *a = p;
    @autoreleasepool {
        u64 t0 = now_ns();
        [event waitUntilSignaledValue:a->serial timeoutMS:a->timeout_ms];
        // The event is signalled when the GPU finishes the command buffer; the completion word the caller
        // checks is set by the buffer's completed handler, a little later. Returning before it is set made
        // the completion thread loop at full speed (millions of calls a second, one core busy), so wait for
        // the word, sleeping in between, within the same timeout.
        static int early = -1;
        if (early < 0) { const char *e = getenv("VICTORY_METAL_COMPLETION_EARLY"); early = !(e && strcmp(e, "0") == 0); }
        if (completion_word && early && event.signaledValue >= a->serial) {
            // The event is the last thing in the buffer, signalled once its commands have run: the work up to
            // the signalled serial is done, so the word can move now instead of when the completed handler
            // gets to run (it sets it too, never lower). Saves the handler's delay on every fence the title waits for.
            u64 sig = event.signaledValue, seen = atomic_load(completion_word);
            while (seen < sig && !atomic_compare_exchange_weak(completion_word, &seen, sig)) {}
        } else if (completion_word && getenv("VICTORY_METAL_COMPLETION_SPIN") == NULL) {
            u64 limit = t0 + a->timeout_ms * 1000000ull;
            while (atomic_load(completion_word) < a->serial && now_ns() < limit) usleep(30);
        }
        a->done = event.signaledValue;
    }
    return 0;
}

// Private texture heap pools: separate long-lived render/depth targets (64 MiB
// heaps) from streamed CPU-fed textures (32 MiB heaps) so transient loading
// textures never pin render-target heaps and empty heaps reclaim cleanly.
static os_unfair_lock tex_heap_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock buf_heap_lock = OS_UNFAIR_LOCK_INIT;
// Smaller texture heaps fragment less: a heap goes back to the system once its
// last texture dies, so 16 MiB heaps empty out far more often than 64 MiB ones.
// VICTORY_METAL_TEX_HEAP_MB overrides (default 16).
static NSUInteger tex_heap_bytes(void)
{
    static NSUInteger v;
    if (!v) { const char *e = getenv("VICTORY_METAL_TEX_HEAP_MB"); int mb = e ? atoi(e) : 16; v = (NSUInteger)(mb < 4 ? 4 : mb > 64 ? 64 : mb) << 20; }
    return v;
}
static const NSUInteger RT_HEAP_BYTES = 64ull << 20;
static const NSUInteger TEX_HEAP_MAX_ALLOC = 64ull << 20;

// Bytes of empty heaps given back since the start (the governor's line, entry 20).
static _Atomic u64 pruned_bytes;
static void prune_heap_pool_locked(NSMutableArray<id<MTLHeap>> *pool, NSUInteger keep)
{
    if (!pool || pool.count <= keep) return;
    for (NSInteger k = (NSInteger)pool.count - 1; k >= 0 && pool.count > keep; k--) {
        id<MTLHeap> eh = pool[(NSUInteger)k];
        if (eh.usedSize == 0) {
            atomic_fetch_add(&pruned_bytes, (u64)eh.size);
            unresident(eh);
            [pool removeObjectAtIndex:(NSUInteger)k];
        }
    }
}

// Memory policy (24 GB Macs): VICTORY_METAL_BUDGET_GB caps the device's
// allocated size. Above it, empty heaps are given back at once (keep 0) instead
// of staying resident. VICTORY_METAL_KEEP_HEAPS=<tex>,<rt>,<buf> sets how many
// empty heaps each pool keeps below the budget (default 2,1,2).
static double budget_gb(void)
{
    static double v = -1;
    if (v < 0) { const char *e = getenv("VICTORY_METAL_BUDGET_GB"); v = e ? atof(e) : 0; }
    return v;
}
// VICTORY_METAL_GOVERNOR=1: the target the layer aims to keep the device's allocated size under, in bytes, as the
// caller last gave it (entry 20); 0: none. Above it empty heaps are given back at once, as above the budget.
static _Atomic u64 governor_target;
static int over_budget(void)
{
    double b = budget_gb();
    u64 t = atomic_load(&governor_target);
    if (b <= 0 && !t) return 0;
    u64 now = device.currentAllocatedSize;
    return (b > 0 && now / 1073741824.0 > b) || (t && now > t);
}
static void keep_heaps(NSUInteger out[3])
{
    static NSUInteger k[3] = {2, 1, 2};
    static int init;
    if (!init) {
        init = 1;
        const char *e = getenv("VICTORY_METAL_KEEP_HEAPS");
        if (e) sscanf(e, "%lu,%lu,%lu", (unsigned long *)&k[0], (unsigned long *)&k[1], (unsigned long *)&k[2]);
    }
    int over = over_budget();
    for (int i = 0; i < 3; i++) out[i] = over ? 0 : k[i];
}

static void prune_empty_tex_heaps(void)
{
    static _Atomic u64 last_say;
    if (getenv("VICTORY_METAL_MEMLOG")) {
        u64 n = now_ns(), l = atomic_load(&last_say);
        if (n - l > 5000000000ull) { atomic_store(&last_say, n); say_memory("periodic"); }
    }
    NSUInteger keep[3];
    keep_heaps(keep);
    os_unfair_lock_lock(&tex_heap_lock);
    prune_heap_pool_locked(tex_heaps, keep[0]);
    prune_heap_pool_locked(rt_heaps, keep[1]);
    os_unfair_lock_unlock(&tex_heap_lock);
    os_unfair_lock_lock(&buf_heap_lock);
    prune_heap_pool_locked(buf_heaps, keep[2]);
    os_unfair_lock_unlock(&buf_heap_lock);
}

static id<MTLTexture> alloc_private_texture(MTLTextureDescriptor *d)
{
    MTLSizeAndAlign sa = [device heapTextureSizeAndAlignWithDescriptor:d];
    if (sa.size == 0 || sa.size > TEX_HEAP_MAX_ALLOC) return nil;
    int is_rt = (d.usage & MTLTextureUsageRenderTarget) != 0;
    os_unfair_lock_lock(&tex_heap_lock);
    if (!tex_heaps) tex_heaps = [NSMutableArray new];
    if (!rt_heaps) rt_heaps = [NSMutableArray new];
    NSMutableArray<id<MTLHeap>> *pool = is_rt ? rt_heaps : tex_heaps;
    NSUInteger heap_bytes = is_rt ? RT_HEAP_BYTES : tex_heap_bytes();
    id<MTLTexture> t = nil;
    NSUInteger count = pool.count;
    // First-fit from oldest heap so long-lived textures pack into early heaps
    // and newer heaps empty out cleanly after loading bursts.
    for (NSUInteger k = 0; k < count; k++) {
        id<MTLHeap> h = pool[k];
        if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
            t = [h newTextureWithDescriptor:d];
            if (t) break;
        }
    }
    if (!t) {
        { NSUInteger kp[3]; keep_heaps(kp); prune_heap_pool_locked(pool, is_rt ? kp[1] : kp[0]); }
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypeAutomatic;
        hd.storageMode = MTLStorageModePrivate;
        hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.size = sa.size > heap_bytes ? sa.size : heap_bytes;
        id<MTLHeap> h = [device newHeapWithDescriptor:hd];
        if (h) {
            make_resident(h);
            [pool addObject:h];
            t = [h newTextureWithDescriptor:d];
        }
    }
    os_unfair_lock_unlock(&tex_heap_lock);
    return t;
}

// 20: the device's memory, asked once a frame by the governor (VICTORY_METAL_GOVERNOR=1, victory-gpu
// metal/governor.rs): what is allocated now and the working set macOS recommends. `target` (in) is what the caller
// aims to stay under, 0 for none: above it the empty heaps of every pool are given back here and at every release.
// With `detail` set the pools' sizes and what is used of them are counted too (a walk of every heap: the caller
// asks for it once a minute). `pruned` is the bytes of empty heaps given back since the start.
struct memory_args { u64 target, detail, allocated, working_set, pruned, tex, tex_used, rt, rt_used, buf, buf_used; };
static void pool_bytes_locked(NSMutableArray<id<MTLHeap>> *pool, u64 *size, u64 *used)
{
    u64 t = 0, u = 0;
    for (id<MTLHeap> h in pool) { t += h.size; u += h.usedSize; }
    *size = t;
    *used = u;
}
static NTSTATUS memory(void *p)
{
    struct memory_args *a = p;
    @autoreleasepool {
        if (!device) return 0;
        atomic_store(&governor_target, a->target);
        a->allocated = device.currentAllocatedSize;
        a->working_set = device.recommendedMaxWorkingSetSize;
        if (a->target && a->allocated > a->target) prune_empty_tex_heaps();
        a->pruned = atomic_load(&pruned_bytes);
        if (a->detail) {
            os_unfair_lock_lock(&tex_heap_lock);
            pool_bytes_locked(tex_heaps, &a->tex, &a->tex_used);
            pool_bytes_locked(rt_heaps, &a->rt, &a->rt_used);
            os_unfair_lock_unlock(&tex_heap_lock);
            os_unfair_lock_lock(&buf_heap_lock);
            pool_bytes_locked(buf_heaps, &a->buf, &a->buf_used);
            os_unfair_lock_unlock(&buf_heap_lock);
        }
    }
    return 0;
}

// 21: the title's alias pool as a placement heap (VICTORY_METAL_ALIAS_SHARE=1, victory-gpu metal/poolheap.rs). By `op`:
// 0: the size and alignment a private texture of the description takes in a heap (`size`, `align` out; size 0: not
//    one a heap can hold);
// 1: a private placement heap of `size` bytes, made resident (`handle` out), given back when its handle and the
//    handles of every texture in it are released;
// 2: a texture of the description placed in `heap` at `offset` (`handle`, `resource_id` out). Metal has two textures
//    whose ranges overlap share that memory ("implicitly aliased"): what one holds is undefined once the other is
//    written. The caller keeps the offset on `align` and the range inside the heap.
struct placed_args { u64 op, heap, offset, size, align, type, format, width, height, depth, layers, levels, samples, usage, ok, handle, resource_id; };
static NTSTATUS placed(void *p)
{
    struct placed_args *a = p;
    @autoreleasepool {
        if (!device) return 0;
        if (a->op == 1) {
            MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
            hd.type = MTLHeapTypePlacement;
            hd.storageMode = MTLStorageModePrivate;
            hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
            hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
            hd.size = a->size;
            id<MTLHeap> h = [device newHeapWithDescriptor:hd];
            if (!h) return 0;
            h.label = @"alias pool";
            atomic_fetch_add(&placed_heaps, 1);
            atomic_fetch_add(&placed_heap_bytes, (long long)h.size);
            make_resident(h);
            a->size = h.size;
            a->handle = hand_out(h);
            a->ok = 1;
            return 0;
        }
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = (MTLTextureType)a->type;
        d.pixelFormat = (MTLPixelFormat)a->format;
        d.width = a->width;
        d.height = a->height;
        d.depth = a->depth ? a->depth : 1;
        d.arrayLength = a->layers ? a->layers : 1;
        d.mipmapLevelCount = a->levels ? a->levels : 1;
        d.sampleCount = a->samples ? a->samples : 1;
        d.usage = (MTLTextureUsage)a->usage;
        d.storageMode = MTLStorageModePrivate;
        d.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        MTLSizeAndAlign sa = [device heapTextureSizeAndAlignWithDescriptor:d];
        a->size = sa.size;
        a->align = sa.align;
        if (a->op == 0) { a->ok = sa.size != 0; return 0; }
        if (a->op != 2 || !a->heap || sa.size == 0 || sa.align == 0) return 0;
        id<MTLHeap> h = OBJ(a->heap);
        if (h.type != MTLHeapTypePlacement || a->offset % sa.align || a->offset + sa.size > h.size) return 0;
        id<MTLTexture> t = [h newTextureWithDescriptor:d offset:a->offset];
        if (!t) return 0;
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// 9: a texture, made resident. `usage` and `storage` are MTLTextureUsage and
// MTLStorageMode values; `resource_id` is its gpuResourceID for heap entries.
struct texture_args { u64 type, format, width, height, depth, layers, levels, samples, usage, storage, ok, handle, resource_id; };

static NTSTATUS make_texture(void *p)
{
    struct texture_args *a = p;
    @autoreleasepool {
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = (MTLTextureType)a->type;
        d.pixelFormat = (MTLPixelFormat)a->format;
        d.width = a->width;
        d.height = a->height;
        d.depth = a->depth ? a->depth : 1;
        d.arrayLength = a->layers ? a->layers : 1;
        d.mipmapLevelCount = a->levels ? a->levels : 1;
        d.sampleCount = a->samples ? a->samples : 1;
        d.usage = (MTLTextureUsage)a->usage;
        d.storageMode = (MTLStorageMode)a->storage;
        d.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        id<MTLTexture> t = nil;
        int pooled = 0;
        if (a->storage == MTLStorageModePrivate) {
            t = alloc_private_texture(d);
            pooled = (t != nil);
        }
        if (!t) t = [device newTextureWithDescriptor:d];
        if (!t) return 0;
        if (!pooled) { make_resident(t); atomic_fetch_add(&mem_tex, (long long)t.allocatedSize); }
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// 10: a sampler that heaps can hold. Filters, address modes and the compare
// function are MTLSampler* values; LOD clamps are float bits.
struct sampler_args { u64 min, mag, mip, u, v, w, compare, anisotropy, lod_min, lod_max, border, normalized, ok, handle, resource_id; };
static NTSTATUS make_sampler(void *p)
{
    struct sampler_args *a = p;
    @autoreleasepool {
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        d.minFilter = (MTLSamplerMinMagFilter)a->min;
        d.magFilter = (MTLSamplerMinMagFilter)a->mag;
        d.mipFilter = (MTLSamplerMipFilter)a->mip;
        d.sAddressMode = (MTLSamplerAddressMode)a->u;
        d.tAddressMode = (MTLSamplerAddressMode)a->v;
        d.rAddressMode = (MTLSamplerAddressMode)a->w;
        d.compareFunction = (MTLCompareFunction)a->compare;
        d.maxAnisotropy = a->anisotropy ? a->anisotropy : 1;
        float lod_min, lod_max;
        uint32_t bits = (uint32_t)a->lod_min;
        memcpy(&lod_min, &bits, 4);
        bits = (uint32_t)a->lod_max;
        memcpy(&lod_max, &bits, 4);
        d.lodMinClamp = lod_min;
        d.lodMaxClamp = lod_max;
        d.borderColor = (MTLSamplerBorderColor)a->border;
        d.normalizedCoordinates = a->normalized != 0;
        d.supportArgumentBuffers = YES;
        id<MTLSamplerState> s = [device newSamplerStateWithDescriptor:d];
        if (!s) return 0;
        a->resource_id = s.gpuResourceID._impl;
        a->handle = hand_out(s);
        a->ok = 1;
    }
    return 0;
}

// 11: copies bytes between PE memory and a region of a shared texture on the
// CPU: `write` 1 uploads from `memory`, 0 reads into it. For tests and shots;
// the GPU must not be using the texture.
struct region_args { u64 texture, write, level, slice, x, y, z, width, height, depth, memory, row_bytes, image_bytes, ok; };
static NTSTATUS texture_region(void *p)
{
    struct region_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLRegion r = MTLRegionMake3D(a->x, a->y, a->z, a->width, a->height, a->depth ? a->depth : 1);
        if (a->write)
            [t replaceRegion:r mipmapLevel:a->level slice:a->slice withBytes:(const void *)(uintptr_t)a->memory
                 bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes];
        else
            [t getBytes:(void *)(uintptr_t)a->memory bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes
                fromRegion:r mipmapLevel:a->level slice:a->slice];
        a->ok = 1;
    }
    return 0;
}

// 14: a view of a texture in another format, type, range of levels and
// slices, or channel order (`swizzle`: MTLTextureSwizzle red, green, blue,
// alpha in bytes 0-3; 0 keeps the identity).
struct view_args { u64 texture, format, type, level, levels, slice, slices, swizzle, ok, handle, resource_id; };
static NTSTATUS make_view(void *p)
{
    struct view_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLTextureSwizzleChannels s = MTLTextureSwizzleChannelsDefault;
        if (a->swizzle)
            s = MTLTextureSwizzleChannelsMake(a->swizzle & 0xff, a->swizzle >> 8 & 0xff, a->swizzle >> 16 & 0xff, a->swizzle >> 24 & 0xff);
        id<MTLTexture> v = [t newTextureViewWithPixelFormat:(MTLPixelFormat)a->format textureType:(MTLTextureType)a->type
                                                     levels:NSMakeRange(a->level, a->levels)
                                                     slices:NSMakeRange(a->slice, a->slices)
                                                    swizzle:s];
        if (!v) return 0;
        a->resource_id = v.gpuResourceID._impl;
        a->handle = hand_out(v);
        a->ok = 1;
    }
    return 0;
}

// 15: a typed buffer view: a texture buffer of `width` texels of `format`
// over `buffer` from byte `offset` (16-byte aligned), read and written by
// shaders. The converter takes a typed view's heap entry as {address,
// the texture buffer's resource id, length}; it applies no element offset
// of its own, so the view starts where the title's does.
struct buffer_view_args { u64 buffer, offset, width, format, bytes_per_texel, ok, handle, resource_id; };
static NTSTATUS make_buffer_view(void *p)
{
    struct buffer_view_args *a = p;
    @autoreleasepool {
        id<MTLBuffer> b = OBJ(a->buffer);
        MTLTextureDescriptor *d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:(MTLPixelFormat)a->format
                                                                                         width:a->width
                                                                               resourceOptions:b.resourceOptions
                                                                                         usage:MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite];
        id<MTLTexture> t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        if (!t) return 0;
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// Shared buffer heap pool for PhysicalHeap sections <= 32 MiB (64 KiB aligned),
// keeping the residency set small even when the title allocates many small
// physical-page sections.
static const NSUInteger BUF_HEAP_BYTES = 256ull << 20;
static const NSUInteger BUF_HEAP_MAX_ALLOC = 32ull << 20;

// 16: allocates a shared, untracked Metal buffer of `len` bytes (zeroed) for
// backing a physical-page section, made resident (directly or via its heap).
// With `ok` 2 on the way in (VICTORY_METAL_ALIAS_LAZY, as call 4 has it for wraps): a buffer of its own, in no
// heap and not resident, so that a page of it nothing writes does not exist; call 17 makes it resident.
struct new_buffer_args { u64 len, ok, handle, gpu, cpu; };
static NTSTATUS make_buffer(void *p)
{
    struct new_buffer_args *a = p;
    @autoreleasepool {
        if (a->len == 0) return 0;
        int deferred = a->ok == 2;
        a->ok = 0;
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b = nil;
        int pooled = 0;
        // Suballocate 64 KiB-multiple sections up to 32 MiB from 256 MiB shared
        // heaps; verify 16 KiB page alignment required by mach_vm_remap.
        if (!deferred && a->len <= BUF_HEAP_MAX_ALLOC && (a->len & 0xffffull) == 0) {
            MTLSizeAndAlign sa = [device heapBufferSizeAndAlignWithLength:a->len options:opts];
            if (sa.size > 0 && sa.size <= BUF_HEAP_BYTES) {
                os_unfair_lock_lock(&buf_heap_lock);
                if (!buf_heaps) buf_heaps = [NSMutableArray new];
                NSUInteger count = buf_heaps.count;
                for (NSUInteger k = 0; k < count; k++) {
                    id<MTLHeap> h = buf_heaps[k];
                    if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                            break;
                        }
                    }
                }
                if (!b) {
                    { NSUInteger kp[3]; keep_heaps(kp); prune_heap_pool_locked(buf_heaps, kp[2]); }
                    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
                    hd.type = MTLHeapTypeAutomatic;
                    hd.storageMode = MTLStorageModeShared;
                    hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
                    hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    hd.size = BUF_HEAP_BYTES;
                    id<MTLHeap> h = [device newHeapWithDescriptor:hd];
                    if (h) {
                        make_resident(h);
                        [buf_heaps addObject:h];
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                        }
                    }
                }
                os_unfair_lock_unlock(&buf_heap_lock);
            }
        }
        if (pooled) {
            // Reused heap regions are not guaranteed zeroed by Metal.
            memset(b.contents, 0, a->len);
        } else {
            b = [device newBufferWithLength:a->len options:opts];
            if (!b) return 0;
            atomic_fetch_add(&mem_buf, (long long)a->len);
            if (!deferred) make_resident(b);
        }
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->cpu = (u64)(uintptr_t)b.contents;
        a->ok = 1;
    }
    return 0;
}

// VICTORY_METAL_CPU_TIMES=1: the time every call into this library takes on the calling thread, summed per
// entry and printed every 5 s with the call counts (threads overlap, so the sums can pass the wall time).
// For finding where a frame's CPU time goes when the GPU time does not explain it; off by default.
#define CT_N 19
static const char *const ct_names[CT_N] = { "init", "nop", "layer", "present", "wrap", "release", "pipeline", "submit", "wait", "texture", "sampler",
    "tex_region", "graphics", "depth", "view", "buffer_view", "buffer", "resident", "panel" };
static _Atomic u64 ct_ns[CT_N], ct_calls[CT_N], ct_last;
static int ct_on(void)
{
    static int on = -1;
    if (on < 0) on = getenv("VICTORY_METAL_CPU_TIMES") != NULL;
    return on;
}
static void ct_note(int i, u64 ns)
{
    atomic_fetch_add(&ct_ns[i], ns);
    atomic_fetch_add(&ct_calls[i], 1);
    u64 now = now_ns(), last = atomic_load(&ct_last);
    if (!last) { atomic_compare_exchange_strong(&ct_last, &last, now); return; }
    if (now - last < 5000000000ull || !atomic_compare_exchange_strong(&ct_last, &last, now)) return;
    char line[2048]; int n = snprintf(line, sizeof line, "victory_metal: cpu in calls (5 s):");
    for (int k = 0; k < CT_N; k++) {
        u64 t = atomic_exchange(&ct_ns[k], 0), c = atomic_exchange(&ct_calls[k], 0);
        if (c && k != 8 && n < (int)sizeof line - 60) n += snprintf(line + n, sizeof line - n, " %s %llu ms/%llu", ct_names[k], t / 1000000, c);
        else if (c && k == 8 && n < (int)sizeof line - 60) n += snprintf(line + n, sizeof line - n, " (wait %llu ms/%llu)", t / 1000000, c);
    }
    n += snprintf(line + n, sizeof line - n, " | wrap split: protect %llu ms newbuffer %llu ms resident %llu ms",
                  atomic_exchange(&wrap_split_ns[0], 0) / 1000000, atomic_exchange(&wrap_split_ns[1], 0) / 1000000, atomic_exchange(&wrap_split_ns[2], 0) / 1000000);
    n += snprintf(line + n, sizeof line - n, " | residency: lock wait %llu ms/%llu add %llu ms/%llu commit %llu ms/%llu bg commit %llu ms/%llu",
                  atomic_exchange(&rs_ns[0], 0) / 1000000, atomic_exchange(&rs_n[0], 0), atomic_exchange(&rs_ns[1], 0) / 1000000, atomic_exchange(&rs_n[1], 0),
                  atomic_exchange(&rs_ns[2], 0) / 1000000, atomic_exchange(&rs_n[2], 0),
                  atomic_exchange(&rs_ns[3], 0) / 1000000, atomic_exchange(&rs_n[3], 0));
    n += snprintf(line + n, sizeof line - n, " | dispatches %llu barriers sent %llu skipped %llu at a pipeline change %llu",
                  atomic_exchange(&disp_n, 0), atomic_exchange(&bar_sent, 0), atomic_exchange(&bar_skipped, 0), atomic_exchange(&bar_auto, 0));
    n += snprintf(line + n, sizeof line - n, " | indirect dispatches: direct %llu clamped %llu in %llu clamp batches, %llu encoders ended for a direct one",
                  atomic_exchange(&ind_direct, 0), atomic_exchange(&ind_clamped, 0), atomic_exchange(&ind_clamp_batches, 0), atomic_exchange(&ind_direct_splits, 0));
    n += snprintf(line + n, sizeof line - n, " | encoders: compute %llu blit %llu (copy %llu fill %llu upload %llu copytex %llu download %llu clearuav %llu)",
                  atomic_exchange(&enc_compute, 0), atomic_exchange(&enc_blit, 0), atomic_exchange(&cmd_copy, 0), atomic_exchange(&cmd_fill, 0),
                  atomic_exchange(&cmd_upload, 0), atomic_exchange(&cmd_copytex, 0), atomic_exchange(&cmd_download, 0), atomic_exchange(&cmd_clearuav, 0));
    n += snprintf(line + n, sizeof line - n, " | passes %llu adjacent %llu same-targets %llu mergeable %llu (barrier between %llu: same-targets %llu mergeable %llu)",
                  atomic_exchange(&bp_passes, 0), atomic_exchange(&bp_pairs, 0), atomic_exchange(&bp_same, 0), atomic_exchange(&bp_merge, 0), atomic_exchange(&bp_bar, 0),
                  atomic_exchange(&bp_bar_same, 0), atomic_exchange(&bp_bar_merge, 0));
    n += snprintf(line + n, sizeof line - n, " | gpu busy %llu ms idle %llu ms (gaps>1ms %llu ms/%llu) in %llu CBs",
                  atomic_exchange(&gap_busy_ns, 0) / 1000000, atomic_exchange(&gap_idle_ns, 0) / 1000000,
                  atomic_exchange(&gap_big_ns, 0) / 1000000, atomic_exchange(&gap_big_n, 0), atomic_exchange(&gap_cbs, 0));
    fprintf(stderr, "%s\n", line);
}
// VICTORY_METAL_COMMIT_LOG=1 (with VICTORY_METAL_HITCH_MS): a line for each call of 5 ms or more but the wait for a
// serial (its number, ms, when it ended in the commits' clock, its thread), to set beside the long commits.
static int call_log_on(void)
{
    static int on = -1;
    if (on < 0) on = commit_lines_on() && getenv("VICTORY_METAL_COMMIT_LOG") != NULL;
    return on;
}
#define CT(i, fn) static NTSTATUS fn##_ct(void *p) { int lg = call_log_on(); if (!ct_on() && !lg) return fn(p); u64 t = now_ns(); NTSTATUS r = fn(p); \
    u64 d = now_ns() - t; if (ct_on()) ct_note(i, d); \
    if (lg && i != 8 && d >= 5000000ull) fprintf(stderr, "victory_metal: call %d %.2f %.2f %u\n", i, d / 1e6, tl_now() * 1e3, pthread_mach_thread_np(pthread_self())); \
    return r; }
CT(0, init) CT(1, nop) CT(2, make_layer) CT(3, present) CT(4, wrap) CT(5, release_handle) CT(6, make_pipeline) CT(7, submit) CT(8, wait_serial)
CT(9, make_texture) CT(10, make_sampler) CT(11, texture_region) CT(12, make_graphics) CT(13, make_depth) CT(14, make_view) CT(15, make_buffer_view)
CT(16, make_buffer) CT(17, resident) CT(18, panel)

struct thread_qos_args {
    u64 qos_class;
    u64 relative;
    u64 rt_period_ns;
    u64 rt_comp_ns;
    u64 rt_constraint_ns;
    u64 ok;
    u64 qos_rc;
    u64 rt_kr;
};

static NTSTATUS set_thread_qos(void *p)
{
    struct thread_qos_args *a = p;
    int rc = pthread_set_qos_class_self_np((qos_class_t)a->qos_class, (int)(int64_t)a->relative);
    a->qos_rc = (u64)(int64_t)rc;
    a->rt_kr = 0;
    int ok = (rc == 0);
    if (a->rt_period_ns > 0) {
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        double ns_to_abs = (double)tb.denom / (double)tb.numer;
        thread_time_constraint_policy_data_t tc;
        tc.period = (uint32_t)((double)a->rt_period_ns * ns_to_abs);
        tc.computation = (uint32_t)((double)a->rt_comp_ns * ns_to_abs);
        tc.constraint = (uint32_t)((double)a->rt_constraint_ns * ns_to_abs);
        tc.preemptible = 1;
        kern_return_t kr = thread_policy_set(
            mach_thread_self(),
            THREAD_TIME_CONSTRAINT_POLICY,
            (thread_policy_t)&tc,
            THREAD_TIME_CONSTRAINT_POLICY_COUNT
        );
        a->rt_kr = (u64)(int64_t)kr;
        if (kr == KERN_SUCCESS) ok = 1;
    } else if (!ok) {
        thread_precedence_policy_data_t prec;
        prec.importance = 31;
        kern_return_t kr = thread_policy_set(
            mach_thread_self(),
            THREAD_PRECEDENCE_POLICY,
            (thread_policy_t)&prec,
            THREAD_PRECEDENCE_POLICY_COUNT
        );
        a->rt_kr = (u64)(int64_t)kr;
        if (kr == KERN_SUCCESS) ok = 1;
    }
    a->ok = ok ? 1 : 0;
    return 0;
}

// 22: Metal acceleration structures (VICTORY_METAL_RT, crates/victory-gpu/src/metal/rt.rs). Original Mac work.
//   op 0: the sizes of `count` descriptions at `descs` (struct rt_desc each: a bottom level's `count` geometries of
//         RT_GEOMETRY_WORDS words at `geometries`, or a top level of at most `count` indirect instances): the
//         structure's bytes, its build's scratch and a refit's scratch. `ok` 0 on a device with no ray tracing.
//   op 1: a structure of `size` bytes, of its own (in no heap) and resident: `handle` and its `resource_id`, which an
//         indirect instance or a shader's header names it by. It is released by entry 5 like any handle.
struct rt_desc { u64 top, count, geometries, usage, size, scratch, refit_scratch; };
struct structure_args { u64 op, count, descs, size, ok, handle, resource_id; };
static NTSTATUS structure(void *p)
{
    struct structure_args *a = p;
    a->ok = 0;
    @autoreleasepool {
        if (!device || !device.supportsRaytracing) return 0;
        if (a->op == 0) {
            struct rt_desc *d = (struct rt_desc *)(uintptr_t)a->descs;
            for (u64 i = 0; i < a->count; i++) {
                MTLAccelerationStructureDescriptor *desc = d[i].top
                    ? (MTLAccelerationStructureDescriptor *)rt_top(0, 0, 0, 0, d[i].count, d[i].usage)
                    : (MTLAccelerationStructureDescriptor *)rt_bottom((const u64 *)(uintptr_t)d[i].geometries, d[i].count, d[i].usage | 0x200, 0);
                MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:desc];
                d[i].size = sizes.accelerationStructureSize;
                d[i].scratch = sizes.buildScratchBufferSize;
                d[i].refit_scratch = sizes.refitScratchBufferSize;
            }
            a->ok = 1;
        } else if (a->op == 1 && a->size) {
            id<MTLAccelerationStructure> made = [device newAccelerationStructureWithSize:a->size];
            if (!made) return 0;
            make_resident(made);
            a->resource_id = made.gpuResourceID._impl;
            a->handle = hand_out(made);
            a->ok = 1;
        }
    }
    return 0;
}

// 23: the mouse look's input since the last call (`install_mouse_monitor_main`): relative
// motion and scroll summed, buttons held or pressed since (bit 0 left, 1 right, 2 middle), whether the cursor is
// captured; and the click's trackpad pressure (VICTORY_TRACKPAD_PRESSURE): its last pressure 0..1 and stage, and
// `pressure_seen` 1 once this click had a pressure event, `pressure_capable` 1 when its mouse down came from a pressure
// device. `ok` 0 until the window's monitor is in.
struct poll_mouse_args { double dx, dy, scroll_y, pressure; u64 buttons, captured, stage, pressure_seen, pressure_capable, ok; };
static NTSTATUS poll_mouse(void *p)
{
    struct poll_mouse_args *a = p;
    os_unfair_lock_lock(&mouse_lock);
    a->dx = mouse_dx;
    a->dy = mouse_dy;
    a->scroll_y = mouse_scroll_y;
    a->buttons = (u64)(mouse_held | mouse_pressed);
    a->captured = (u64)mouse_captured;
    a->pressure = press_pressure;
    a->stage = (u64)(press_stage > 0 ? press_stage : 0);
    a->pressure_seen = (u64)press_seen;
    a->pressure_capable = (u64)press_capable;
    mouse_dx = 0.0;
    mouse_dy = 0.0;
    mouse_scroll_y = 0.0;
    mouse_pressed = 0;
    os_unfair_lock_unlock(&mouse_lock);
    a->ok = mouse_monitor_installed ? 1 : 0;
    return 0;
}

__attribute__((visibility("default"))) const void *__wine_unix_call_funcs[] = {
    init_ct,
    nop_ct,
    make_layer_ct,
    present_ct,
    wrap_ct,
    release_handle_ct,
    make_pipeline_ct,
    submit_ct,
    wait_serial_ct,
    make_texture_ct,
    make_sampler_ct,
    texture_region_ct,
    make_graphics_ct,
    make_depth_ct,
    make_view_ct,
    make_buffer_view_ct,
    make_buffer_ct,
    resident_ct,
    panel_ct,
    set_thread_qos,
    memory,
    placed,
    structure,
    poll_mouse,
};
OBJC
codesign -s - -f "$so" 2>/dev/null

"$cc" -O2 -shared -o "$dll" -x c - <<'C'
/* The PE side of the Metal bridge: nothing but a module for Wine to bind
   victory_metal.so to. VIctory finds the library's calls through ntdll. */
#include <windows.h>
BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved)
{
    (void)instance; (void)reason; (void)reserved;
    return TRUE;
}
C
# Wine treats a PE file as builtin when "Wine builtin DLL" and a NUL are at
# offset 0x40 (server/mapping.c). That is in the DOS stub, before the PE
# header (its offset is the 32-bit word at 0x3c), which must start at 0x60
# or later for the 32 bytes to fit.
pe=$(od -An -t u4 -j 60 -N 4 "$dll" | tr -d ' ')
[ "$pe" -ge 96 ] || { echo "$dll: PE header at $pe, inside the builtin mark" >&2; exit 1; }
{ printf 'Wine builtin DLL'; head -c 16 /dev/zero; } | dd of="$dll" bs=1 seek=64 conv=notrunc 2>/dev/null
nm -gU "$so" | grep -q ___wine_unix_call_funcs || { echo "$so: no __wine_unix_call_funcs" >&2; exit 1; }
