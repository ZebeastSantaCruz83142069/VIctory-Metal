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

fg_dir="$(cd "$(dirname "$0")/framegen" && pwd)"
fg_source="$(mktemp "${TMPDIR:-/tmp}/victory-metal.XXXXXXXX")"
trap 'rm -f "$fg_source"' EXIT
trap 'exit 1' HUP INT TERM
sh "$fg_dir/emit.sh" head >"$fg_source"
cat >>"$fg_source" <<'OBJC'
#define FG_BRIDGE_PRESENT 1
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
#import <objc/runtime.h>
#import <objc/message.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <math.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <os/lock.h>
#include <sys/time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef uint32_t NTSTATUS;
typedef uint64_t u64;

// Raised whenever an entry, an argument struct or a stream command changes.
#define ABI 30

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLSharedEvent> event;
static bool pipeline_labels;
// Every resource is untracked, so Metal orders nothing by itself: every
// encoder waits for this fence when it starts and updates it when it ends,
// which keeps all work on the queue in order (to be relaxed later).
static id<MTLFence> fence;
// VICTORY_METAL_RELAX_FENCE=1 (rf_begin): a ring of fences, one per encoder, beside `fence`. All of it is used
// under submit_lock.
#define RF_N 32
static id<MTLFence> rf_fence[RF_N];
static u64 rf_seq, rf_relaxed, rf_full;
static int rf_unjoined[8], rf_unjoined_n;     // encoders `fence` no longer stands for (a relaxed pass ran beside them)
static int rf_last_slot = -1, rf_last_kind = -1, rf_last_known; // the newest encoder: its slot, kind, waits complete
static int rf_last_waits[9], rf_last_waits_n;   // the slots it waited on
static int rf_enc_in_cb;                      // encoders begun in the command buffer being encoded
static int rf_bar;                            // a title barrier since the newest encoder began
static int rf_c_dep;                          // the open compute encoder holds bridge work for what follows
static int rf_split_pending;                  // =2: the next compute encoder (a pass's clamp) runs beside the one before
static int rf_last_split;                     // the newest encoder is such a clamp encoder
static int rf_present_since;                  // a present since the newest encoder (whose fence it then stands for)
static u64 rf_no_bar, rf_no_dep, rf_no_known, rf_no_room, rf_split, rf_chain; // why a pass after compute waited, =2
// =3: a render pass right after a render pass, with no title barrier between and no attachment in common with it or
// with an unjoined pass, runs beside it too. The attachments' base objects (texture, its parent, or the buffer under
// it) of each ring slot's render pass; compute and blit slots hold none.
static uintptr_t rf_att[RF_N][10];
static int rf_att_n[RF_N];
static u64 rf_relaxed_rr, rf_rr_bar, rf_rr_shared;
// A title barrier inside the pass being begun: its draws after the barrier may read what any earlier encoder wrote, so
// it waits for all of them (every mode). =4: the open compute encoder runs beside the render pass before it (title
// work only; a barrier or bridge work ends it).
static int rf_force_full, rf_c_relaxed;
static u64 rf_pass_bar, rf_relaxed_rc, rf_rc_ended;
// VICTORY_METALFX_FG: MetalFX frame interpolation is on and this Mac has it.
static int mfx_fg_enabled;
static bool shadow_visibility_enabled;
static _Atomic u64 shadow_latest_present;
static id<MTLResidencySet> residency;
static os_unfair_lock residency_lock = OS_UNFAIR_LOCK_INIT;
static int residency_dirty;
// VICTORY_METAL_FREE_AFTER_COMMIT=1 (8 Dec, off by default): a standalone buffer or texture taken out of the residency
// set stays alive until the commit that removes it. Freed at once, its range can go to the next allocation of its
// size (the frame generation snapshots, made and freed every frame) before that commit, and the commit then unmaps the
// new one: the "render 1024x576" page faults inside a 1024x576 snapshot of vbfg99, vbctaa-midpoints, vbqp-def and
// vbfgd-on3 (7-8 Dec). Under residency_lock.
static NSMutableArray *free_after_commit;
static _Atomic u64 free_after_commit_held;
// VICTORY_METAL_FREE_AFTER_COMMIT=2 (8 Dec): as 1, and a released allocation leaves the residency set only once every
// command buffer submitted before the release has completed (=3: and 64 more command buffers, a few frames, as a
// quarantine against stale descriptors). Command buffers here hold unretained references, so removing an allocation
// at the release took it out of residency while work already sent could still read it: the title's "render #7
// 1024x576" page faults kept coming with =1 (vbfg30-flow 8 Dec), and after one macOS ignores every submission.
static int free_after_commit_mode;
static NSMutableArray *release_wait;       // waiting for the GPU, under residency_lock
static u64 *release_wait_serial;           // the serial each one waits for, same order
static NSUInteger release_wait_cap;
static _Atomic u64 release_waited;
static int free_after_commit_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("VICTORY_METAL_FREE_AFTER_COMMIT");
        on = e && strcmp(e, "0") != 0;
        if (on) {
            int m = atoi(e);
            free_after_commit_mode = m >= 2 && m <= 3 ? m : 1;
            fprintf(stderr, "victory_metal: VICTORY_METAL_FREE_AFTER_COMMIT=%d: allocations taken out of the residency set are freed after the commit that removes them%s\n",
                    free_after_commit_mode, free_after_commit_mode == 2 ? "; released ones leave it once the work submitted before the release is done" :
                    free_after_commit_mode == 3 ? "; released ones leave it 64 command buffers after the work submitted before the release is done" : "");
        }
    }
    return on;
}
// After removeAllocation, under residency_lock.
static void hold_until_commit_locked(id object)
{
    if (!object || !free_after_commit_on()) return;
    if (!free_after_commit) free_after_commit = [NSMutableArray new];
    [free_after_commit addObject:object];
    atomic_fetch_add(&free_after_commit_held, 1);
}
// After [residency commit], under residency_lock.
static void free_committed_locked(void)
{
    if (free_after_commit.count) [free_after_commit removeAllObjects];
}
// Metal IR (converted MTLLibrary + reflection) and MTLBinaryArchive disk cache.
static NSString *ir_cache_dir;
static NSString *archive_path;
static NSMutableDictionary<NSString *, NSArray *> *ir_cache;
static os_unfair_lock ir_cache_lock = OS_UNFAIR_LOCK_INIT;
static id<MTLBinaryArchive> binary_archive;
static pthread_rwlock_t archive_lock = PTHREAD_RWLOCK_INITIALIZER;
static dispatch_queue_t archive_save_queue;
static _Atomic u64 archive_dirty_count, archive_save_scheduled;
// Archive misses (a pipeline the archive did not hold, compiled now and added) by kind (compute, render, mesh,
// emulated geometry), saves, and the times of the last miss and of the first one not saved yet.
static _Atomic u64 archive_misses[4], archive_miss_total, archive_saves, archive_last_miss_ns, archive_first_unsaved_ns;
// VICTORY_METAL_ARCHIVE_QUIET=<s>: see mark_archive_dirty.
static double archive_quiet_s;
// VICTORY_METAL_ARCHIVE_SAFE=1. On the M1 Max (applegpu_g13s) a save of an archive holding a render pipeline with no
// fragment function (depth-only passes) fails: "cannot pack .../applegpu_g13s: expecting 'fragment' stage in pipeline
// no. N". After a failed save the archive object holds nothing (the next save that works writes only what was added
// since: vb9-gaps-a 175 -> 34 MB), so that save replaced a 533 MB archive with a few dozen pipelines, and the next run
// compiled ~3,200 pipelines in its first minute of gameplay at 1.6 fps. With the switch, pipelines with no fragment
// function stay out of the archive (they compile in ~0.5 ms from macOS's own shader cache), and a process whose save
// failed saves no more, so the file keeps its last good contents.
static int archive_safe(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_ARCHIVE_SAFE"); on = e && strcmp(e, "0") != 0; }
    return on;
}
static _Atomic int archive_broken;
static _Atomic u64 archive_nofrag;
static int gpu_family;
static id<MTLBuffer> ambient_cells, ambient_points;

static void init_cache(void)
{
    for (gpu_family = 1010; gpu_family > 1001 && ![device supportsFamily:(MTLGPUFamily)gpu_family]; gpu_family--) {}
    ir_cache = [NSMutableDictionary new];
    if (getenv("VICTORY_METAL_NO_CACHE")) return;
    const char *raw = getenv("VICTORY_METAL_CACHE");
    if (!raw || !raw[0]) raw = getenv("VICTORY_CACHE_DIR");
    // Convert Wine Z:\... paths to POSIX /...
    char buf[1024];
    size_t i = 0, o = 0;
    if (raw && (raw[0] == 'Z' || raw[0] == 'z') && raw[1] == ':') i = 2;
    for (; raw && raw[i] && o + 1 < sizeof(buf); i++) buf[o++] = raw[i] == '\\' ? '/' : raw[i];
    buf[o] = 0;
    // Neither names a Mac folder (unset, or a Windows path such as the default
    // %LOCALAPPDATA%\victory\cache that victory.exe uses): keep the cache in
    // ~/Library/Caches/victory-metal rather than none. Without it every start
    // converted and compiled every pipeline again, and pipelines first seen in
    // the world compiled cold mid-frame (hitches).
    if (buf[0] != '/') {
        const char *home = getenv("HOME");
        if (!home || home[0] != '/') return;
        snprintf(buf, sizeof(buf), "%s/Library/Caches/victory-metal", home);
    }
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
    // VICTORY_METAL_ARCHIVE=0: no MTLBinaryArchive (the IR cache stays). On the M1 Max the archive cost more than it
    // saved: its saves failed and emptied it (see VICTORY_METAL_ARCHIVE_SAFE), each save held the archive's write
    // lock for 0.6-11 s while every pipeline creation waited on it (vb9-gaps-a: the first minute of gameplay at
    // 1.6 fps), and macOS's own shader cache already compiles a pipeline seen before in 0.2-1.2 ms (vb11-arwarm, an
    // empty archive: all ~3,900 pipelines made before the world came up).
    const char *use_archive = getenv("VICTORY_METAL_ARCHIVE");
    if (use_archive && strcmp(use_archive, "0") == 0) {
        archive_path = nil;
        fprintf(stderr, "victory_metal: binary archive off (VICTORY_METAL_ARCHIVE=0)\n");
        return;
    }
    archive_save_queue = dispatch_queue_create("victory.metal.archive_save", DISPATCH_QUEUE_SERIAL);
    const char *quiet = getenv("VICTORY_METAL_ARCHIVE_QUIET");
    archive_quiet_s = quiet ? atof(quiet) : 0;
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

static u64 now_ns(void);

// A save serializes the whole archive (530 MB on 2 Dec 2026) under the write lock, so every pipeline creation waits
// for it (each one looks the archive up under the read lock), and Metal leaves a 100-350 MB staging folder in
// com.apple.gpuarchiver under the process's cache folder that nothing removes when the game is killed. One line
// per save says how many pipelines it added, how long the lock was held and the file's size.
static void save_archive_now(void)
{
    if (!binary_archive || !archive_path) return;
    if (archive_safe() && atomic_load(&archive_broken)) return;
    u64 dirty = atomic_exchange(&archive_dirty_count, 0);
    if (!dirty) return;
    NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d", archive_path, (int)getpid()];
    NSURL *tmp_url = [NSURL fileURLWithPath:tmp];
    NSError *err = nil;
    u64 t0 = now_ns();
    pthread_rwlock_wrlock(&archive_lock);
    u64 t1 = now_ns();
    BOOL ok = [binary_archive serializeToURL:tmp_url error:&err];
    pthread_rwlock_unlock(&archive_lock);
    u64 t2 = now_ns();
    if (ok) {
        rename(tmp.UTF8String, archive_path.UTF8String);
    } else {
        unlink(tmp.UTF8String);
    }
    struct stat st;
    double mb = stat(archive_path.UTF8String, &st) == 0 ? st.st_size / 1048576.0 : -1;
    fprintf(stderr, "victory_metal: archive save %llu: %llu new pipelines, lock wait %.0f ms, held %.0f ms, %s, %.0f MB "
            "(misses so far: compute %llu, render %llu, mesh %llu, geometry %llu; kept out with no fragment stage %llu)\n",
            atomic_fetch_add(&archive_saves, 1) + 1, dirty, (t1 - t0) / 1e6, (t2 - t1) / 1e6,
            ok ? "saved" : err.localizedDescription.UTF8String ?: "FAILED", mb,
            atomic_load(&archive_misses[0]), atomic_load(&archive_misses[1]), atomic_load(&archive_misses[2]),
            atomic_load(&archive_misses[3]), atomic_load(&archive_nofrag));
    if (!ok && archive_safe()) {
        atomic_store(&archive_broken, 1);
        fprintf(stderr, "victory_metal: archive saves stop for this run (VICTORY_METAL_ARCHIVE_SAFE): the file keeps its last good contents\n");
    }
}

// VICTORY_METAL_ARCHIVE_SAFE: whether a render pipeline goes through the archive (one with no fragment function
// does not).
static int use_binary_archive(void);
static int archive_takes(id<MTLFunction> fragment)
{
    if (!use_binary_archive()) return 0;
    if (fragment || !archive_safe()) return 1;
    atomic_fetch_add(&archive_nofrag, 1);
    return 0;
}

// VICTORY_METAL_ARCHIVE_QUIET: runs on archive_save_queue; saves once no miss has come for the quiet time, or once the
// oldest unsaved miss is 6 quiet times old, else checks again when the sooner of the two is due.
static void archive_quiet_check(void)
{
    u64 quiet = (u64)(archive_quiet_s * 1e9), now = now_ns();
    u64 last = atomic_load(&archive_last_miss_ns), first = atomic_load(&archive_first_unsaved_ns);
    if (now - last < quiet && now - first < 6 * quiet) {
        u64 wait = quiet - (now - last), cap = 6 * quiet - (now - first);
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(wait < cap ? wait : cap)), archive_save_queue, ^{
            archive_quiet_check();
        });
        return;
    }
    save_archive_now();
    atomic_store(&archive_save_scheduled, 0);
}

static u64 fnv_bytes(u64 ptr, u64 len, u64 h)
{
    for (u64 i = 0; ptr && i < len; i++) h = (h ^ ((const unsigned char *)(uintptr_t)ptr)[i]) * 1099511628211ull;
    return h;
}

// A pipeline missed the archive: it was compiled at t0..now and added. The first 24 misses of a process are logged
// with the FNV-1a of their DXIL (the first stage's, then the fragment's) and their compile time: a warm run should
// have none, and the same hashes in every run would mean the archive never keeps them.
// Default saves: 8 s after a miss, or at once at 128 unsaved. VICTORY_METAL_ARCHIVE_QUIET=<s>: once no miss has come
// for <s> seconds (at the latest 6 x <s> after the first unsaved one), so a burst of misses costs one save at its end.
static void mark_archive_dirty(int kind, u64 dxil, u64 len, u64 dxil2, u64 len2, u64 t0)
{
    static const char *names[4] = {"compute", "render", "mesh", "geometry"};
    u64 now = now_ns();
    atomic_fetch_add(&archive_misses[kind & 3], 1);
    u64 total = atomic_fetch_add(&archive_miss_total, 1);
    if (total < 24)
        fprintf(stderr, "victory_metal: archive miss %llu: %s pipeline fnv %016llx compiled in %.1f ms\n", total + 1,
                names[kind & 3], fnv_bytes(dxil2, len2, fnv_bytes(dxil, len, 1469598103934665603ull)), (now - t0) / 1e6);
    atomic_store(&archive_last_miss_ns, now);
    u64 n = atomic_fetch_add(&archive_dirty_count, 1) + 1;
    if (n == 1) atomic_store(&archive_first_unsaved_ns, now);
    if (!archive_save_queue) return;
    if (archive_quiet_s > 0) {
        if (atomic_exchange(&archive_save_scheduled, 1) == 0)
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(archive_quiet_s * 1e9)), archive_save_queue, ^{
                archive_quiet_check();
            });
        return;
    }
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
static _Atomic u64 last_serial;
// VICTORY_METAL_RETIRE_HEAPS (prune_heap_pool_locked): heaps to free after the next residency commit, under
// residency_lock; reap_heaps moves them there.
static NSMutableArray *heap_free_after_commit;
static void reap_heaps(void);
// PE memory: the last serial the GPU finished, and how many command buffers
// ended in an error.
static _Atomic u64 *completion_word;
// VICTORY_METAL_DONE_ORDER (default 5): what counts as done. On one queue a command buffer committed later
// (compute or blit only) can finish on the GPU and signal the shared event while an earlier one (a long render
// pass) still runs - harness agents/claude/tools/faultlab.m mode order: 5 of 5 later ones ended 30-60 ms before
// it, the event already at the last serial - while completed handlers still come in commit order. So
// event.signaledValue >= serial does not mean that serial is done, yet the indirect scratch and TLAB pools reuse
// a slot on it (overwriting arguments a running command buffer still reads), retired buffers and heaps are freed
// on it, and wait_serial's early path moves the completion word (the title's fence payments) to it.
// =1: all of those go by in-order completion (every command buffer up to the serial ran its completed handler).
// =2: nothing changes; reports how often the signalled value ran ahead and how many pool slots it let go early.
// =3: the pools and the retired buffers and heaps go by in-order completion; the title's fences as before (the
// early path): vbnh2 hunts measured =1 and VICTORY_METAL_COMPLETION_EARLY=0 ~10 ms of GPU time a frame slower.
// =5: as =1, but in-order completion is read from the GPU's own signals, not from completed handlers: each command
// buffer also signals ring_ev[serial & 255] with its serial (the queue holds at most 256), so "every serial up to N
// has signalled" needs no handler delay and no chain (a wait for serial - 1 before each signal ordered them but kept
// later command buffers from starting: faultlab order2, 1 of 5 overlapped instead of 5 of 5). wait_serial waits on
// the ring events up to the serial, then moves the completion word.
// Explicit test settings print a line every 10 s while pools are checked.
// Set once during bridge initialization, before any command buffer is submitted.
static int done_order_mode = 5;
static bool done_order_diagnostics;
static _Atomic u64 hd_ring[4096];  // completed serials at serial & 4095 (at most 256 command buffers in flight)
static _Atomic u64 hd_contig;      // every serial up to here has run its completed handler
static _Atomic u64 do_checks, do_ahead, do_ahead_max, do_slots_early;
static void hd_note(u64 serial)
{
    atomic_store(&hd_ring[serial & 4095], serial);
    for (;;) {
        u64 c = atomic_load(&hd_contig);
        if (atomic_load(&hd_ring[(c + 1) & 4095]) != c + 1) break;
        atomic_compare_exchange_weak(&hd_contig, &c, c + 1);
    }
}
static __strong id<MTLSharedEvent> ring_ev[256];  // DONE_ORDER=5: serial s signals ring_ev[s & 255] with s
static _Atomic u64 gpu_contig_v;                    // every serial up to here has signalled its ring event
static u64 gpu_contig(void)
{
    u64 c0 = atomic_load(&gpu_contig_v), c = c0, last = atomic_load(&last_serial);
    while (c < last) {
        id<MTLSharedEvent> e = ring_ev[(c + 1) & 255];
        if (!e || e.signaledValue < c + 1) break;
        c++;
    }
    u64 cur = c0;
    while (cur < c && !atomic_compare_exchange_weak(&gpu_contig_v, &cur, c)) {}
    return c > cur ? c : cur;
}
// The last serial counted done: in-order completion under DONE_ORDER=1, 3 or 5, else the signalled value.
static u64 done_upto(void)
{
    int m = done_order_mode;
    return m == 1 || m == 3 ? atomic_load(&hd_contig) : m == 5 ? gpu_contig() : event.signaledValue;
}
// release_handle, under residency_lock: YES if the allocation now waits for the GPU (FREE_AFTER_COMMIT=2 or 3).
static BOOL release_wait_locked(id object)
{
    if (!object || !free_after_commit_on() || free_after_commit_mode < 2) return NO;
    if (!release_wait) release_wait = [NSMutableArray new];
    NSUInteger n = release_wait.count;
    if (n == release_wait_cap) {
        NSUInteger cap = release_wait_cap ? 2 * release_wait_cap : 256;
        u64 *grown = realloc(release_wait_serial, cap * sizeof(u64));
        if (!grown) return NO;
        release_wait_serial = grown;
        release_wait_cap = cap;
    }
    release_wait_serial[n] = atomic_load(&last_serial) + 1 + (free_after_commit_mode == 3 ? 64 : 0);
    [release_wait addObject:object];
    atomic_fetch_add(&release_waited, 1);
    return YES;
}
// submit, under residency_lock before its commit: the waiting allocations whose work is done leave the residency set
// (and are freed after that commit, as under =1).
static void release_wait_reap_locked(void)
{
    NSUInteger n = release_wait.count;
    if (!n) return;
    u64 done = done_upto();
    NSMutableIndexSet *gone = nil;
    for (NSUInteger i = 0; i < n; i++) {
        if (release_wait_serial[i] > done) continue;
        id object = release_wait[i];
        [residency removeAllocation:object];
        hold_until_commit_locked(object);
        if (!gone) gone = [NSMutableIndexSet new];
        [gone addIndex:i];
    }
    if (!gone) return;
    residency_dirty = 1;
    NSUInteger k = 0;
    for (NSUInteger i = 0; i < n; i++)
        if (![gone containsIndex:i]) release_wait_serial[k++] = release_wait_serial[i];
    [release_wait removeObjectsAtIndexes:gone];
}
static void done_order_report(void)
{
    static _Atomic u64 last_ns;
    u64 now = now_ns(), last = atomic_load(&last_ns);
    if (now - last < 10000000000ull || !atomic_compare_exchange_strong(&last_ns, &last, now)) return;
    fprintf(stderr, "victory_metal: done order (VICTORY_METAL_DONE_ORDER=%d): at %llu of %llu pool checks the signalled value "
            "was ahead of in-order completion (by up to %llu serials); pool slots it counted done while their command buffer "
            "still ran: %llu (%s)\n", done_order_mode, (unsigned long long)atomic_load(&do_ahead),
            (unsigned long long)atomic_load(&do_checks), (unsigned long long)atomic_load(&do_ahead_max),
            (unsigned long long)atomic_load(&do_slots_early), done_order_mode == 2 ? "reused" : "held back");
}
// VICTORY_METAL_CPU_TIMES=1: GPU busy time and the idle gaps between one command buffer's end and the next one's start.
static os_unfair_lock gap_lock = OS_UNFAIR_LOCK_INIT;
static double gap_last_end;
static _Atomic u64 gap_busy_ns, gap_idle_ns, gap_big_ns, gap_big_n, gap_cbs;
// Barriers the title asked for inside compute encoders: sent / left out (VICTORY_METAL_SERIAL_NO_BARRIER), and dispatches.
static _Atomic u64 bar_sent, bar_skipped, disp_n, rbar_sent;  // rbar_sent: title barriers sent inside a render pass
static _Atomic u64 render_args_reused;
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
// VICTORY_METAL_AB=<seconds>: an A/B within one run. Every <seconds> (at a present, under submit_lock, where the
// relaxed fences' unjoined encoders have just been joined) the switches that ask ab_keep() turn off or back on as set
// (RELAX_FENCE, CLAMP_AHEAD, INDIRECT_BARRIER), and one line gives the phase's presents a second and GPU time a present.
// On a still camera the scene stays put, so on and off phases minutes apart compare what run-to-run noise (about 10 %
// between runs of one setting) hides.
static int ab_state = 1;
static int ab_render_args_only;
static int ab_twins_only;  // VICTORY_METAL_AB=<s>:twins: only the twin switches (NOBOUNDS_AB=1, NOBOUNDS_GFX_AB=1, MESH_MERGE) turn
static int ab_clamp_only;  // VICTORY_METAL_AB=<s>:clamp_ahead: only VICTORY_METAL_CLAMP_AHEAD turns (8 Dec evening)
static int ab_light_only;  // VICTORY_METAL_AB=<s>:light: only the stand-in light's VICTORY_AMBIENT_WIDE, _SHINE and _AIR turn (8 Dec night; AIR 9 Dec)
static int ab_reuse_only;  // VICTORY_METAL_AB=<s>:reuse: only VICTORY_AMBIENT_REUSE turns
static int ab_dic_only;    // VICTORY_METAL_AB=<s>:dic: only VICTORY_METAL_DIRECT_INDIRECT_COMPUTE turns
static int ab_dsort_only;  // VICTORY_METAL_AB=<s>:depth_sort: only VICTORY_METAL_MESH_MERGE_DEPTH_SORT turns
static int ab_depth_buckets_only;
static int ab_cv_merge_only;  // Only the mixed CV and merge path turns.
static _Atomic u64 cv_merge_allowed, cv_merge_excluded;
static u64 ab_t0, ab_presents, ab_gpu0, ab_phase;
static _Atomic u64 ab_gpu_ns;  // GPU time of the completed title command buffers (gpu_word is read and reset elsewhere)
// VICTORY_METAL_NOBOUNDS_AB (defined below): ab_present reports its twin counts each phase.
static int nb_on(void);
static _Atomic u64 nb_made, nb_failed, nb_used;
// VICTORY_METAL_NOBOUNDS_GFX_AB (defined below): ab_present reports its twin counts each phase.
static int nbg_on(void);
static _Atomic u64 nbg_made, nbg_failed, nbg_used;
static int ab_period(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("VICTORY_METAL_AB");
        const char *target = e ? strchr(e, ':') : NULL;
        ab_render_args_only = target && !strcmp(target, ":render_args");
        ab_twins_only = target && !strcmp(target, ":twins");
        ab_clamp_only = target && !strcmp(target, ":clamp_ahead");
        ab_light_only = target && !strcmp(target, ":light");
        ab_reuse_only = target && !strcmp(target, ":reuse");
        ab_dic_only = target && !strcmp(target, ":dic");
        ab_dsort_only = target && !strcmp(target, ":depth_sort");
        ab_depth_buckets_only = target && !strcmp(target, ":depth_buckets");
        ab_cv_merge_only = target && !strcmp(target, ":cv_merge");
        v = e ? atoi(e) : 0;
        if (v < 0) v = 0;
    }
    return v;
}
// Whether an A/B switch keeps the value it was set to now (1) or is off for this phase (0).
static int ab_keep(void) { return !ab_period() || ab_render_args_only || ab_twins_only || ab_clamp_only || ab_light_only || ab_reuse_only || ab_dic_only || ab_dsort_only || ab_depth_buckets_only || ab_cv_merge_only || ab_state; }
// The same for the twin switches, which also turn under VICTORY_METAL_AB=<s>:twins (the others keep their values there).
static int ab_twin_keep(void) { return !ab_period() || ab_render_args_only || ab_clamp_only || ab_light_only || ab_reuse_only || ab_dic_only || ab_dsort_only || ab_depth_buckets_only || ab_cv_merge_only || ab_state; }
static void ab_present(void)
{
    if (!ab_period()) return;
    u64 now = now_ns(), g = atomic_load(&ab_gpu_ns);
    if (!ab_t0) { ab_t0 = now; ab_gpu0 = g; ab_presents = 0; return; }
    ab_presents++;
    if (now - ab_t0 < (u64)ab_period() * 1000000000ull) return;
    double secs = (double)(now - ab_t0) / 1e9;
    struct timeval wall;  // the phase's end on the wall clock, to match screen captures (their file times) to phases
    gettimeofday(&wall, NULL);
    fprintf(stderr, "victory_metal: ab phase %llu %s: %.2f s, %llu presents = %.3f a second, GPU %.2f ms a present, ends %.3f\n",
            ab_phase, ab_state ? "on" : "off", secs, ab_presents, (double)ab_presents / secs,
            ab_presents ? (double)(g - ab_gpu0) / 1e6 / (double)ab_presents : 0.0,
            (double)wall.tv_sec + (double)wall.tv_usec / 1e6);
    if (ab_cv_merge_only)
        fprintf(stderr, "victory_metal: CV_MERGE_AB: %llu CV-free ranges, %llu ranges held back this phase\n",
                atomic_exchange(&cv_merge_allowed, 0), atomic_exchange(&cv_merge_excluded, 0));
    if (nb_on())
        fprintf(stderr, "victory_metal: NOBOUNDS_AB: %llu twins made, %llu failed, %llu twin binds this phase\n",
                atomic_load(&nb_made), atomic_load(&nb_failed), atomic_exchange(&nb_used, 0));
    if (nbg_on())
        fprintf(stderr, "victory_metal: NOBOUNDS_GFX_AB: %llu twins made, %llu failed, %llu twin binds this phase\n",
                atomic_load(&nbg_made), atomic_load(&nbg_failed), atomic_exchange(&nbg_used, 0));
    ab_phase++; ab_state = !ab_state; ab_t0 = now; ab_gpu0 = g; ab_presents = 0;
}

// VICTORY_METAL_PASS_TRAFFIC=1 (diagnostics, off by default): where the render passes' tile traffic goes. As each K_PASS is
// encoded (pt_pass, below) its attachments are counted by format and by load and store action, with the bytes a load or a
// store moves (the pass's render area x its layers x the format's bytes a texel: compression and tiles the GPU skips are
// not known), the draws it holds, what ran before it and what comes next; at a present, every 5 s, a block of lines says
// per frame how many passes there are by what came before and after them, what they load and store by format and action,
// and how much of that two rules would leave out, rules that need nothing the title does later:
//   dead: the store of an attachment that the next pass clears whole, with nothing but barriers between (nothing between
//         can read it);
//   untouched: a Load attachment that no draw of the pass can change (no pipeline of the pass writes its colour slot; no
//         depth-stencil state of it writes depth, or enables stencil), so that its store gives back what the load read
//         (its load is needless too when no draw reads it: never for colour, a depth test or a stencil use for the others).
// VICTORY_METAL_PASS_DONTCARE=1|dead|untouched encodes the rules as DontCare stores (and loads where nothing reads them).
// The picture stays the same if a DontCare store leaves the texture's memory as it was (what the GPU does; Metal calls the
// contents undefined). VICTORY_METAL_PASS_CEILING=1|2|3 leaves every store (1), every load that is not a clear (2) or both
// (3) out whatever the title wants, to measure the most the traffic can cost: the picture is wrong while it is on. Both flip
// with VICTORY_METAL_AB (ab_keep). All of it runs under submit_lock.
static char pt_key;  // objc_setAssociatedObject key: what a render pipeline or a depth-stencil state can change (pt_note_*)
static int pt_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("VICTORY_METAL_PASS_TRAFFIC");
        on = e && strcmp(e, "0") != 0;
        if (on) fprintf(stderr, "victory_metal: pass traffic report on (VICTORY_METAL_PASS_TRAFFIC): every 5 s, per frame\n");
    }
    return on;
}
static int pt_ceiling_asked(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("VICTORY_METAL_PASS_CEILING");
        v = e ? atoi(e) : 0;
        if (v < 0 || v > 3) v = 0;
        if (v) fprintf(stderr, "victory_metal: VICTORY_METAL_PASS_CEILING=%d: %s left out whatever the title wants (the picture is wrong while it is on)\n", v,
                       v == 1 ? "every store" : v == 2 ? "every load that is not a clear" : "every store and every load that is not a clear");
    }
    return v;
}
static int pt_ceiling(void) { int v = pt_ceiling_asked(); return v && ab_keep() ? v : 0; }
// Bit 0 the dead rule, bit 1 the untouched rule.
static int pt_dontcare_asked(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("VICTORY_METAL_PASS_DONTCARE");
        v = !e || !strcmp(e, "0") ? 0 : !strcmp(e, "dead") ? 1 : !strcmp(e, "untouched") ? 2 : 3;
        if (v) fprintf(stderr, "victory_metal: VICTORY_METAL_PASS_DONTCARE=%s: DontCare stores by the %s rule\n", e, v == 1 ? "dead" : v == 2 ? "untouched" : "dead and untouched");
    }
    return v;
}
static int pt_dontcare(void) { int v = pt_dontcare_asked(); return v && ab_keep() ? v : 0; }
static int pt_meta(void) { return pt_on() || (pt_dontcare_asked() & 2); }
// VICTORY_METAL_MESH_MERGE_DEPTH_SORT=1 (with VICTORY_METAL_MESH_MERGE; off by default): in a pass with a depth
// attachment and no colour, mesh draws that write only depth, with an ordering compare, give the same picture in any
// order, so the merge groups them by pipeline and state instead of taking neighbours only. What may move: draws of a
// pipeline whose shaders call nothing that writes memory (read from their DXIL below), under a depth state that writes
// depth, compares less/less-equal or greater/greater-equal (one direction per stretch), without stencil. Any other draw
// or command ends the stretch. VICTORY_METAL_AB=<s>:depth_sort turns only this.
static char mmg_clean_key, mmg_dir_key;  // associated objects: a pipeline that writes nothing; a depth state's direction
static _Atomic u64 mmg_ds_clean, mmg_ds_dirty;  // mesh pipelines found writing nothing, and not
static int mmg_dsort_env(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("VICTORY_METAL_MESH_MERGE_DEPTH_SORT");
        on = e && (!strcmp(e, "1") || !strcmp(e, "on") || !strcmp(e, "true"));
    }
    return on;
}
static int mmg_dsort_now(void) { return mmg_dsort_env() && (!ab_period() || !ab_dsort_only || ab_state); }

// With depth sort, use buckets to narrow the search for matching draws in each stretch.
// VICTORY_METAL_AB=<s>:depth_buckets compares the two searches with the rest of the render path fixed.
static int mmg_depth_buckets_now(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("VICTORY_METAL_MESH_MERGE_DEPTH_BUCKETS");
        on = e && !strcmp(e, "1");
    }
    return on && (!ab_period() || !ab_depth_buckets_only || ab_state);
}

// The translator writes its bitcode with unabbreviated records only, so little is needed to read the module's names.
struct mmg_bits { const uint8_t *p; u64 at, n; int bad; };
static u64 mmg_read(struct mmg_bits *b, unsigned w)
{
    if (w > 32 || b->at + w > b->n) { b->bad = 1; return 0; }
    u64 v = 0;
    for (unsigned i = 0; i < w;) {
        const u64 at = b->at + i;
        unsigned sh = at & 7, take = 8 - sh;
        if (take > w - i) take = w - i;
        v |= (u64)((b->p[at >> 3] >> sh) & ((1u << take) - 1)) << i;
        i += take;
    }
    b->at += w;
    return v;
}
static u64 mmg_vbr(struct mmg_bits *b, unsigned w)
{
    u64 v = 0;
    for (unsigned sh = 0; sh < 64; sh += w - 1) {
        const u64 x = mmg_read(b, w);
        v |= (x & ((1ull << (w - 1)) - 1)) << sh;
        if (b->bad || !(x >> (w - 1))) return v;
    }
    b->bad = 1;
    return v;
}
// The operations (dx.op.<class>) that write nothing but the shader's own outputs. Anything else counts as a write.
static int mmg_op_reads_only(const char *op, size_t len)
{
    static const char *const ok[] = {
        "annotateHandle", "createHandle", "createHandleFromBinding", "createHandleFromHeap", "cbufferLoad",
        "cbufferLoadLegacy", "bufferLoad", "rawBufferLoad", "rawBufferVectorLoad", "textureLoad", "textureGather",
        "textureGatherCmp", "sample", "sampleBias", "sampleLevel", "sampleGrad", "sampleCmp", "sampleCmpLevelZero",
        "sampleCmpLevel", "sampleCmpGrad", "sampleCmpBias", "calculateLOD", "getDimensions", "unary", "unaryBits",
        "binary", "tertiary", "quaternary", "dot2", "dot3", "dot4", "legacyF32ToF16", "legacyF16ToF32", "makeDouble",
        "splitDouble", "loadInput", "storeOutput", "storeVertexOutput", "storePrimitiveOutput", "setMeshOutputCounts",
        "emitIndices", "discard", "isHelperLane", "barrier", "coverage", "sampleIndex", "primitiveID", "viewID",
        "threadId", "groupId", "threadIdInGroup", "flattenedThreadIdInGroup", "waveIsFirstLane", "waveGetLaneIndex",
        "waveGetLaneCount", "waveAnyTrue", "waveAllTrue", "waveActiveAllEqual", "waveActiveBallot", "waveReadLaneAt",
        "waveReadLaneFirst", "waveActiveOp", "waveActiveBit", "wavePrefixOp", "quadReadLaneAt", "quadOp",
        "evalSnapped", "evalSampleIndex", "evalCentroid", "dot4AddPacked", "isSpecialFloat", "bitcastI16toF16",
        "bitcastF16toI16", "bitcastI32toF32", "bitcastF32toI32",
    };
    for (size_t i = 0; i < sizeof ok / sizeof *ok; i++)
        if (strlen(ok[i]) == len && !memcmp(ok[i], op, len)) return 1;
    return 0;
}
// Whether the DXIL container's module declares no operation that writes memory. Whatever is not understood (another
// writer's abbreviated records among it) counts as writing; `why` names it.
static int mmg_dxil_writes_nothing(const uint8_t *d, u64 len, char *why, size_t why_len)
{
    snprintf(why, why_len, "unreadable shader");
    if (!d || len < 36 || memcmp(d, "DXBC", 4)) return 0;
    uint32_t parts;
    memcpy(&parts, d + 28, 4);
    const uint8_t *bc = NULL;
    uint32_t bc_len = 0;
    for (u64 q = 0; q < parts && 36 + 4 * q <= len; q++) {
        uint32_t off, from, size;
        memcpy(&off, d + 32 + 4 * q, 4);
        if (off + 32ull > len || memcmp(d + off, "DXIL", 4) || memcmp(d + off + 16, "DXIL", 4)) continue;
        memcpy(&from, d + off + 24, 4);
        memcpy(&size, d + off + 28, 4);
        if ((u64)off + 16 + from + size > len) return 0;
        bc = d + off + 16 + from;
        bc_len = size;
        break;
    }
    if (!bc) return 0;
    struct mmg_bits b = {bc, 0, (u64)bc_len * 8, 0};
    if (mmg_read(&b, 32) != 0xdec04342u) return 0;  // 'BC' 0xC0 0xDE
    unsigned width = 2, outer_width[2];
    u64 block = ~0ull, outer_block[2];
    int depth = 0, named = 0;
    for (;;) {
        const u64 a = mmg_read(&b, width);
        if (b.bad) return 0;
        if (a == 0) {  // END_BLOCK
            b.at = (b.at + 31) & ~31ull;
            if (!depth) return 0;
            depth--;
            width = outer_width[depth];
            block = outer_block[depth];
            if (!depth) return named;  // the module is read
        } else if (a == 1) {  // ENTER_SUBBLOCK
            const u64 id = mmg_vbr(&b, 8), nw = mmg_vbr(&b, 4);
            b.at = (b.at + 31) & ~31ull;
            const u64 words = mmg_read(&b, 32);
            if (b.bad || nw < 2 || nw > 32) return 0;
            if ((depth == 0 && id == 8) || (depth == 1 && id == 14)) {  // the module; its value names
                outer_width[depth] = width;
                outer_block[depth] = block;
                depth++;
                width = (unsigned)nw;
                block = id;
            } else {
                b.at += words * 32;
            }
        } else if (a == 3) {  // UNABBREV_RECORD
            const u64 code = mmg_vbr(&b, 6), n = mmg_vbr(&b, 6);
            char name[64];
            size_t nl = 0;
            for (u64 q = 0; q < n && !b.bad; q++) {
                const u64 v = mmg_vbr(&b, 6);
                if (block == 14 && q && nl < sizeof name - 1) name[nl++] = (char)v;
            }
            name[nl] = 0;
            if (b.bad) return 0;
            if (block != 14 || code == 2) continue;  // 2: a block's name
            if (code != 1) return 0;
            named = 1;
            if (strncmp(name, "dx.op.", 6)) continue;
            if (!mmg_op_reads_only(name + 6, strcspn(name + 6, "."))) {
                snprintf(why, why_len, "%s", name);
                return 0;
            }
        } else {
            return 0;
        }
    }
}
static void mmg_note_pipeline(id pipeline, u64 mesh, u64 mesh_len, u64 fragment, u64 fragment_len)
{
    if (!pipeline || !mmg_dsort_env()) return;
    char why[64];
    if (mmg_dxil_writes_nothing((const uint8_t *)(uintptr_t)mesh, mesh_len, why, sizeof why)
        && (!fragment || mmg_dxil_writes_nothing((const uint8_t *)(uintptr_t)fragment, fragment_len, why, sizeof why))) {
        objc_setAssociatedObject(pipeline, &mmg_clean_key, @YES, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        atomic_fetch_add(&mmg_ds_clean, 1);
    } else if (atomic_fetch_add(&mmg_ds_dirty, 1) < 8) {
        fprintf(stderr, "victory_metal: mesh merge depth sort: a mesh pipeline stays in order: %s\n", why);
    }
}
static void mmg_note_depth(id state, u64 compare, u64 write, u64 stencil)
{
    if (!state || !mmg_dsort_env() || !write || stencil) return;
    const int dir = compare == MTLCompareFunctionLess || compare == MTLCompareFunctionLessEqual ? 1
                    : compare == MTLCompareFunctionGreater || compare == MTLCompareFunctionGreaterEqual ? 2 : 0;
    if (dir) objc_setAssociatedObject(state, &mmg_dir_key, @(dir), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

// What a render pipeline can write (bit i: colour slot i has a format, a write mask and a pixel stage) and what a
// depth-stencil state can (bit 0 depth writes, bit 1 depth is tested, bit 2 stencil is on), kept on the Metal objects.
static void pt_note_pipeline(id pipeline, const u64 *colors, const u64 *blend, int fragment)
{
    if (!pipeline || !pt_meta()) return;
    u64 written = 0;
    for (int i = 0; i < 8; i++)
        if (fragment && colors[i] && (blend[i] >> 27 & 15)) written |= 1ull << i;
    objc_setAssociatedObject(pipeline, &pt_key, [NSNumber numberWithUnsignedLongLong:written], OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}
static void pt_note_depth(id state, u64 compare, u64 write, u64 stencil)
{
    if (!state || !pt_meta()) return;
    u64 flags = (write ? 1 : 0) | (compare != MTLCompareFunctionAlways ? 2 : 0) | (stencil ? 4 : 0);
    objc_setAssociatedObject(state, &pt_key, [NSNumber numberWithUnsignedLongLong:flags], OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}
#define PT_FMTS 40
static struct {
    u64 frames, passes, kind_n[4];                       // passes by the draws they hold: none, vertex, mesh, geometry
    u64 begin[5];                                        // ... by what ran before: nothing, compute, a pass, a pass and a barrier, a copy
    u64 end[7], end_bar[7];                              // ... and what comes next: the end, compute, a copy, a pass on other attachments, on the same (loads / clears), other
    u64 role_n[3], role_load[3], role_store[3];          // attachments, bytes loaded, bytes stored: colour, depth, stencil
    u64 lact_n[3], lact_b[3], sact_n[2], sact_b[2];      // attachments and bytes by load action (load, clear, don't care) and store action (store, don't care)
    u64 dead_n, dead_b, unt_n[3], unt_load_b[3], unt_store_b[3];  // the rules
    u64 nodraw_n, nodraw_store_b, nodraw_next[7], same_n[2][2];    // passes that draw nothing; same-attachment neighbours [barrier between][clears]
    u64 enc_load_b, enc_store_b, enc_changed;            // what was encoded, with the switches
    struct { NSUInteger pf; int stencil; u64 n, load_b, store_b; } fmt[PT_FMTS];
} pt;
static const char *pt_name(NSUInteger pf, int stencil)
{
    if (stencil) return "stencil8";
    switch (pf) {
    case 1: return "A8";
    case 10: case 11: case 12: case 13: case 14: return "R8";
    case 20: case 22: case 23: case 24: return "R16";
    case 25: return "R16F";
    case 30: case 31: case 32: case 33: case 34: return "RG8";
    case 40: case 41: case 42: case 43: return "16bit";
    case 53: case 54: return "R32";
    case 55: return "R32F";
    case 60: case 62: case 63: case 64: return "RG16";
    case 65: return "RG16F";
    case 70: case 72: case 73: case 74: return "RGBA8";
    case 71: return "RGBA8s";
    case 80: return "BGRA8";
    case 81: return "BGRA8s";
    case 90: case 91: return "RGB10A2";
    case 92: return "RG11B10F";
    case 93: return "RGB9E5";
    case 103: case 104: return "RG32";
    case 105: return "RG32F";
    case 110: case 112: case 113: case 114: return "RGBA16";
    case 115: return "RGBA16F";
    case 123: case 124: return "RGBA32";
    case 125: return "RGBA32F";
    case 250: return "D16";
    case 252: return "D32F";
    case 255: return "D24";
    case 260: return "D32F+S8";
    default: return "?";
    }
}
// Bytes a texel of an attachment's plane takes (the stencil plane of a depth-stencil texture is its own attachment).
static u64 pt_bpp(NSUInteger pf, int stencil)
{
    if (stencil) return 1;
    if (pf >= 1 && pf <= 14) return 1;
    if ((pf >= 20 && pf <= 34) || (pf >= 40 && pf <= 43) || pf == 250) return 2;
    if (pf >= 103 && pf <= 115) return 8;
    if (pf >= 123 && pf <= 125) return 16;
    return 4;  // R32, RG16, RGBA8, BGRA8, RGB10A2, RG11B10, RGB9E5, Depth32Float
}
static int pt_slot(NSUInteger pf, int stencil)
{
    for (int i = 0; i < PT_FMTS; i++) {
        if (pt.fmt[i].n && pt.fmt[i].pf == pf && pt.fmt[i].stencil == stencil) return i;
        if (!pt.fmt[i].n) { pt.fmt[i].pf = pf; pt.fmt[i].stencil = stencil; return i; }
    }
    return PT_FMTS - 1;
}
static void pt_report(void)
{
    static u64 last;
    u64 now = now_ns();
    if (!last) { last = now; return; }
    if (now - last < 5000000000ull) return;
    last = now;
    const double F = pt.frames ? (double)pt.frames : 1.0, MBF = 1048576.0 * F;
    u64 lb = pt.role_load[0] + pt.role_load[1] + pt.role_load[2], sb = pt.role_store[0] + pt.role_store[1] + pt.role_store[2];
    fprintf(stderr, "victory_metal: pass traffic (5 s, %llu frames, all per frame): %.1f passes (no draws %.1f, vertex %.1f, mesh %.1f, geometry %.1f); began after nothing %.1f, compute %.1f, a pass %.1f, a pass and a barrier %.1f, a copy %.1f\n",
            pt.frames, (double)pt.passes / F, (double)pt.kind_n[0] / F, (double)pt.kind_n[1] / F, (double)pt.kind_n[2] / F, (double)pt.kind_n[3] / F,
            (double)pt.begin[0] / F, (double)pt.begin[1] / F, (double)pt.begin[2] / F, (double)pt.begin[3] / F, (double)pt.begin[4] / F);
    fprintf(stderr, "victory_metal: pass traffic: followed by (with barriers between): the end of the command buffer %.1f, compute %.1f (%.1f), a copy %.1f (%.1f), a pass on other attachments %.1f (%.1f), a pass on the same ones that loads them %.1f (%.1f), one that clears %.1f (%.1f), other %.1f\n",
            (double)pt.end[0] / F, (double)pt.end[1] / F, (double)pt.end_bar[1] / F, (double)pt.end[2] / F, (double)pt.end_bar[2] / F, (double)pt.end[3] / F, (double)pt.end_bar[3] / F,
            (double)pt.end[4] / F, (double)pt.end_bar[4] / F, (double)pt.end[5] / F, (double)pt.end_bar[5] / F, (double)pt.end[6] / F);
    fprintf(stderr, "victory_metal: pass traffic: %.1f attachments (colour %.1f, depth %.1f, stencil %.1f); loads %.0f MB (%.0f, %.0f, %.0f), stores %.0f MB (%.0f, %.0f, %.0f) = %.1f ms at 400 GB/s, %.1f ms at 250 GB/s, if every byte moved\n",
            (double)(pt.role_n[0] + pt.role_n[1] + pt.role_n[2]) / F, (double)pt.role_n[0] / F, (double)pt.role_n[1] / F, (double)pt.role_n[2] / F,
            (double)lb / MBF, (double)pt.role_load[0] / MBF, (double)pt.role_load[1] / MBF, (double)pt.role_load[2] / MBF,
            (double)sb / MBF, (double)pt.role_store[0] / MBF, (double)pt.role_store[1] / MBF, (double)pt.role_store[2] / MBF,
            (double)(lb + sb) / F / 400e9 * 1e3, (double)(lb + sb) / F / 250e9 * 1e3);
    fprintf(stderr, "victory_metal: pass traffic: by action, attachments a frame (their MB): load %.1f (%.0f), clear %.1f (%.0f), load don't care %.1f; store %.1f (%.0f), store don't care %.1f (%.0f)\n",
            (double)pt.lact_n[0] / F, (double)pt.lact_b[0] / MBF, (double)pt.lact_n[1] / F, (double)pt.lact_b[1] / MBF, (double)pt.lact_n[2] / F,
            (double)pt.sact_n[0] / F, (double)pt.sact_b[0] / MBF, (double)pt.sact_n[1] / F, (double)pt.sact_b[1] / MBF);
    {
        char line[1100];
        int n = snprintf(line, sizeof line, "victory_metal: pass traffic: by format, MB loaded/stored (attachments):");
        for (int r = 0; r < 14; r++) {
            int best = -1;
            for (int i = 0; i < PT_FMTS; i++)
                if (pt.fmt[i].n && (best < 0 || pt.fmt[i].load_b + pt.fmt[i].store_b > pt.fmt[best].load_b + pt.fmt[best].store_b)) best = i;
            if (best < 0 || n > (int)sizeof line - 120) break;
            n += snprintf(line + n, sizeof line - n, " %s %.0f/%.0f (%.1f);", pt_name(pt.fmt[best].pf, pt.fmt[best].stencil),
                          (double)pt.fmt[best].load_b / MBF, (double)pt.fmt[best].store_b / MBF, (double)pt.fmt[best].n / F);
            pt.fmt[best].n = 0;
        }
        fprintf(stderr, "%s\n", line);
    }
    fprintf(stderr, "victory_metal: pass traffic: passes that draw nothing %.1f, storing %.0f MB; followed by the end %.1f, compute %.1f, a copy %.1f, a pass on other attachments %.1f, on the same ones %.1f, other %.1f; same-attachment neighbours: loads %.1f (after a barrier %.1f), clears %.1f (%.1f)\n",
            (double)pt.nodraw_n / F, (double)pt.nodraw_store_b / MBF, (double)pt.nodraw_next[0] / F, (double)pt.nodraw_next[1] / F, (double)pt.nodraw_next[2] / F,
            (double)pt.nodraw_next[3] / F, (double)(pt.nodraw_next[4] + pt.nodraw_next[5]) / F, (double)pt.nodraw_next[6] / F,
            (double)(pt.same_n[0][0] + pt.same_n[1][0]) / F, (double)pt.same_n[1][0] / F, (double)(pt.same_n[0][1] + pt.same_n[1][1]) / F, (double)pt.same_n[1][1] / F);
    fprintf(stderr, "victory_metal: pass traffic: DontCare candidates: dead (the next pass clears it whole, only barriers between) %.1f attachments, %.0f MB of stores; untouched (no draw of the pass can change it): colour %.1f (stores %.0f MB, loads %.0f MB), depth %.1f (%.0f, %.0f), stencil %.1f (%.0f, %.0f)\n",
            (double)pt.dead_n / F, (double)pt.dead_b / MBF,
            (double)pt.unt_n[0] / F, (double)pt.unt_store_b[0] / MBF, (double)pt.unt_load_b[0] / MBF,
            (double)pt.unt_n[1] / F, (double)pt.unt_store_b[1] / MBF, (double)pt.unt_load_b[1] / MBF,
            (double)pt.unt_n[2] / F, (double)pt.unt_store_b[2] / MBF, (double)pt.unt_load_b[2] / MBF);
    if (pt.enc_changed)
        fprintf(stderr, "victory_metal: pass traffic: the switches changed %.1f attachment actions a frame: encoded loads %.0f MB, stores %.0f MB (asked for %.0f, %.0f)\n",
                (double)pt.enc_changed / F, (double)pt.enc_load_b / MBF, (double)pt.enc_store_b / MBF, (double)lb / MBF, (double)sb / MBF);
    memset(&pt, 0, sizeof pt);
}
// At a present (under submit_lock): a frame counted, and the report when its 5 s are up.
static void pt_present(void)
{
    if (!pt_on()) return;
    pt.frames++;
    pt_report();
}
static void mm_present(void);  // VICTORY_METAL_MESH_MERGE=report (mm_note, below the command kinds)
static void mmg_present(void);  // VICTORY_METAL_MESH_MERGE=1 (below the command kinds)
// VICTORY_AMBIENT_TRACE=1 (diagnostics, off by default; 8 Dec night): counts the stand-in light's passes (K_AMBIENT, by
// kind: keep, mean, place, gather, raise, air, hold) between presents and logs each present whose count of keepings or
// of raises (the pass that writes the light image) is not one, or whose raise had no depth (every texel the mean), with
// the wall-clock time, to set beside captures of frames whose shade went black. Also a line every 300 presents with
// how many had each count of keepings and raises. Counts from the first present with a keeping.
static _Atomic unsigned amb_seen[8];
static void amb_present(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_AMBIENT_TRACE"); on = e && atoi(e) > 0; }
    if (!on) return;
    unsigned n[8];
    for (int i = 0; i < 8; i++) n[i] = atomic_exchange(&amb_seen[i], 0);
    // The GPU's counts (AMB_TALLY in ambient_keep, at FLOOR_AT + 3 of the cells buffer): keepings, keepings whose
    // radiance image was empty (all 64 probes zero), cells that came up with no light. Read as they stand (the GPU can
    // be a frame or two past what this present showed); the change since the last present is what counts.
    static unsigned t_was[3];
    unsigned t[3] = {0, 0, 0};
    if (ambient_cells && ambient_cells.length >= (2 * 2304 + 5) * 16) {
        const volatile unsigned *w = (const volatile unsigned *)((const char *)ambient_cells.contents + (2 * 2304 + 4) * 16);
        for (int i = 0; i < 3; i++) t[i] = w[i];
    }
    unsigned dk = t[0] - t_was[0], de = t[1] - t_was[1], dc = t[2] - t_was[2];
    memcpy(t_was, t, sizeof(t));
    // Counted from the first present with a keeping (loading screens have none).
    static int started;
    if (!started) {
        if (!n[0]) return;
        started = 1;
    }
    static unsigned long long presents, odd;
    static unsigned hist[3][3];  // keepings 0, 1, 2+ by raises 0, 1, 2+ since the last summary
    presents++;
    hist[n[0] < 2 ? n[0] : 2][n[4] < 2 ? n[4] : 2]++;
    struct timeval tv;
    gettimeofday(&tv, NULL);
    static unsigned long long gpu_keeps, gpu_empty, gpu_half;
    static double cells_dark;
    gpu_keeps += dk;
    gpu_empty += de;
    cells_dark += dc;
    if (dk && dc > dk * 1152u) gpu_half++;
    if (de || (dk && dc > dk * 1152u)) {
        static unsigned logged;
        if (++logged <= 400)
            fprintf(stderr, "victory_metal: AMBIENT_TRACE empty: present %llu at %.3f: GPU keepings %u, with an empty radiance image %u, cells with no light %u (%u a keeping, of 2304)\n",
                    presents, tv.tv_sec + tv.tv_usec / 1e6, dk, de, dc, dk ? dc / dk : 0);
    }
    if (n[0] != 1 || n[4] != 1 || n[7]) {
        odd++;
        if (odd <= 400)
            fprintf(stderr, "victory_metal: AMBIENT_TRACE present %llu at %.3f: keep %u mean %u place %u gather %u raise %u (%u without depth) air %u hold %u\n",
                    presents, tv.tv_sec + tv.tv_usec / 1e6, n[0], n[1], n[2], n[3], n[4], n[7], n[5], n[6]);
    }
    if (presents % 300 == 0) {
        fprintf(stderr, "victory_metal: AMBIENT_TRACE %llu presents, %llu odd ones, at %.3f; last 300 by keepings/raises: "
                "0/0 %u 0/1 %u 0/2+ %u 1/0 %u 1/1 %u 1/2+ %u 2+/0 %u 2+/1 %u 2+/2+ %u; GPU since the start: keepings %llu, "
                "empty radiance images %llu, presents with over half the cells empty %llu, cells with no light %.0f a keeping\n",
                presents, odd, tv.tv_sec + tv.tv_usec / 1e6,
                hist[0][0], hist[0][1], hist[0][2], hist[1][0], hist[1][1], hist[1][2], hist[2][0], hist[2][1], hist[2][2],
                gpu_keeps, gpu_empty, gpu_half, gpu_keeps ? cells_dark / gpu_keeps : 0.0);
        memset(hist, 0, sizeof(hist));
    }
}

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

// VICTORY_METAL_TEXTURE_IDS (8 Dec, set or not: off by default): the texture resource ids handed out to the title are
// Metal's descriptor-table indices (consecutive, freed ones reused lowest first, 24 bytes a descriptor). Set to any
// value, the periodic memory line reports the highest id handed out; a number n > 0 also reserves ids at start
// (id_reserve, below init).
static int id_track = -1;
static _Atomic u64 id_high, id_made, id_reserved;
static inline void note_texture_id(u64 v)
{
    if (id_track < 0) id_track = getenv("VICTORY_METAL_TEXTURE_IDS") != NULL;
    if (!id_track) return;
    atomic_fetch_add_explicit(&id_made, 1, memory_order_relaxed);
    u64 cur = atomic_load_explicit(&id_high, memory_order_relaxed);
    while (v > cur && !atomic_compare_exchange_weak_explicit(&id_high, &cur, v, memory_order_relaxed, memory_order_relaxed)) {}
}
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
    u64 waiting = free_after_commit.count, gpu_waiting = release_wait.count;
    os_unfair_lock_unlock(&residency_lock);
    if (free_after_commit_on())
        fprintf(stderr, "victory_metal: free after commit: %llu waiting for the next residency commit, %llu held in all; %llu waiting for the GPU, %llu in all\n",
                waiting, (unsigned long long)atomic_load(&free_after_commit_held), gpu_waiting,
                (unsigned long long)atomic_load(&release_waited));
    fprintf(stderr, "victory_metal: memory at %s: device %.1f GiB allocated of %.1f GiB working set; residency set %.1f GiB in %llu allocations\n",
            when, device.currentAllocatedSize / 1073741824.0, device.recommendedMaxWorkingSetSize / 1073741824.0,
            resident / 1073741824.0, count);
    if (id_track > 0)
        fprintf(stderr, "victory_metal: texture ids: highest handed out %llu (%#llx), %llu textures and views made; reserved up to %llu\n",
                (unsigned long long)atomic_load(&id_high), (unsigned long long)atomic_load(&id_high),
                (unsigned long long)atomic_load(&id_made), (unsigned long long)atomic_load(&id_reserved));
}

// VICTORY_METAL_FAULT_MAP=1 (diagnostics, off by default): macOS writes a report for every GPU fault,
// /Library/Logs/DiagnosticReports/gpuEvent-<process>-<time>.ips, a few ms after the command buffer fails; it names the
// faulting address ("bif0_fault"). A detached thread waits for the report, reads the address and says where it lies
// among the buffers, standalone textures and heaps the residency set holds and the last ones released: inside one
// (and then when it joined the set, against when the failed command buffer was committed), just past the end of one
// or before the start of the next among those there at the failure (a read beyond a view, or a hole between wraps) or
// inside one released a moment ago (a lifetime race); then what was released while the failed command buffer was in
// flight, and what was made around the failure.
static int fm_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("VICTORY_METAL_FAULT_MAP");
        on = e && strcmp(e, "0") != 0;
        if (on) fprintf(stderr, "victory_metal: fault map on (VICTORY_METAL_FAULT_MAP): the address of a failed GPU access is looked up among the buffers\n");
    }
    return on;
}
#define FM_GRAVE 65536
struct fm_dead { u64 gpu, len, contents, at_ns; char label[40]; };
static struct fm_dead fm_grave[FM_GRAVE];
static _Atomic u64 fm_graves;
// When the residency set was last committed, when each command buffer was committed (by serial) and when each
// allocation joined the set (an associated NSNumber): a fault inside a live allocation then says whether the failed
// command buffer was committed before the allocation joined the set, so that its residency did not cover it.
static _Atomic u64 fm_rs_commit_ns, fm_rs_commits;
#define FM_CBS 1024
static _Atomic u64 fm_cb_commit_ns[FM_CBS];
static char fm_added_key;
#define FM_COMMITS 8192
static _Atomic u64 fm_commit_ring[FM_COMMITS];  // residency commit times, oldest overwritten first
static void fm_note_rs_commit(void)
{
    if (!fm_on()) return;
    u64 now = now_ns();
    atomic_store(&fm_rs_commit_ns, now);
    atomic_store(&fm_commit_ring[atomic_fetch_add(&fm_rs_commits, 1) % FM_COMMITS], now);
}
// Textures, buffers and heaps made lately (heap slots too): where and when (the call's start and end), so that a fault
// in no live allocation can still be matched to one made (and perhaps released) there, and timed against the
// residency commits and the failed command buffer's commit (6 Dec, vb72-fs07: a fault in a 3.8 MiB gap between two
// live streamed BC1 textures; vbnh-c-1: a fault inside a texture made 42 ms after the failure).
#define FM_MADE 65536
struct fm_made_rec { u64 gpu, len, at_ns, t0_ns; char label[40]; };
static struct fm_made_rec fm_made[FM_MADE];
static _Atomic u64 fm_mades;
static double fm_ms_before(u64 t_fail, u64 at) { return ((double)t_fail - (double)at) / 1e6; }
// The GPU range of a buffer, texture or heap: textures and heaps answer IOGPUMetalResource's -gpuAddress (private, but
// present on macOS 26: an M1 Max lab check gives a texture's address between the buffers made before and after it,
// and a heap's base as its first texture's address). Their length: allocatedSize, or the heap's size.
static int fm_range(id object, u64 *gpu, u64 *len, u64 *contents, char *label, size_t label_len)
{
    static SEL sel_gpu;
    if (!sel_gpu) sel_gpu = sel_registerName("gpuAddress");
    if ([object conformsToProtocol:@protocol(MTLBuffer)]) {
        id<MTLBuffer> b = (id<MTLBuffer>)object;
        *gpu = b.gpuAddress; *len = b.length; *contents = (u64)(uintptr_t)b.contents;
        snprintf(label, label_len, "%s%s", b.label.length ? "buffer " : "buffer", b.label.UTF8String ?: "");
        return 1;
    }
    if (![object respondsToSelector:sel_gpu]) return 0;
    *gpu = ((u64 (*)(id, SEL))objc_msgSend)(object, sel_gpu);
    *contents = 0;
    if ([object conformsToProtocol:@protocol(MTLTexture)]) {
        id<MTLTexture> t = (id<MTLTexture>)object;
        *len = t.allocatedSize;
        snprintf(label, label_len, "texture %lux%lux%lu fmt %lu%s", (unsigned long)t.width, (unsigned long)t.height,
                 (unsigned long)(t.depth > 1 ? t.depth : t.arrayLength), (unsigned long)t.pixelFormat, t.heap ? " (heap)" : "");
        return t.heap == nil;  // a heap's texture lies inside its heap: the heap is listed
    }
    if ([object conformsToProtocol:@protocol(MTLHeap)]) {
        id<MTLHeap> h = (id<MTLHeap>)object;
        *len = h.size;
        snprintf(label, label_len, "heap %.0f MiB, %.1f MiB used", h.size / 1048576.0, h.usedSize / 1048576.0);
        return 1;
    }
    return 0;
}
// A handle's object (or a heap) is about to be released: remember its address range.
static void fm_note_release(id object)
{
    if (!fm_on()) return;
    u64 gpu = 0, len = 0, contents = 0;
    char label[40];
    if (!fm_range(object, &gpu, &len, &contents, label, sizeof label) || !gpu || !len) return;
    struct fm_dead *d = &fm_grave[atomic_fetch_add(&fm_graves, 1) % FM_GRAVE];
    d->gpu = gpu; d->len = len; d->contents = contents; d->at_ns = now_ns();
    memcpy(d->label, label, sizeof d->label);
}
// A texture (a standalone one or a heap slot), buffer or heap was just made by a call that began at t0.
static void fm_note_made(id object, u64 t0)
{
    if (!fm_on()) return;
    u64 gpu = 0, len = 0, contents = 0;
    char label[40] = "";
    fm_range(object, &gpu, &len, &contents, label, sizeof label);  // fills heap textures too, though it answers 0
    if (!gpu || !len) return;
    struct fm_made_rec *m = &fm_made[atomic_fetch_add(&fm_mades, 1) % FM_MADE];
    m->gpu = gpu; m->len = len; m->at_ns = now_ns(); m->t0_ns = t0 ? t0 : m->at_ns;
    memcpy(m->label, label, sizeof m->label);
}
static void fm_describe(const char *what, u64 gpu, u64 len, u64 contents, const char *label, u64 addr, u64 added, u64 t_fail)
{
    char joined[64] = "";
    if (added) snprintf(joined, sizeof joined, "; it joined the set %.1f ms before the failure", fm_ms_before(t_fail, added));
    fprintf(stderr, "victory_metal:   %s: '%s' [%#llx, %#llx) %.2f MiB, memory at %#llx; the fault is %s %#llx bytes %s it%s\n",
            what, label, gpu, gpu + len, len / 1048576.0, contents,
            addr >= gpu + len ? "past" : "before", addr >= gpu + len ? addr - (gpu + len) : gpu - addr,
            addr >= gpu + len ? "the end of" : "the start of", joined);
}
struct fm_start_args { u64 t_fail, serial; };
static void *fm_thread(void *arg)
{
    struct fm_start_args sa = *(struct fm_start_args *)arg;
    free(arg);
    u64 t_fail = sa.t_fail, serial = sa.serial;
    pthread_setname_np("victory-faultmap");
    @autoreleasepool {
        NSString *dir = @"/Library/Logs/DiagnosticReports";
        NSFileManager *fmgr = [NSFileManager defaultManager];
        NSMutableSet *seen = [NSMutableSet set];
        int reports = 0;
        for (int round = 0; round < 100 && reports < 3; round++) {
            usleep(50000);
            for (NSString *n in [fmgr contentsOfDirectoryAtPath:dir error:nil]) {
                if (![n hasPrefix:@"gpuEvent-"] || [seen containsObject:n]) continue;
                NSString *path = [dir stringByAppendingPathComponent:n];
                NSDate *mt = [fmgr attributesOfItemAtPath:path error:nil][NSFileModificationDate];
                if (!mt || -[mt timeIntervalSinceNow] > (now_ns() - t_fail) / 1e9 + 1.0) continue;
                [seen addObject:n];
                NSString *txt = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
                const char *c = txt.UTF8String;
                const char *bif = c ? strstr(c, "\"bif0_fault\"") : NULL;
                const char *ad = bif ? strstr(bif, "\"address\":") : NULL;
                if (!ad) continue;
                u64 addr = strtoull(ad + 10, NULL, 10);
                const char *rd = strstr(bif, "\"is_read\":");
                const char *dm = strstr(c, "\"guilty_dm\":");
                fprintf(stderr, "victory_metal: GPU fault report %s: %s of address %#llx (data master %d)\n", n.UTF8String,
                        rd && !strncmp(rd + 10, "true", 4) ? "read" : "access", addr, dm ? atoi(dm + 12) : -1);
                reports++;
                os_unfair_lock_lock(&residency_lock);
                NSArray<id<MTLAllocation>> *all = [residency allAllocations];
                os_unfair_lock_unlock(&residency_lock);
                // Buffers, standalone textures and heaps (fm_range): the one holding the address now, and the nearest
                // below and above it among those that had joined the set by the failure, so were there when the fault
                // happened (6 Dec, vbnh-c-1: the texture holding the address had been made 42 ms after the failure).
                u64 cbc = serial ? atomic_load(&fm_cb_commit_ns[serial % FM_CBS]) : 0;
                u64 nseen = 0, below_end = 0, above_start = ~0ull;
                struct { u64 gpu, len, contents, added; char label[40]; } below = {0}, above = {0}, inside = {0};
                int have_below = 0, have_above = 0, have_inside = 0;
                for (id<MTLAllocation> a in all) {
                    u64 g = 0, l = 0, ct = 0;
                    char lb[40];
                    if (!fm_range((id)a, &g, &l, &ct, lb, sizeof lb) || !g) continue;
                    nseen++;
                    u64 e = g + l, added = [objc_getAssociatedObject((id)a, &fm_added_key) unsignedLongLongValue];
                    if (addr >= g && addr < e) {
                        if (!have_inside) { inside.gpu = g; inside.len = l; inside.contents = ct; inside.added = added; memcpy(inside.label, lb, sizeof lb); have_inside = 1; }
                        continue;
                    }
                    if (added > t_fail) continue;  // made after the failure: not there when the fault happened
                    if (e <= addr && e >= below_end) { below_end = e; below.gpu = g; below.len = l; below.contents = ct; below.added = added; memcpy(below.label, lb, sizeof lb); have_below = 1; }
                    if (g > addr && g < above_start) { above_start = g; above.gpu = g; above.len = l; above.contents = ct; above.added = added; memcpy(above.label, lb, sizeof lb); have_above = 1; }
                }
                fprintf(stderr, "victory_metal:   %lu resident allocations, %llu buffers, textures and heaps searched\n", (unsigned long)all.count, nseen);
                const int inside_then = have_inside && (!inside.added || inside.added <= t_fail);
                if (have_inside) {
                    fprintf(stderr, "victory_metal:   INSIDE '%s' [%#llx, %#llx) %.2f MiB at offset %#llx, memory at %#llx\n",
                            inside.label, inside.gpu, inside.gpu + inside.len, inside.len / 1048576.0, addr - inside.gpu, inside.contents);
                    u64 rsc = atomic_load(&fm_rs_commit_ns);
                    fprintf(stderr, "victory_metal:   residency: it joined the set %.1f ms before the failure; the failed command buffer %llu was committed %.1f ms before the failure (%s); the set was last committed %.1f ms before the failure (%llu commits in all)\n",
                            inside.added ? fm_ms_before(t_fail, inside.added) : -1.0, serial, cbc ? fm_ms_before(t_fail, cbc) : -1.0,
                            !inside.added || !cbc ? "order unknown" : inside.added > cbc ? "the allocation joined AFTER it: its residency did not cover it" : "the allocation joined before it",
                            rsc ? fm_ms_before(t_fail, rsc) : -1.0, (unsigned long long)atomic_load(&fm_rs_commits));
                }
                if (!inside_then) {
                    fprintf(stderr, "victory_metal:   %s\n", have_inside ? "it joined after the failure, so when the fault happened the address lay in none of the allocations the set holds now; next to it then:"
                                                                         : "in no resident buffer, texture or heap");
                    if (have_below) fm_describe("nearest below", below.gpu, below.len, below.contents, below.label, addr, below.added, t_fail);
                    if (have_above) fm_describe("nearest above", above.gpu, above.len, above.contents, above.label, addr, above.added, t_fail);
                }
                // The buffers released lately: one holding the address, else the closest.
                u64 total = atomic_load(&fm_graves), have = total < FM_GRAVE ? total : FM_GRAVE, now = now_ns();
                int hit = 0;
                u64 best_d = ~0ull; const struct fm_dead *best = NULL;
                for (u64 i = 0; i < have; i++) {
                    const struct fm_dead *d = &fm_grave[i];
                    if (!d->len) continue;
                    if (addr >= d->gpu && addr < d->gpu + d->len) {
                        fprintf(stderr, "victory_metal:   RELEASED %.1f ms before the failure: '%s' [%#llx, %#llx) %.2f MiB, memory at %#llx holds the address (offset %#llx)\n",
                                ((double)t_fail - (double)d->at_ns) / 1e6, d->label, d->gpu, d->gpu + d->len, d->len / 1048576.0, d->contents, addr - d->gpu);
                        hit = 1;
                    } else {
                        u64 dist = addr >= d->gpu + d->len ? addr - (d->gpu + d->len) : d->gpu - addr;
                        if (dist < best_d) { best_d = dist; best = d; }
                    }
                }
                // Released from 50 ms before the failed command buffer's commit (while it was encoded, roughly) to the
                // failure: with unretained references, work that still reads one of these reads freed memory, or
                // whatever was made in its place.
                if (cbc) {
                    u64 n_rel = 0, n_rel_tex = 0, lo = cbc > 50000000ull ? cbc - 50000000ull : 0;
                    const struct fm_dead *nr[4] = {0};
                    u64 nr_d[4] = {~0ull, ~0ull, ~0ull, ~0ull};
                    for (u64 i = 0; i < have; i++) {
                        const struct fm_dead *d = &fm_grave[i];
                        if (!d->len || d->at_ns < lo || d->at_ns > t_fail) continue;
                        n_rel++;
                        if (!strncmp(d->label, "texture", 7)) n_rel_tex++;
                        u64 dist = addr >= d->gpu + d->len ? addr - (d->gpu + d->len) : addr >= d->gpu ? 0 : d->gpu - addr;
                        for (int s = 0; s < 4; s++) {
                            if (dist >= nr_d[s]) continue;
                            for (int q = 3; q > s; q--) { nr[q] = nr[q - 1]; nr_d[q] = nr_d[q - 1]; }
                            nr[s] = d; nr_d[s] = dist;
                            break;
                        }
                    }
                    fprintf(stderr, "victory_metal:   released from 50 ms before the failed command buffer's commit to the failure: %llu, %llu of them textures%s\n",
                            n_rel, n_rel_tex, n_rel ? "; nearest the address:" : "");
                    for (int s = 0; s < 4 && nr[s]; s++)
                        fprintf(stderr, "victory_metal:     '%s' [%#llx, %#llx) released %.1f ms before the failure, %#llx bytes from the address\n",
                                nr[s]->label, nr[s]->gpu, nr[s]->gpu + nr[s]->len, fm_ms_before(t_fail, nr[s]->at_ns), nr_d[s]);
                }
                // Textures, buffers and heaps made lately whose range held the address, newest first, timed against
                // the residency commits and the failed command buffer's commit; then how many were made around the
                // failure, and a call that was under way across it.
                {
                    u64 nm = atomic_load(&fm_mades), have_m = nm < FM_MADE ? nm : FM_MADE, nc = atomic_load(&fm_rs_commits);
                    u64 have_c = nc < FM_COMMITS ? nc : FM_COMMITS;
                    int shown = 0;
                    u64 n_flight = 0, n_after = 0, span_ns = 0;
                    const struct fm_made_rec *span = NULL;
                    for (u64 k = 0; k < have_m; k++) {
                        const struct fm_made_rec *m = &fm_made[(nm - 1 - k) % FM_MADE];
                        if (!m->len) continue;
                        if (cbc && m->at_ns >= cbc && m->at_ns <= t_fail) n_flight++;
                        if (m->at_ns > t_fail && m->at_ns <= t_fail + 100000000ull) n_after++;
                        if (m->t0_ns <= t_fail && m->at_ns > t_fail && m->at_ns - m->t0_ns > span_ns) { span_ns = m->at_ns - m->t0_ns; span = m; }
                        if (shown >= 4 || addr < m->gpu || addr >= m->gpu + m->len) continue;
                        u64 first_commit = 0;
                        for (u64 j = 0; j < have_c; j++) {
                            u64 c = atomic_load(&fm_commit_ring[(nc - 1 - j) % FM_COMMITS]);
                            if (c < m->at_ns) break;
                            first_commit = c;
                        }
                        char when[96];
                        if (first_commit) snprintf(when, sizeof when, "first residency commit after it %.1f ms before the failure", fm_ms_before(t_fail, first_commit));
                        else snprintf(when, sizeof when, "no residency commit after it");
                        fprintf(stderr, "victory_metal:   MADE %.1f ms before the failure (its call began %.1f ms before it): '%s' [%#llx, %#llx) held the address (offset %#llx); %s; the failed command buffer %llu was committed %.1f ms before the failure (%s)\n",
                                fm_ms_before(t_fail, m->at_ns), fm_ms_before(t_fail, m->t0_ns), m->label, m->gpu, m->gpu + m->len, addr - m->gpu, when, serial,
                                cbc ? fm_ms_before(t_fail, cbc) : -1.0,
                                !cbc ? "order unknown" : m->at_ns > cbc ? "it was made AFTER it" :
                                !first_commit || first_commit > cbc ? "made before it but committed to the set AFTER it" : "made and committed before it");
                        shown++;
                    }
                    if (!shown) fprintf(stderr, "victory_metal:   none of the last %llu textures, buffers and heaps made held the address\n", have_m);
                    fprintf(stderr, "victory_metal:   made while the failed command buffer was in flight: %llu; in the 100 ms after the failure: %llu\n", n_flight, n_after);
                    if (span)
                        fprintf(stderr, "victory_metal:   a call making '%s' [%#llx, %#llx) was under way across the failure: it began %.1f ms before it and returned %.1f ms after it\n",
                                span->label, span->gpu, span->gpu + span->len, fm_ms_before(t_fail, span->t0_ns), -fm_ms_before(t_fail, span->at_ns));
                }
                if (!hit) {
                    fprintf(stderr, "victory_metal:   none of the last %llu released buffers, textures and heaps holds the address", have);
                    if (best) fprintf(stderr, "; the closest, '%s' [%#llx, %#llx), was released %.1f s before the failure and lies %#llx bytes away", best->label, best->gpu, best->gpu + best->len,
                                      ((double)t_fail - (double)best->at_ns) / 1e9, best_d);
                    fprintf(stderr, "\n");
                }
                (void)now;
            }
        }
        if (!reports) fprintf(stderr, "victory_metal: GPU fault report: none appeared within 5 s of the failure (is /Library/Logs/DiagnosticReports readable?)\n");
    }
    return NULL;
}
static void fm_start(u64 serial)
{
    pthread_t th;
    struct fm_start_args *sa = malloc(sizeof *sa);
    if (!sa) return;
    sa->t_fail = now_ns(); sa->serial = serial;
    if (pthread_create(&th, NULL, fm_thread, sa) == 0) pthread_detach(th);
    else free(sa);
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
                free_committed_locked();
                fm_note_rs_commit();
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
    if (fm_on()) objc_setAssociatedObject(allocation, &fm_added_key, [NSNumber numberWithUnsignedLongLong:now_ns()], OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    if (t0) {
        atomic_fetch_add(&rs_ns[0], t1 - t0); atomic_fetch_add(&rs_n[0], 1);
        atomic_fetch_add(&rs_ns[1], now_ns() - t1); atomic_fetch_add(&rs_n[1], 1);
    }
    res_kick();
}

// 0: the device, its queue, the completion event and the residency set,
// made once. `completion` and `errors` are PE words this library writes.
struct init_args { u64 abi, ok, completion, errors, gpu_ns, max_buffer, working_set, unified, max_samplers; char name[64]; char err[128]; };
// VICTORY_METAL_TEXTURE_IDS=<n> (8 Dec, off by default): grow Metal's texture descriptor table to n ids once, at start,
// with no GPU work in flight. The opening-burst GPU address faults (gpuEvent requestor 0x?4 "IAP", sideband 0x65, level
// 0, fragment phase; an address 1.52-1.54 MiB into a ~3.6 MiB hole no allocation of ours holds; two of them close
// together get every later submission ignored: the frozen picture) are texture-descriptor reads past the table's mapped
// end. Harness tools/tablab.m: sampling an id a few thousand past the highest handed out faults with exactly that
// signature, an id one past it does not, and the descriptors are 24 bytes apart; at 24 bytes the game's faulting reads
// are ids of about 66,200-66,900, just past 65,536, as the burst of streamed textures takes the live count over it.
// Making n tiny textures and keeping only the last one (the table cannot shrink below a live id; the title's textures
// then reuse the freed ids, lowest first) moves that growth to here. About 8 us a texture.
static id<MTLTexture> id_reserve_top;
static void id_reserve(void)
{
    const char *e = getenv("VICTORY_METAL_TEXTURE_IDS");
    long n = e ? strtol(e, NULL, 10) : 0;
    if (n <= 0) return;
    if (n > 1000000) n = 1000000;
    u64 t0 = now_ns();
    @autoreleasepool {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:1 height:1 mipmapped:NO];
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageShaderRead;
        NSMutableArray *made = [NSMutableArray arrayWithCapacity:(NSUInteger)n];
        for (long i = 0; i < n; i++) {
            id<MTLTexture> t = [device newTextureWithDescriptor:d];
            if (!t) break;
            [made addObject:t];
        }
        NSUInteger count = made.count;
        id_reserve_top = made.lastObject;
        u64 top = id_reserve_top ? id_reserve_top.gpuResourceID._impl : 0;
        atomic_store(&id_reserved, top);
        [made removeAllObjects];
        fprintf(stderr, "victory_metal: texture ids reserved (VICTORY_METAL_TEXTURE_IDS=%ld): %lu made and freed in %.0f ms, the last kept (id %llu)\n",
                n, (unsigned long)count, (now_ns() - t0) / 1e6, (unsigned long long)top);
    }
}

static NTSTATUS init(void *p)
{
    struct init_args *a = p;
    @autoreleasepool {
        if (a->abi != ABI) {
            SAY(a->err, "the library has ABI %d and the caller %llu: rebuild both", ABI, a->abi);
            a->abi = ABI;
            return 0;
        }
        // VICTORY_METAL_NO_APP_NAP=1 (off by default; after WinMac's switch of the same name): a process activity, so
        // macOS does not nap the game's process (when its window is behind others, say). This process only, no system
        // setting; the activity lives as long as the process.
        static id nap_activity;
        const char *nap_e = getenv("VICTORY_METAL_NO_APP_NAP");
        if (!nap_activity && nap_e && atoi(nap_e)) {
            nap_activity = [[NSProcessInfo processInfo]
                beginActivityWithOptions:NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical
                                  reason:@"VIctory-Metal frame loop"];
            fprintf(stderr, "victory_metal: VICTORY_METAL_NO_APP_NAP: App Nap off for this process\n");
        }
        if (!device) {
            const char *shadow_queries = getenv("VICTORY_METAL_QUERY_SHADOW");
            shadow_visibility_enabled = shadow_queries && strcmp(shadow_queries, "1") == 0;
            if (shadow_visibility_enabled) fprintf(stderr, "victory_metal: private visibility query sampling enabled\n");
            const char *labels = getenv("VICTORY_METAL_LABELS");
            pipeline_labels = labels && labels[0] && strcmp(labels, "0") != 0;
            device = MTLCreateSystemDefaultDevice();
            queue = [device newCommandQueueWithMaxCommandBufferCount:256];
            event = [device newSharedEvent];
            fence = [device newFence];
            const char *order = getenv("VICTORY_METAL_DONE_ORDER");
            if (order && *order) {
                char *end;
                long requested = strtol(order, &end, 10);
                if (!*end && requested >= 0 && requested <= 5 && requested != 4) {
                    done_order_mode = (int)requested;
                    done_order_diagnostics = requested != 0;
                }
            }
            if (done_order_mode == 5) {
                for (int i = 0; i < 256; i++) {
                    ring_ev[i] = [device newSharedEvent];
                    if (ring_ev[i]) continue;
                    while (i > 0) ring_ev[--i] = nil;
                    done_order_mode = 1;
                    fprintf(stderr, "victory_metal: completion events unavailable; using in-order completed handlers\n");
                    break;
                }
            }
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
            id_reserve();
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
static double fg_layer_refresh;
static BOOL fg_measure_off(void);
static void *metal_view;

struct fg_ld_item {
    const char *route;
    u64 group;
    unsigned long drawable;
    int item;
    BOOL real, sampled;
    double entry, ready, acquire, acquired, atTime, scoreTarget;
};
static BOOL fg_ld_enabled(void);
static void fg_ld_window(double request);
static struct fg_ld_item fg_ld_begin(const char *route, u64 group, int item, BOOL real, double entry, double ready);
static void fg_ld_acquired(struct fg_ld_item *t, id<CAMetalDrawable> d);
static void fg_ld_trace(const struct fg_ld_item *t, const char *outcome, double commit);
static void fg_ld_arm(id<MTLCommandBuffer> cb, id<CAMetalDrawable> drawable, struct fg_ld_item t);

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
                if (fg_settings()->multiplier >= 2 || fg_measure_off()) {
                    NSScreen *screen = [NSClassFromString(@"NSScreen") mainScreen];
                    NSInteger hz = screen.maximumFramesPerSecond;
                    FG_LOG("screen: nominal %ld Hz, refresh range %.3f..%.3f ms, drawable %.0fx%.0f\n",
                           (long)hz, 1000. * screen.minimumRefreshInterval, 1000. * screen.maximumRefreshInterval,
                           (double)layer.drawableSize.width, (double)layer.drawableSize.height);
                    fg_layer_refresh = hz > 0 ? 1. / hz : 1. / 120.;
                }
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
// VICTORY_METAL_SHARPEN=<amount 0..1>[,<tap distance in plane texels>] (off by default): present_sharp in place of
// present_fragment. The distance defaults to 0.4 of the upscale ratio (1 / VICTORY_RENDER_SCALE), held to 1..2.
// VICTORY_METAL_SHARPEN_SPLIT=<0..1>: only left of that share of the width (the rest as before), to compare.
static id<MTLRenderPipelineState> present_sharp_pipeline;
static float sharpen_dist, sharpen_amount, sharpen_split = 1.0f;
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
    // VICTORY_METAL_SHADOWS=<gamma> (SHADOWS, off by default): lifts the dark tones of the presented plane. Luma goes
    // toward luma^gamma by (1 - luma)^2, at most 2.5 times; black stays black, bright tones barely move; the colour
    // keeps its ratios. The overlay and the FPS counter are drawn after, untouched.
    "#ifdef SHADOWS\n"
    "static inline float3 lift_dark(float3 c) {\n"
    "    float y = dot(c, float3(0.2126f, 0.7152f, 0.0722f));\n"
    "    if (!(y > 0.0f)) return c;\n"
    "    float t = min(y, 1.0f), w = (1.0f - t) * (1.0f - t);\n"
    "    return saturate(c * min((y + (pow(t, SHADOWS) - t) * w) / y, 2.5f));\n"
    "}\n"
    "#else\n"
    "static inline float3 lift_dark(float3 c) { return c; }\n"
    "#endif\n"
    "fragment float4 present_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    uint2 size = uint2(plane.get_width(), plane.get_height());\n"
    "    uint2 at = min(uint2(v.uv * float2(size)), size - 1);\n"
    "    return float4(lift_dark(plane.read(at).rgb), 1);\n"
    "}\n"
    "fragment float4 present_linear_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
    "    return float4(lift_dark(plane.sample(s, v.uv).rgb), 1);\n"
    "}\n"
    "fragment float4 overlay_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    return plane.sample(s, v.uv);\n"
    "}\n"
    // VICTORY_METAL_SHARPEN (present_sharp_pipeline): the plane resampled bilinearly and sharpened as FidelityFX
    // RCAS does (a cross of four taps, the negative lobe limited so that no channel leaves the taps' range: no halo,
    // no new extremes), with the taps `tap` apart in uv: about 0.4 of the title's upscale ratio in plane texels, the
    // scale its upscaler's blur has (a 1024x576 scene in a 3840x2160 plane is a 3.75x stretch). Right of `split`
    // the plane is shown as present_fragment shows it, for same-frame comparisons.
    "struct SharpenArgs { float2 tap; float amount; float split; };\n"
    "fragment float4 present_sharp(V v [[stage_in]], texture2d<float> plane [[texture(0)]], constant SharpenArgs &a [[buffer(0)]]) {\n"
    "    if (v.uv.x > a.split) {\n"
    "        uint2 size = uint2(plane.get_width(), plane.get_height());\n"
    "        uint2 at = min(uint2(v.uv * float2(size)), size - 1);\n"
    "        return float4(lift_dark(plane.read(at).rgb), 1);\n"
    "    }\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    float3 e = saturate(plane.sample(s, v.uv).rgb);\n"
    "    float3 b = saturate(plane.sample(s, v.uv - float2(0.0f, a.tap.y)).rgb);\n"
    "    float3 h = saturate(plane.sample(s, v.uv + float2(0.0f, a.tap.y)).rgb);\n"
    "    float3 d = saturate(plane.sample(s, v.uv - float2(a.tap.x, 0.0f)).rgb);\n"
    "    float3 f = saturate(plane.sample(s, v.uv + float2(a.tap.x, 0.0f)).rgb);\n"
    "    float3 mn4 = min(min(b, d), min(f, h));\n"
    "    float3 mx4 = max(max(b, d), max(f, h));\n"
    "    float3 hit_min = min(mn4, e) / max(4.0f * mx4, 1e-5f);\n"
    "    float3 hit_max = (1.0f - max(mx4, e)) / min(4.0f * mn4 - 4.0f, -1e-5f);\n"
    "    float3 lobe3 = max(-hit_min, hit_max);\n"
    "    float lobe = max(-0.1875f, min(max(lobe3.x, max(lobe3.y, lobe3.z)), 0.0f)) * a.amount;\n"
    "    return float4(lift_dark((lobe * (b + d + f + h) + e) / (4.0f * lobe + 1.0f)), 1);\n"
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
    "constant uchar kHudGlyphs[45][7] = {\n"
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
    "    {0x01,0x02,0x02,0x04,0x08,0x08,0x10},\n" // 44: /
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
    "    if (ry < 0 || ry >= 7 || gx >= 5u || g >= 45u) return false;\n"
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
    case '/': return 44;
    default:  return 11;
    }
}

// Lays the counter's rows out ('\x01' switches dim on and off, '\x02' a chip).
static void layout_fps_hud(struct fps_hud_uniform *hud, float target_w, float target_h, const char *const rows[4],
                           int fps_len, double disp_fps, float bar_frac)
{
    memset(hud, 0, sizeof(*hud));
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
    // Drawable pixels a glyph pixel, by the drawable's height (4 from 1200 lines, 3 from 800, else 2).
    // VICTORY_METAL_HUD_SCALE=1 to 6 sets it.
    static float sc_env = -1.0f;
    if (sc_env < 0.0f) {
        const char *e = getenv("VICTORY_METAL_HUD_SCALE");
        int v = e ? atoi(e) : 0;
        sc_env = (v >= 1 && v <= 6) ? (float)v : 0.0f;
    }
    float sc = sc_env > 0.0f ? sc_env : (target_h >= 1200.0f) ? 4.0f : ((target_h >= 800.0f) ? 3.0f : 2.0f);
    float text_w = (float)(max_len * 6u - 1u);
    hud->bar_on = lens[2] > 0 ? 1u : 0u;
    hud->bar_frac = bar_frac;
    hud->bar_w = text_w;
    // Padding 5 x 3 glyph pixels; rows 10 apart; the bar ends at 41.
    float box_w = (text_w + 10.0f) * sc;
    float box_h = ((lens[2] > 0 ? 41.0f : lens[1] > 0 ? 17.0f : 7.0f) + 6.0f) * sc;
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

// One row of plain text (the frame generator's counter, framegen/fg-core.sh).
static void format_fps_hud(struct fps_hud_uniform *hud, float target_w, float target_h,
                           const char *buf, int fps_len, double disp_fps)
{
    const char *rows[4] = { buf, "", "", "" };
    layout_fps_hud(hud, target_w, target_h, rows, fps_len, disp_fps, 0.0f);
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

    const char *rows[4] = { row0, row1, row2, row3 };
    layout_fps_hud(hud, target_w, target_h, rows, fps_len, disp_fps, bar_frac);
}

static id<MTLRenderPipelineState> make_present_pipeline(void)
{
    if (present_pipeline) return present_pipeline;
    NSError *e = nil;
    MTLCompileOptions *po = nil;
    const char *shadows_e = getenv("VICTORY_METAL_SHADOWS");
    double lift_g = shadows_e && *shadows_e ? atof(shadows_e) : 0.0;
    if (lift_g >= 0.4 && lift_g < 1.0) {
        po = [MTLCompileOptions new];
        po.preprocessorMacros = @{@"SHADOWS": [NSString stringWithFormat:@"%.4ff", lift_g]};
        fprintf(stderr, "victory_metal: VICTORY_METAL_SHADOWS: dark tones of the presented picture lifted, gamma %.2f\n", lift_g);
    }
    id<MTLLibrary> library = [device newLibraryWithSource:PRESENT_SOURCE options:po error:&e];
    if (!library) {
        fprintf(stderr, "victory_metal: present shader failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"present_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"present_fragment"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    present_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    const char *sharpen = getenv("VICTORY_METAL_SHARPEN");
    double amount = 0.0, dist = 0.0;
    int given = sharpen && *sharpen ? sscanf(sharpen, "%lf,%lf", &amount, &dist) : 0;
    if (present_pipeline && given >= 1 && amount > 0.0) {
        if (amount > 1.0) amount = 1.0;
        if (given < 2 || !(dist > 0.0)) {
            const char *rs = getenv("VICTORY_RENDER_SCALE");
            double scale = rs ? atof(rs) : 0.0;
            dist = 0.4 * (scale > 0.05 && scale <= 1.0 ? 1.0 / scale : 1.0);
            dist = dist < 1.0 ? 1.0 : dist > 2.0 ? 2.0 : dist;
        }
        const char *split = getenv("VICTORY_METAL_SHARPEN_SPLIT");
        double at = split && *split ? atof(split) : 1.0;
        if (!(at > 0.0 && at < 1.0)) at = 1.0;
        NSError *se = nil;
        d.fragmentFunction = [library newFunctionWithName:@"present_sharp"];
        present_sharp_pipeline = d.fragmentFunction ? [device newRenderPipelineStateWithDescriptor:d error:&se] : nil;
        sharpen_amount = (float)amount; sharpen_dist = (float)dist; sharpen_split = (float)at;
        if (present_sharp_pipeline)
            fprintf(stderr, "victory_metal: VICTORY_METAL_SHARPEN: amount %.2f, taps %.2f plane texels apart%s\n",
                    amount, dist, at < 1.0 ? " (left part only: VICTORY_METAL_SHARPEN_SPLIT)" : "");
        else
            fprintf(stderr, "victory_metal: VICTORY_METAL_SHARPEN: no pipeline (%s); presenting unsharpened\n",
                    se.localizedDescription.UTF8String ?: "no function");
    }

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

// `velocity`, `depth`: the title's, for the frame generator. `pipes_left`, `pipes_done`: the PE side's pipeline queue,
// for the counter's shader rows.
struct present_args { u64 frame, refit, texture, overlay, ok, width, height, cpu_ns, waited_ns, velocity, depth, pipes_left, pipes_done; };
_Static_assert(sizeof(struct present_args) == 104 && offsetof(struct present_args, velocity) == 72 && offsetof(struct present_args, depth) == 80
               && offsetof(struct present_args, pipes_left) == 88 && offsetof(struct present_args, pipes_done) == 96, "ABI 30 present layout");
static void fg_mv_probe(struct present_args *a);
static int fg_present(struct present_args *a, double entry);
static void fg_empty_frame(double entry);
static void fg_off_frame(double entry);
static void fg_missed_real(void);
static void fg_off_drawable(id<CAMetalDrawable> drawable, double entry);
static void fg_legacy_wait(id<MTLCommandBuffer> cb);
static void fg_legacy_present(id<MTLCommandBuffer> cb, id<CAMetalDrawable> drawable, double entry, struct fg_ld_item *trace);
// VICTORY_METAL_MESH_CV: whether the twins draw, decided per frame here, where frames are seen in submission order
// (submit and present run in order on the title's submit worker). Rust records every made twin (K_MESH_CV) and, for a
// mesh draw whose pipeline has none made yet, a K_MESH_CV of pipeline 0 (a hold). A frame draws twins only if no hold
// was encoded in the VICTORY_METAL_MESH_CV_HOLD_FRAMES (default 8) frames before it; it is latched at the present that
// starts it, so every command buffer of a frame draws alike. Deciding at recording time (vmb85-87) switched in the
// middle of frames the title had begun recording before the present: one pass drew an object as the twin and the next
// as mesh, and their positions differ in the last bits (differently compiled code), so the equal depth test failed:
// dark mottled frames and black patches on Jason (vbq84-cv1-c, vbq87-cv2, 7 Dec). 8 frames covers passes drawn every
// 2nd or 4th frame (VICTORY_METAL_PASS_SKIP=shadows/2).
static _Atomic u64 cv_gate_frame = 1, cv_hold_frame, cv_held_frames, cv_holds;
static _Atomic int cv_gate_live;
static u64 cv_hold_frames(void)
{
    static u64 k;
    if (!k) {
        const char *e = getenv("VICTORY_METAL_MESH_CV_HOLD_FRAMES");
        u64 v = e ? strtoull(e, NULL, 10) : 0;
        k = v ? v : 8;
    }
    return k;
}
static void cv_gate_present(void)
{
    u64 f = atomic_fetch_add(&cv_gate_frame, 1) + 1;
    int live = atomic_load(&cv_hold_frame) + cv_hold_frames() < f;
    if (!live) atomic_fetch_add(&cv_held_frames, 1);
    atomic_store(&cv_gate_live, live);
}
static void cv_note_hold(void)
{
    atomic_store(&cv_hold_frame, atomic_load(&cv_gate_frame));
    atomic_fetch_add(&cv_holds, 1);
}

// The ambient estimate's slow mean and floor (VICTORY_AMBIENT=estimate), read from the shared cells buffer at each
// present and reported every 5 s as the least and most of the window: dips of the light around show here. A read of
// a buffer the GPU writes, for the log only.
static void ambient_report_present(void)
{
    static u64 at, n;
    static float lo = 1e30f, hi = 0.0f, floor_l;
    if (!ambient_cells) return;
    const float *c = (const float *)ambient_cells.contents;
    float m = 0.2126f * c[2304 * 4] + 0.7152f * c[2304 * 4 + 1] + 0.0722f * c[2304 * 4 + 2];
    const float *f = c + (2 * 2304 + 1) * 4;
    floor_l = 0.2126f * f[0] + 0.7152f * f[1] + 0.0722f * f[2];
    if (m < lo) lo = m;
    if (m > hi) hi = m;
    n++;
    u64 t = now_ns();
    if (!at) at = t;
    if (t - at >= 5000000000ull) {
        // With VICTORY_AMBIENT_SKYVIS the sky term's dome (wide clamp) and the clamped dome (FLOOR_AT + 1), and the
        // share of the picture that is sky, slow and now (FLOOR_AT + 2; zeros without it).
        const float *d = c + (2 * 2304 + 2) * 4, *sk = c + (2 * 2304 + 3) * 4;
        fprintf(stderr, "victory_metal: ambient (5 s, %llu frames): light around %.4f..%.4f (now %.4f), floor %.4f, sky dome %.4f (clamped %.4f), sky share %.3f (now %.3f)\n",
                (unsigned long long)n, lo, hi, m, floor_l, 0.2126f * d[0] + 0.7152f * d[1] + 0.0722f * d[2], d[3], sk[0], sk[1]);
        const char *ds = getenv("VICTORY_AMBIENT_DOMESTATS");
        if (ds && atoi(ds) > 0 && ambient_cells.length >= (2 * 2304 + 9) * 16) {
            const float *r = c + (2 * 2304 + 5) * 4;  // FLOOR_AT + 4..7
            fprintf(stderr, "victory_metal: sky dome %.0fx%.0f raw: least %.4g %.4g %.4g, mean %.4g %.4g %.4g, most %.4g %.4g %.4g, centre %.4g %.4g %.4g %.4g, not finite %.0f of 64\n",
                    r[3], r[11], r[0], r[1], r[2], r[4], r[5], r[6], r[8], r[9], r[10], r[12], r[13], r[14], r[15], r[7]);
        }
        at = t; n = 0; lo = 1e30f; hi = 0.0f;
    }
}

// VICTORY_METAL_FRAME_DUMP=<dir>[,<width>[,<full s>[,<full width>]]] (off by default; diagnostics, 9 Dec): while the file <dir>/on exists
// (looked for twice a second), every presented frame as the window shows it, less the FPS counter (the plane and
// the overlay over it, unsharpened), scaled to <width> pixels wide (480; the height keeps the plane's shape), is
// appended to <dir>/frames.raw: a 32-byte header ("VFD1", width and height as uint32_t, the frame number and the
// present's wall-clock time in ns as u64, 4 spare bytes), then width x height BGRA bytes. Screen captures get one
// frame or two a second while the GPU is busy; this gets every one, to count frames unlike both neighbours
// (one-frame flashes). The file is closed when <dir>/on goes; the harness scores and removes it.
// <full s> (0 = none): also one frame every <full s> seconds at <full width> (1920; 640..3840) appended to
// <dir>/full.raw in the same layout, to judge texture detail and light at near the size the window shows.
enum { FD_RING = 6 };
static struct {
    int state;  // 0 unread, 1 off, 2 on
    char on_path[1024], raw_path[1024];
    uint32_t width, ring_w, ring_h;
    double looked_at;
    int active;
    _Atomic int in_flight[FD_RING];
    u64 next;
    FILE *file;
    _Atomic u64 written, dropped;
    char full_path[1024];
    double full_every, full_last;
    uint32_t full_width;
    _Atomic int full_in_flight;
    _Atomic u64 full_written;
} fd_dump;
static id<MTLTexture> fd_ring[FD_RING];
static dispatch_queue_t fd_writer;

static int frame_dump_wanted(void)
{
    if (fd_dump.state == 0) {
        fd_dump.state = 1;
        const char *v = getenv("VICTORY_METAL_FRAME_DUMP");
        const char *comma = v ? strchr(v, ',') : NULL;
        size_t n = v ? (comma ? (size_t)(comma - v) : strlen(v)) : 0;
        if (n > 0 && n < 900) {
            snprintf(fd_dump.on_path, sizeof(fd_dump.on_path), "%.*s/on", (int)n, v);
            snprintf(fd_dump.raw_path, sizeof(fd_dump.raw_path), "%.*s/frames.raw", (int)n, v);
            snprintf(fd_dump.full_path, sizeof(fd_dump.full_path), "%.*s/full.raw", (int)n, v);
            int w = comma ? atoi(comma + 1) : 0;
            fd_dump.width = w >= 64 && w <= 1920 ? (uint32_t)w & ~1u : 480;
            const char *c2 = comma ? strchr(comma + 1, ',') : NULL;
            const char *c3 = c2 ? strchr(c2 + 1, ',') : NULL;
            double every = c2 ? atof(c2 + 1) : 0.;
            int fw = c3 ? atoi(c3 + 1) : 0;
            fd_dump.full_every = every >= 1. ? every : 0.;
            fd_dump.full_width = fw >= 640 && fw <= 3840 ? (uint32_t)fw & ~1u : 1920;
            fd_writer = dispatch_queue_create("victory frame dump", DISPATCH_QUEUE_SERIAL);
            fd_dump.state = 2;
            fprintf(stderr, "victory_metal: VICTORY_METAL_FRAME_DUMP: frames %u wide into %s while %s exists\n",
                    fd_dump.width, fd_dump.raw_path, fd_dump.on_path);
            if (fd_dump.full_every > 0.)
                fprintf(stderr, "victory_metal: VICTORY_METAL_FRAME_DUMP: and one frame %u wide every %.0f s into %s\n",
                        fd_dump.full_width, fd_dump.full_every, fd_dump.full_path);
        }
    }
    if (fd_dump.state != 2) return 0;
    double now = CACurrentMediaTime();
    if (now - fd_dump.looked_at >= 0.5) {
        fd_dump.looked_at = now;
        int was = fd_dump.active;
        fd_dump.active = access(fd_dump.on_path, F_OK) == 0;
        if (was != fd_dump.active) {
            fprintf(stderr, "victory_metal: VICTORY_METAL_FRAME_DUMP %s (%llu frames written, %llu dropped, %llu full so far)\n",
                    fd_dump.active ? "on" : "off", (unsigned long long)atomic_load(&fd_dump.written),
                    (unsigned long long)atomic_load(&fd_dump.dropped), (unsigned long long)atomic_load(&fd_dump.full_written));
            if (!fd_dump.active)
                dispatch_async(fd_writer, ^{
                    if (fd_dump.file) { fclose(fd_dump.file); fd_dump.file = NULL; }
                });
        }
    }
    return fd_dump.active;
}

// The plane (and the overlay over it) drawn into `into`, after the present's own pass (which waited for everything
// before it) and before the next frame's work overwrites the plane.
static void fd_draw(id<MTLCommandBuffer> commands, struct present_args *a, id<MTLRenderPipelineState> pipeline,
                    id<MTLTexture> into)
{
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = into;
    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [commands renderCommandEncoderWithDescriptor:pass];
    [enc waitForFence:fence beforeStages:MTLRenderStageFragment];
    [enc setRenderPipelineState:pipeline];
    [enc setFragmentTexture:OBJ(a->texture) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    if (a->overlay && overlay_pipeline) {
        [enc setRenderPipelineState:overlay_pipeline];
        [enc setFragmentTexture:OBJ(a->overlay) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [enc updateFence:fence afterStages:MTLRenderStageFragment];
    [enc endEncoding];
}

// <full s>: every that many seconds one frame at the full width into a texture of its own, appended to full.raw on
// completion. One at a time; a frame due while the last is still on its way waits for the next present.
static void frame_dump_full(id<MTLCommandBuffer> commands, struct present_args *a, id<MTLRenderPipelineState> pipeline,
                            u64 frame, u64 at)
{
    double now = CACurrentMediaTime();
    if (now - fd_dump.full_last < fd_dump.full_every || atomic_load(&fd_dump.full_in_flight)) return;
    id<MTLTexture> plane = OBJ(a->texture);
    uint32_t w = fd_dump.full_width < plane.width ? fd_dump.full_width : (uint32_t)plane.width & ~1u;
    uint32_t h = (uint32_t)((u64)w * plane.height / plane.width) & ~1u;
    if (w < 64 || h < 16) return;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                   width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> big = [device newTextureWithDescriptor:td];
    if (!big) return;
    fd_dump.full_last = now;
    fd_draw(commands, a, pipeline, big);
    atomic_store(&fd_dump.full_in_flight, 1);
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        size_t bytes = (size_t)w * h * 4;
        uint8_t *buf = done.status == MTLCommandBufferStatusCompleted ? malloc(32 + bytes) : NULL;
        if (!buf) { atomic_store(&fd_dump.full_in_flight, 0); return; }
        uint32_t spare = 0;
        memcpy(buf, "VFD1", 4); memcpy(buf + 4, &w, 4); memcpy(buf + 8, &h, 4);
        memcpy(buf + 12, &frame, 8); memcpy(buf + 20, &at, 8); memcpy(buf + 28, &spare, 4);
        [big getBytes:buf + 32 bytesPerRow:(NSUInteger)w * 4 fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
        atomic_store(&fd_dump.full_in_flight, 0);
        dispatch_async(fd_writer, ^{
            FILE *f = access(fd_dump.on_path, F_OK) == 0 ? fopen(fd_dump.full_path, "ab") : NULL;
            if (f && fwrite(buf, 1, 32 + bytes, f) == 32 + bytes) atomic_fetch_add(&fd_dump.full_written, 1);
            if (f) fclose(f);
            free(buf);
        });
    }];
}

// Draws the plane (and the overlay over it) into the next small shared texture behind everything before it, and
// on completion queues its bytes for the file. A slot still in flight drops the frame (counted).
static void frame_dump(id<MTLCommandBuffer> commands, struct present_args *a, id<MTLRenderPipelineState> pipeline)
{
    id<MTLTexture> plane = OBJ(a->texture);
    if (!plane.width || !plane.height) return;
    uint32_t w = fd_dump.width, h = (uint32_t)((u64)w * plane.height / plane.width) & ~1u;
    if (h < 16) return;
    if (fd_dump.ring_w != w || fd_dump.ring_h != h) {
        for (int i = 0; i < FD_RING; i++) fd_ring[i] = nil;  // in-flight ones live on in their blocks
        fd_dump.ring_w = w; fd_dump.ring_h = h;
    }
    int slot = (int)(fd_dump.next % FD_RING);
    if (atomic_load(&fd_dump.in_flight[slot])) { atomic_fetch_add(&fd_dump.dropped, 1); return; }
    if (!fd_ring[slot]) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                       width:w height:h mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageRenderTarget;
        fd_ring[slot] = [device newTextureWithDescriptor:td];
        if (!fd_ring[slot]) return;
    }
    fd_dump.next++;
    id<MTLTexture> small = fd_ring[slot];
    fd_draw(commands, a, pipeline, small);
    atomic_store(&fd_dump.in_flight[slot], 1);
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    u64 frame = a->frame, at = (u64)ts.tv_sec * 1000000000ull + (u64)ts.tv_nsec;
    if (fd_dump.full_every > 0.) frame_dump_full(commands, a, pipeline, frame, at);
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        size_t bytes = (size_t)w * h * 4;
        uint8_t *buf = done.status == MTLCommandBufferStatusCompleted ? malloc(32 + bytes) : NULL;
        if (!buf) {
            atomic_store(&fd_dump.in_flight[slot], 0);
            atomic_fetch_add(&fd_dump.dropped, 1);
            return;
        }
        uint32_t spare = 0;
        memcpy(buf, "VFD1", 4); memcpy(buf + 4, &w, 4); memcpy(buf + 8, &h, 4);
        memcpy(buf + 12, &frame, 8); memcpy(buf + 20, &at, 8); memcpy(buf + 28, &spare, 4);
        [small getBytes:buf + 32 bytesPerRow:(NSUInteger)w * 4 fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
        atomic_store(&fd_dump.in_flight[slot], 0);
        dispatch_async(fd_writer, ^{
            // A frame finishing after <dir>/on went does not start the file again.
            if (!fd_dump.file && access(fd_dump.on_path, F_OK) == 0) fd_dump.file = fopen(fd_dump.raw_path, "ab");
            if (fd_dump.file && fwrite(buf, 1, 32 + bytes, fd_dump.file) == 32 + bytes) atomic_fetch_add(&fd_dump.written, 1);
            else atomic_fetch_add(&fd_dump.dropped, 1);
            free(buf);
        });
    }];
}

static NTSTATUS present(void *p)
{
    cv_gate_present();
    ambient_report_present();
    BOOL fg_active = fg_settings()->multiplier >= 2;
    u64 active_start = fg_active ? now_ns() : 0;
    BOOL measure_off = !fg_active && fg_measure_off();
    BOOL layerDiag = fg_ld_enabled();
    double entry = (fg_active || measure_off || layerDiag) ? CACurrentMediaTime() : 0.;
    if (layerDiag && layer) fg_ld_window(entry);
    if (tl_on()) { os_unfair_lock_lock(&tl_lock); double nowt = tl_now();
        if (tl_phead && nowt - tl_pres[(tl_phead - 1) % 32] > 0.045 && nowt - tl_slow_at > 6.0 && nowt - tl_last_dump > 2.0) { tl_slow = 1; tl_slow_at = nowt; }
        tl_pres[tl_phead++ % 32] = nowt; os_unfair_lock_unlock(&tl_lock); }
    struct present_args *a = p;
    if (shadow_visibility_enabled) atomic_store_explicit(&shadow_latest_present, a->frame, memory_order_relaxed);
    atomic_store_explicit(&hud_pipes_left, a->pipes_left, memory_order_relaxed);
    atomic_store_explicit(&hud_pipes_done, a->pipes_done, memory_order_relaxed);
    @autoreleasepool {
        if (!layer) return 0;
        if ((a->velocity || a->depth) && fgm_mode() != FGMTaaTexels) fg_mv_probe(a);
        if (fg_active) {
            if (a->texture) {
                if (fg_present(a, entry)) { a->cpu_ns = now_ns() - active_start; return 0; }
            }
            else fg_empty_frame(entry);
        }
        if (measure_off) fg_off_frame(entry);
        u64 start = fg_active ? active_start : now_ns();
        if (a->refit) fit_layer();
        u64 asked = now_ns();
        struct fg_ld_item trace = {0};
        if (layerDiag) trace = fg_ld_begin(fg_active ? "legacy" : "off", a->frame, 0, YES, entry, 0.);
        mfx_fg_init();
        // Our own frame generator, when it is on, makes the frames: MetalFX's interpolation stands down.
        int want_fg = (!fg_active && mfx_fg_enabled && mfx_fg_ok && a->texture
                       && atomic_load_explicit(&fg_snap_valid, memory_order_acquire)
                       && atomic_load_explicit(&fg_prev_ready, memory_order_acquire));
        id<CAMetalDrawable> drawable_interp = want_fg ? [layer nextDrawable] : nil;
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        if (trace.sampled) fg_ld_acquired(&trace, drawable);
        a->waited_ns = now_ns() - asked;
        if (!drawable) {
            drawable_interp = nil;
            if (trace.sampled) fg_ld_trace(&trace, "no-drawable", 0.);
            if (fg_active || measure_off) fg_missed_real();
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
        if (__builtin_expect(!fg_active && mfx_fg_enabled && mfx_fg_ok, 0)) {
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
        if (fg_active) fg_legacy_wait(commands);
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
        for (int i = 0; i < rf_unjoined_n; i++) [encoder waitForFence:rf_fence[rf_unjoined[i]] beforeStages:MTLRenderStageFragment];
        rf_unjoined_n = 0; rf_last_kind = -1; rf_present_since = 1; rf_last_split = 0;
        ab_present();
        pt_present();
        mm_present();
        mmg_present();
        amb_present();
        if (pipeline) {
            id<MTLTexture> source = scaled ?: plane;  // `scaled`: MetalFX spatial (VICTORY_METAL_PRESENT_FILTER)
            if (present_sharp_pipeline && plane.width && plane.height) {
                struct { float tap[2]; float amount, split; } sa = {
                    { sharpen_dist / (float)plane.width, sharpen_dist / (float)plane.height }, sharpen_amount, sharpen_split };
                [encoder setRenderPipelineState:present_sharp_pipeline];
                [encoder setFragmentBytes:&sa length:sizeof(sa) atIndex:0];
            } else {
                [encoder setRenderPipelineState:(filter == 1 && present_linear_pipeline && !scaled) ? present_linear_pipeline : pipeline];
            }
            [encoder setFragmentTexture:source atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            if (a->overlay && overlay_pipeline) {
                [encoder setRenderPipelineState:overlay_pipeline];
                [encoder setFragmentTexture:OBJ(a->overlay) atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
        }
        if (fps_overlay_enabled() && fps_hud_pipeline) {
            struct fps_hud_uniform hud;
            fill_fps_hud(&hud, (float)target.width, (float)target.height, !fg_active && mfx_fg_enabled && mfx_fg_ok);
            fg_hud_last = hud; fg_hud_saved = 1;
            [encoder setRenderPipelineState:fps_hud_pipeline];
            [encoder setVertexBytes:&hud length:sizeof(hud) atIndex:0];
            [encoder setFragmentBytes:&hud length:sizeof(hud) atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        }
        draw_panels(encoder, target);
        [encoder updateFence:fence afterStages:MTLRenderStageFragment];
        [encoder endEncoding];
        if (pipeline && frame_dump_wanted()) frame_dump(commands, a, pipeline);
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
        if (layerDiag) fg_ld_arm(commands, drawable, trace);
        if (fg_active) fg_legacy_present(commands, drawable, entry, &trace);
        else {
            if (measure_off) fg_off_drawable(drawable, entry);
            // With a frame made in between (VICTORY_METALFX_FG), the real one follows it by half a frame's time.
            if (fg_paced_real) [commands presentDrawable:drawable afterMinimumDuration:fg_pace_dt];
            else [commands presentDrawable:drawable];
        }
        double commit = trace.sampled ? CACurrentMediaTime() : 0.;
        [commands commit];
        if (lv_frame) cap_present(lv_next - 1);
        pthread_mutex_unlock(&submit_lock);
        if (trace.sampled) fg_ld_trace(&trace, "submitted", commit);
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
            u64 nref = atomic_fetch_add(&refused, 1);
            if (nref < 4) say_memory("a refused wrap");
            // Where and what: the first 40, then every 100th (a refused range has no GPU mapping, so a shader reaching
            // it faults; harness ASTRA-LOG 3 Dec: every run refuses some as the world comes up).
            if (nref < 40 || nref % 100 == 0) {
                mach_vm_address_t ra = (mach_vm_address_t)a->va;
                mach_vm_size_t rs = 0;
                natural_t dp = 0;
                vm_region_submap_info_data_64_t ri;
                mach_msg_type_number_t rc = VM_REGION_SUBMAP_INFO_COUNT_64;
                kern_return_t kr = mach_vm_region_recurse(mach_task_self(), &ra, &rs, &dp, (vm_region_recurse_info_t)&ri, &rc);
                fprintf(stderr, "victory_metal: wrap %llu refused: %#llx + %llu bytes (%s16 KiB-aligned); region %#llx + %llu prot %d/%d share %d tag %u%s\n",
                        nref + 1, a->va, a->len, ((a->va | a->len) & 0x3fff) ? "NOT " : "", (u64)ra, (u64)rs,
                        kr == KERN_SUCCESS ? ri.protection : -1, kr == KERN_SUCCESS ? ri.max_protection : -1,
                        kr == KERN_SUCCESS ? ri.share_mode : -1, kr == KERN_SUCCESS ? ri.user_tag : 0u,
                        kr == KERN_SUCCESS && (u64)ra > a->va ? " (starts past the range: a hole)" : "");
                // Every region across the range (the first 16): holes, protections, and the VM objects behind them.
                if (nref < 12) {
                    mach_vm_address_t c = (mach_vm_address_t)a->va, e = c + a->len;
                    for (int n = 0; n < 16 && c < e; n++) {
                        mach_vm_address_t ga = c; mach_vm_size_t gs = 0; natural_t gd = 0;
                        vm_region_submap_info_data_64_t gi; mach_msg_type_number_t gc = VM_REGION_SUBMAP_INFO_COUNT_64;
                        if (mach_vm_region_recurse(mach_task_self(), &ga, &gs, &gd, (vm_region_recurse_info_t)&gi, &gc) != KERN_SUCCESS) {
                            fprintf(stderr, "victory_metal:   +%#llx: no region\n", (u64)(c - a->va)); break;
                        }
                        if (ga > c) fprintf(stderr, "victory_metal:   +%#llx: HOLE of %llu bytes\n", (u64)(c - a->va), (u64)((ga < e ? ga : e) - c));
                        if (ga >= e) break;
                        fprintf(stderr, "victory_metal:   +%#llx: %llu bytes prot %d/%d share %d tag %u object %#x offset %#llx depth %u\n",
                                (u64)(ga - a->va), (u64)gs, gi.protection, gi.max_protection, gi.share_mode, gi.user_tag,
                                gi.object_id, (u64)gi.offset, gd);
                        c = ga + gs;
                    }
                }
            }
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
static NTSTATUS release_handle(void *p);

// Present's retained command buffers hold the Metal object but do not delay
// release_handle's explicit removal from the queue's residency set.
@interface FGSnapshotUse : NSObject {
@public
    unsigned pending;
    u64 deferred;
}
@end
@implementation FGSnapshotUse
@end

static char fg_snapshot_key;
static _Atomic BOOL fg_snapshot_started;
static os_unfair_lock fg_snapshot_lock = OS_UNFAIR_LOCK_INIT;

static void fg_use_snapshot(id<MTLCommandBuffer> cb, id<MTLTexture> texture)
{
    if (!texture) return;
    os_unfair_lock_lock(&fg_snapshot_lock);
    FGSnapshotUse *use = objc_getAssociatedObject(texture, &fg_snapshot_key);
    if (!use) {
        use = [FGSnapshotUse new];
        objc_setAssociatedObject(texture, &fg_snapshot_key, use, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        atomic_store(&fg_snapshot_started, YES);
    }
    use->pending++;
    os_unfair_lock_unlock(&fg_snapshot_lock);

    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        struct release_args release = {0};
        os_unfair_lock_lock(&fg_snapshot_lock);
        if (--use->pending == 0) {
            release.handle = use->deferred;
            use->deferred = 0;
        }
        os_unfair_lock_unlock(&fg_snapshot_lock);
        if (release.handle) release_handle(&release);
    }];
}

static BOOL fg_defer_snapshot_release(u64 handle)
{
    if (!atomic_load(&fg_snapshot_started)) return NO;
    FGSnapshotUse *use = objc_getAssociatedObject(OBJ(handle), &fg_snapshot_key);
    if (!use) return NO;
    os_unfair_lock_lock(&fg_snapshot_lock);
    BOOL defer = use->pending != 0;
    if (defer) use->deferred = handle;
    os_unfair_lock_unlock(&fg_snapshot_lock);
    return defer;
}

static NTSTATUS release_handle(void *p)
{
    struct release_args *a = p;
    @autoreleasepool {
        if (fg_defer_snapshot_release(a->handle)) return 0;
        conc_drop(a->handle);
        id object = (__bridge_transfer id)(void *)(uintptr_t)a->handle;
        fm_note_release(object);
        // Heap-backed resources stay resident via their owning MTLHeap and are
        // never added to or removed from the residency set individually.
        int from_heap = [object conformsToProtocol:@protocol(MTLResource)] && [(id<MTLResource>)object heap] != nil;
        if (!from_heap && [object conformsToProtocol:@protocol(MTLAllocation)]) {
            if (!free_after_commit_on()) unresident(object);
            else {
                os_unfair_lock_lock(&residency_lock);
                drain_pending_residency();  // VICTORY_METAL_RESIDENCY_QUEUE: queued additions first
                if (!release_wait_locked(object)) {
                    [residency removeAllocation:object];
                    residency_dirty = 1;
                    hold_until_commit_locked(object);
                }
                os_unfair_lock_unlock(&residency_lock);
            }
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
// Configure the shader converter with bounds checks, loop yield on Apple 9/10,
// globally coherent views, FP64 emulation, and family workarounds for the
// highest GPU family supported by the device (up to Apple 10).
// VICTORY_METAL_MSC_COMPAT=<flags> (hex or decimal): the converter's
// compatibility flags instead of the family's defaults below; 0 when unset.
static uint64_t compat_override(void)
{
    static uint64_t value = ~0ull;
    if (value == ~0ull) {
        const char *raw = getenv("VICTORY_METAL_MSC_COMPAT");
        value = raw && raw[0] ? strtoull(raw, NULL, 0) : 0;
    }
    return value;
}

// The flags of the first native-backend builds: bounds check 1, positions inf
// to NaN 2, minimum LOD clamp 4, LOD bias 8 (below Apple 10), position
// invariance 16, sample NaN to zero 32 (below Apple 10), D3DMetal's 0x80 and
// 0x100 (below Apple 10), and 0x600.
static uint64_t first_flags(int family)
{
    uint64_t flags = 1 | 2 | 4 | 16 | 0x80 | 0x600;
    if (family < 1010) flags |= 8 | 32 | 0x100;
    return flags;
}

// The flags conversions use. Apple 7 and 8 (M1, M2) leave out 8 | 32 | 0x100
// (0x697): with them every frame of an M1 Max came out black, the world and
// the interface's text alike, at 12 fps with the GPU busy (2 December 2026,
// macOS 26.6.2); without them the picture is right (8.9 fps, Series X). The
// backend was measured only on Apple 10, where they are off anyway. Flags
// other than the first builds' join the IR cache key, so a cache made with
// the old flags is not reused.
// VICTORY_METAL_NOBOUNDS_AB: nonzero while a twin is converted on this thread (its flags instead).
static __thread uint64_t compat_tls;
static uint64_t compat_flags(void)
{
    if (compat_tls) return compat_tls;
    if (compat_override()) return compat_override();
    // VICTORY_METAL_IR_FLAGS=<flags>: as VICTORY_METAL_MSC_COMPAT (WinMac's name for it).
    const char *forced = getenv("VICTORY_METAL_IR_FLAGS");
    if (forced && forced[0]) return (uint64_t)strtoull(forced, NULL, 0);
    uint64_t flags = first_flags(gpu_family);
    if (gpu_family < 1009) flags &= ~(uint64_t)(8 | 32 | 0x100);
    // VICTORY_METAL_NATIVE_SAMPLES=1: sample NaN to zero (32) on, whatever the family.
    const char *samples = getenv("VICTORY_METAL_NATIVE_SAMPLES");
    if (samples && strcmp(samples, "1") == 0) flags |= 32;
    return flags;
}

static void configure(IRCompiler *compiler)
{
    int family = gpu_family;
    int yield = (family == 1009 || family == 1010);
    uint64_t flags = compat_flags();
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
    uint32_t hdr[3] = {(uint32_t)mode, (uint32_t)dual, (uint32_t)gpu_family};
    CC_SHA256_Update(&ctx, hdr, sizeof(hdr));
    // Only flags other than the first builds' join the key, so caches made
    // with those stay valid.
    uint64_t compat = compat_flags();
    if (compat != first_flags(gpu_family)) CC_SHA256_Update(&ctx, &compat, sizeof(compat));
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
        // VICTORY_METAL_SLOW_CONVERT_DUMP=<mac folder>: the container goes there before the converter runs and is
        // removed again unless the converter took over 10 s (or never came back): the slow ones stay, to study.
        static const char *slow_dir;
        static dispatch_once_t slow_once;
        dispatch_once(&slow_once, ^{ slow_dir = getenv("VICTORY_METAL_SLOW_CONVERT_DUMP"); });
        char slow_path[1100] = {0};
        if (slow_dir && slow_dir[0] == '/') {
            snprintf(slow_path, sizeof(slow_path), "%s/%s.dxil", slow_dir, key.UTF8String);
            FILE *f = fopen(slow_path, "wb");
            if (f) { fwrite((const void *)(uintptr_t)dxil, 1, len, f); fclose(f); } else slow_path[0] = 0;
        }
        u64 convert_t0 = now_ns();
        if (in) {
            on_big_stack(^{
                out = ir.CompileAndLink(compiler, NULL, in, &e);
            });
        }
        u64 convert_ms = (now_ns() - convert_t0) / 1000000;
        if (convert_ms > 10000) {
            fprintf(stderr, "victory_metal: the converter took %llu ms over %llu bytes (%s)\n", convert_ms, len, key.UTF8String);
        } else if (slow_path[0]) {
            unlink(slow_path);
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

// VICTORY_METAL_NOBOUNDS_AB=1 (diagnostics, off by default): each title compute pipeline also gets a twin converted
// without the converter's bounds checks (compatibility flag 1 cleared; its own IR cache key), and with
// VICTORY_METAL_AB=<s> the "on" phases dispatch the twins, so one run measures what the bounds checks cost (the skinning's
// AGX code is ~1,100 bounds-checked loads). A twin may read outside a view where the title does: GPU address faults end
// such a run. =2 dispatches the twins for the whole run (no A/B needed), to check the picture they give.
// nb_twin() is read per dispatch without a lock; a twin is written once, before its pipeline is handed out.
static int nb_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("VICTORY_METAL_NOBOUNDS_AB");
        on = !e || !strcmp(e, "0") ? 0 : !strcmp(e, "2") ? 2 : 1;
        if (on == 1) fprintf(stderr, "victory_metal: VICTORY_METAL_NOBOUNDS_AB: compute pipelines get twins without bounds checks, dispatched in the A/B toggle's on phases\n");
        if (on == 2) fprintf(stderr, "victory_metal: VICTORY_METAL_NOBOUNDS_AB=2: compute pipelines get twins without bounds checks, dispatched for the whole run (held on, for picture checks)\n");
    }
    return on;
}
#define NB_SLOTS 8192
static _Atomic u64 nb_key[NB_SLOTS], nb_val[NB_SLOTS];
static void nb_put(u64 handle, u64 twin)
{
    u64 h = (handle >> 4) * 0x9E3779B97F4A7C15ull;
    for (int j = 0; j < NB_SLOTS; j++) {
        int s = (int)((h >> 51) + (u64)j) & (NB_SLOTS - 1);
        u64 expect = 0;
        if (atomic_load(&nb_key[s]) == 0 && atomic_compare_exchange_strong(&nb_key[s], &expect, handle)) { atomic_store(&nb_val[s], twin); return; }
    }
}
static u64 nb_twin(u64 handle)
{
    u64 h = (handle >> 4) * 0x9E3779B97F4A7C15ull;
    for (int j = 0; j < 64; j++) {
        int s = (int)((h >> 51) + (u64)j) & (NB_SLOTS - 1);
        u64 k = atomic_load(&nb_key[s]);
        if (k == handle) return atomic_load(&nb_val[s]);
        if (!k) return 0;
    }
    return 0;
}
// VICTORY_METAL_NOBOUNDS_SINGLE=1 (off by default): with VICTORY_METAL_NOBOUNDS_AB=2, convert and compile
// non-skipped compute pipelines once directly without bounds checks instead of building an unused checked copy.
static int nb_single_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("VICTORY_METAL_NOBOUNDS_SINGLE");
        on = e && strcmp(e, "0") != 0 && strcmp(e, "off") != 0;
        if (on) fprintf(stderr, "victory_metal: VICTORY_METAL_NOBOUNDS_SINGLE=1: compute pipelines under NOBOUNDS_AB=2 compile once without bounds checks\n");
    }
    return on;
}
// VICTORY_METAL_NOBOUNDS_GFX_SINGLE=1 (off by default): with VICTORY_METAL_NOBOUNDS_GFX_AB=2 or mesh2,
// convert and compile non-skipped graphics stages once directly without bounds checks instead of building
// an unused checked copy plus a duplicate twin.
static int nbg_single_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("VICTORY_METAL_NOBOUNDS_GFX_SINGLE");
        on = e && strcmp(e, "0") != 0 && strcmp(e, "off") != 0;
        if (on) fprintf(stderr, "victory_metal: VICTORY_METAL_NOBOUNDS_GFX_SINGLE=1: graphics pipelines under NOBOUNDS_GFX_AB=2/mesh2 compile once without bounds checks\n");
    }
    return on;
}
// VICTORY_METAL_TG_HINTS=1 (off by default): populate maxTotalThreadsPerThreadgroup and
// threadGroupSizeIsMultipleOfThreadExecutionWidth on compute pipeline descriptors from MSC reflection tg_size.
static int tg_hints_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("VICTORY_METAL_TG_HINTS");
        on = e && strcmp(e, "0") != 0 && strcmp(e, "off") != 0;
        if (on) fprintf(stderr, "victory_metal: VICTORY_METAL_TG_HINTS=1: compute pipeline descriptors set threadgroup size hints\n");
    }
    return on;
}

// The pipeline to bind for title compute pipeline `handle` now: its twin in an "on" phase (or always, with =2), else
// itself.
static inline u64 nb_pick(u64 handle)
{
    int on = nb_on();
    if (!on || (on == 1 && (!ab_period() || !ab_twin_keep()))) return handle;
    u64 t = nb_twin(handle);
    if (t) { atomic_fetch_add(&nb_used, 1); return t; }
    return handle;
}

// Converts one DXIL stage with compatibility bit 0 (bounds checks) cleared; always clears compat_tls before returning.
static id<MTLFunction> convert_nobounds_as(u64 dxil, u64 len, int mode, long *vertex_output, int dual, char *err, size_t errlen, NSString **json)
{
    compat_tls = compat_flags() & ~(uint64_t)1;
    id<MTLFunction> fn = convert_as(dxil, len, mode, vertex_output, dual, err, errlen, json);
    compat_tls = 0;
    return fn;
}

// VICTORY_METAL_NOBOUNDS_GFX_AB=1|2|mesh|mesh2 (diagnostics, off by default): mirror of VICTORY_METAL_NOBOUNDS_AB for
// graphics render pipelines. =1 (A/B via ab_keep) and =2 (held on) clear bounds checks on all stages (first, geometry,
// fragment); =mesh (A/B) and =mesh2 (held on) clear them only on the first/geometry (mesh/vertex/object) stages while
// keeping fragment bounds checks on. Each twin is retained on its original pipeline via objc_setAssociatedObject
// (&nbg_key), so release_handle automatically frees the twin and pointer reuse can never bind a stale twin.
static char nbg_key;
static int nbg_on(void)
{
    static dispatch_once_t once;
    static int on;
    dispatch_once(&once, ^{
        const char *e = getenv("VICTORY_METAL_NOBOUNDS_GFX_AB");
        if (!e || !*e || !strcmp(e, "0")) on = 0;
        else if (!strcmp(e, "1")) on = 1;
        else if (!strcmp(e, "2")) on = 2;
        else if (!strcmp(e, "mesh")) on = 3;
        else if (!strcmp(e, "mesh2")) on = 4;
        else {
            fprintf(stderr, "victory_metal: unknown VICTORY_METAL_NOBOUNDS_GFX_AB=%s (use 1, 2, mesh, mesh2); off\n", e);
            on = 0;
        }
        if (on == 1) fprintf(stderr, "victory_metal: VICTORY_METAL_NOBOUNDS_GFX_AB=1: graphics pipelines get twins without bounds checks (all stages), bound in the A/B toggle's on phases\n");
        if (on == 2) fprintf(stderr, "victory_metal: VICTORY_METAL_NOBOUNDS_GFX_AB=2: graphics pipelines get twins without bounds checks (all stages), bound for the whole run (held on)\n");
        if (on == 3) fprintf(stderr, "victory_metal: VICTORY_METAL_NOBOUNDS_GFX_AB=mesh: graphics pipelines get twins without bounds checks on first/geometry stages only (fragment checks kept), bound in the A/B toggle's on phases\n");
        if (on == 4) fprintf(stderr, "victory_metal: VICTORY_METAL_NOBOUNDS_GFX_AB=mesh2: graphics pipelines get twins without bounds checks on first/geometry stages only (fragment checks kept), bound for the whole run (held on)\n");
    });
    return on;
}
static inline id<MTLRenderPipelineState> nbg_pick(u64 handle)
{
    id<MTLRenderPipelineState> p = OBJ(handle);
    int on = nbg_on();
    if (!on || !p) return p;
    if ((on == 1 || on == 3) && (!ab_period() || !ab_twin_keep())) return p;
    id<MTLRenderPipelineState> t = objc_getAssociatedObject(p, &nbg_key);
    if (t) { atomic_fetch_add(&nbg_used, 1); return t; }
    return p;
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

// VICTORY_METAL_LABELS=1 names title pipelines in Metal shader validation reports.
// VICTORY_METAL_PIPE_NAMES=1 joins the logged handles to the title's shader hashes.
// Use translated shader keys so a reported label can enable validation in another run.
static NSString *pipeline_shader_key(u64 dxil, u64 len, int mode, int dual)
{
    return [ir_cache_key(dxil, len, mode, dual) substringToIndex:16];
}
static void log_pipeline_label(NSString *label, u64 handle)
{
    if (label) fprintf(stderr, "victory_metal: label %s = pipeline %#llx\n", label.UTF8String, (unsigned long long)handle);
}
static NTSTATUS make_pipeline(void *p)
{
    struct pipeline_args *a = p;
    // Bit 32 of kind: VICTORY_METAL_NOBOUNDS_SKIP names one of this pipeline's title shaders (matched on the Rust
    // side, where the title's hashes are known; they stay the same when a translation switch changes the DXIL).
    int keep_title = (int)((a->kind >> 32) & 1);
    u64 kind = a->kind & 0xffffffffull;
    if (kind != 0) {
        SAY(a->err, "pipeline kind %llu: use the graphics entry", kind);
        return 0;
    }
    @autoreleasepool {
        // Determine bounds-check skip before conversion so VICTORY_METAL_NOBOUNDS_SINGLE=1 can build once.
        int nb_keep_checks = 0;
        u64 dxil_fnv = 0;
        int have_fnv = 0;
        if (nb_on() && keep_title) {
            nb_keep_checks = 1;
        }
        if (nb_on() && !nb_keep_checks) {
            const char *skip = getenv("VICTORY_METAL_NOBOUNDS_SKIP");
            if (skip && *skip) {
                u64 fh = 1469598103934665603ull;
                for (u64 i = 0; i < a->len; i++) fh = (fh ^ ((const unsigned char *)(uintptr_t)a->dxil)[i]) * 1099511628211ull;
                dxil_fnv = fh; have_fnv = 1;
                char fx[17];
                snprintf(fx, sizeof fx, "%016llx", fh);
                if (strcasestr(skip, fx)) nb_keep_checks = 1;
            }
        }
        int single_nb = nb_single_on() && nb_on() == 2 && !nb_keep_checks;
        u64 t = now_ns();
        NSString *json = nil;
        if (single_nb) compat_tls = compat_flags() & ~(uint64_t)1;
        id<MTLFunction> function = convert(a->dxil, a->len, a->err, sizeof(a->err), &json);
        if (single_nb) compat_tls = 0;
        a->convert_us = (now_ns() - t) / 1000;
        if (!function) return 0;
        three(json, "tg_size", &a->threads_x);
        u64 tg_total = a->threads_x * (a->threads_y ? a->threads_y : 1) * (a->threads_z ? a->threads_z : 1);
        int apply_tg = tg_hints_on() && tg_total > 0 && tg_total <= 1024;
        NSString *label = pipeline_labels ? [@"c-" stringByAppendingString:pipeline_shader_key(a->dxil, a->len, PLAIN, 0)] : nil;
        if (label && single_nb) label = [label stringByAppendingString:@"-nb"];
        t = now_ns();
        NSError *error = nil;
        id<MTLComputePipelineState> pipeline = nil;
        if (use_binary_archive()) {
            MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
            cd.computeFunction = function;
            if (label) cd.label = label;
            if (apply_tg) {
                cd.maxTotalThreadsPerThreadgroup = (NSUInteger)tg_total;
                if ((tg_total % 32) == 0) cd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            }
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
                    mark_archive_dirty(0, a->dxil, a->len, 0, 0, t);
                }
            }
        } else if (label || apply_tg) {
            MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
            cd.computeFunction = function;
            if (label) cd.label = label;
            if (apply_tg) {
                cd.maxTotalThreadsPerThreadgroup = (NSUInteger)tg_total;
                if ((tg_total % 32) == 0) cd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            }
            pipeline = [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:&error];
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
        if (pipeline_labels) log_pipeline_label(pipeline.label, a->handle);
        if (nb_on() && keep_title) {
            fprintf(stderr, "victory_metal: pipeline %#llx keeps its bounds checks (its title shader is in VICTORY_METAL_NOBOUNDS_SKIP)\n", a->handle);
        } else if (nb_on() && nb_keep_checks && have_fnv) {
            fprintf(stderr, "victory_metal: pipeline %#llx (fnv %016llx) keeps its bounds checks (VICTORY_METAL_NOBOUNDS_SKIP)\n", a->handle, (unsigned long long)dxil_fnv);
        }
        if (single_nb) {
            atomic_fetch_add(&nb_made, 1);
        } else if (nb_on() && !nb_keep_checks) {
            // The twin: the same DXIL converted with the bounds-check flag cleared.
            char nerr[256] = {0};
            compat_tls = compat_flags() & ~(uint64_t)1;
            id<MTLFunction> nf = convert(a->dxil, a->len, nerr, sizeof nerr, NULL);
            compat_tls = 0;
            NSError *ne = nil;
            id<MTLComputePipelineState> np = nil;
            if (nf && (label || apply_tg)) {
                // VICTORY_METAL_LABELS=1: the twin is named "<label>-nb" and logged with its DXIL FNV, so a shader
                // validation report against it gives the hash VICTORY_METAL_NOBOUNDS_SKIP takes.
                MTLComputePipelineDescriptor *nd = [MTLComputePipelineDescriptor new];
                nd.computeFunction = nf;
                if (label) nd.label = [label stringByAppendingString:@"-nb"];
                if (apply_tg) {
                    nd.maxTotalThreadsPerThreadgroup = (NSUInteger)tg_total;
                    if ((tg_total % 32) == 0) nd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                }
                np = [device newComputePipelineStateWithDescriptor:nd options:MTLPipelineOptionNone reflection:nil error:&ne];
                if (np && label) {
                    u64 fh = have_fnv ? dxil_fnv : 1469598103934665603ull;
                    if (!have_fnv) for (u64 i = 0; i < a->len; i++) fh = (fh ^ ((const unsigned char *)(uintptr_t)a->dxil)[i]) * 1099511628211ull;
                    fprintf(stderr, "victory_metal: label %s = no-bounds twin of pipeline %#llx (fnv %016llx)\n",
                            nd.label.UTF8String, (unsigned long long)a->handle, (unsigned long long)fh);
                }
            } else if (nf) {
                np = [device newComputePipelineStateWithFunction:nf error:&ne];
            }
            if (np) { nb_put(a->handle, hand_out(np)); atomic_fetch_add(&nb_made, 1); }
            else atomic_fetch_add(&nb_failed, 1);
        }
        const char *conc_list = getenv("VICTORY_METAL_CONCURRENT_PIPES");
        if (conc_list || getenv("VICTORY_METAL_GPU_TIMES")) {
            u64 h = have_fnv ? dxil_fnv : 1469598103934665603ull;
            if (!have_fnv) for (u64 i = 0; i < a->len; i++) h = (h ^ ((const unsigned char *)(uintptr_t)a->dxil)[i]) * 1099511628211ull;
            if (getenv("VICTORY_METAL_GPU_TIMES")) {  // with the IR cache file, to run the converted copy alone (harness realdil)
                if (single_nb) compat_tls = compat_flags() & ~(uint64_t)1;
                NSString *irk = ir_cache_key(a->dxil, a->len, PLAIN, 0);
                if (single_nb) compat_tls = 0;
                fprintf(stderr, "victory_metal: compute pipeline %#llx dxil %llu bytes fnv %016llx ir %s\n", a->handle, a->len, h,
                        irk.UTF8String);
            }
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

// Render pipeline variants with the same translated stages share their label.
static NSString *graphics_pipeline_label(const struct graphics_args *a, int dual)
{
    u64 kind = a->kind & 0xffffffffull;
    int first_mode = kind == 3 ? EMULATED_VERTEX : PLAIN;
    NSMutableString *label = [NSMutableString stringWithFormat:@"g%llu-%@", (unsigned long long)kind,
                              pipeline_shader_key(a->first, a->first_len, first_mode, 0)];
    if (kind == 3)
        [label appendFormat:@"-%@", pipeline_shader_key(a->geometry, a->geometry_len, EMULATED_GEOMETRY, 0)];
    if (a->fragment)
        [label appendFormat:@"-%@", pipeline_shader_key(a->fragment, a->fragment_len, PLAIN, dual)];
    return label;
}

static MTLVertexDescriptor *graphics_vertex_descriptor(const struct graphics_args *a, NSString *json)
{
    if (!a->inputs) return nil;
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
    return v;
}

static NTSTATUS make_graphics(void *p)
{
    struct graphics_args *a = p;
    // Bits 32-35 of kind: matched on the Rust side against title shader hashes in VICTORY_METAL_NOBOUNDS_GFX_SKIP
    // (stable across translation switches such as VICTORY_GUARD_STORES=1, mirroring bit 32 of pipeline_args.kind).
    // Bit 32 keeps bounds checks on all stages; bits 33/34/35 keep them on first/geometry/fragment respectively.
    int keep_all = (int)((a->kind >> 32) & 1);
    int keep_first = keep_all || (int)((a->kind >> 33) & 1);
    int keep_geom = keep_all || (int)((a->kind >> 34) & 1);
    int keep_frag = keep_all || (int)((a->kind >> 35) & 1);
    u64 kind = a->kind & 0xffffffffull;
    @autoreleasepool {
        const int nbg_mode = nbg_on();
        const int log_gfx_fnv = nbg_mode || getenv("VICTORY_METAL_GPU_TIMES") != NULL;
        u64 first_fnv = 0, geom_fnv = 0, frag_fnv = 0;
        char frag_hex[17] = "none";
        if (log_gfx_fnv) {
            first_fnv = fnv_bytes(a->first, a->first_len, 1469598103934665603ull);
            if (kind == 3) geom_fnv = fnv_bytes(a->geometry, a->geometry_len, 1469598103934665603ull);
            if (a->fragment) {
                frag_fnv = fnv_bytes(a->fragment, a->fragment_len, 1469598103934665603ull);
                snprintf(frag_hex, sizeof frag_hex, "%016llx", frag_fnv);
            }
        }
        int nb_first = 0, nb_geom = 0, nb_frag = 0;
        int skip_fnv_first = 0, skip_fnv_geom = 0, skip_fnv_frag = 0;
        if (nbg_mode) {
            const int nbg_mesh_only = (nbg_mode == 3 || nbg_mode == 4);
            nb_first = !keep_first;
            nb_geom = (kind == 3) && !keep_geom;
            nb_frag = (a->fragment != 0) && !nbg_mesh_only && !keep_frag;
            const char *skip = getenv("VICTORY_METAL_NOBOUNDS_GFX_SKIP");
            if (skip && *skip && (nb_first || nb_geom || nb_frag)) {
                char fx[17];
                if (nb_first) {
                    snprintf(fx, sizeof fx, "%016llx", first_fnv);
                    if (strcasestr(skip, fx)) { nb_first = 0; skip_fnv_first = 1; }
                }
                if (kind == 3 && nb_geom) {
                    snprintf(fx, sizeof fx, "%016llx", geom_fnv);
                    if (strcasestr(skip, fx)) { nb_geom = 0; skip_fnv_geom = 1; }
                }
                if (a->fragment && nb_frag) {
                    snprintf(fx, sizeof fx, "%016llx", frag_fnv);
                    if (strcasestr(skip, fx)) { nb_frag = 0; skip_fnv_frag = 1; }
                }
            }
        }
        int single_nbg = nbg_single_on() && (nbg_mode == 2 || nbg_mode == 4) && (nb_first || nb_geom || nb_frag);
        // Dual-source blending: the first target's blending reads the
        // second source (MTLBlendFactorSource1Color to
        // OneMinusSource1Alpha, 15 to 18).
        static const int factors_at[] = {1, 6, 14, 19};
        int dual = 0;
        for (int i = 0; i < 4 && (a->blend[0] & 1); i++) {
            u64 factor = a->blend[0] >> factors_at[i] & 31;
            dual |= factor >= 15 && factor <= 18;
        }
        u64 t = now_ns();
        NSString *json = nil;
        long vertex_output = 0;
        id<MTLFunction> first = nil;
        if (single_nbg && nb_first) {
            first = kind == 3
                ? convert_nobounds_as(a->first, a->first_len, EMULATED_VERTEX, &vertex_output, 0, a->err, sizeof(a->err), NULL)
                : convert_nobounds_as(a->first, a->first_len, PLAIN, NULL, 0, a->err, sizeof(a->err), &json);
            if (!first) {
                single_nbg = 0; vertex_output = 0; json = nil; a->err[0] = 0;
            }
        }
        if (!first) {
            first = kind == 3
                ? convert_as(a->first, a->first_len, EMULATED_VERTEX, &vertex_output, 0, a->err, sizeof(a->err), NULL)
                : convert(a->first, a->first_len, a->err, sizeof(a->err), &json);
        }
        id<MTLFunction> geometry = nil;
        if (first && kind == 3) {
            if (single_nbg && nb_geom) {
                geometry = convert_nobounds_as(a->geometry, a->geometry_len, EMULATED_GEOMETRY, &vertex_output, 0, a->err, sizeof(a->err), &json);
                if (!geometry) { single_nbg = 0; json = nil; a->err[0] = 0; }
            }
            if (!geometry) {
                geometry = convert_as(a->geometry, a->geometry_len, EMULATED_GEOMETRY, &vertex_output, 0, a->err, sizeof(a->err), &json);
            }
        }
        id<MTLFunction> fragment = nil;
        if (first && (kind != 3 || geometry) && a->fragment) {
            if (single_nbg && nb_frag) {
                fragment = convert_nobounds_as(a->fragment, a->fragment_len, PLAIN, NULL, dual, a->err, sizeof(a->err), NULL);
                if (!fragment) { single_nbg = 0; a->err[0] = 0; }
            }
            if (!fragment) {
                fragment = convert_as(a->fragment, a->fragment_len, PLAIN, NULL, dual, a->err, sizeof(a->err), NULL);
            }
        }
        a->convert_us = (now_ns() - t) / 1000;
        if (!first || (kind == 3 && !geometry) || (a->fragment && !fragment)) return 0;
        NSString *label = pipeline_labels ? graphics_pipeline_label(a, dual) : nil;
        if (label && single_nbg) label = [label stringByAppendingString:@"-nb"];
        const int allow_archive = !single_nbg && archive_takes(fragment);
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
            if (kind == 1) {
                MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                if (label) d.label = label;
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
                if (a->inputs) d.vertexDescriptor = graphics_vertex_descriptor(a, json);
                if (allow_archive) {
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
                            mark_archive_dirty(1, a->first, a->first_len, a->fragment, a->fragment_len, t);
                        }
                    }
                } else {
                    pipeline = [device newRenderPipelineStateWithDescriptor:d error:&error];
                    RETRY_COMPILE("render", pipeline = [device newRenderPipelineStateWithDescriptor:d error:&error]);
                }
            } else if (kind == 2) {
                three(json, "num_threads", a->threads);
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                if (label) d.label = label;
                d.meshFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                u64 threads = a->threads[0] * (a->threads[1] ? a->threads[1] : 1) * (a->threads[2] ? a->threads[2] : 1);
                if (threads) d.maxTotalThreadsPerMeshThreadgroup = threads;
                if (allow_archive) {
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
                            mark_archive_dirty(kind == 3 ? 3 : 2, a->first, a->first_len, a->fragment, a->fragment_len, t);
                        }
                    }
                } else {
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
                    RETRY_COMPILE("mesh", pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error]);
                }
            } else if (kind == 3) {
                long payload = number(json, "max_payload_size_in_bytes", 0);
                long prims = number(json, "max_input_primitives_per_mesh_threadgroup", 0);
                if (vertex_output <= 0 || payload <= 0 || prims <= 0) {
                    SAY(a->err, "geometry emulation sizes: vertex output %ld, payload %ld, primitives %ld", vertex_output, payload, prims);
                    return 0;
                }
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                if (label) d.label = label;
                d.objectFunction = first;
                d.meshFunction = geometry;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                if (allow_archive) {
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
                            mark_archive_dirty(kind == 3 ? 3 : 2, a->first, a->first_len, a->fragment, a->fragment_len, t);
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
                SAY(a->err, "graphics kind %llu unknown", kind);
                return 0;
            }
            a->build_us = (now_ns() - t) / 1000;
            if (!pipeline) {
                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                return 0;
            }
            a->handle = hand_out(pipeline);
            if (pipeline_labels) log_pipeline_label(pipeline.label, a->handle);
            pt_note_pipeline(pipeline, a->colors, a->blend, fragment != nil);
            if (kind == 2) mmg_note_pipeline(pipeline, a->first, a->first_len, a->fragment, a->fragment_len);
            if (log_gfx_fnv) {
                if (kind == 3)
                    fprintf(stderr, "victory_metal: graphics pipeline %#llx kind geometry first %016llx (%llu bytes) geometry %016llx (%llu bytes) fragment %s (%llu bytes)\n",
                            a->handle, first_fnv, a->first_len, geom_fnv, a->geometry_len, frag_hex, a->fragment_len);
                else
                    fprintf(stderr, "victory_metal: graphics pipeline %#llx kind %s first %016llx (%llu bytes) fragment %s (%llu bytes)\n",
                            a->handle, kind == 2 ? "mesh" : "vertex", first_fnv, a->first_len, frag_hex, a->fragment_len);
            }
            if (nbg_mode) {
                if (keep_all) {
                    fprintf(stderr, "victory_metal: graphics pipeline %#llx keeps its bounds checks (its title shader is in VICTORY_METAL_NOBOUNDS_GFX_SKIP)\n", a->handle);
                } else {
                    if (keep_first)
                        fprintf(stderr, "victory_metal: graphics pipeline %#llx %s stage keeps its bounds checks (its title shader is in VICTORY_METAL_NOBOUNDS_GFX_SKIP)\n",
                                a->handle, kind == 2 ? "mesh" : "vertex");
                    if (kind == 3 && keep_geom)
                        fprintf(stderr, "victory_metal: graphics pipeline %#llx geometry stage keeps its bounds checks (its title shader is in VICTORY_METAL_NOBOUNDS_GFX_SKIP)\n", a->handle);
                    if (a->fragment && !(nbg_mode == 3 || nbg_mode == 4) && keep_frag)
                        fprintf(stderr, "victory_metal: graphics pipeline %#llx fragment stage keeps its bounds checks (its title shader is in VICTORY_METAL_NOBOUNDS_GFX_SKIP)\n", a->handle);
                }
                if (skip_fnv_first)
                    fprintf(stderr, "victory_metal: graphics pipeline %#llx %s stage (fnv %016llx) keeps its bounds checks (VICTORY_METAL_NOBOUNDS_GFX_SKIP)\n",
                            a->handle, kind == 2 ? "mesh" : "vertex", first_fnv);
                if (skip_fnv_geom)
                    fprintf(stderr, "victory_metal: graphics pipeline %#llx geometry stage (fnv %016llx) keeps its bounds checks (VICTORY_METAL_NOBOUNDS_GFX_SKIP)\n",
                            a->handle, geom_fnv);
                if (skip_fnv_frag)
                    fprintf(stderr, "victory_metal: graphics pipeline %#llx fragment stage (fnv %016llx) keeps its bounds checks (VICTORY_METAL_NOBOUNDS_GFX_SKIP)\n",
                            a->handle, frag_fnv);
                if (single_nbg) {
                    atomic_fetch_add(&nbg_made, 1);
                } else if (nb_first || nb_geom || nb_frag) {
                    char nerr[256] = {0};
                    long n_vertex_output = vertex_output;
                    NSString *njson = json;
                    id<MTLFunction> nfirst = first;
                    if (nb_first) {
                        if (kind == 3) {
                            n_vertex_output = 0;
                            nfirst = convert_nobounds_as(a->first, a->first_len, EMULATED_VERTEX, &n_vertex_output, 0, nerr, sizeof nerr, NULL);
                        } else {
                            NSString *fj = nil;
                            nfirst = convert_nobounds_as(a->first, a->first_len, PLAIN, NULL, 0, nerr, sizeof nerr, &fj);
                            if (fj) njson = fj;
                        }
                    }
                    id<MTLFunction> ngeometry = geometry;
                    if (nfirst && kind == 3) {
                        if (nb_geom) {
                            NSString *gj = nil;
                            ngeometry = convert_nobounds_as(a->geometry, a->geometry_len, EMULATED_GEOMETRY, &n_vertex_output, 0, nerr, sizeof nerr, &gj);
                            if (gj) njson = gj;
                        } else if (n_vertex_output != vertex_output) {
                            NSString *gj = nil;
                            ngeometry = convert_as(a->geometry, a->geometry_len, EMULATED_GEOMETRY, &n_vertex_output, 0, nerr, sizeof nerr, &gj);
                            if (gj) njson = gj;
                        }
                    }
                    id<MTLFunction> nfragment = fragment;
                    if (nfirst && (kind != 3 || ngeometry) && a->fragment && nb_frag)
                        nfragment = convert_nobounds_as(a->fragment, a->fragment_len, PLAIN, NULL, dual, nerr, sizeof nerr, NULL);
                    NSError *ne = nil;
                    id<MTLRenderPipelineState> np = nil;
                    if (nfirst && (kind != 3 || ngeometry) && (!a->fragment || nfragment)) {
                        if (kind == 1) {
                            MTLRenderPipelineDescriptor *nd = [MTLRenderPipelineDescriptor new];
                            if (label) nd.label = [label stringByAppendingString:@"-nb"];
                            nd.vertexFunction = nfirst;
                            nd.fragmentFunction = nfragment;
                            targets(nd.colorAttachments);
                            nd.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                            nd.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                            nd.rasterSampleCount = a->samples ? a->samples : 1;
                            nd.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                            nd.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)a->topology;
                            if (a->inputs) nd.vertexDescriptor = graphics_vertex_descriptor(a, njson);
                            np = [device newRenderPipelineStateWithDescriptor:nd error:&ne];
                        } else if (kind == 2) {
                            u64 nthreads[3] = {0, 0, 0};
                            three(njson, "num_threads", nthreads);
                            if (nthreads[0] == a->threads[0] && nthreads[1] == a->threads[1] && nthreads[2] == a->threads[2]) {
                                MTLMeshRenderPipelineDescriptor *nd = [MTLMeshRenderPipelineDescriptor new];
                                if (label) nd.label = [label stringByAppendingString:@"-nb"];
                                nd.meshFunction = nfirst;
                                nd.fragmentFunction = nfragment;
                                targets(nd.colorAttachments);
                                nd.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                                nd.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                                nd.rasterSampleCount = a->samples ? a->samples : 1;
                                nd.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                                u64 threads = a->threads[0] * (a->threads[1] ? a->threads[1] : 1) * (a->threads[2] ? a->threads[2] : 1);
                                if (threads) nd.maxTotalThreadsPerMeshThreadgroup = threads;
                                np = [device newRenderPipelineStateWithMeshDescriptor:nd options:MTLPipelineOptionNone reflection:nil error:&ne];
                            }
                        } else if (kind == 3) {
                            long npayload = number(njson, "max_payload_size_in_bytes", 0);
                            long nprims = number(njson, "max_input_primitives_per_mesh_threadgroup", 0);
                            long ninst = number(njson, "instance_count", 1);
                            if (n_vertex_output > 0 && npayload > 0 && nprims > 0
                                && (u64)nprims == a->threads[1] && (u64)ninst == a->threads[2]
                                && (u64)(npayload / n_vertex_output / 3 * 3) >= a->threads[0]) {
                                MTLMeshRenderPipelineDescriptor *nd = [MTLMeshRenderPipelineDescriptor new];
                                if (label) nd.label = [label stringByAppendingString:@"-nb"];
                                nd.objectFunction = nfirst;
                                nd.meshFunction = ngeometry;
                                nd.fragmentFunction = nfragment;
                                targets(nd.colorAttachments);
                                nd.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                                nd.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                                nd.rasterSampleCount = a->samples ? a->samples : 1;
                                nd.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                                np = [device newRenderPipelineStateWithMeshDescriptor:nd options:MTLPipelineOptionNone reflection:nil error:&ne];
                                if (np && (u64)np.maxTotalThreadsPerObjectThreadgroup < a->threads[0]) np = nil;
                            }
                        }
                    }
                    if (np) {
                        if (pipeline_labels && np.label) {
                            if (kind == 3)
                                fprintf(stderr, "victory_metal: label %s = no-bounds twin of graphics pipeline %#llx (first %016llx geometry %016llx fragment %s)\n",
                                        np.label.UTF8String, (unsigned long long)a->handle, (unsigned long long)first_fnv, (unsigned long long)geom_fnv, frag_hex);
                            else
                                fprintf(stderr, "victory_metal: label %s = no-bounds twin of graphics pipeline %#llx (first %016llx fragment %s)\n",
                                        np.label.UTF8String, (unsigned long long)a->handle, (unsigned long long)first_fnv, frag_hex);
                        }
                        objc_setAssociatedObject(pipeline, &nbg_key, np, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
                        atomic_fetch_add(&nbg_made, 1);
                    } else if (atomic_fetch_add(&nbg_failed, 1) < 8) {
                        fprintf(stderr, "victory_metal: NOBOUNDS_GFX_AB twin failed for pipeline %#llx (kind %llu): %s\n",
                                a->handle, kind, ne ? (ne.localizedDescription.UTF8String ?: "?") : (nerr[0] ? nerr : "stage/thread mismatch"));
                    }
                }
            }
            a->ok = 1;
            if (kind == 2 && getenv("VICTORY_METAL_GPU_TIMES"))  // the mesh stage's IR cache file (harness mtl/agx/meshtool)
                fprintf(stderr, "victory_metal: mesh pipeline %#llx ir %s fragment %s formats %llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu depth %llu stencil %llu samples %llu\n",
                        a->handle, ir_cache_key(a->first, a->first_len, PLAIN, 0).UTF8String,
                        a->fragment ? ir_cache_key(a->fragment, a->fragment_len, PLAIN, dual).UTF8String : "none",
                        a->colors[0], a->colors[1], a->colors[2], a->colors[3], a->colors[4], a->colors[5], a->colors[6], a->colors[7],
                        a->depth, a->stencil, a->samples);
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
        pt_note_depth(state, a->compare, a->write, a->stencil);
        mmg_note_depth(state, a->compare, a->write, a->stencil);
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
    K_EXPAND_RECTS_INDIRECT = 26, // slot, src_buf, src_off, stride, max_rects, elems_len, elems...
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
    K_CHAIN = 43,    // VICTORY_METAL_QUEUE_CHAINS: the title queue of what follows: chain index, D3D12 list type, flags
    K_MESH_CV = 44,  // VICTORY_METAL_MESH_CV: the mesh K_INDIRECT after it may run as its pipeline's twin: compute
                     // pipeline, vertex + pixel pipeline, threads per group, bytes per group, vertices per group, byte of
                     // the output address in the compute arguments (the K_ARGS of stage 4 before it)
    K_MESH_MERGE = 45, // VICTORY_METAL_MESH_MERGE=1: the mesh K_INDIRECT after it may be drawn with its neighbours as one
                     // draw of the pipeline's merged twin: twin pipeline, bytes of user data at the start of the mesh and
                     // pixel stages' K_ARGS, the byte in each stage's twin arguments where the table's address goes
                     // (0xffffffff: that stage reads no table)
    K_VISIBILITY_SCOPE = 46, // diagnostic: begin, recording, heap, index
};

// Permit mesh merging in CV-free scan ranges of a mixed submission.
// Malformed streams conservatively retain the old non-merged path.
static int cv_merge_scan_has_cv(const u64 *words, u64 size, u64 start, u64 ahead_end)
{
    if (start > size || ahead_end > size || (ahead_end && ahead_end < start)) return 1;
    for (u64 at = start; at < size;) {
        u64 header = words[at], kind = header & 0xffff, len = (header >> 16) & 0xffff;
        if (ahead_end ? at >= ahead_end : (kind == K_END_PASS || kind == K_PASS)) return 0;
        if (!len || len > size - at || (ahead_end && len > ahead_end - at)) return 1;
        if (kind == K_MESH_CV) return 1;
        at += len;
    }
    return ahead_end && ahead_end != size;
}

static int cv_merge_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_CV_MERGE"); on = e && strcmp(e, "1") == 0; }
    return on && (!ab_period() || !ab_cv_merge_only || ab_state);
}

// This experiment samples private visibility results. It does not service a
// guest ResolveQueryData or use the sampling buffer to make any draw decision.
#define SHADOW_VISIBILITY_LIMIT 512

struct visibility_pair { u64 begin, end; };
struct visibility_plan {
    unsigned candidates, selected, overlap, unpaired, stray_end, boundary, capacity, invalid;
    struct visibility_pair pairs[SHADOW_VISIBILITY_LIMIT];
};

static void shadow_visibility_plan(struct visibility_plan *plan, const u64 *words, u64 size)
{
    struct open_scope { u64 begin; const u64 *key; bool duplicate; } open[SHADOW_VISIBILITY_LIMIT];
    unsigned count = 0;
    u64 segment = 0;
    bool over_capacity = false, invalid = false;
    for (u64 at = 0; at < size;) {
        u64 kind = words[at] & 0xffff, len = (words[at] >> 16) & 0xffff;
        if (!len || len > size - at) { invalid = true; break; }
        // The temporal scaler may commit part of the submission. The
        // spatial scaler uses the current buffer's compute encoder.
        if (kind == K_DRAIN || kind == K_TEMPORAL_UPSCALE) segment = at;
        if (kind == K_VISIBILITY_SCOPE) {
            const u64 *o = words + at + 1;
            if (len != 5 || o[0] > 1) { invalid = true; break; }
            if (o[0]) plan->candidates++;
            if (plan->candidates > SHADOW_VISIBILITY_LIMIT) over_capacity = true;
            if (!over_capacity) {
                unsigned i = 0;
                while (i < count && memcmp(open[i].key, o + 1, 3 * sizeof(u64)) != 0) i++;
                if (o[0]) {
                    if (i == count) open[count++] = (struct open_scope){ .begin = at, .key = o + 1 };
                    else { open[i].duplicate = true; plan->unpaired++; }
                } else if (i == count) {
                    plan->stray_end++;
                } else {
                    struct open_scope start = open[i];
                    open[i] = open[--count];
                    if (start.duplicate) plan->unpaired++;
                    else if (start.begin < segment) plan->boundary++;
                    // Earliest finish gives the largest non-overlapping sample.
                    // Overlapping scopes cannot share Metal's active result slot.
                    else if (plan->selected && start.begin < plan->pairs[plan->selected - 1].end) plan->overlap++;
                    else plan->pairs[plan->selected++] = (struct visibility_pair){start.begin, at};
                }
            }
        }
        at += len;
    }
    plan->unpaired += count;
    if (invalid || over_capacity) {
        plan->selected = plan->overlap = plan->unpaired = plan->boundary = 0;
        if (invalid) plan->invalid = plan->candidates;
        else plan->capacity = plan->candidates;
    }
}

struct visibility_observation {
    unsigned first_buffer, buffer_count;
    unsigned char closed;
};

struct visibility_shadow {
    unsigned requested, slots, sealed;
    int active;
    bool started, discarded, drew_direct, other_draw_command;
    struct visibility_pair pairs[SHADOW_VISIBILITY_LIMIT];
    struct visibility_observation observations[SHADOW_VISIBILITY_LIMIT];
};

static bool shadow_visibility_pass_needed(const struct visibility_shadow *state, const u64 *words, u64 size, u64 at)
{
    if (state->active >= 0 && !state->discarded) return true;
    if (state->slots >= state->requested) return false;
    u64 begin = state->pairs[state->slots].begin;
    while (at < size && at <= begin) {
        if (at == begin) return true;
        u64 kind = words[at] & 0xffff, len = (words[at] >> 16) & 0xffff;
        if (!len || len > size - at || kind == K_PASS || kind == K_END_PASS || kind == K_DRAIN) return false;
        at += len;
    }
    return false;
}

static void shadow_visibility_start(struct visibility_shadow *state, id<MTLRenderCommandEncoder> render, int buffer_index)
{
    if (!state || state->active < 0 || state->discarded || state->started || !render || buffer_index < 0) return;
    struct visibility_observation *item = &state->observations[state->active];
    if (item->buffer_count == 0) item->first_buffer = (unsigned)buffer_index;
    // A scope owns each measured encoder between its first and last. If
    // that continuity breaks, none of the fragments prove its result.
    if (item->first_buffer + item->buffer_count != (unsigned)buffer_index) {
        state->discarded = true;
        return;
    }
    [render setVisibilityResultMode:MTLVisibilityResultModeCounting offset:(NSUInteger)state->active * sizeof(u64)];
    item->buffer_count++;
    state->started = true;
}

static void shadow_visibility_scope(struct visibility_shadow *state, id<MTLRenderCommandEncoder> render, int buffer_index, u64 at, bool begin)
{
    if (begin) {
        if (state->slots >= state->requested || at != state->pairs[state->slots].begin) return;
        if (state->started && render) [render setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
        state->active = -1;
        state->started = false;
        state->active = (int)state->slots++;
        state->discarded = render && buffer_index < 0;
        state->drew_direct = state->other_draw_command = false;
        shadow_visibility_start(state, render, buffer_index);
    } else {
        if (state->active < 0 || at != state->pairs[state->active].end) return;
        if (state->started && render) [render setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
        struct visibility_observation *item = &state->observations[state->active];
        if (!state->discarded && item->buffer_count) {
            item->closed = state->other_draw_command ? 3 : state->drew_direct ? 2 : 1;
        }
        state->active = -1;
        state->started = false;
    }
}

static void shadow_visibility_end_encoder(struct visibility_shadow *state, id<MTLRenderCommandEncoder> render)
{
    if (!state->started) return;
    [render setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
    state->started = false;
}

struct visibility_stats {
    u64 candidates, rejected, completed, without_draw, zero, nonzero, other_zero, other_nonzero, lost, failed;
    u64 overlap, unpaired, stray_end, boundary, capacity, invalid, allocation, multi_encoder;
};

static void shadow_visibility_report(struct visibility_stats delta)
{
    static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
    static struct visibility_stats totals;
    static u64 started, start_present;
    os_unfair_lock_lock(&lock);
    u64 now = now_ns();
    u64 present = atomic_load_explicit(&shadow_latest_present, memory_order_relaxed);
    if (!started) { started = now; start_present = present; }
    totals.candidates += delta.candidates;
    totals.rejected += delta.rejected;
    totals.completed += delta.completed;
    totals.without_draw += delta.without_draw;
    totals.zero += delta.zero;
    totals.nonzero += delta.nonzero;
    totals.other_zero += delta.other_zero;
    totals.other_nonzero += delta.other_nonzero;
    totals.lost += delta.lost;
    totals.failed += delta.failed;
    totals.overlap += delta.overlap;
    totals.unpaired += delta.unpaired;
    totals.stray_end += delta.stray_end;
    totals.boundary += delta.boundary;
    totals.capacity += delta.capacity;
    totals.invalid += delta.invalid;
    totals.allocation += delta.allocation;
    totals.multi_encoder += delta.multi_encoder;
    if (now - started < 5000000000ull) { os_unfair_lock_unlock(&lock); return; }
    double seconds = (now - started) / 1e9;
    u64 first_present = start_present;
    struct visibility_stats result = totals;
    totals = (struct visibility_stats){0};
    started = now;
    start_present = present;
    os_unfair_lock_unlock(&lock);
    fprintf(stderr, "victory_metal: visibility_shadow seconds=%.3f first_observed_present=%llu last_observed_present=%llu candidates=%llu rejected=%llu completed=%llu without_draw_commands=%llu direct_zero=%llu direct_nonzero=%llu other_zero=%llu other_nonzero=%llu lost=%llu failed=%llu rejected_overlap=%llu rejected_unpaired=%llu stray_end=%llu rejected_boundary=%llu rejected_capacity=%llu rejected_invalid=%llu rejected_allocation=%llu multi_encoder=%llu\n",
            seconds, first_present, present, result.candidates, result.rejected, result.completed, result.without_draw, result.zero, result.nonzero, result.other_zero, result.other_nonzero, result.lost, result.failed,
            result.overlap, result.unpaired, result.stray_end, result.boundary, result.capacity, result.invalid, result.allocation, result.multi_encoder);
}

// Own each segment's results on the physical buffer that wrote them.
static void shadow_visibility_attach(struct visibility_shadow *state, NSArray<id<MTLBuffer>> *buffers,
                                     id<MTLCommandBuffer> commands)
{
    unsigned first = state->sealed, count = state->slots - first;
    state->sealed = state->slots;
    if (!count && !buffers.count) return;
    size_t bytes = count * sizeof(struct visibility_observation);
    struct visibility_observation *observations = bytes ? malloc(bytes) : NULL;
    if (observations) memcpy(observations, state->observations + first, bytes);
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        // Capture the array even if allocation failed. These resources are
        // unretained by this command buffer.
        (void)buffers;
        if (!count) return;
        struct visibility_stats result = { .candidates = count };
        if (done.status == MTLCommandBufferStatusCompleted && observations) {
            for (unsigned i = 0; i < count; i++) {
                struct visibility_observation item = observations[i];
                NSUInteger end = (NSUInteger)item.first_buffer + item.buffer_count;
                if (!item.closed || !item.buffer_count || end > buffers.count) { result.lost++; continue; }
                result.completed++;
                if (item.buffer_count > 1) result.multi_encoder++;
                if (item.closed == 1) {
                    result.without_draw++;
                    continue;
                }
                // The probe only needs zero versus nonzero. A sample in
                // any encoder makes the whole scope visible.
                bool visible = false;
                for (NSUInteger j = item.first_buffer; !visible && j < end; j++) {
                    const u64 *values = (const u64 *)buffers[j].contents;
                    visible = values[first + i] != 0;
                }
                if (item.closed == 3) {
                    if (visible) result.other_nonzero++;
                    else result.other_zero++;
                } else if (visible) result.nonzero++;
                else result.zero++;
            }
        } else {
            result.failed = count;
        }
        free(observations);
        shadow_visibility_report(result);
    }];
}

// VICTORY_METAL_MESH_MERGE=report (diagnostics, off by default): what the title's mesh ExecuteIndirects look like in the
// command stream, to see whether neighbouring ones could be one draw. The title issues about 3,000 of them a frame, each
// with ONE record (ExecuteIndirect stats: commands == record slots), and the GPU spends ~3.8 us on each (meshbench). Every
// mesh K_INDIRECT is compared with the one before it in the same render pass: a run goes on while nothing but the same
// pipeline, depth-stencil state and K_ARGS bytes (mesh and pixel stage) lie between them, since one draw could then take
// both records; otherwise a new run starts, for the first reason that applies. Printed every 5 s: the reasons, the run
// lengths (counted in commands, so "16-63: 900" means 900 commands sit in runs that long), and for runs that only the mesh
// stage's arguments broke, how many of their 32-bit words changed. All of it runs under submit_lock.
#define MM_ARGS_MAX 512
static int mm_report_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("VICTORY_METAL_MESH_MERGE");
        on = e && !strcmp(e, "report");
        if (on) fprintf(stderr, "victory_metal: mesh merge report on (VICTORY_METAL_MESH_MERGE=report): every 5 s\n");
    }
    return on;
}
static struct mm_stats {
    u64 frames, total, starts, first, other, pipe, dstate, margs, fargs, same, same_contig, contig, many, counted;
    u64 other_kind[32];
    u64 run_hist[7], wdiff_hist[7], runs;
    u64 combo[4], fwdiff_hist[7];  // same pipeline/depth state/nothing between: [mesh args differ | pixel args differ << 1]
    u64 wkind[2][2];               // changed words, [mesh, pixel][constant, in an 8-byte slot holding an address both times]
    u64 delta_hist[2][5];          // changed addresses' distance (bytes): < 64 KiB, < 16 MiB, < 2 GiB, more, went down
} mm;
static void mm_kinds(int st, const uint8_t *a, const uint8_t *b, u64 n)
{
    for (u64 i = 0; i + 4 <= n; i += 4) {
        if (!memcmp(a + i, b + i, 4)) continue;
        u64 s = i & ~7ull, x = 0, y = 0;
        if (s + 8 <= n) { memcpy(&x, a + s, 8); memcpy(&y, b + s, 8); }
        int addr = x >> 32 && y >> 32 && x >> 48 == 0 && y >> 48 == 0 && !(x & 3) && !(y & 3);  // 48-bit, 4-aligned
        mm.wkind[st][addr]++;
        if (addr && (i & 7) == 0) {
            u64 d = x - y;  // a is this command's, b the previous one's
            mm.delta_hist[st][x < y ? 4 : d < 65536 ? 0 : d < (16ull << 20) ? 1 : d < (2ull << 30) ? 2 : 3]++;
        }
    }
}
static struct mm_track {
    int have; u64 pipe, dstate; u64 other_kind;
    uint8_t margs[MM_ARGS_MAX], fargs[MM_ARGS_MAX], pmargs[MM_ARGS_MAX], pfargs[MM_ARGS_MAX];
    u64 mlen, flen, pmlen, pflen, mheap[2], fheap[2], pmheap[2], pfheap[2];
    u64 run, in_buf, in_off, in_next;
} mmt;
static void mm_run_end(void)
{
    if (!mmt.run) return;
    u64 r = mmt.run;
    mm.run_hist[r == 1 ? 0 : r < 4 ? 1 : r < 8 ? 2 : r < 16 ? 3 : r < 64 ? 4 : r < 256 ? 5 : 6] += r;
    mm.runs++;
    mmt.run = 0;
}
static void mm_note(u64 kind, u64 len, const u64 *o, u64 cur_pipe, u64 cur_dstate)
{
    switch (kind) {
    case K_ARGS:
        if (len == 6 && (o[0] == 1 || o[0] == 2)) {
            u64 n = o[2] < MM_ARGS_MAX ? o[2] : MM_ARGS_MAX;
            if (o[0] == 2) { memcpy(mmt.margs, (const void *)(uintptr_t)o[1], n); mmt.mlen = o[2]; mmt.mheap[0] = o[3]; mmt.mheap[1] = o[4]; }
            else { memcpy(mmt.fargs, (const void *)(uintptr_t)o[1], n); mmt.flen = o[2]; mmt.fheap[0] = o[3]; mmt.fheap[1] = o[4]; }
            return;
        }
        break;
    case K_RENDER_PIPELINE: case K_MESH_MERGE:
        return;
    case K_PASS: case K_END_PASS:
        mm_run_end();
        mmt.have = 0; mmt.other_kind = 0;
        return;
    case K_INDIRECT:
        if (len == 17 && o[0] == 3) {
            mm.total++;
            if (o[4] > 1) mm.many++;
            if (o[5]) mm.counted++;
            int cont = mmt.have && o[1] == mmt.in_buf && o[2] == mmt.in_next;
            if (cont) mm.contig++;
            u64 mn = mmt.mlen < MM_ARGS_MAX ? mmt.mlen : MM_ARGS_MAX, fn = mmt.flen < MM_ARGS_MAX ? mmt.flen : MM_ARGS_MAX;
            int new_run = 1;
            if (mmt.have && !mmt.other_kind && cur_pipe == mmt.pipe && cur_dstate == mmt.dstate) {
                int md = mmt.mlen != mmt.pmlen || mmt.mheap[0] != mmt.pmheap[0] || mmt.mheap[1] != mmt.pmheap[1] || memcmp(mmt.margs, mmt.pmargs, mn);
                int fd = mmt.flen != mmt.pflen || mmt.fheap[0] != mmt.pfheap[0] || mmt.fheap[1] != mmt.pfheap[1] || memcmp(mmt.fargs, mmt.pfargs, fn);
                mm.combo[md | fd << 1]++;
                if (md && mmt.mlen == mmt.pmlen) mm_kinds(0, mmt.margs, mmt.pmargs, mn);
                if (fd && mmt.flen == mmt.pflen) mm_kinds(1, mmt.fargs, mmt.pfargs, fn);
                if (fd && mmt.flen == mmt.pflen) {
                    u64 w = 0;
                    for (u64 i = 0; i + 4 <= fn; i += 4) w += memcmp(mmt.fargs + i, mmt.pfargs + i, 4) != 0;
                    mm.fwdiff_hist[w == 0 ? 0 : w == 1 ? 1 : w == 2 ? 2 : w <= 4 ? 3 : w <= 8 ? 4 : w <= 16 ? 5 : 6]++;
                }
            }
            if (!mmt.have) mm.first++;
            else if (mmt.other_kind) { mm.other++; mm.other_kind[mmt.other_kind & 31]++; }
            else if (cur_pipe != mmt.pipe) mm.pipe++;
            else if (cur_dstate != mmt.dstate) mm.dstate++;
            else if (mmt.mlen != mmt.pmlen || mmt.mheap[0] != mmt.pmheap[0] || mmt.mheap[1] != mmt.pmheap[1] || memcmp(mmt.margs, mmt.pmargs, mn)) {
                mm.margs++;
                if (mmt.mlen == mmt.pmlen) {
                    u64 w = 0;
                    for (u64 i = 0; i + 4 <= mn; i += 4) w += memcmp(mmt.margs + i, mmt.pmargs + i, 4) != 0;
                    mm.wdiff_hist[w == 0 ? 0 : w == 1 ? 1 : w == 2 ? 2 : w <= 4 ? 3 : w <= 8 ? 4 : w <= 16 ? 5 : 6]++;
                }
            }
            else if (mmt.flen != mmt.pflen || mmt.fheap[0] != mmt.pfheap[0] || mmt.fheap[1] != mmt.pfheap[1] || memcmp(mmt.fargs, mmt.pfargs, fn)) mm.fargs++;
            else { mm.same++; if (cont) mm.same_contig++; new_run = 0; }
            if (new_run) { mm_run_end(); mm.starts++; }
            mmt.run++;
            memcpy(mmt.pmargs, mmt.margs, mn); memcpy(mmt.pfargs, mmt.fargs, fn);
            mmt.pmlen = mmt.mlen; mmt.pflen = mmt.flen;
            mmt.pmheap[0] = mmt.mheap[0]; mmt.pmheap[1] = mmt.mheap[1]; mmt.pfheap[0] = mmt.fheap[0]; mmt.pfheap[1] = mmt.fheap[1];
            mmt.pipe = cur_pipe; mmt.dstate = cur_dstate; mmt.have = 1; mmt.other_kind = 0;
            mmt.in_buf = o[1]; mmt.in_off = o[2]; mmt.in_next = o[2] + o[3] * o[4];
            return;
        }
        break;
    }
    if (!mmt.other_kind) mmt.other_kind = kind;
}
static void mm_present(void)
{
    if (!mm_report_on()) return;
    static u64 last;
    mm.frames++;
    u64 now = now_ns();
    if (!last) { last = now; memset(&mm, 0, sizeof mm); return; }
    if (now - last < 5000000000ull) return;
    last = now;
    mm_run_end();
    const double F = mm.frames ? (double)mm.frames : 1.0;
    fprintf(stderr, "victory_metal: mesh ExecuteIndirect runs (5 s, %llu frames): %llu commands (%.0f a frame), %llu runs; same state as the previous command %llu (%.1f %%, records contiguous %llu); "
            "run starts %llu: first in pass %llu, other command %llu, pipeline %llu, depth state %llu, mesh args %llu, pixel args %llu; records > 1: %llu, counted: %llu, source contiguous: %llu\n",
            mm.frames, mm.total, mm.total / F, mm.runs, mm.same, mm.total ? 100.0 * mm.same / mm.total : 0.0, mm.same_contig,
            mm.starts, mm.first, mm.other, mm.pipe, mm.dstate, mm.margs, mm.fargs, mm.many, mm.counted, mm.contig);
    fprintf(stderr, "victory_metal: mesh ExecuteIndirect runs: commands by run length: 1: %llu; 2-3: %llu; 4-7: %llu; 8-15: %llu; 16-63: %llu; 64-255: %llu; 256+: %llu\n",
            mm.run_hist[0], mm.run_hist[1], mm.run_hist[2], mm.run_hist[3], mm.run_hist[4], mm.run_hist[5], mm.run_hist[6]);
    fprintf(stderr, "victory_metal: mesh ExecuteIndirect runs: mesh args changed by 32-bit words (same length): 0: %llu; 1: %llu; 2: %llu; 3-4: %llu; 5-8: %llu; 9-16: %llu; 17+: %llu\n",
            mm.wdiff_hist[0], mm.wdiff_hist[1], mm.wdiff_hist[2], mm.wdiff_hist[3], mm.wdiff_hist[4], mm.wdiff_hist[5], mm.wdiff_hist[6]);
    fprintf(stderr, "victory_metal: mesh ExecuteIndirect runs: same pipeline and depth state, nothing between: both args same %llu, mesh args only %llu, pixel args only %llu, both differ %llu; pixel args changed by 32-bit words: 0: %llu; 1: %llu; 2: %llu; 3-4: %llu; 5-8: %llu; 9-16: %llu; 17+: %llu\n",
            mm.combo[0], mm.combo[1], mm.combo[2], mm.combo[3], mm.fwdiff_hist[0], mm.fwdiff_hist[1], mm.fwdiff_hist[2], mm.fwdiff_hist[3], mm.fwdiff_hist[4], mm.fwdiff_hist[5], mm.fwdiff_hist[6]);
    fprintf(stderr, "victory_metal: mesh ExecuteIndirect runs: changed words (same pipeline/depth state): mesh constants %llu, mesh addresses %llu (up < 64 KiB %llu, < 16 MiB %llu, < 2 GiB %llu, more %llu, down %llu); pixel constants %llu, pixel addresses %llu (up < 64 KiB %llu, < 16 MiB %llu, < 2 GiB %llu, more %llu, down %llu)\n",
            mm.wkind[0][0], mm.wkind[0][1], mm.delta_hist[0][0], mm.delta_hist[0][1], mm.delta_hist[0][2], mm.delta_hist[0][3], mm.delta_hist[0][4],
            mm.wkind[1][0], mm.wkind[1][1], mm.delta_hist[1][0], mm.delta_hist[1][1], mm.delta_hist[1][2], mm.delta_hist[1][3], mm.delta_hist[1][4]);
    char line[400]; int n = snprintf(line, sizeof line, "victory_metal: mesh ExecuteIndirect runs: runs ended by another command, by its kind:");
    for (int k = 0; k < 32; k++) if (mm.other_kind[k] && n < (int)sizeof line - 40) n += snprintf(line + n, sizeof line - n, " %d: %llu;", k, mm.other_kind[k]);
    fprintf(stderr, "%s\n", line);
    memset(&mm, 0, sizeof mm);
}

// VICTORY_METAL_MESH_MERGE=1 (off by default): runs of the title's one-record mesh ExecuteIndirects (K_MESH_MERGE before
// each, from Rust) drawn as one draw of their pipeline's merged twin, whose programs read their user data and group id
// from a table (crates/victory-shader/src/emit/mesh_merge.rs). A run is neighbours in a pass with nothing between them
// but their own K_ARGS, the same pipeline, depth state, twin, group size and heaps, and the same argument bytes past the
// user data (root views, tables) in both stages. Before the pass (after its indirect clamp) the table goes to scratch:
// 16 bytes (records, row bytes, rows at, pixel user data at), the records' first groups (written on the GPU by
// mmg_prep from the clamped records, with the merged draw's arguments), and per record its rows of user data, copied
// here from its K_ARGS. The run's first draw draws the twin; the others draw nothing. VICTORY_METAL_AB=<s>:twins turns
// it off in "off" phases. VICTORY_METAL_MESH_MERGE_MAX=<n> (default 64, 2..256): the longest run.
static int mmg_env(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("VICTORY_METAL_MESH_MERGE");
        on = e && (!strcmp(e, "1") || !strcmp(e, "on") || !strcmp(e, "true"));
        if (on) fprintf(stderr, "victory_metal: VICTORY_METAL_MESH_MERGE=1: runs of one-record mesh ExecuteIndirects draw as one draw of the pipeline's merged twin\n");
    }
    return on;
}
static int mmg_now(void) { return mmg_env() && ab_twin_keep(); }
static u64 mmg_max(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("VICTORY_METAL_MESH_MERGE_MAX");
        v = e ? atoi(e) : 64;
        if (v < 2) v = 2;
        if (v > 256) v = 256;
    }
    return (u64)v;
}
static const char *MMG_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct MergeJob { uint table, n, args, offs; };\n"
    "kernel void mmg_prep(device const MergeJob *jobs [[buffer(0)]], device uchar *base [[buffer(1)]],\n"
    "                     uint id [[thread_position_in_grid]]) {\n"
    "    MergeJob j = jobs[id];\n"
    "    device uint *first = (device uint *)(base + j.table + 16u);\n"
    "    device const uint *offs = (device const uint *)(base + j.offs);\n"
    "    uint sum = 0u;\n"
    "    for (uint k = 0u; k < j.n; ++k) {\n"
    "        first[k] = sum;\n"
    "        device const uint *d = (device const uint *)(base + offs[k]);\n"
    "        sum += d[0] * min(d[1], 1u) * min(d[2], 1u);\n"
    "    }\n"
    "    device uint *a = (device uint *)(base + j.args);\n"
    "    a[0] = sum; a[1] = 1u; a[2] = 1u;\n"
    "}\n";
struct mmg_job { uint32_t table, n, args, offs; };
struct mmg_run { u64 twin, args_off, tm_off, tp_off, tp_len, n; };
static id<MTLComputePipelineState> mmg_prep_pipeline(void)
{
    static id<MTLComputePipelineState> p;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:MMG_SOURCE] options:nil error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"mmg_prep"];
        p = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!p) fprintf(stderr, "victory_metal: mesh merge prep did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return p;
}
static _Atomic u64 mmg_cands, mmg_runs_n, mmg_recs_n, mmg_drawn, mmg_short[4];  // short: no room in scratch, tlab, jobs; table byte
// VICTORY_METAL_MESH_MERGE_DEPTH_SORT: depth-only draws grouped, the stretches they came in, the draws made of them,
// and the draws merging neighbours only would have made of the same ones.
static _Atomic u64 mmg_ds_cands, mmg_ds_segs, mmg_ds_draws, mmg_ds_adj;
// One draw of a stretch: its index among the indirects, pipeline, depth state, K_MESH_MERGE, mesh and pixel K_ARGS,
// K_INDIRECT, and the viewport, scissor and raster commands in force (NULL: none since the pass began).
struct mmg_item { u64 k, pipe, ds; const u64 *pm, *am, *ap, *thr, *vp, *sc, *rs; int adj, used; };
// A draw can only match another draw with the same pipeline and depth state.
// Link candidates in the original order. The full state comparison still decides which draws match.
static void mmg_depth_bucket_links(const struct mmg_item *items, uint16_t n, uint16_t *next)
{
    uint16_t head[256];
    for (unsigned i = 0; i < 256; i++) head[i] = n;
    for (uint16_t i = n; i > 0;) {
        --i;
        u64 key = (items[i].pipe >> 4) ^ (items[i].ds >> 15);
        unsigned bucket = (unsigned)((key * 11400714819323198485ull) >> 56);
        next[i] = head[bucket];
        head[bucket] = i;
    }
}
static int mmg_same_state(const u64 *a, const u64 *b)
{
    return a == b || (a && b && a[0] == b[0] && !memcmp(a, b, ((a[0] >> 16) & 0xffff) * sizeof(u64)));
}
// Where mesh ExecuteIndirects drop out of the merge (5 s line): submissions with K_MESH_MERGE, with the run table, scans with the
// prep pipeline; then per mesh K_INDIRECT met in a scan: with a K_MESH_MERGE before it, a twin, one record, clamped, mesh
// arguments, a pipeline, pixel arguments if the twin wants them.
static _Atomic u64 mmg_funnel[11];
static void mmg_present(void)
{
    if (!mmg_env()) return;
    static u64 last, frames;
    frames++;
    u64 now = now_ns();
    if (!last) { last = now; return; }
    if (now - last < 5000000000ull) return;
    last = now;
    const double F = frames ? (double)frames : 1.0;
    u64 c = atomic_exchange(&mmg_cands, 0), r = atomic_exchange(&mmg_runs_n, 0), n = atomic_exchange(&mmg_recs_n, 0), d = atomic_exchange(&mmg_drawn, 0);
    fprintf(stderr, "victory_metal: mesh merge (5 s, %llu frames): %llu candidate draws (%.0f a frame), %llu runs drawn as one (%llu planned) holding %llu records (%.0f draws a frame saved); short of scratch %llu, tlab %llu, jobs %llu, bad table byte %llu\n",
            frames, c, c / F, d, r, n, (n - r) / F, atomic_exchange(&mmg_short[0], 0), atomic_exchange(&mmg_short[1], 0),
            atomic_exchange(&mmg_short[2], 0), atomic_exchange(&mmg_short[3], 0));
    u64 fu[11];
    for (int q = 0; q < 11; q++) fu[q] = atomic_exchange(&mmg_funnel[q], 0);
    fprintf(stderr, "victory_metal: mesh merge funnel: submissions with K_MESH_MERGE %llu, with a run table %llu, scans with prep %llu; mesh indirects in scans %llu, after a K_MESH_MERGE %llu, with a twin %llu, one record %llu, clamped %llu, mesh args %llu, pipeline %llu, pixel args %llu\n",
            fu[0], fu[1], fu[2], fu[3], fu[4], fu[5], fu[6], fu[7], fu[8], fu[9], fu[10]);
    if (mmg_dsort_env()) {
        const u64 dc = atomic_exchange(&mmg_ds_cands, 0), dg = atomic_exchange(&mmg_ds_segs, 0);
        const u64 dd = atomic_exchange(&mmg_ds_draws, 0), da = atomic_exchange(&mmg_ds_adj, 0);
        fprintf(stderr, "victory_metal: mesh merge depth sort (5 s, %llu frames): %llu depth-only draws (%.0f a frame) in %llu stretches, drawn as %llu sorted (neighbours only: %llu; %.0f fewer a frame); mesh pipelines %llu write nothing, %llu stay in order\n",
                frames, dc, dc / F, dg, dd, da, ((double)da - (double)dd) / F, atomic_load(&mmg_ds_clean), atomic_load(&mmg_ds_dirty));
    }
    frames = 0;
}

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
    "    if (kind == 6u) {\n"
    "        uint rects = min(a[0], 1u << 24) / 3u;\n"
    "        uint count = rects * 6u;\n"
    "        uint instances = min(a[1], (1u << 26) / max(count, 1u));\n"
    "        d[0] = count; d[1] = instances; d[2] = (a[2] / 3u) * 6u; d[3] = a[3]; d[4] = 0;\n"
    "        return count * instances;\n"
    "    }\n"
    "    if (kind <= 1 || kind == 4 || kind == 5) {\n"
    "        uint indexed = (kind == 1 || kind == 5) ? 1u : 0u;\n"
    "        uint count = min(a[0], 1u << 24);\n"
    "        uint instances = min(a[1], (1u << 26) / max(count, 1u));\n"
    "        d[0] = count; d[1] = instances; d[2] = a[2]; d[3] = a[3]; d[4] = indexed ? a[4] : 0;\n"
    "        if (kind == 4 || kind == 5) {\n"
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
    "kernel void clamp_single(device const ClampJob *jobs [[buffer(0)]], device atomic_uint *budget [[buffer(1)]],\n"
    "                         device uchar *dest_base [[buffer(2)]],\n"
    "#ifdef CLAMP_STATS\n"
    "                         device atomic_uint *stats [[buffer(3)]],\n"
    "#endif\n"
    "                         uint id [[thread_position_in_grid]]) {\n"
    "    ClampJob r = jobs[id];\n"
    "    device uint *d = (device uint *)(dest_base + r.out_off);\n"
    "    uint cost = 0u;\n"
    "    bool is_geom = (r.kind == 4u || r.kind == 5u);\n"
    "    if (!r.counted || *(device const uint *)r.count_gpu) {\n"
    "        cost = clamped((device const uint *)r.in_gpu, d, r.kind, r.widest, r.vertices);\n"
    "        if (cost) {\n"
    "            uint used = atomic_load_explicit(budget, memory_order_relaxed);\n"
    "            if (cost <= (1u << 27) - min(used, 1u << 27)) atomic_fetch_add_explicit(budget, cost, memory_order_relaxed);\n"
    "            else { cost = 0; d[0] = 0; if (is_geom) { d[5] = 0; d[6] = 0; d[7] = 0; } }\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = 0; i < (is_geom ? 8u : 5u); ++i) d[i] = 0;\n"
    "    }\n"
    "#ifdef CLAMP_STATS\n"
    "    uint sk = (r.kind == 6u) ? 0u : r.kind;\n"
    "    if (sk < 6u) {\n"
    "        atomic_fetch_add_explicit(stats + 2u * sk, 1u, memory_order_relaxed);\n"
    "        if (!cost) atomic_fetch_add_explicit(stats + 2u * sk + 1u, 1u, memory_order_relaxed);\n"
    "    }\n"
    "#endif\n"
    "}\n"
    "kernel void clamp_batch(device const ClampJob *jobs [[buffer(0)]], device atomic_uint *budget [[buffer(1)]],\n"
    "                        device uchar *dest_base [[buffer(2)]],\n"
    "#ifdef CLAMP_STATS\n"
    "                        device atomic_uint *stats [[buffer(3)]],\n"
    "#endif\n"
    "                        uint tg [[threadgroup_position_in_grid]],\n"
    "                        uint lane [[thread_index_in_threadgroup]]) {\n"
    "    ClampJob r = jobs[tg];\n"
    "    device const uchar *args = (device const uchar *)r.in_gpu;\n"
    "    device const uint *count = (device const uint *)r.count_gpu;\n"
    "    device uint *dest = (device uint *)(dest_base + r.out_off);\n"
    "    threadgroup uint costs[64];\n"
    "    uint walked = r.counted ? min(r.records, count[0]) : r.records;\n"
    "    bool is_geom = (r.kind == 4u || r.kind == 5u);\n"
    "    uint words = is_geom ? 8u : 5u;\n"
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
    "        if (lane == 0) {\n"
    "            if (tile * 64 < walked) {\n"
    "                uint used = atomic_load_explicit(budget, memory_order_relaxed);\n"
    "                uint left = (1u << 27) - min(used, 1u << 27);\n"
    "                uint spent = 0;\n"
    "                for (uint i = 0; i < 64; i++) {\n"
    "                    if (costs[i] > left) { costs[i] = 0xffffffffu; left = 0; } else { left -= costs[i]; spent += costs[i]; }\n"
    "                }\n"
    "                if (spent) atomic_fetch_add_explicit(budget, spent, memory_order_relaxed);\n"
    "            }\n"
    "#ifdef CLAMP_STATS\n"
    "            uint sk = (r.kind == 6u) ? 0u : r.kind;\n"
    "            if (sk < 6u) {\n"
    "                uint n_tile = min(64u, r.records - tile * 64u);\n"
    "                uint n_zero = 0u;\n"
    "                for (uint i = 0u; i < n_tile; i++) {\n"
    "                    if (costs[i] == 0u || costs[i] == 0xffffffffu) n_zero++;\n"
    "                }\n"
    "                atomic_fetch_add_explicit(stats + 2u * sk, n_tile, memory_order_relaxed);\n"
    "                if (n_zero) atomic_fetch_add_explicit(stats + 2u * sk + 1u, n_zero, memory_order_relaxed);\n"
    "            }\n"
    "#endif\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (costs[lane] == 0xffffffffu) {\n"
    "            d[0] = 0;\n"
    "            if (is_geom) { d[5] = 0; d[6] = 0; d[7] = 0; }\n"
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

// Bridge-owned scratch buffers that a bigger one replaced, or that found no free ring slot. Command buffers keep
// unretained references, so one dropped while the command buffer being encoded, or one still in flight, names it
// is freed under the GPU: kIOGPUCommandBufferCallbackErrorInvalidResource or PageFault, for that command buffer and
// the others in flight with it (vb5-sc0-b 4 + present, vb5-nf-b 1, both while the opening cutscene streamed).
// VICTORY_METAL_RETIRE_SCRATCH=1 keeps each one until the GPU has finished the serial the command buffer being
// encoded will get. Each one is logged either way. Called under submit_lock.
static __strong id<MTLBuffer> retired_buf[64];
static u64 retired_serial[64];
static int retired_n;
static int retire_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_RETIRE_SCRATCH"); on = e && strcmp(e, "0") != 0; }
    return on;
}
static void retire_buffer(id<MTLBuffer> b, const char *what)
{
    if (!b) return;
    fprintf(stderr, "victory_metal: %s scratch of %.1f MB dropped while serial %llu may use it: %s\n", what,
            b.length / 1048576.0, last_serial + 1, retire_on() ? "kept until it is done" : "freed now");
    if (!retire_on()) return;
    for (int i = 0; i < 64; i++)
        if (!retired_buf[i]) { retired_buf[i] = b; retired_serial[i] = last_serial + 1; retired_n++; return; }
    static NSMutableArray *overflow;  // 64 in flight at once: keep the rest for good (a few MB)
    if (!overflow) overflow = [NSMutableArray new];
    [overflow addObject:b];
}
static void reap_retired(void)
{
    if (!retired_n) return;
    u64 done = done_upto();
    for (int i = 0; i < 64; i++)
        if (retired_buf[i] && retired_serial[i] <= done) { retired_buf[i] = nil; retired_n--; }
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
    // By the bits: fast math may drop isfinite(), and one NaN from the title's images would stay in the running mean.
    "static inline bool finite3(float3 v) { return all((as_type<uint3>(v) & 0x7f800000u) != 0x7f800000u); }\n"
    // VICTORY_AMBIENT_STILL (STILL, off by default): the raise's and the hold's per-pixel noise (interleaved gradient
    // noise, the same every frame and never filtered: a diagonal lattice on walls once the sky term is most of their
    // light) is left out, and the sky's horizon search takes more directions and finer steps in its place.
    "#ifdef STILL\n"
    "#define SKY_DIRS STILL_DIRS\n"
    "#define SKY_STEPS STILL_STEPS\n"
    "#else\n"
    "#define SKY_DIRS 4\n"
    "#define SKY_STEPS 8\n"
    "#endif\n"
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
    // VICTORY_AMBIENT_CUTHOLD (CUT_HOLD) and VICTORY_AMBIENT_TRACE (AMB_TALLY), both off by default (9 Dec): 64 probes
    // over the whole radiance image tell whether it is empty this frame (every probe zero or not a number), which by the
    // black-shade theory is the frame after a camera cut. With CUT_HOLD every cell then keeps what it had (the light
    // stays the last frame's instead of falling to the floor's); with AMB_TALLY the keepings, the empty images and the
    // cells that came up with no light are counted at FLOOR_AT + 3 (read by amb_present, the log's AMBIENT_TRACE lines).
    // A cell can be empty on its own (sky, by its look) without the image being empty: only the whole image holds.
    "#if defined(CUT_HOLD) || defined(AMB_TALLY)\n"
    "    uint probes_lit = 0u;\n"
    "    for (uint j = 0u; j < 8u; j++)\n"
    "        for (uint i = 0u; i < 8u; i++) {\n"
    "            uint2 q = min(uint2((float2(i, j) + 0.5f) * float2(s.width, s.height) / 8.0f), uint2(s.width - 1, s.height - 1));\n"
    "            float3 c = radiance.read(q).xyz;\n"
    "            bool sane = c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f && c.x < 65100.0f && c.y < 65100.0f && c.z < 65100.0f;\n"
    "            probes_lit += sane && luma(c) > 1e-6f ? 1u : 0u;\n"
    "        }\n"
    "#endif\n"
    "#ifdef AMB_TALLY\n"
    "    device atomic_uint *tally = (device atomic_uint *)&cells[FLOOR_AT + 3u];\n"
    "    if (at.x == 0u && at.y == 0u) {\n"
    "        atomic_fetch_add_explicit(&tally[0], 1u, memory_order_relaxed);\n"
    "        if (probes_lit == 0u) atomic_fetch_add_explicit(&tally[1], 1u, memory_order_relaxed);\n"
    "    }\n"
    "#endif\n"
    "#ifdef CUT_HOLD\n"
    "    if (probes_lit == 0u) return;\n"
    "#endif\n"
    // VICTORY_AMBIENT_STEADY (STEADY, off by default, 8 Dec night): the 25 fixed points of a cell caught or missed a
    // lamp, a glint or a sunlit edge as the camera moved, so a cell's light jumped from frame to frame and the light
    // gathered from it flickered in patches; with STEADY a cell is the mean of its whole area (at most 16x16 reads)
    // and follows it with a time constant of STEADY_MS, so what a cut or a turn brings in arrives over that time.
    "#ifdef STEADY\n"
    "    uint2 lo = uint2(float2(at) * float2(s.width, s.height) / float2(CX, CY));\n"
    "    uint2 hi = min(max(uint2(float2(at + 1u) * float2(s.width, s.height) / float2(CX, CY)), lo + 1u), uint2(s.width, s.height));\n"
    "    uint2 step = max((hi - lo + 15u) / 16u, uint2(1u));\n"
    "    float count = 0.0f, lit = 0.0f;\n"
    "    for (uint y = lo.y; y < hi.y; y += step.y)\n"
    "        for (uint x = lo.x; x < hi.x; x += step.x) {\n"
    "            float3 c = radiance.read(uint2(x, y)).xyz;\n"
    "            bool sane = c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f && c.x < 65100.0f && c.y < 65100.0f && c.z < 65100.0f;\n"
    "            if (!sane) c = float3(0.0f);\n"
    "            lit += luma(c) > 1e-6f ? 1.0f : 0.0f;\n"
    "            sum += c / max(1.0f, luma(c) / 20.0f);\n"
    "            count += 1.0f;\n"
    "        }\n"
    "    float3 now = sum / max(count, 1.0f);\n"
    "    float4 had = cells[at.y * CX + at.x];\n"
    // A cell with no light at all this frame keeps what it had: the frame after a camera cut the title's radiance image
    // can still be empty, and the points gathered from empty cells (and so the light, clamped to a multiple of theirs)
    // came out zero, which left everything in shade at the floor's light for that frame (black porches and walls).
    "#ifdef AMB_TALLY\n"
    "    if (lit == 0.0f) atomic_fetch_add_explicit(&tally[2], 1u, memory_order_relaxed);\n"
    "#endif\n"
    "    if (lit == 0.0f && had.w > 0.0f) return;\n"
    "    float keep = had.w > 0.0f ? exp(-s.dt * 1000.0f / STEADY_MS) : 0.0f;\n"
    "    cells[at.y * CX + at.x] = float4(mix(now, had.xyz, keep), 1.0f);\n"
    "#else\n"
    "#ifdef AMB_TALLY\n"
    "    uint lit25 = 0u;\n"
    "#endif\n"
    "    for (uint y = 0; y < 5; y++)\n"
    "        for (uint x = 0; x < 5; x++) {\n"
    "            uint2 p = uint2((float2(at) + (float2(x, y) + 0.5f) / 5.0f) * float2(s.width, s.height) / float2(CX, CY));\n"
    "            p = min(p, uint2(s.width - 1, s.height - 1));\n"
    "            float3 c = radiance.read(p).xyz;\n"
    "            bool sane = c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f && c.x < 65100.0f && c.y < 65100.0f && c.z < 65100.0f;\n"
    "            if (!sane) c = float3(0.0f);\n"
    "#ifdef AMB_TALLY\n"
    "            lit25 += luma(c) > 1e-6f ? 1u : 0u;\n"
    "#endif\n"
    "            sum += c / max(1.0f, luma(c) / 20.0f);\n"
    "        }\n"
    "#ifdef AMB_TALLY\n"
    "    if (lit25 == 0u) atomic_fetch_add_explicit(&tally[2], 1u, memory_order_relaxed);\n"
    "#endif\n"
    "    cells[at.y * CX + at.x] = float4(sum / 25.0f, 1.0f);\n"
    "#endif\n"
    "}\n"
    "kernel void ambient_mean(device float4 *cells [[buffer(0)]], constant AmbientSet &s [[buffer(2)]],\n"
    "                         texture2d<float, access::read> sky [[texture(2)]]) {\n"
    "    float3 sum = float3(0.0f);\n"
    "    for (uint i = 0; i < CELLS; i++) sum += cells[i].xyz;\n"
    "    float4 was = cells[CELLS];\n"
    "    float3 mean = sum / float(CELLS);\n"
    "    float a = max(luma(mean), 1e-5f), b = max(luma(was.xyz), 1e-5f);\n"
    "    bool jumped = s.jump > 0.0f && max(a / b, b / a) > s.jump;\n"
    "    float k = s.follow;\n"
    // VICTORY_AMBIENT_FALL=<ms> (FALL_MS; off by default): the slow mean never jumps down and falls by its own
    // time constant, so turning toward a shaded wall (nothing bright on screen) does not take the light around
    // with it at once (the black shade on camera turns, 7 Dec); rises keep SETTLE's follow and jump.
    "#ifdef FALL_MS\n"
    "    if (a < b) { jumped = false; k = 1.0f - exp(-s.dt * 1000.0f / FALL_MS); }\n"
    "#endif\n"
    // VICTORY_AMBIENT_RISE=<ms> (RISE_MS; off by default, 8 Dec): the same for rises, so turning toward a bright
    // window and back does not pump the light around up at once and then let it sink for FALL_MS (the shade that
    // came and went on camera turns even with VICTORY_AMBIENT_FALL).
    "#ifdef RISE_MS\n"
    "    if (a > b) { jumped = false; k = 1.0f - exp(-s.dt * 1000.0f / RISE_MS); }\n"
    "#endif\n"
    "    float age = 0.001f;\n"
    "    if (was.w > 0.0f && !jumped && finite3(was.xyz)) { age = was.w + s.dt; mean = mix(was.xyz, mean, k); }\n"
    "    if (!finite3(mean)) { mean = float3(0.0f); age = 0.001f; }\n"
    "    cells[CELLS] = float4(mean, age);\n"
    "    float3 least_light = float3(s.floor_r, s.floor_g, s.floor_b);\n"
    // VICTORY_AMBIENT_SKYVIS (SKY_VIS): the sky dome's mean again, clamped at 32 instead of 8 (a noon dome sits at
    // the 8 the floor's clamp allows), kept at FLOOR_AT + 1 for the sky term of ambient_raise, with the luminance
    // of the floor's own (clamped) mean beside it, which the outdoors test compares the light around with.
    "#ifdef SKY_VIS\n"
    "    float3 dome_wide = float3(0.0f);\n"
    "    float dome_narrow = 0.0f;\n"
    "#endif\n"
    "    if (s.sky_gain > 0.0f && s.sky_width > 0 && s.sky_height > 0) {\n"
    "        float3 all = float3(0.0f);\n"
    "        const uint N = 8u;\n"
    "        for (uint y = 0; y < N; y++)\n"
    "            for (uint x = 0; x < N; x++) {\n"
    "                uint2 sp = uint2((x * 2u + 1u) * s.sky_width / (N * 2u), (y * 2u + 1u) * s.sky_height / (N * 2u));\n"
    "                all += clamp(sky.read(sp).xyz, 0.0f, 8.0f);\n"
    "#ifdef SKY_VIS\n"
    "                dome_wide += clamp(sky.read(sp).xyz, 0.0f, 32.0f);\n"
    "#endif\n"
    "            }\n"
    "        float3 dome = all / float(N * N);\n"
    "        float m = luma(dome);\n"
    // VICTORY_AMBIENT_DOMESTATS (DOME_STATS, off by default; diagnostics): the same 64 texels unclamped, at
    // FLOOR_AT + 4..7 (least, mean, most, the centre texel); .w of the mean counts texels with an infinity or a NaN
    // (tested by their bits: the library is built with fast math).
    "#ifdef DOME_STATS\n"
    "        {\n"
    "            float3 lo = float3(1e30f), hi = float3(-1e30f), total = float3(0.0f);\n"
    "            uint bad = 0u, good = 0u;\n"
    "            for (uint y = 0; y < N; y++)\n"
    "                for (uint x = 0; x < N; x++) {\n"
    "                    uint2 sp = uint2((x * 2u + 1u) * s.sky_width / (N * 2u), (y * 2u + 1u) * s.sky_height / (N * 2u));\n"
    "                    float3 c = sky.read(sp).xyz;\n"
    "                    if (any((as_type<uint3>(c) & uint3(0x7f800000u)) == uint3(0x7f800000u))) { bad++; continue; }\n"
    "                    lo = min(lo, c); hi = max(hi, c); total += c; good++;\n"
    "                }\n"
    "            cells[FLOOR_AT + 4u] = float4(lo, float(s.sky_width));\n"
    "            cells[FLOOR_AT + 5u] = float4(total / float(max(good, 1u)), float(bad));\n"
    "            cells[FLOOR_AT + 6u] = float4(hi, float(s.sky_height));\n"
    "            cells[FLOOR_AT + 7u] = float4(sky.read(uint2(s.sky_width, s.sky_height) / 2u));\n"
    "        }\n"
    "#endif\n"
    "        const float3 NIGHT = float3(0.6f, 0.75f, 1.0f);\n"
    "        float3 hue = mix(NIGHT, mix(float3(1.0f), dome / max(m, 1e-6f), 0.5f), saturate(m / 0.05f));\n"
    "#ifdef SKY_VIS\n"
    "        dome_narrow = m;\n"
    "#endif\n"
    "        least_light = hue * (s.sky_gain * pow(max(m, 0.0f), s.sky_power) + s.sky_least);\n"
    "    }\n"
    "    cells[FLOOR_AT] = float4(least_light, 1.0f);\n"
    "#ifdef SKY_VIS\n"
    "    dome_wide /= 64.0f;\n"
    "    cells[FLOOR_AT + 1u] = float4(dome_wide, dome_narrow);\n"
    "    {\n"
    "        uint far_cells = 0u;\n"
    "        for (uint i = 0; i < CELLS; i++) far_cells += cells[CELLS + 1u + i].z >= 900.0f ? 1u : 0u;\n"
    "        float share = float(far_cells) / float(CELLS);\n"
    "        float4 had = cells[FLOOR_AT + 2u];\n"
    // With STEADY the outdoors share rises by STEADY_SKY_RISE and falls by STEADY_SKY_FALL ms (1 and 4 s before): a look
    // down a street took the sky's light out of the shade within seconds and a look up brought it back (pumping).
    "#ifdef STEADY\n"
    "        float ms = share > had.x ? STEADY_SKY_RISE : STEADY_SKY_FALL;\n"
    "#else\n"
    "        float ms = share > had.x ? 1000.0f : 4000.0f;\n"
    "#endif\n"
    "        float ks = had.w > 0.0f ? 1.0f - exp(-s.dt * 1000.0f / ms) : 1.0f;\n"
    "        cells[FLOOR_AT + 2u] = float4(mix(had.x, share, ks), share, 0.0f, 1.0f);\n"
    "    }\n"
    "#endif\n"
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
    "                          texture2d<float, access::read> depth [[texture(1)]],\n"
    // VICTORY_AMBIENT_REUSE (SKY_KEEP: 1 and 2; TERMS_PASS, TERMS_USE: 2). SKY_KEEP: what the sky search found at each
    // pixel is kept for ambient_hold, which searched the same depth the same way over again. TERMS_PASS: this kernel over
    // every second pixel of every second row, writing only the two shades and the sky search (what costs: up to 60 depth
    // reads a pixel). TERMS_USE: each pixel takes them from the half-size samples lying in its own surface plane; where
    // none does (thin things, edges) it works them out itself, as before.
    "#ifdef SKY_KEEP\n"
    "                          device float *sky_kept [[buffer(4)]],\n"
    "#endif\n"
    "#if defined(TERMS_PASS) || defined(TERMS_USE)\n"
    "                          device uint4 *terms [[buffer(3)]],\n"
    "#endif\n"
    "                          uint2 at [[thread_position_in_grid]]) {\n"
    "#ifdef TERMS_PASS\n"
    "    uint2 hs = (uint2(s.width, s.height) + 1u) / 2u;\n"
    "    if (at.x >= hs.x || at.y >= hs.y || s.flat != 0u) return;\n"
    "    float2 size = float2(s.width, s.height);\n"
    "    int2 p = int2(at) * 2;\n"
    "    float terms_sky = -1.0f;\n"
    "#else\n"
    "    if (at.x >= s.width || at.y >= s.height) return;\n"
    "    float2 size = float2(s.width, s.height);\n"
    "    int2 p = int2(at);\n"
    "#endif\n"
    "#ifdef SKY_KEEP\n"
    "    float kept_v = -1.0f;\n"
    "#endif\n"
    "    float4 around = cells[CELLS];\n"
    "    float3 found = around.xyz * s.level;\n"
    "    float open = 1.0f;\n"
    "    float shape = 1.0f;\n"
    "#ifdef WIDE\n"
    "    float wide = 1.0f;\n"
    "#endif\n"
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
    // VICTORY_AMBIENT_FLOOR_SHAPE (FLOOR_SHAPE): the floor by the way the surface faces, view space y up (a level
    // camera's up): FLOOR_UP for a face looking up, FLOOR_DOWN looking down, FLOOR_SIDE for a wall, blended by n.y.
    "#ifdef FLOOR_SHAPE\n"
    "        { float up = saturate(n.y), down = saturate(-n.y);\n"
    "          shape = FLOOR_UP * up + FLOOR_DOWN * down + FLOOR_SIDE * (1.0f - up - down); }\n"
    "#endif\n"
    "        bool own = true;\n"
    "#ifdef TERMS_USE\n"
    "        float3 reused = float3(0.0f);\n"
    "        {\n"
    "            // The half-size samples around, weighted 1,2,1 (an even pixel) or 2,2,0 (an odd one) an axis, so that the\n"
    "            // four rotations the half-size pass took count alike; only those in this surface plane and facing its way.\n"
    "            int2 hs = (int2(size) + 1) / 2;\n"
    "            int2 mid = (p + 1) / 2;\n"
    "            int2 odd = p & 1;\n"
    "            float total = 0.0f;\n"
    "            for (int y = -1; y <= 1; y++)\n"
    "                for (int x = -1; x <= 1; x++) {\n"
    "                    float bx = odd.x != 0 ? (x < 1 ? 2.0f : 0.0f) : (x == 0 ? 2.0f : 1.0f);\n"
    "                    float by = odd.y != 0 ? (y < 1 ? 2.0f : 0.0f) : (y == 0 ? 2.0f : 1.0f);\n"
    "                    if (bx * by == 0.0f) continue;\n"
    "                    int2 q = clamp(mid + int2(x, y), int2(0), hs - 1);\n"
    "                    uint4 t = terms[q.y * hs.x + q.x];\n"
    "                    float z = as_type<float>(t.w);\n"
    "                    float2 ndc = (float2(q * 2) + 0.5f) / size * 2.0f - 1.0f;\n"
    "                    float3 there = float3(ndc.x * s.tan_y * size.x / size.y * z, -ndc.y * s.tan_y * z, z);\n"
    "                    if (abs(dot(there - c, n)) > 0.01f * c.z || abs(z - c.z) > 0.25f * c.z) continue;\n"
    "                    if (dot(n, unpack_snorm4x8_to_float(t.z).xyz) < 0.9f) continue;\n"
    "                    half2 shades = as_type<half2>(t.x);\n"
    "                    reused += bx * by * float3(float(shades.x), float(shades.y), as_type<float>(t.y));\n"
    "                    total += bx * by;\n"
    "                }\n"
    "            own = total < 4.0f;\n"
    "            reused /= max(total, 1.0f);\n"
    "        }\n"
    "#endif\n"
    "        float px = min(s.radius * size.y / (2.0f * s.tan_y * c.z), 128.0f);\n"
    "        float noise = fract(52.9829189f * fract(dot(float2(p), float2(0.06711056f, 0.00583715f))));\n"
    "#ifdef TERMS_PASS\n"
    "        // Four rotations in a 2x2 pattern, which the full-size pass averages in equal parts: no pattern is left.\n"
    "        noise = (float((at.x & 1u) * 2u + (at.y & 1u)) + 0.5f) * 0.25f;\n"
    "#endif\n"
    "#ifdef STILL\n"
    "        noise = 0.5f;\n"
    "#endif\n"
    "        if (own && s.strength > 0.0f && px >= 1.5f && c.z < 400.0f) {\n"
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
    "#ifdef TERMS_USE\n"
    "        if (!own) open = reused.x;\n"
    "#endif\n"
    // VICTORY_AMBIENT_WIDE (WIDE, off by default, 8 Dec night): the creases' shade above reaches 0.6 m, so nothing
    // larger than a crease shut any light out: the ground under a car or a table, a room's corners and the foot of a
    // wall got what open ground gets, and the picture looked flat. A second shade out to WIDE_R metres (16 samples,
    // more of them near the texel, each counted by how far it stands above the surface's plane and fading out at
    // WIDE_R), raised to the power WIDE_GAIN (2 darkens a crease more without taking a corner to black), shades the
    // estimate, the floor and (by its square root, the sky term searching its own horizon) the sky's light.
    "#ifdef WIDE\n"
    "        {\n"
    "            float wpx = min(WIDE_R * size.y / (2.0f * s.tan_y * c.z), 256.0f);\n"
    "            if (own && wpx >= 2.0f && c.z < 400.0f) {\n"
    "                float occ = 0.0f;\n"
    "                const int WN = 16;\n"
    "                float spin = fract(noise * 1.6180340f + 0.3183099f) * 6.2831853f;\n"
    "                for (int i = 0; i < WN; i++) {\n"
    "                    float a = float(i) * 2.399963f + spin;\n"
    "                    float2 o = float2(cos(a), sin(a)) * ((float(i) + 0.5f) / float(WN) * wpx);\n"
    "                    float3 v = seen(depth, p + int2(round(o)), size, s.near_z, s.tan_y) - c;\n"
    "                    float vv = dot(v, v);\n"
    "                    float len = sqrt(vv + 1e-6f);\n"
    "                    float up = dot(v, n) - 0.02f * len - 0.004f * c.z;\n"
    "                    occ += saturate(up / len) * saturate(1.0f - vv / (WIDE_R * WIDE_R));\n"
    "                }\n"
    "                wide = pow(saturate(1.0f - 2.0f * occ / float(WN)), WIDE_GAIN);\n"
    "            }\n"
    "#ifdef TERMS_USE\n"
    "            if (!own) wide = reused.y;\n"
    "#endif\n"
    "        }\n"
    "#endif\n"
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
    "#ifdef WIDE\n"
    "        found *= wide;\n"
    "#endif\n"
    // VICTORY_AMBIENT_SKYVIS (SKY_VIS, off by default, 8 Dec): the sky's own light, which the title's rays bring
    // to outdoor shade and the estimate cannot (the sky's cells lie far along the view and weigh next to nothing),
    // so shade outdoors by day sat near black under a blown-out sky. Added: the dome's mean (wide clamp) times
    // SKY_GAIN, times how much of the sky the texel sees (a horizon search up the screen in 4 jittered directions,
    // 8 steps each out to SKY_REACH of the picture's height; only what stands in front of the surface's own plane
    // blocks it, so a wall sees half of it and its own face does not shut it), times its facing (1 up, 0.5 a wall,
    // 0 down), times the crease shade, times how outdoors the picture is: the share of the picture that is sky or
    // lies farther than 900 (the cells placed at the depth's far end, kept by ambient_mean at FLOOR_AT + 2, rising
    // by 1 s and falling by 4 s), from SKY_LO to SKY_HI. Not the light around over the dome: that took the term's
    // own light back in (the beach house's room held 3.6 with the term, 0.14 without), so it stayed on indoors.
    "#ifdef SKY_VIS\n"
    "        {\n"
    "            float4 dome = cells[FLOOR_AT + 1u];\n"
    "            float outdoors = saturate((cells[FLOOR_AT + 2u].x - SKY_LO) / max(SKY_HI - SKY_LO, 1e-4f));\n"
    "            float facing = saturate(0.5f + 0.5f * n.y);\n"
    "#ifdef SKY_KEEP\n"
    "            if (dome.w > 1e-4f && outdoors > 0.0f) kept_v = 0.0f;\n"
    "#endif\n"
    "#ifdef TERMS_PASS\n"
    "            if (dome.w > 1e-4f && outdoors > 0.0f) {\n"
    "#else\n"
    "            if (dome.w > 1e-4f && outdoors > 0.0f && facing > 0.0f) {\n"
    "#endif\n"
    "                float reach = size.y * SKY_REACH;\n"
    "                float seen_sky = 0.0f;\n"
    "                for (int k = 0; own && k < SKY_DIRS; k++) {\n"
    "                    float a = ((float(k) + noise) / float(SKY_DIRS) - 0.5f) * 2.4f;\n"
    "                    float2 dir = float2(sin(a), -cos(a));\n"
    "                    float h = 0.0f;\n"
    "                    for (int i = 1; i <= SKY_STEPS; i++) {\n"
    "                        int2 q = p + int2(round(dir * (reach * exp2(float(i - SKY_STEPS) * (8.0f / float(SKY_STEPS))))));\n"
    "                        if (q.y < 0 || q.x < 0 || q.x >= int(size.x)) break;\n"
    "                        float3 v = seen(depth, q, size, s.near_z, s.tan_y);\n"
    "                        if (v.z >= 900.0f) break;\n"
    "                        float3 w = v - c;\n"
    "                        float len = sqrt(dot(w, w) + 1e-6f);\n"
    "                        if (dot(w, n) > 0.05f * len + 0.004f * c.z) h = max(h, w.y / len);\n"
    "                    }\n"
    "                    seen_sky += 1.0f - saturate(h);\n"
    "                }\n"
    "                seen_sky *= 4.0f / float(SKY_DIRS);\n"
    "#ifdef TERMS_USE\n"
    "                if (!own) seen_sky = reused.z;\n"
    "#endif\n"
    "#ifdef TERMS_PASS\n"
    "                terms_sky = seen_sky;\n"
    "#endif\n"
    "#ifdef SKY_KEEP\n"
    "                if (c.z < 900.0f) kept_v = facing * 0.25f * seen_sky;\n"
    "#endif\n"
    // WIDE_COVER (VICTORY_AMBIENT_WIDE's third value, outdoors only): what the estimate gives a surface is cut by the
    // sky it does not see, by its facing (all of it facing up, half on a wall: a porch's floor and back wall, the
    // ground under a roof or a car): it gathers the light of the whole picture, the sunlit street included, which such
    // a place sees only through its opening.
    "#ifdef WIDE_COVER\n"
    "                found *= mix(1.0f, 0.25f * seen_sky, WIDE_COVER * outdoors * facing);\n"
    "#endif\n"
    // VICTORY_AMBIENT_SKYTINT=r,g,b (SKY_TINT, off by default): the sky term's colour. The dome reads at or above the
    // 32 clamp in nearly every texel (the 5 s line's "sky dome"), so the term is a neutral white whatever the hour.
    "#ifdef SKY_TINT\n"
    "                float3 sky_light = dome.xyz * float3(SKY_TINT_R, SKY_TINT_G, SKY_TINT_B);\n"
    "#else\n"
    "                float3 sky_light = dome.xyz;\n"
    "#endif\n"
    "#ifdef WIDE\n"
    "                found += sky_light * (SKY_GAIN * 0.25f * seen_sky * facing * open * sqrt(wide) * outdoors);\n"
    "#else\n"
    "                found += sky_light * (SKY_GAIN * 0.25f * seen_sky * facing * open * outdoors);\n"
    "#endif\n"
    "            }\n"
    "        }\n"
    "#endif\n"
    "#ifdef TERMS_PASS\n"
    "#ifdef WIDE\n"
    "        half2 shades = half2(open, wide);\n"
    "#else\n"
    "        half2 shades = half2(open, 1.0f);\n"
    "#endif\n"
    "        terms[at.y * hs.x + at.x] = uint4(as_type<uint>(shades), as_type<uint>(terms_sky),\n"
    "                                          pack_float_to_snorm4x8(float4(n, 0.0f)), as_type<uint>(c.z));\n"
    "        return;\n"
    "#endif\n"
    "    }\n"
    // With FLOOR_SHAPE the floor (light from what is off screen) is also shut out of creases more than the light
    // the estimate gathers (FLOOR_AO, a power of `open`) and shaped by the facing above; unset, as before.
    "#ifdef FLOOR_SHAPE\n"
    "    float3 floor_light = cells[FLOOR_AT].xyz * pow(open, FLOOR_AO) * shape;\n"
    "#else\n"
    "    float3 floor_light = cells[FLOOR_AT].xyz * open;\n"
    "#endif\n"
    "#ifdef WIDE\n"
    "    floor_light *= wide;\n"
    "#endif\n"
    "    found = max(found, floor_light);\n"
    "    float3 written = found;\n"
    "    if (s.most > 0.0f) {\n"
    "        float3 was = unpack9995(light.read(at).x);\n"
    "        float bound = s.most;\n"
    "        if (s.fresh > 0.0f) bound = mix(1.0f, s.most, saturate(around.w / s.fresh));\n"
    "        float top = max(luma(found) * bound, 1e-6f);\n"
    "        was *= min(1.0f, top / max(luma(was), 1e-6f));\n"
    "        written = max(was, found);\n"
    "    }\n"
    "#ifdef SKY_KEEP\n"
    "    sky_kept[at.y * s.width + at.x] = kept_v;\n"
    "#endif\n"
    "    light.write(uint4(pack9995(written), 0u, 0u, 0u), at);\n"
    "}\n"
    "kernel void ambient_air(device const float4 *cells [[buffer(0)]], device const float4 *points [[buffer(1)]],\n"
    "                        constant AmbientSet &s [[buffer(2)]], texture3d<float, access::read_write> scattered [[texture(0)]],\n"
    "                        uint3 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= s.width || at.y >= s.height || at.z >= s.slices) return;\n"
    // AIR_AB_OFF: the "off" library of VICTORY_METAL_AB=<s>:light when VICTORY_AMBIENT_AIR is set (9 Dec): the off
    // phases leave what the air scatters as the title has it, so one run shows the veil with and without the bound.
    "#ifdef AIR_AB_OFF\n"
    "    return;\n"
    "#endif\n"
    "    uint2 q = min(uint2((float2(at.xy) + 0.5f) / float2(s.width, s.height) * float2(PX, PY)), uint2(PX - 1u, PY - 1u));\n"
    "    uint at0 = (q.y * PX + q.x) * 3u;\n"
    "    float3 seen_there = float3(points[at0].w, points[at0 + 1u].w, points[at0 + 2u].w);\n"
    "    float away = float(at.z) / float(s.slices);\n"
    "    float cap = s.air * max(mix(luma(cells[CELLS].xyz), luma(seen_there), away), luma(cells[FLOOR_AT].xyz));\n"
    "    float4 c = scattered.read(at);\n"
    "    float has = luma(c.xyz);\n"
    "    if (has > cap) scattered.write(float4(c.xyz * (cap / has), c.w), at);\n"
    "}\n"
    "#ifndef HOLD_FLOOR\n"
    "#define HOLD_FLOOR 1.0f\n"
    "#endif\n"
    "#ifndef HOLD_CHROMA\n"
    "#define HOLD_CHROMA 0\n"
    "#endif\n"
    "kernel void ambient_hold(device const float4 *cells [[buffer(0)]], device const float4 *points [[buffer(1)]],\n"
    "                         constant AmbientSet &s [[buffer(2)]], texture2d<uint, access::read_write> light [[texture(0)]],\n"
    "#ifdef SHINE\n"
    "                         texture2d<float, access::read> depth [[texture(1)]],\n"
    "#ifdef SKY_KEEP\n"
    "                         device const float *sky_kept [[buffer(4)]],\n"
    "#endif\n"
    "#endif\n"
    "                         uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= s.width || at.y >= s.height) return;\n"
    "    uint2 q = min(uint2((float2(at) + 0.5f) / float2(s.width, s.height) * float2(PX, PY)), uint2(PX - 1u, PY - 1u));\n"
    "    uint at0 = (q.y * PX + q.x) * 3u;\n"
    "    float3 seen_there = float3(points[at0].w, points[at0 + 1u].w, points[at0 + 2u].w);\n"
    "    float cap = max(luma(mix(seen_there, cells[CELLS].xyz, s.mean_part)) * s.level, luma(cells[FLOOR_AT].xyz) * HOLD_FLOOR) * s.held;\n"
    "    float3 there = unpack9995(light.read(at).x);\n"
    // VICTORY_AMBIENT_SHINE (SHINE, off by default, 8 Dec night): the hold keeps every reflection under half the light
    // around and (HOLD_CHROMA=3) without its colour, which indoors stops the sky the rays bring back without a BVH
    // from glowing in floors and furniture, and outdoors took the sky out of car paint, glass and water: they looked
    // matte. Outdoors (the picture's sky share, as SKY_VIS reads it), where the surface sees the sky (the horizon
    // search of SKY_VIS, from the depth the raise read last, which the bridge binds) and by its facing (1 up, 0.5 a
    // wall), the reflection keeps that much of the title's own value, colour and all, up to SHINE_TOP times the sky
    // dome's mean; covered or indoors, the hold as before.
    "#ifdef SHINE\n"
    "    float shine = 0.0f;\n"
    "    float3 bright = there;\n"
    "    {\n"
    "        float4 dome = cells[FLOOR_AT + 1u];\n"
    "        float outdoors = saturate((cells[FLOOR_AT + 2u].x - SKY_LO) / max(SKY_HI - SKY_LO, 1e-4f));\n"
    "        float2 dsize = float2(depth.get_width(), depth.get_height());\n"
    "        if (dome.w > 1e-4f && outdoors > 0.0f && dsize.x > 2.0f) {\n"
    "            int2 p = int2((float2(at) + 0.5f) / float2(s.width, s.height) * dsize);\n"
    "#ifdef SKY_KEEP\n"
    "            float kept = sky_kept[uint(p.y) * uint(dsize.x) + uint(p.x)];\n"
    "            if (kept >= 0.0f) {\n"
    "                shine = saturate(SHINE_GAIN * outdoors * kept);\n"
    "                float top = max(luma(dome.xyz) * SHINE_TOP, cap);\n"
    "                float has_l = luma(there);\n"
    "                if (has_l > top) bright = there * (top / has_l);\n"
    "            } else\n"
    "#endif\n"
    "            {\n"
    "            float3 c = seen(depth, p, dsize, s.near_z, s.tan_y);\n"
    "            if (c.z < 900.0f) {\n"
    "                float3 l = seen(depth, p + int2(-1, 0), dsize, s.near_z, s.tan_y);\n"
    "                float3 r = seen(depth, p + int2(1, 0), dsize, s.near_z, s.tan_y);\n"
    "                float3 u = seen(depth, p + int2(0, -1), dsize, s.near_z, s.tan_y);\n"
    "                float3 d = seen(depth, p + int2(0, 1), dsize, s.near_z, s.tan_y);\n"
    "                float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;\n"
    "                float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;\n"
    "                float3 n = normalize(cross(dy, dx) + float3(0.0f, 0.0f, -1e-9f));\n"
    "                if (dot(n, c) > 0.0f) n = -n;\n"
    "                float facing = saturate(0.5f + 0.5f * n.y);\n"
    "                float noise = fract(52.9829189f * fract(dot(float2(p), float2(0.06711056f, 0.00583715f))));\n"
    "#ifdef STILL\n"
    "                noise = 0.5f;\n"
    "#endif\n"
    "                float reach = dsize.y * SKY_REACH;\n"
    "                float seen_sky = 0.0f;\n"
    "                for (int k = 0; k < SKY_DIRS && facing > 0.0f; k++) {\n"
    "                    float a = ((float(k) + noise) / float(SKY_DIRS) - 0.5f) * 2.4f;\n"
    "                    float2 dir = float2(sin(a), -cos(a));\n"
    "                    float h = 0.0f;\n"
    "                    for (int i = 1; i <= SKY_STEPS; i++) {\n"
    "                        int2 q = p + int2(round(dir * (reach * exp2(float(i - SKY_STEPS) * (8.0f / float(SKY_STEPS))))));\n"
    "                        if (q.y < 0 || q.x < 0 || q.x >= int(dsize.x)) break;\n"
    "                        float3 v = seen(depth, q, dsize, s.near_z, s.tan_y);\n"
    "                        if (v.z >= 900.0f) break;\n"
    "                        float3 w = v - c;\n"
    "                        float len = sqrt(dot(w, w) + 1e-6f);\n"
    "                        if (dot(w, n) > 0.05f * len + 0.004f * c.z) h = max(h, w.y / len);\n"
    "                    }\n"
    "                    seen_sky += 1.0f - saturate(h);\n"
    "                }\n"
    "                seen_sky *= 4.0f / float(SKY_DIRS);\n"
    "                shine = saturate(SHINE_GAIN * outdoors * facing * 0.25f * seen_sky);\n"
    "                float top = max(luma(dome.xyz) * SHINE_TOP, cap);\n"
    "                float has_l = luma(there);\n"
    "                if (has_l > top) bright = there * (top / has_l);\n"
    "            }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "#define HOLD_PUT(v) light.write(uint4(pack9995(mix((v), bright, shine)), 0u, 0u, 0u), at)\n"
    "#else\n"
    "#define HOLD_PUT(v) light.write(uint4(pack9995(v), 0u, 0u, 0u), at)\n"
    "#endif\n"
    "#if HOLD_CHROMA == 0\n"
    "    float has = luma(there);\n"
    "    if (has > cap) {\n"
    "        HOLD_PUT(there * (cap / has));\n"
    "    } else if (s.reflect_least > 0.0f) {\n"
    "        float3 around = mix(seen_there, cells[CELLS].xyz, s.mean_part) * s.level;\n"
    "        if (luma(around) < luma(cells[FLOOR_AT].xyz)) around = cells[FLOOR_AT].xyz;\n"
    "        float3 least = around * s.reflect_least;\n"
    "        if (has < luma(least)) HOLD_PUT(least);\n"
    "    }\n"
    "#elif HOLD_CHROMA == 1\n"
    "    float lum = luma(there);\n"
    "    float peak = max(there.x, max(there.y, there.z));\n"
    "    float has = max(lum, peak);\n"
    "    if (has > cap && has > 0.0f) {\n"
    "        HOLD_PUT(there * (cap / has));\n"
    "    } else if (s.reflect_least > 0.0f) {\n"
    "        float3 around = mix(seen_there, cells[CELLS].xyz, s.mean_part) * s.level;\n"
    "        if (luma(around) < luma(cells[FLOOR_AT].xyz)) around = cells[FLOOR_AT].xyz;\n"
    "        float3 least = around * s.reflect_least;\n"
    "        if (lum < luma(least)) HOLD_PUT(least);\n"
    "    }\n"
    "#elif HOLD_CHROMA == 2\n"
    "    float lum = luma(there);\n"
    "    float peak = max(there.x, max(there.y, there.z));\n"
    "    float has = max(lum, peak);\n"
    "    float3 out = there;\n"
    "    bool changed = false;\n"
    "    bool floored = false;\n"
    "    if (has > cap && has > 0.0f) {\n"
    "        out = there * (cap / has);\n"
    "        changed = true;\n"
    "    } else if (s.reflect_least > 0.0f) {\n"
    "        float3 around = mix(seen_there, cells[CELLS].xyz, s.mean_part) * s.level;\n"
    "        if (luma(around) < luma(cells[FLOOR_AT].xyz)) around = cells[FLOOR_AT].xyz;\n"
    "        float3 least = around * s.reflect_least;\n"
    "        if (lum < luma(least)) { out = least; changed = true; floored = true; }\n"
    "    }\n"
    "    float c_peak = max(out.x, max(out.y, out.z));\n"
    "    if (!floored && c_peak > 1e-4f) {\n"
    "        float c_lo = min(out.x, min(out.y, out.z));\n"
    "        float c_lum = luma(out);\n"
    "        float sat_g = 1.0f - sqrt(saturate(c_lo / c_peak));\n"
    "        float ratio = c_peak / max(c_lum, 1e-6f);\n"
    "        float pull = max(smoothstep(0.82f, 0.96f, sat_g), smoothstep(3.0f, 6.5f, ratio)) * 0.85f;\n"
    "        if (pull > 0.0f) {\n"
    "            float3 around = mix(seen_there, cells[CELLS].xyz, s.mean_part) * s.level;\n"
    "            if (luma(around) < luma(cells[FLOOR_AT].xyz)) around = cells[FLOOR_AT].xyz;\n"
    "            float al = luma(around);\n"
    "            float3 tint = al > 1e-5f ? mix(float3(1.0f), min(around / al, float3(2.0f)), 0.5f) : float3(1.0f);\n"
    "            out = mix(out, tint * c_lum, pull);\n"
    "            float op = max(out.x, max(out.y, out.z));\n"
    "            if (op > cap && op > 0.0f) out *= cap / op;\n"
    "            changed = true;\n"
    "        }\n"
    "    }\n"
    "    if (changed) HOLD_PUT(out);\n"
    "#elif HOLD_CHROMA == 3\n"
    "    float lum = luma(there);\n"
    "    float target_lum = min(lum, max(cap, 0.0f));\n"
    "    float3 around = mix(seen_there, cells[CELLS].xyz, s.mean_part) * s.level;\n"
    "    if (luma(around) < luma(cells[FLOOR_AT].xyz)) around = cells[FLOOR_AT].xyz;\n"
    "    float al = luma(around);\n"
    "    float3 tint = al > 1e-5f ? mix(float3(1.0f), min(around / al, float3(2.0f)), 0.5f) : float3(1.0f);\n"
    "    float3 out = tint * target_lum;\n"
    "    float op = max(out.x, max(out.y, out.z));\n"
    "    if (op > cap && op > 0.0f) out *= cap / op;\n"
    "    if (s.reflect_least > 0.0f) {\n"
    "        float3 least = around * s.reflect_least;\n"
    "        if (luma(out) < luma(least)) out = least;\n"
    "    }\n"
    "    HOLD_PUT(out);\n"
    "#endif\n"
    "}\n";

// VICTORY_AMBIENT_SHINE: the depth the stand-in's raise read last, which the reflections' hold searches for the sky (the
// hold's own program binds no depth); until there is one, a 1x1 texture of 0 (the far plane: no shine anywhere).
// VICTORY_AMBIENT_REUSE: the raise and hold that share their work, the half-size pass (2), the buffers between them, and
// the size of the depth image the kept sky search belongs to (0: none). All used under the submit lock.
static id<MTLComputePipelineState> amb_re_raise, amb_re_hold, amb_re_terms;
static id<MTLBuffer> amb_sky_kept, amb_terms;
static u64 amb_kept_size;
#define AMB_RE_W 2560u
#define AMB_RE_H 1440u
// Under VICTORY_METAL_AB=<s>:reuse the "off" phases run without it.
static int ambient_reuse_now(void) { return !(ab_period() && ab_reuse_only && !ab_state); }
static int ambient_shine;
static id<MTLTexture> ambient_depth;
static os_unfair_lock ambient_depth_lock = OS_UNFAIR_LOCK_INIT;
static void ambient_keep_depth(id<MTLTexture> t)
{
    os_unfair_lock_lock(&ambient_depth_lock);
    ambient_depth = t;
    os_unfair_lock_unlock(&ambient_depth_lock);
}
static id<MTLTexture> ambient_shine_depth(void)
{
    os_unfair_lock_lock(&ambient_depth_lock);
    id<MTLTexture> t = ambient_depth;
    os_unfair_lock_unlock(&ambient_depth_lock);
    if (t) return t;
    static id<MTLTexture> none;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:1 height:1 mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead;
        d.storageMode = MTLStorageModeShared;
        none = [device newTextureWithDescriptor:d];
        float z = 0.0f;
        [none replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&z bytesPerRow:4];
    });
    return none;
}

static id<MTLComputePipelineState> ambient_pipeline(u64 pass)
{
    static id<MTLComputePipelineState> made[7], made_off[7];  // made_off: without WIDE and SHINE (VICTORY_METAL_AB=<s>:light)
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        ambient_cells = [device newBufferWithLength:(2 * 2304 + 9) * 16 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        ambient_points = [device newBufferWithLength:160 * 90 * 48 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (ambient_cells) memset(ambient_cells.contents, 0, ambient_cells.length);
        if (ambient_points) memset(ambient_points.contents, 0, ambient_points.length);
        NSError *e = nil;
        // VICTORY_AMBIENT_HOLD_FLOOR=<multiple> (1 by default): how much of the floor's light (VICTORY_AMBIENT_FLOOR)
        // counts toward the reflection hold's cap. Without rays the title's reflections hold noisy colour that the
        // cap keeps near the light around; where the floor is that light (dark rooms), raising the floor raised the cap
        // with it and showed the noise as blue and magenta speckles (vb58-light-f30/-f50/-f30r5, 5 Dec). A multiple
        // below 1 lets the floor brighten the diffuse light while the cap stays where it was.
        // VICTORY_AMBIENT_HOLD_CHROMA=1|2|3 (0 by default): fixes Rec.709 luma letting pure blue pass ambient_hold at
        // 13.85x cap and purple/green pass as neon speckles. =1 caps max(luma, peak) <= cap; =2 also smoothly pulls
        // extreme single/dual-channel chroma spikes toward ambient-tinted luma while leaving sky/sunset/neon vibrant;
        // =3 replaces all reflection chroma with ambient-tinted luma (diagnostic attribution to REFLECTIONS). Applied
        // to ambient_hold only (not ambient_air, to preserve attribution and Rayleigh blue volumetric haze).
        NSMutableDictionary<NSString *, NSObject *> *ambient_macros = nil;
        const char *hold_floor = getenv("VICTORY_AMBIENT_HOLD_FLOOR");
        if (hold_floor && *hold_floor) {
            float v = strtof(hold_floor, NULL);
            if (v >= 0.0f && v < 100.0f) {
                ambient_macros = [NSMutableDictionary new];
                ambient_macros[@"HOLD_FLOOR"] = [NSString stringWithFormat:@"%.6ff", v];
                fprintf(stderr, "victory_metal: VICTORY_AMBIENT_HOLD_FLOOR: the reflection cap counts %.3f of the floor's light\n", v);
            }
        }
        const char *hold_chroma = getenv("VICTORY_AMBIENT_HOLD_CHROMA");
        if (hold_chroma && *hold_chroma) {
            int hc = atoi(hold_chroma);
            if (hc >= 1 && hc <= 3) {
                if (!ambient_macros) ambient_macros = [NSMutableDictionary new];
                ambient_macros[@"HOLD_CHROMA"] = [NSString stringWithFormat:@"%d", hc];
                static const char *hc_desc[4] = {
                    "",
                    "peak-channel reflection cap",
                    "peak-channel cap + extreme chroma pull toward ambient tint",
                    "diagnostic neutral/ambient-tinted reflection chroma"
                };
                fprintf(stderr, "victory_metal: VICTORY_AMBIENT_HOLD_CHROMA=%d: %s\n", hc, hc_desc[hc]);
            }
        }
        const char *fall = getenv("VICTORY_AMBIENT_FALL");
        if (fall && *fall) {
            float v = strtof(fall, NULL);
            if (v > 0.0f && v < 600000.0f) {
                if (!ambient_macros) ambient_macros = [NSMutableDictionary new];
                ambient_macros[@"FALL_MS"] = [NSString stringWithFormat:@"%.3ff", v];
                fprintf(stderr, "victory_metal: VICTORY_AMBIENT_FALL: the light around falls by %.0f ms, never at once\n", v);
            }
        }
        const char *rise = getenv("VICTORY_AMBIENT_RISE");
        if (rise && *rise) {
            float v = strtof(rise, NULL);
            if (v > 0.0f && v < 600000.0f) {
                if (!ambient_macros) ambient_macros = [NSMutableDictionary new];
                ambient_macros[@"RISE_MS"] = [NSString stringWithFormat:@"%.3ff", v];
                fprintf(stderr, "victory_metal: VICTORY_AMBIENT_RISE: the light around rises by %.0f ms, never at once\n", v);
            }
        }
        // VICTORY_AMBIENT_FLOOR_SHAPE=<up>,<side>,<down>,<ao power> (off by default; values left out: 1.25, 1, 0.6, 2):
        // the floor is the least light a texel gets (VICTORY_AMBIENT_FLOOR) and wins wherever the on-screen estimate
        // is weaker, which indoors is most of a room: then every surface gets the same light whichever way it faces,
        // shaded only by `open`, and the room looks flat. Shaped, a floor or a table top gets more of it than a wall
        // and a ceiling less (light from off screen comes more from above than from below), and creases shut it
        // out by open^power.
        const char *floor_shape = getenv("VICTORY_AMBIENT_FLOOR_SHAPE");
        if (floor_shape && *floor_shape && strcmp(floor_shape, "0") && strcmp(floor_shape, "off")) {
            float fs[4] = {1.25f, 1.0f, 0.6f, 2.0f};
            const char *at = floor_shape;
            for (int i = 0; i < 4 && at; i++) {
                char *end = NULL;
                float v = strtof(at, &end);
                if (end != at && v >= 0.0f && v < 16.0f) fs[i] = v;
                at = strchr(at, ',');
                if (at) at++;
            }
            if (!ambient_macros) ambient_macros = [NSMutableDictionary new];
            ambient_macros[@"FLOOR_SHAPE"] = @"1";
            ambient_macros[@"FLOOR_UP"] = [NSString stringWithFormat:@"%.6ff", fs[0]];
            ambient_macros[@"FLOOR_SIDE"] = [NSString stringWithFormat:@"%.6ff", fs[1]];
            ambient_macros[@"FLOOR_DOWN"] = [NSString stringWithFormat:@"%.6ff", fs[2]];
            ambient_macros[@"FLOOR_AO"] = [NSString stringWithFormat:@"%.6ff", fs[3]];
            fprintf(stderr, "victory_metal: VICTORY_AMBIENT_FLOOR_SHAPE: floor x %.2f facing up, %.2f a wall, %.2f facing down, creases open^%.2f\n",
                    fs[0], fs[1], fs[2], fs[3]);
        }
        // VICTORY_AMBIENT_SKYVIS=<gain>[,<lo>,<hi>,<reach>] (off by default; values left out: 0.5, 0.03, 0.12, 0.5;
        // 8 Dec): adds the sky's own light to what the estimate gives (SKY_VIS in ambient_raise): the dome's mean
        // times <gain>, by how much sky the texel sees, its facing and how outdoors the picture is (the share of the
        // picture that is sky or farther than 900, from <lo> to <hi>); <reach>: how far up the screen the horizon
        // search goes, as a part of the picture's height. For outdoor shade by day, black without the title's rays.
        const char *sky_vis = getenv("VICTORY_AMBIENT_SKYVIS");
        if (sky_vis && *sky_vis && strcmp(sky_vis, "0") && strcmp(sky_vis, "off")) {
            float sv[4] = {0.5f, 0.03f, 0.12f, 0.5f};
            const char *at = sky_vis;
            for (int i = 0; i < 4 && at; i++) {
                char *end = NULL;
                float v = strtof(at, &end);
                if (end != at && v >= 0.0f && v < 16.0f) sv[i] = v;
                at = strchr(at, ',');
                if (at) at++;
            }
            if (sv[2] <= sv[1]) sv[2] = sv[1] + 0.01f;
            if (sv[3] <= 0.0f || sv[3] > 1.0f) sv[3] = 0.5f;
            if (!ambient_macros) ambient_macros = [NSMutableDictionary new];
            ambient_macros[@"SKY_VIS"] = @"1";
            ambient_macros[@"SKY_GAIN"] = [NSString stringWithFormat:@"%.6ff", sv[0]];
            ambient_macros[@"SKY_LO"] = [NSString stringWithFormat:@"%.6ff", sv[1]];
            ambient_macros[@"SKY_HI"] = [NSString stringWithFormat:@"%.6ff", sv[2]];
            ambient_macros[@"SKY_REACH"] = [NSString stringWithFormat:@"%.6ff", sv[3]];
            fprintf(stderr, "victory_metal: VICTORY_AMBIENT_SKYVIS: sky light added, %.2f of the dome's mean, outdoors from %.2f to %.2f of the picture sky, horizon search %.2f of the height\n",
                    sv[0], sv[1], sv[2], sv[3]);
        }
        // VICTORY_AMBIENT_SKYTINT=<r>,<g>,<b> (off by default; needs VICTORY_AMBIENT_SKYVIS): multiplies the sky term.
        const char *sky_tint = getenv("VICTORY_AMBIENT_SKYTINT");
        float tr = 1.0f, tg = 1.0f, tb = 1.0f;
        if (sky_tint && sscanf(sky_tint, "%f,%f,%f", &tr, &tg, &tb) == 3 && tr >= 0.0f && tg >= 0.0f && tb >= 0.0f &&
            tr < 8.0f && tg < 8.0f && tb < 8.0f) {
            if (!ambient_macros) ambient_macros = [NSMutableDictionary new];
            ambient_macros[@"SKY_TINT"] = @"1";
            ambient_macros[@"SKY_TINT_R"] = [NSString stringWithFormat:@"%.6ff", tr];
            ambient_macros[@"SKY_TINT_G"] = [NSString stringWithFormat:@"%.6ff", tg];
            ambient_macros[@"SKY_TINT_B"] = [NSString stringWithFormat:@"%.6ff", tb];
            fprintf(stderr, "victory_metal: VICTORY_AMBIENT_SKYTINT: the sky term times %.2f, %.2f, %.2f\n", tr, tg, tb);
        }
        // VICTORY_AMBIENT_DOMESTATS=1 (diagnostics, off by default): the sky dome's unclamped texels, in the 5 s line.
        const char *dome_stats = getenv("VICTORY_AMBIENT_DOMESTATS");
        if (dome_stats && atoi(dome_stats) > 0) {
            if (!ambient_macros) ambient_macros = [NSMutableDictionary new];
            ambient_macros[@"DOME_STATS"] = @"1";
        }
        // VICTORY_AMBIENT_STEADY=<trail ms>[,<sky rise s>,<sky fall s>] (off by default; values left out: 300, 1, 20; 8 Dec
        // night): steadies the stand-in light for a moving camera (STEADY in ambient_keep and ambient_mean): each cell is the
        // mean of its whole area and follows it over <trail ms>, and the outdoors share (VICTORY_AMBIENT_SKYVIS) rises by
        // <sky rise s> and falls by <sky fall s> (1 and 4 before), so the sky's light does not leave the shade on a look down.
        const char *steady_e = getenv("VICTORY_AMBIENT_STEADY");
        if (steady_e && *steady_e && strcmp(steady_e, "0") && strcmp(steady_e, "off")) {
            float sv[3] = {300.0f, 1.0f, 20.0f};
            const char *at = steady_e;
            for (int i = 0; i < 3 && at; i++) {
                char *end = NULL;
                float v = strtof(at, &end);
                if (end != at && v > 0.0f && v < 600000.0f) sv[i] = v;
                at = strchr(at, ',');
                if (at) at++;
            }
            if (!ambient_macros) ambient_macros = [NSMutableDictionary new];
            ambient_macros[@"STEADY"] = @"1";
            ambient_macros[@"STEADY_MS"] = [NSString stringWithFormat:@"%.3ff", sv[0]];
            ambient_macros[@"STEADY_SKY_RISE"] = [NSString stringWithFormat:@"%.3ff", sv[1] * 1000.0f];
            ambient_macros[@"STEADY_SKY_FALL"] = [NSString stringWithFormat:@"%.3ff", sv[2] * 1000.0f];
            fprintf(stderr, "victory_metal: VICTORY_AMBIENT_STEADY: cells are their whole area's mean and follow it over %.0f ms; the outdoors share rises by %.1f s and falls by %.1f s\n",
                    sv[0], sv[1], sv[2]);
        }
        // VICTORY_AMBIENT_TRACE=1 also counts on the GPU (AMB_TALLY in ambient_keep) the keepings whose radiance image was
        // empty and the cells that came up with no light; VICTORY_AMBIENT_CUTHOLD=1 (off by default, 9 Dec): when the
        // radiance image is empty (the frame after a camera cut, by the black-shade theory) the cells keep the last
        // frame's light, so the shade does not fall to the floor's light (black) for that frame. Only a whole empty image
        // holds; a cell empty on its own (sky) does not.
        const char *tally_e = getenv("VICTORY_AMBIENT_TRACE");
        if (tally_e && atoi(tally_e) > 0) {
            if (!ambient_macros) ambient_macros = [NSMutableDictionary new];
            ambient_macros[@"AMB_TALLY"] = @"1";
        }
        const char *cut_e = getenv("VICTORY_AMBIENT_CUTHOLD");
        if (cut_e && atoi(cut_e) > 0) {
            if (!ambient_macros) ambient_macros = [NSMutableDictionary new];
            ambient_macros[@"CUT_HOLD"] = @"1";
            fprintf(stderr, "victory_metal: VICTORY_AMBIENT_CUTHOLD: when the radiance image is empty (64 probes, all zero) the stand-in light keeps the last frame's cells\n");
        }
        // VICTORY_AMBIENT_STILL=1 or <directions>,<steps> (off by default; 6 directions of 16 steps for 1; the noisy
        // search has 4 of 8): no per-pixel noise in the stand-in light (STILL).
        const char *still_e = getenv("VICTORY_AMBIENT_STILL");
        if (still_e && *still_e && strcmp(still_e, "0") && strcmp(still_e, "off")) {
            int dirs = 6, steps = 16, a = 0, b = 0;
            if (sscanf(still_e, "%d,%d", &a, &b) == 2 && a >= 2 && a <= 16 && b >= 4 && b <= 32) { dirs = a; steps = b; }
            if (!ambient_macros) ambient_macros = [NSMutableDictionary new];
            ambient_macros[@"STILL"] = @"1";
            ambient_macros[@"STILL_DIRS"] = [NSString stringWithFormat:@"%d", dirs];
            ambient_macros[@"STILL_STEPS"] = [NSString stringWithFormat:@"%d", steps];
            fprintf(stderr, "victory_metal: VICTORY_AMBIENT_STILL: no per-pixel noise; the sky search takes %d directions of %d steps\n", dirs, steps);
        }
        // VICTORY_AMBIENT_WIDE=<gain>[,<radius m>,<cover>] (off by default; values left out: 1, 2, 0.5; 8 Dec night): a second,
        // wider shade (WIDE in ambient_raise) out to <radius> metres, raised to the power <gain>, on the estimate, the floor and the sky's
        // light, for the flat look (nothing darker under cars, porches or furniture, or in corners: the creases' shade
        // reaches 0.6 m); <cover> (outdoors, with VICTORY_AMBIENT_SKYVIS; 0 for none): the part of what the estimate gives
        // a face (an upward one; half of it on a wall) that goes where that face sees no sky.
        NSMutableDictionary<NSString *, NSObject *> *extra = [NSMutableDictionary new];
        const char *wide_e = getenv("VICTORY_AMBIENT_WIDE");
        if (wide_e && *wide_e && strcmp(wide_e, "0") && strcmp(wide_e, "off")) {
            float wv[3] = {1.0f, 2.0f, 0.5f};
            const char *at = wide_e;
            for (int i = 0; i < 3 && at; i++) {
                char *end = NULL;
                float v = strtof(at, &end);
                if (end != at && v >= 0.0f && v < 16.0f) wv[i] = v;
                at = strchr(at, ',');
                if (at) at++;
            }
            if (wv[1] < 0.2f) wv[1] = 0.2f;
            if (wv[2] > 1.0f) wv[2] = 1.0f;
            int sky = ambient_macros && ambient_macros[@"SKY_VIS"];
            extra[@"WIDE"] = @"1";
            extra[@"WIDE_GAIN"] = [NSString stringWithFormat:@"%.6ff", wv[0]];
            extra[@"WIDE_R"] = [NSString stringWithFormat:@"%.6ff", wv[1]];
            if (wv[2] > 0.0f && sky) extra[@"WIDE_COVER"] = [NSString stringWithFormat:@"%.6ff", wv[2]];
            fprintf(stderr, "victory_metal: VICTORY_AMBIENT_WIDE: a wider shade to the power %.2f out to %.2f m; outdoors a face that sees no sky keeps %.2f less of the estimate (half on a wall)%s\n",
                    wv[0], wv[1], sky ? wv[2] : 0.0f, sky ? "" : " (the cover needs VICTORY_AMBIENT_SKYVIS)");
        }
        // VICTORY_AMBIENT_SHINE=<gain>[,<top>] (off by default; values left out: 1, 2; 8 Dec night; needs VICTORY_AMBIENT_SKYVIS):
        // outdoors, where a reflecting surface sees the sky, its reflection keeps <gain> of the title's own value (colour and
        // all, at most <top> times the sky dome's mean) instead of the hold's cap (SHINE in ambient_hold): car paint, glass
        // and water had lost the sky and looked matte. Indoors and under cover the hold stays as it was.
        const char *shine_e = getenv("VICTORY_AMBIENT_SHINE");
        if (shine_e && *shine_e && strcmp(shine_e, "0") && strcmp(shine_e, "off")) {
            if (!(ambient_macros && ambient_macros[@"SKY_VIS"])) {
                fprintf(stderr, "victory_metal: VICTORY_AMBIENT_SHINE needs VICTORY_AMBIENT_SKYVIS (its sky share and dome): off\n");
            } else {
                float sh[2] = {1.0f, 2.0f};
                const char *at = shine_e;
                for (int i = 0; i < 2 && at; i++) {
                    char *end = NULL;
                    float v = strtof(at, &end);
                    if (end != at && v >= 0.0f && v < 64.0f) sh[i] = v;
                    at = strchr(at, ',');
                    if (at) at++;
                }
                extra[@"SHINE"] = @"1";
                extra[@"SHINE_GAIN"] = [NSString stringWithFormat:@"%.6ff", sh[0]];
                extra[@"SHINE_TOP"] = [NSString stringWithFormat:@"%.6ff", sh[1]];
                ambient_shine = 1;
                fprintf(stderr, "victory_metal: VICTORY_AMBIENT_SHINE: outdoors, reflections that see the sky keep %.2f of the title's value, up to %.2f times the sky dome's mean\n",
                        sh[0], sh[1]);
            }
        }
        // VICTORY_METAL_AB=<s>:light: the "on" phases run with WIDE and SHINE, the "off" phases without (two libraries).
        // With VICTORY_AMBIENT_AIR=<multiple> (the Rust side's bound on what the air scatters: rooms lit by the sky's
        // light through the probes, a veil) the off library also skips that bound (AIR_AB_OFF in ambient_air; 9 Dec).
        NSMutableDictionary<NSString *, NSObject *> *off_extra = [NSMutableDictionary new];
        const char *air_e = getenv("VICTORY_AMBIENT_AIR");
        if (air_e && strtof(air_e, NULL) > 0.0f) off_extra[@"AIR_AB_OFF"] = @"1";
        int light_ab = (extra.count || off_extra.count) && ab_period() && ab_light_only;
        if (light_ab) fprintf(stderr, "victory_metal: VICTORY_METAL_AB=%d:light: the stand-in light's%s%s%s turn each phase\n", ab_period(),
                              extra[@"WIDE"] ? " WIDE" : "", extra[@"SHINE"] ? " SHINE" : "",
                              off_extra.count ? " and the air's bound (VICTORY_AMBIENT_AIR)" : "");
        // Keep the math mode the same in the baseline and reuse pipelines.
        // The running mean checks for nonfinite values by their bits.
        const char *safe_math_env = getenv("VICTORY_AMBIENT_SAFE_MATH");
        const int safe_math = safe_math_env && strcmp(safe_math_env, "1") == 0;
        static NSString *names[7] = {@"ambient_keep", @"ambient_mean", @"ambient_place", @"ambient_gather", @"ambient_raise", @"ambient_air", @"ambient_hold"};
        for (int variant = 0; variant < (light_ab ? 2 : 1); variant++) {
            NSMutableDictionary<NSString *, NSObject *> *macros = ambient_macros ? [ambient_macros mutableCopy] : [NSMutableDictionary new];
            if (variant == 0) [macros addEntriesFromDictionary:extra];
            else [macros addEntriesFromDictionary:off_extra];
            MTLCompileOptions *ambient_options = nil;
            if (macros.count || safe_math) {
                ambient_options = [MTLCompileOptions new];
                if (macros.count) ambient_options.preprocessorMacros = macros;
                if (safe_math) ambient_options.mathMode = MTLMathModeSafe;
            }
            id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:AMBIENT_SOURCE] options:ambient_options error:&e];
            if (!l) fprintf(stderr, "victory_metal: ambient library%s failed: %s\n", variant ? " (A/B off)" : "", e.localizedDescription.UTF8String ?: "?");
            for (int i = 0; i < 7; i++) {
                id<MTLFunction> f = [l newFunctionWithName:names[i]];
                id<MTLComputePipelineState> ps = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
                if (!ps) fprintf(stderr, "victory_metal: ambient[%d]%s failed: %s\n", i, variant ? " (A/B off)" : "", e.localizedDescription.UTF8String ?: "?");
                if (variant == 0) made[i] = ps; else made_off[i] = ps;
            }
        }
        if (!light_ab) for (int i = 0; i < 7; i++) made_off[i] = made[i];
        // VICTORY_AMBIENT_REUSE=1|2 (off by default): 1: ambient_hold takes the sky search of ambient_raise instead of
        // searching again (the same values); 2: also the raise's shades and sky search at half size (see SKY_KEEP above).
        // Not with VICTORY_METAL_AB=<s>:light, whose off libraries have no such twins.
        const char *reuse_e = getenv("VICTORY_AMBIENT_REUSE");
        int reuse = reuse_e ? atoi(reuse_e) : 0;
        if (reuse > 0 && !light_ab) {
            NSMutableDictionary<NSString *, NSObject *> *m = ambient_macros ? [ambient_macros mutableCopy] : [NSMutableDictionary new];
            [m addEntriesFromDictionary:extra];
            NSMutableDictionary<NSString *, NSObject *> *tm = [m mutableCopy];
            m[@"SKY_KEEP"] = @"1";
            if (reuse >= 2) { m[@"TERMS_USE"] = @"1"; tm[@"TERMS_PASS"] = @"1"; }
            id<MTLComputePipelineState> (^build)(NSDictionary<NSString *, NSObject *> *, NSString *) = ^(NSDictionary<NSString *, NSObject *> *macros, NSString *name) {
                MTLCompileOptions *o = [MTLCompileOptions new];
                o.preprocessorMacros = macros;
                if (safe_math) o.mathMode = MTLMathModeSafe;
                NSError *err = nil;
                id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:AMBIENT_SOURCE] options:o error:&err];
                id<MTLFunction> f = [l newFunctionWithName:name];
                id<MTLComputePipelineState> ps = f ? [device newComputePipelineStateWithFunction:f error:&err] : nil;
                if (!ps) fprintf(stderr, "victory_metal: VICTORY_AMBIENT_REUSE: %s failed: %s\n", name.UTF8String, err.localizedDescription.UTF8String ?: "?");
                return ps;
            };
            id<MTLComputePipelineState> re_raise = build(m, @"ambient_raise"), re_hold = build(m, @"ambient_hold");
            id<MTLComputePipelineState> re_terms = reuse >= 2 ? build(tm, @"ambient_raise") : nil;
            const MTLResourceOptions ro = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
            amb_sky_kept = [device newBufferWithLength:AMB_RE_W * AMB_RE_H * 4u options:ro];
            if (reuse >= 2) amb_terms = [device newBufferWithLength:AMB_RE_W / 2u * (AMB_RE_H / 2u) * 16u options:ro];
            if (re_raise && re_hold && amb_sky_kept && (reuse < 2 || (re_terms && amb_terms))) {
                amb_re_raise = re_raise; amb_re_hold = re_hold; amb_re_terms = re_terms;
                fprintf(stderr, "victory_metal: VICTORY_AMBIENT_REUSE=%d: the reflections' hold takes the raise's sky search%s\n",
                        reuse >= 2 ? 2 : 1, reuse >= 2 ? "; the shades and the search are worked out at half size" : "");
            }
        }
    });
    if (pass >= 7) return nil;
    return ab_period() && ab_light_only && !ab_state ? made_off[pass] : made[pass];
}

static int gt_enabled(void);
// VICTORY_METAL_GPU_TIMES: GPU-written monotonic {total, zero} record counters per ExecuteIndirect kind (0..5),
// read on the CPU by delta in gt_account so there is no CPU/GPU write race. Unallocated when GPU_TIMES is off.
static id<MTLBuffer> ind_stats_buffer(void)
{
    if (!gt_enabled()) return nil;
    static id<MTLBuffer> buf;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        buf = [device newBufferWithLength:64 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (buf) memset(buf.contents, 0, buf.length);
    });
    return buf;
}
static id<MTLComputePipelineState> clamp_batch_pipeline(bool single)
{
    static id<MTLComputePipelineState> batch_pipeline, single_pipeline;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        MTLCompileOptions *opts = nil;
        NSMutableDictionary<NSString *, NSObject *> *defines = [NSMutableDictionary new];
        if (ind_stats_buffer()) defines[@"CLAMP_STATS"] = @"1";
        // VICTORY_METAL_MESH_N00=1 (off by default; after WinMac's WINMAC_METAL_MESH_N00, GPL-3.0-or-later,
        // github.com/sahib453/WinMac): a mesh record whose first count is not zero runs as (n, 1, 1). WinMac found the
        // title writes such records as (n, 0, 0), which the clamp of the other two counts to at most 1 left at no
        // groups at all: those meshes were not drawn. (0, y, z) stays empty.
        const char *n00 = getenv("VICTORY_METAL_MESH_N00");
        if (n00 && atoi(n00)) {
            defines[@"MESH_N00"] = @"1";
            fprintf(stderr, "victory_metal: VICTORY_METAL_MESH_N00: mesh records (n, 0, 0) run as (n, 1, 1)\n");
        }
        if (defines.count) {
            opts = [MTLCompileOptions new];
            opts.preprocessorMacros = defines;
        }
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLAMP_SOURCE] options:opts error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"clamp_batch"];
        batch_pipeline = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!batch_pipeline) fprintf(stderr, "victory_metal: indirect clamp did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
        const char *enabled = getenv("VICTORY_METAL_CLAMP_SINGLE");
        if (enabled && atoi(enabled)) {
            f = [l newFunctionWithName:@"clamp_single"];
            single_pipeline = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!single_pipeline) fprintf(stderr, "victory_metal: single-record clamp did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
        }
    });
    return single ? single_pipeline : batch_pipeline;
}

struct clamp_job {
    u64 in_gpu;
    u64 count_gpu;
    uint32_t out_off, kind, stride, records, counted, widest, vertices, _pad;
};
_Static_assert(sizeof(struct clamp_job) == 48, "clamp_job must match MSL ClampJob (48 bytes)");

// VICTORY_METAL_MESH_CV (set for the Rust side too; off by default). On this M1 Max an indirect mesh draw costs ~4 us
// whatever it draws (meshbench6/7) and the title issues thousands a frame, one record each. A mesh pipeline then also
// has a twin (crates/victory-gpu pipeline/metal.rs MeshCv): its mesh program as a compute program that writes its
// vertices, index triples and per-primitive values to a buffer, and a vertex program that draws them back as plain
// triangles with the pipeline's own pixel program. Rust puts a K_ARGS of stage 4 (the compute program's arguments) and
// a K_MESH_CV before each one-record mesh K_INDIRECT. Before a pass starts, those of its mesh K_INDIRECTs that come
// before any barrier in it get a region of a pool (one per command buffer, reused by in-order completion): cv_prep
// reads each clamped record's group counts, takes 16 + groups * block bytes, writes the region's header (gx gy gz 0),
// the dispatch's and the draw's indirect arguments (groups * vertices per group) and the region's address into the
// compute arguments (at the byte K_MESH_CV gives) and the vertex program's (8 bytes); then the compute programs run.
// In the pass each such record is one drawPrimitives:indirect with the twin's pipeline; the title's pipeline comes back
// before the next other draw. A record that does not fit the pool draws nothing (counted: "overflowed"); one that does
// not fit is counted separately. The pool's counter buffer holds
// [0] units of 256 bytes taken, [1] records that did not fit, [2] the most groups in a record, [3] records with groups,
// [4] their groups (each at most 65535), [5] the KB they asked for; the CPU folds them in when the pool is reused.
// VICTORY_METAL_MESH_CV_POOL=<MB> sizes each pool (default 256).
struct cv_job {
    u64 rec_gpu, cargs_gpu, vslot_gpu;
    uint32_t block, group_vertices, out_at, disp_off, draw_off, vgroup_bytes, igroup_bytes, _pad[3];
};
_Static_assert(sizeof(struct cv_job) == 64, "cv_job must match MSL CvJob (64 bytes)");
struct cv_pool_info { u64 gpu, bytes; uint32_t n, _pad[3]; };
_Static_assert(sizeof(struct cv_pool_info) == 32, "cv_pool_info must match MSL CvPool (32 bytes)");
// What the pass encodes per job: the twin's compute pipeline, heaps, arguments' place in the TLAB, threads, and the
// job's 64 bytes of scratch (dispatch arguments, draw arguments at +16 [20 B], the vertex program's argument at +40).
struct cv_enc { u64 pipe, h0, h1, toff, threads, area; };
enum { CV_PREP_THREADS = 64, CV_MAX_POOL_UNITS = 0xffffff };
static const char *CV_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct CvJob { ulong rec_gpu; ulong cargs_gpu; ulong vslot_gpu; uint block, group_vertices, out_at, disp_off, draw_off, vgroup_bytes, igroup_bytes, p0, p1, p2; };\n"
    "struct CvPool { ulong gpu; ulong bytes; uint n, q0, q1, q2; };\n"
    "struct CvRegion { uint3 groups; uint count, index_bytes, units, requested_kb; };\n"
    "inline CvRegion cv_region(CvJob j, uint cap) {\n"
    "    device const uint *rec = (device const uint *)j.rec_gpu;\n"
    "    uint3 groups = uint3(rec[0], rec[1], rec[2]);\n"
    "    if (any(groups == 0u)) return {groups, 0u, 0u, 0u, 0u};\n"
    "    if (any(groups > 65535u)) return {groups, 0xffffffffu, 0u, 0u, 0x400000u};\n"
    "    ulong g = ulong(groups.x) * groups.y * groups.z;\n"
    "    if (g > 0xfffffffful || g * j.group_vertices > 0xfffffffful)\n"
    "        return {groups, uint(min(g, 0xfffffffful)), 0u, 0u, 0x400000u};\n"
    "    ulong vbytes = j.igroup_bytes ? ((32ul + g * j.vgroup_bytes + 15ul) & ~15ul) : 0ul;\n"
    "    ulong ibytes = j.igroup_bytes ? g * j.igroup_bytes : (16ul + g * j.block);\n"
    "    ulong bytes = min(vbytes, 0x100000000ul) + min(ibytes, 0x100000000ul);\n"
    "    uint units = uint((bytes + 255ul) / 256ul);\n"
    "    return {groups, uint(g), units <= cap ? uint(vbytes) : 0u,\n"
    "            units <= cap ? units : 0u, uint((bytes + 1023ul) / 1024ul)};\n"
    "}\n"
    "inline void cv_write(CvJob j, CvRegion r, bool fits, uint at, device uchar *scratch, constant CvPool &pool) {\n"
    "    ulong region_off = ulong(at) * 256ul;\n"
    "    ulong region = pool.gpu + region_off;\n"
    "    if (fits) {\n"
    "        device uint *hdr = (device uint *)region;\n"
    "        hdr[0] = r.groups.x; hdr[1] = r.groups.y; hdr[2] = r.groups.z; hdr[3] = r.index_bytes;\n"
    "    }\n"
    "    device uint *disp = (device uint *)(scratch + j.disp_off);\n"
    "    device uint *draw = (device uint *)(scratch + j.draw_off);\n"
    "    disp[0] = fits ? r.groups.x : 0u; disp[1] = fits ? r.groups.y : 0u; disp[2] = fits ? r.groups.z : 0u;\n"
    "    draw[0] = fits ? r.count * j.group_vertices : 0u; draw[1] = 1u;\n"
    "    draw[2] = fits && r.index_bytes ? uint((region_off + r.index_bytes) / 4ul) : 0u;\n"
    "    draw[3] = 0u; if (j.igroup_bytes) draw[4] = 0u;\n"
    "    *(device ulong *)j.vslot_gpu = region;\n"
    "    *(device ulong *)(j.cargs_gpu + ulong(j.out_at)) = region;\n"
    "}\n"
    "inline uint cv_capacity(constant CvPool &pool) { return uint(min(pool.bytes / 256ul, 0xfffffful)); }\n"
    "// The encoder bounds the total possible increment of a dispatch, so the cursor never wraps.\n"
    "// Saturating at capacity cannot reopen any range after a reservation that did not fit.\n"
    "inline uint cv_reserve(device atomic_uint *ctr, uint cap, uint units) {\n"
    "    if (units == 0u || atomic_load_explicit(ctr, memory_order_relaxed) > cap - units) return cap;\n"
    "    uint at = atomic_fetch_add_explicit(ctr, units, memory_order_relaxed);\n"
    "    if (at > cap - units) atomic_fetch_min_explicit(ctr, cap, memory_order_relaxed);\n"
    "    return min(at, cap);\n"
    "}\n"
    "kernel void cv_prep(device const CvJob *jobs [[buffer(0)]], device atomic_uint *ctr [[buffer(1)]],\n"
    "                    device uchar *scratch [[buffer(2)]], constant CvPool &pool [[buffer(3)]],\n"
    "                    uint id [[thread_position_in_grid]]) {\n"
    "    if (id >= pool.n) return;\n"
    "    CvJob j = jobs[id];\n"
    "    uint cap = cv_capacity(pool);\n"
    "    CvRegion r = cv_region(j, cap);\n"
    "    uint at = cv_reserve(ctr, cap, r.units);\n"
    "    bool fits = r.units && at <= cap - r.units;\n"
    "    if (r.count) {\n"
    "        if (!fits) atomic_fetch_add_explicit(ctr + 1, 1u, memory_order_relaxed);\n"
    "        atomic_fetch_max_explicit(ctr + 2, r.count, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(ctr + 3, 1u, memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(ctr + 4, min(r.count, 65535u), memory_order_relaxed);\n"
    "        atomic_fetch_add_explicit(ctr + 5, r.requested_kb, memory_order_relaxed);\n"
    "    }\n"
    "    cv_write(j, r, fits, fits ? at : 0u, scratch, pool);\n"
    "}\n";
static id<MTLComputePipelineState> cv_prep_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CV_SOURCE] options:nil error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"cv_prep"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "victory_metal: mesh cv prep did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return made;
}
static u64 cv_pool_bytes(void)
{
    static u64 bytes;
    if (!bytes) {
        const char *e = getenv("VICTORY_METAL_MESH_CV_POOL");
        u64 mb = e ? strtoull(e, NULL, 10) : 0;
        bytes = (mb ? mb : 256) << 20;
    }
    return bytes;
}
#define CV_POOLS 24
static __strong id<MTLBuffer> cv_pool[CV_POOLS], cv_ctr[CV_POOLS];
static u64 cv_pool_serial[CV_POOLS];
static _Atomic u64 cv_drawn, cv_drawn_idx, cv_left, cv_jobs, cv_passes, cv_overflow, cv_high, cv_no_pool, cv_pools;
static _Atomic u64 cv_gmax, cv_gjobs, cv_gsum, cv_want_kb, cv_want_high, cv_cbs, cv_grown, cv_pool_target;
static void make_resident(id<MTLAllocation> allocation);
// A pool for the command buffer being encoded (stamped with its serial at commit); -1 only on allocation/timeout failure.
static int cv_pool_get(u64 done_serial)
{
    u64 base_bytes = cv_pool_bytes(), max_bytes = 4 * base_bytes;
    u64 target = atomic_load(&cv_pool_target);
    if (target < base_bytes) { target = base_bytes; atomic_store(&cv_pool_target, target); }
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < CV_POOLS; i++) {
            if (cv_pool[i] && cv_pool_serial[i] <= done_serial) {
                uint32_t *c = (uint32_t *)cv_ctr[i].contents;
                u64 used = (u64)c[0] * 256;
                if (used > atomic_load(&cv_high)) atomic_store(&cv_high, used);
                if (c[1]) {
                    atomic_fetch_add(&cv_overflow, c[1]);
                    cv_note_hold();
                }
                if (c[2] > atomic_load(&cv_gmax)) atomic_store(&cv_gmax, c[2]);
                if (c[5] > atomic_load(&cv_want_high)) atomic_store(&cv_want_high, c[5]);
                if (c[3]) {
                    atomic_fetch_add(&cv_gjobs, c[3]);
                    atomic_fetch_add(&cv_gsum, c[4]);
                    atomic_fetch_add(&cv_want_kb, c[5]);
                    atomic_fetch_add(&cv_cbs, 1);
                }
                // Raise the global pool target when any pool overflows or exceeds 75% (or asked > 75%),
                // so every subsequent pool upgrades immediately instead of each overflowing once.
                u64 len = cv_pool[i].length;
                u64 want_bytes = (u64)c[5] * 1024ull;
                if (c[1] || used > len - len / 4 || want_bytes > len - len / 4) {
                    u64 need = len * 2;
                    while (need < want_bytes + want_bytes / 2 && need < max_bytes) need *= 2;
                    if (need > max_bytes) need = max_bytes;
                    u64 cur_t = atomic_load(&cv_pool_target);
                    while (need > cur_t && !atomic_compare_exchange_weak(&cv_pool_target, &cur_t, need)) {}
                    target = atomic_load(&cv_pool_target);
                }
                if (len < target) {
                    id<MTLBuffer> bigger = [device newBufferWithLength:target options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
                    if (bigger) {
                        bigger.label = @"victory mesh cv pool";
                        make_resident(bigger);
                        os_unfair_lock_lock(&residency_lock);
                        [residency removeAllocation:cv_pool[i]];
                        residency_dirty = 1;
                        hold_until_commit_locked(cv_pool[i]);
                        os_unfair_lock_unlock(&residency_lock);
                        cv_pool[i] = bigger;
                        atomic_fetch_add(&cv_grown, 1);
                    }
                }
                memset(c, 0, 6 * sizeof *c);
                cv_pool_serial[i] = ~0ull;
                return i;
            }
        }
        if (pass == 0) {
            for (int i = 0; i < CV_POOLS; i++) {
                if (cv_pool[i]) continue;
                cv_pool[i] = [device newBufferWithLength:target options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
                cv_ctr[i] = [device newBufferWithLength:256 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (!cv_pool[i] || !cv_ctr[i]) { cv_pool[i] = nil; cv_ctr[i] = nil; break; }
                cv_pool[i].label = @"victory mesh cv pool";
                memset(cv_ctr[i].contents, 0, 256);
                make_resident(cv_pool[i]);
                make_resident(cv_ctr[i]);
                atomic_fetch_add(&cv_pools, 1);
                cv_pool_serial[i] = ~0ull;
                return i;
            }
            // All pools in flight: wait briefly for the oldest committed pool instead of falling back mid-frame.
            u64 min_s = ~0ull;
            for (int i = 0; i < CV_POOLS; i++)
                if (cv_pool[i] && cv_pool_serial[i] < min_s) min_s = cv_pool_serial[i];
            if (min_s < ~0ull) {
                for (int w = 0; w < 2000 && (done_serial = done_upto()) < min_s; w++) usleep(100);
                if (done_serial >= min_s) continue;
            }
            break;
        }
    }
    atomic_fetch_add(&cv_no_pool, 1);
    cv_note_hold();
    return -1;
}
// Every 10 s while twins draw: what they did.
static void cv_report(void)
{
    static u64 last;
    u64 t = now_ns();
    if (!last) { last = t; return; }
    if (t - last < 10000000000ull) return;
    last = t;
    u64 d = atomic_exchange(&cv_drawn, 0), l = atomic_exchange(&cv_left, 0), j = atomic_exchange(&cv_jobs, 0);
    u64 di = atomic_exchange(&cv_drawn_idx, 0);
    u64 p = atomic_exchange(&cv_passes, 0), o = atomic_exchange(&cv_overflow, 0), n = atomic_exchange(&cv_no_pool, 0);
    u64 hf = atomic_exchange(&cv_held_frames, 0), hd = atomic_exchange(&cv_holds, 0);
    if (!d && !l && !j && !hd) return;
    u64 gj = atomic_exchange(&cv_gjobs, 0), gs = atomic_exchange(&cv_gsum, 0), wk = atomic_exchange(&cv_want_kb, 0);
    u64 cbs = atomic_exchange(&cv_cbs, 0), gm = atomic_exchange(&cv_gmax, 0), wh = atomic_exchange(&cv_want_high, 0);
    fprintf(stderr, "victory_metal: mesh cv (10 s): %llu twin draws (%llu indexed; %llu jobs in %llu passes), %llu mesh draws left as mesh "
            "(barrier, args or records), overflowed %llu, no pool %llu; pools %llu of %llu MB, high-water %.1f MB; "
            "records with groups %llu: mean %.1f groups, most %llu; asked %.1f MB per command buffer (%llu), most %.1f MB; "
            "pools grown %llu; gate: %llu holds, %llu frames held, live %d\n",
            d, di, j, p, l, o, n, (u64)atomic_load(&cv_pools), cv_pool_bytes() >> 20, atomic_load(&cv_high) / 1048576.0,
            gj, gj ? (double)gs / gj : 0.0, gm, cbs ? wk / 1024.0 / cbs : 0.0, cbs, wh / 1024.0,
            (u64)atomic_load(&cv_grown), hd, hf, atomic_load(&cv_gate_live));
}

// Dispatches `n_jobs` clamp_job entries written at `scratch + jobs_off`.
// VICTORY_METAL_RELAX_FENCE=1. Every encoder waits for the one before on `fence`, which keeps all work in order. D3D12
// orders a draw after a dispatch only through a barrier between them, and on the M1 Max a render pass that waits for
// a compute encoder starts 180-330 us after it ends: 28.5 render passes a frame followed title compute with no title
// barrier since it began, 9.4 ms of GPU idle (vb15-gaps-a, cell gameplay). With the switch such a pass (the compute
// encoder in the same command buffer, holding no bridge work such as the pass's own indirect-draw clamp) waits only
// for what that compute encoder waited for, so the two may run together; that encoder then joins the "unjoined" set,
// which the next encoder that does not relax waits for besides `fence`, as does the present. Each encoder also
// updates its own ring fence. Returns nothing; encodes the waits.
static int rf_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_RELAX_FENCE"); on = e ? atoi(e) : 0; if (on < 0) on = 0; }
    return ab_keep() ? on : 0;
}
static void rf_wait(id enc, int kind, id<MTLFence> f)
{
    if (kind == 1)
        [(id<MTLRenderCommandEncoder>)enc waitForFence:f
                                       beforeStages:MTLRenderStageVertex | MTLRenderStageFragment | MTLRenderStageObject | MTLRenderStageMesh];
    else if (kind == 0) [(id<MTLComputeCommandEncoder>)enc waitForFence:f];
    else [(id<MTLBlitCommandEncoder>)enc waitForFence:f];
}
static int rf_begin(id enc, int kind, int may_relax)
{
    int slot = (int)(rf_seq++ % RF_N);
    if (!rf_fence[slot]) rf_fence[slot] = [device newFence];
    int waits[9], nw = 0, known, split = 0;
    if (kind == 1 && rf_last_kind == 0) {
        if (rf_bar) rf_no_bar++;
        else if (!may_relax && !rf_last_split) rf_no_dep++;
        else if (!rf_last_known || rf_enc_in_cb == 0) rf_no_known++;
        else if (rf_unjoined_n >= 8) rf_no_room++;
    }
    int rr = kind == 1 && may_relax && rf_last_kind == 1 && rf_on() >= 3;  // =3: a pass beside the pass before
    int rc = kind == 0 && may_relax && rf_last_kind == 1 && rf_on() >= 4;  // =4: title compute beside the pass before
    int relaxed = 0;
    rf_att_n[slot] = 0;
    if (rf_force_full) rr = rc = 0;
    if (!rf_force_full && ((((may_relax && kind == 1) || (kind == 0 && rf_split_pending)) && rf_last_kind == 0) || rr || rc)
        && rf_last_known && rf_unjoined_n < 8 && rf_enc_in_cb > 0) {
        // Beside the compute encoder before: wait for what it waited for (=2: also a pass's clamp, given an encoder of
        // its own next to title compute it needs nothing from).
        for (int i = 0; i < rf_last_waits_n; i++) { waits[nw++] = rf_last_waits[i]; rf_wait(enc, kind, rf_fence[rf_last_waits[i]]); }
        rf_unjoined[rf_unjoined_n++] = rf_last_slot;
        known = 1;
        split = kind == 0 && !rc;
        relaxed = 1;
        if (split) rf_split++; else if (rr) rf_relaxed_rr++; else if (rc) rf_relaxed_rc++; else rf_relaxed++;
    } else if (kind == 1 && rf_last_split && !rf_bar && !rf_force_full) {
        // The pass after its own clamp encoder: that encoder (which waited for everything but the unjoined title
        // compute beside it) is all it needs.
        rf_wait(enc, kind, fence);
        if (rf_last_slot >= 0) waits[nw++] = rf_last_slot;
        known = 1;
        rf_chain++;
    } else {
        rf_wait(enc, kind, fence);
        // =2: a command buffer's first encoder waited for the last one of the command buffer before (`fence`)
        // unless a present came between.
        known = rf_last_slot >= 0 && !rf_present_since && (rf_enc_in_cb > 0 || rf_on() >= 2);
        if (rf_last_slot >= 0) waits[nw++] = rf_last_slot;
        for (int i = 0; i < rf_unjoined_n; i++) { waits[nw++] = rf_unjoined[i]; rf_wait(enc, kind, rf_fence[rf_unjoined[i]]); }
        rf_unjoined_n = 0;
        rf_full++;
    }
    rf_split_pending = 0; rf_last_split = split; rf_present_since = 0;
    rf_last_slot = slot; rf_last_kind = kind; rf_last_known = known;
    memcpy(rf_last_waits, waits, sizeof(int) * (size_t)nw); rf_last_waits_n = nw;
    rf_enc_in_cb++;
    rf_bar = 0;
    rf_force_full = 0;
    if (kind == 0) rf_c_dep = 0;
    return relaxed && rc;
}

// VICTORY_METAL_RELAX_FENCE=3: the object an attachment's memory belongs to (a view's parent texture, a texture's
// buffer), so that two views of one texture count as the same attachment.
static uintptr_t rf_base(__unsafe_unretained id<MTLTexture> t)
{
    for (int i = 0; i < 4 && t.parentTexture; i++) t = t.parentTexture;
    __unsafe_unretained id<MTLBuffer> b = t.buffer;
    return b ? (uintptr_t)(__bridge void *)b : (uintptr_t)(__bridge void *)t;
}
// Whether attachments `att` (n of them) share one with the newest encoder or an unjoined one.
static int rf_shares(const uintptr_t *att, int n)
{
    int slots[9], ns = 0;
    if (rf_last_slot >= 0) slots[ns++] = rf_last_slot;
    for (int i = 0; i < rf_unjoined_n; i++) slots[ns++] = rf_unjoined[i];
    for (int k = 0; k < ns; k++)
        for (int j = 0; j < rf_att_n[slots[k]]; j++)
            for (int i = 0; i < n; i++)
                if (rf_att[slots[k]][j] == att[i]) return 1;
    return 0;
}

// VICTORY_METAL_CLAMP_AHEAD=1. A pass with indirect draws gets their arguments clamped by a compute dispatch right
// before it starts. After a render pass that dispatch is a compute encoder of its own between two render passes, and
// on the M1 Max a render pass that waits for a compute encoder starts 180-260 us after it ends (other encoder
// boundaries 8-37 us): 43 such encoders a frame, 10.6 ms of GPU idle (vb12-gaps-a, cell gameplay). With the switch
// the clamp before a pass also takes the indirect draws of the whole passes after it that hold render work only
// (state, draws, rectangle expansions), up to the first barrier, dispatch, copy, upload or other command; those passes
// then start with no compute encoder of their own. D3D12 orders nothing between those passes but render target
// writes, so arguments that one of them wrote for a later one would need a barrier, which ends the run.
static _Atomic u64 clamp_ahead_scans, clamp_ahead_skips;
// VICTORY_METAL_INDIRECT_BARRIER=1. After the batched clamp of indirect dispatches the compute encoder is ended and
// begun again, so that the indirect fetch waits on the fence: a compute->compute boundary each time (about 114 a frame
// in cell gameplay, ~30 us of drain each on the M1 Max in harness/mtl/gapbench). On Apple 7 a buffer memory barrier in
// the encoder orders the clamp's writes before the indirect dispatches' argument fetches (harness/mtl/argtest: 0 of
// 3,000 stale fetches with the barrier, 2,954 of 3,000 without it), so with the switch the encoder stays open with a
// barrier between. The clamp binds its own pipeline and buffers 0-2, so the encoder's binding cache is reset after it
// (a first version left it stale: the title's next indirect dispatch ran on the clamp's bindings and faulted the GPU
// in every run as the world came up).
static _Atomic u64 indirect_barriers;
static int indirect_barrier_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_INDIRECT_BARRIER"); on = e && strcmp(e, "0") != 0; }
    return on && ab_keep();
}
static int clamp_ahead_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_CLAMP_AHEAD"); on = e && strcmp(e, "0") != 0; }
    return on && (ab_period() && ab_clamp_only ? ab_state : ab_keep());
}
// VICTORY_METAL_CV_AHEAD=1 (needs VICTORY_METAL_CLAMP_AHEAD=1; VICTORY_METAL_MESH_CV).
static _Atomic u64 cv_ahead_skips;
static int cv_ahead_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_CV_AHEAD"); on = e && strcmp(e, "0") != 0; }
    return on && clamp_ahead_on();
}
// VICTORY_METAL_MESH_CV_LEAN=1: skip redundant native mesh PSO binds, stage-2 mesh arg TLAB copies,
// and full setVertexBuffer binds on consecutive twin draws in live twin frames.
static int cv_lean_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_MESH_CV_LEAN"); on = e && strcmp(e, "0") != 0; }
    return on;
}
// Reuse an encoder's existing stage bindings when the two heaps and the
// already-patched root arguments match byte for byte. The recorded data
// remains valid for the duration of submit.
static int render_args_changed(const u64 **last, const u64 *args)
{
    const u64 *previous = *last;
    if (previous && previous[2] == args[2] && previous[3] == args[3] && previous[4] == args[4]
        && (!args[2] || !memcmp((const void *)(uintptr_t)previous[1], (const void *)(uintptr_t)args[1], args[2])))
        return 0;
    *last = args;
    return 1;
}
static int reuse_render_args_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_REUSE_RENDER_ARGS"); on = e && strcmp(e, "0") != 0; }
    // VICTORY_METAL_AB=<seconds>:render_args toggles only this cache.
    return on && (!ab_period() || !ab_render_args_only || ab_state);
}
// Commands that may lie in a pass, or between passes, that the clamp before an earlier pass covers.
static int clamp_ahead_op(u64 op, const u64 *cmd)
{
    switch (op) {
    case K_RENDER_PIPELINE: case K_RASTER: case K_VIEWPORTS: case K_SCISSORS: case K_BLEND_COLOR: case K_STENCIL_REF:
    case K_ARGS: case K_DRAW: case K_DRAW_INDEXED: case K_DRAW_MESH: case K_DRAW_GEOMETRY: case K_VERTEX_BUFFERS:
    case K_EXPAND_RECTS_INDIRECT: case K_MESH_CV: case K_MESH_MERGE:
        return 1;
    case K_INDIRECT:
        return cmd[1] != 2;  // a draw, not a dispatch
    default:
        return 0;
    }
}
// VICTORY_METAL_GPU_TIMES: the draws of the pass whose commands start at `start`, up to its end (bit 0 a mesh draw or
// mesh ExecuteIndirect, bit 1 a geometry-program draw, direct or indirect, bit 2 a vertex draw, direct or indirect).
static uint32_t pass_draw_kinds(const u64 *w, u64 words, u64 start)
{
    uint32_t f = 0;
    for (u64 i = start; i < words;) {
        u64 h = w[i], l = (h >> 16) & 0xffff, k = h & 0xffff;
        if (l == 0 || k == K_END_PASS || k == K_PASS) break;
        if (k == K_DRAW_MESH) f |= 1;
        else if (k == K_DRAW_GEOMETRY) f |= 2;
        else if (k == K_DRAW || k == K_DRAW_INDEXED) f |= 4;
        else if (k == K_INDIRECT && l == 17) {
            u64 ik = w[i + 1];
            if (ik == 3) f |= 1u;
            else if (ik == 4 || ik == 5) f |= 2u;
            else if (ik < 2 || ik == 6) f |= 4u;
        }
        i += l;
    }
    return f;
}
// VICTORY_METAL_SKIP_EMPTY_PASS=1 (off by default): skip truly empty render passes
// (no clears, no DontCare->Store, no draws, no barriers/copies/writes) without
// opening an MTLRenderCommandEncoder or breaking open compute/blit encoders.
static int skip_empty_pass_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("VICTORY_METAL_SKIP_EMPTY_PASS");
        on = e && e[0] && strcmp(e, "0") && strcmp(e, "off") && strcmp(e, "false");
        if (on) fprintf(stderr, "victory_metal: VICTORY_METAL_SKIP_EMPTY_PASS=1: truly empty render passes (no clears, no draws, no barriers) are skipped\n");
    }
    return on;
}
static _Atomic u64 empty_passes_skipped = 0;
// If the K_PASS at `o` (commands starting at `start`) has no clears, no DontCare->Store,
// and only render-pass-local state commands up to K_END_PASS, returns the index of its
// K_END_PASS word; otherwise returns 0.
static u64 empty_pass_end(const u64 *o, const u64 *w, u64 words, u64 start)
{
    for (int q = 0; q < 8; q++) {
        if (!o[5 * q]) continue;
        u64 load = (o[5 * q + 2] & 0xff) % 3, store = (o[5 * q + 2] >> 8) & 0xff;
        if (load == 1 || (load == 2 && store == 0)) return 0;
    }
    if (o[40]) {
        u64 load = (o[42] & 0xff) % 3, store = (o[42] >> 8) & 0xff;
        if (load == 1 || (load == 2 && store == 0)) return 0;
    }
    if (o[44]) {
        u64 load = (o[46] & 0xff) % 3, store = (o[46] >> 8) & 0xff;
        if (load == 1 || (load == 2 && store == 0)) return 0;
    }
    for (u64 i = start; i < words;) {
        u64 h = w[i], l = (h >> 16) & 0xffff, k = h & 0xffff;
        if (l == 0) return 0;
        if (k == K_END_PASS) return i;
        if (k == K_RENDER_PIPELINE || k == K_RASTER || k == K_VIEWPORTS || k == K_SCISSORS
            || k == K_BLEND_COLOR || k == K_STENCIL_REF || k == K_VERTEX_BUFFERS
            || (k == K_ARGS && l == 6 && w[i + 1] != 4)) {
            i += l;
            continue;
        }
        return 0;
    }
    return 0;
}
// VICTORY_METAL_GPU_TIMES: ExecuteIndirect commands and the record slots encoded for them, by kind (0 draw, 1 indexed draw,
// 2 dispatch, 3 mesh, 4-5 geometry): one Metal draw or dispatch is encoded per slot (the title's most records), the
// clamp zeroes those past its count, and on this GPU an empty indirect mesh draw still costs ~4 us (harness gapbench6).
static _Atomic u64 ind_cmds[6], ind_slots[6];
// Where the clamp before the pass whose commands start at `start` stops scanning: the pass's end, then the end of each
// following whole pass whose commands (and those between it and the one before) are all clamp_ahead_op.
static u64 clamp_ahead_end(const u64 *w, u64 words, u64 start, u64 *own_end)
{
    u64 i = start;
    int inner_bar = 0;
    *own_end = start;
    while (i < words) {
        u64 h = w[i], l = (h >> 16) & 0xffff;
        if (l == 0) return i;
        if ((h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
        if ((h & 0xffff) == K_BARRIER) inner_bar = 1;
        i += l;
    }
    u64 end = i;
    *own_end = i;
    if (inner_bar) return end;
    while (i < words) {
        u64 j = i;
        // Between passes: the pass end, then state only.
        while (j < words) {
            u64 h = w[j], l = (h >> 16) & 0xffff;
            if (l == 0) return end;
            if ((h & 0xffff) == K_PASS) break;
            if ((h & 0xffff) != K_END_PASS && !clamp_ahead_op(h & 0xffff, w + j)) return end;
            j += l;
        }
        if (j >= words) return end;
        u64 b = j + ((w[j] >> 16) & 0xffff);
        while (b < words) {
            u64 h = w[b], l = (h >> 16) & 0xffff;
            if (l == 0) return end;
            if ((h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
            if (!clamp_ahead_op(h & 0xffff, w + b)) return end;
            b += l;
        }
        end = b;
        i = b;
    }
    return end;
}

static void dispatch_clamp_batch(id<MTLComputeCommandEncoder> compute, id<MTLBuffer> scratch, u64 jobs_off, u64 n_jobs)
{
    if (!scratch || !n_jobs) return;
    // Most game batches contain one indirect record per job. Pack these across SIMD lanes
    // instead of issuing a 64-thread group with two barriers for each individual record.
    id<MTLComputePipelineState> p = clamp_batch_pipeline(true);
    bool single = p != nil;
    if (single) {
        const struct clamp_job *jobs = (const struct clamp_job *)((const uint8_t *)scratch.contents + jobs_off);
        for (u64 i = 0; i < n_jobs; ++i) {
            if (jobs[i].records != 1) { single = false; break; }
        }
    }
    if (!single) p = clamp_batch_pipeline(false);
    if (!p) return;
    [compute setComputePipelineState:p];
    [compute setBuffer:scratch offset:jobs_off atIndex:0];
    [compute setBuffer:scratch offset:0 atIndex:1];
    [compute setBuffer:scratch offset:0 atIndex:2];
    id<MTLBuffer> stats_buf = ind_stats_buffer();
    if (stats_buf) [compute setBuffer:stats_buf offset:0 atIndex:3];
    if (single) [compute dispatchThreads:MTLSizeMake(n_jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    else [compute dispatchThreadgroups:MTLSizeMake(n_jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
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

// VICTORY_METAL_ENCODER_STATUS=1: command buffers ask for each encoder's
// execution status, encoders are labelled by kind and index and every
// pipeline change leaves a signpost, so a GPU fault names the encoder that
// faulted and its last pipelines (handles: VICTORY_METAL_PIPE_NAMES=1 names
// them by shaders). For finding what an address fault ran; off by default.
static int enc_status_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("VICTORY_METAL_ENCODER_STATUS");
        on = e && strcmp(e, "0") != 0;
        if (on) fprintf(stderr, "victory_metal: encoder execution status on (VICTORY_METAL_ENCODER_STATUS)\n");
    }
    return on;
}

static void report_encoders(NSError *e)
{
    NSArray *infos = e.userInfo[MTLCommandBufferEncoderInfoErrorKey];
    if (!infos.count) return;
    int states[5] = {0};
    for (id<MTLCommandBufferEncoderInfo> info in infos) {
        NSInteger st = info.errorState;
        if (st >= 0 && st < 5) states[st]++;
        if (st != MTLCommandEncoderErrorStateFaulted) continue;
        NSArray<NSString *> *sp = info.debugSignposts;
        NSUInteger from = sp.count > 4 ? sp.count - 4 : 0;
        NSMutableString *last = [NSMutableString string];
        for (NSUInteger i = from; i < sp.count; i++) [last appendFormat:@" %@;", sp[i]];
        fprintf(stderr, "victory_metal:   FAULTED encoder %s (%lu signposts, last:%s)\n", info.label.UTF8String ?: "?",
                (unsigned long)sp.count, last.UTF8String);
    }
    fprintf(stderr, "victory_metal:   encoders: %lu (unknown %d, completed %d, affected %d, pending %d, faulted %d)\n",
            (unsigned long)infos.count, states[0], states[1], states[2], states[3], states[4]);
}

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
    if (enc_status_on()) report_encoders(e);
    if (error_encoders() && e.code != 1) {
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
    if (fm_on() && e.code == MTLCommandBufferErrorPageFault) fm_start(serial);
}

// VICTORY_METAL_PASS_TRAFFIC / PASS_CEILING / PASS_DONTCARE (see pt_on): per attachment, the load and store action to
// encode when it is not the stream's (an index into loads[] and stores[] of the K_PASS case; -1: the stream's). Slots 0-7
// are the colours, 8 the depth and 9 the stencil.
struct pt_plan { int8_t load[10], store[10]; };
// What ran before the next pass: `enc` 0 nothing, 1 compute, 2 a pass, 4 a copy, 5 inside a pass; `bar` a barrier since.
static void pt_track(u64 kind, u64 len, const u64 *o, int *enc, int *bar)
{
    switch (kind) {
    case K_DISPATCH: case K_CLEAR_UAV: case K_SYNC_DEPTH: case K_AMBIENT: *enc = 1; *bar = 0; break;
    case K_INDIRECT: if (len == 17 && o[0] == 2) { *enc = 1; *bar = 0; } break;
    case K_COPY: case K_FILL: case K_UPLOAD: case K_DOWNLOAD: case K_COPY_TEXTURE: *enc = 4; *bar = 0; break;
    case K_END_PASS: *enc = 2; *bar = 0; break;
    case K_BARRIER: *bar = 1; break;
    default: break;
    }
}
// Counts the pass whose K_PASS starts at word `at` (`len` words) and fills `pl` where a switch changes what an
// attachment loads or stores. `before`: what ran before it (0 nothing, 1 compute, 2 a pass, 3 a pass and a barrier, 4 a copy).
static void pt_pass(struct pt_plan *pl, const u64 *w, u64 words, u64 at, u64 len, int before)
{
    const u64 *o = w + at + 1;
    const int trace = pt_on(), cmode = pt_ceiling(), dc = pt_dontcare();
    // What the pass's pipelines and depth-stencil states can change, from its commands up to its end. A pipeline or state
    // the Metal objects carry nothing for (made before the switch was read) can change everything.
    u64 written = 0;
    int depth_w = 0, depth_r = 0, stencil_u = 0, draws = 0;
    u64 i = at + len;
    while (i < words) {
        u64 h = w[i], l = (h >> 16) & 0xffff, k = h & 0xffff;
        if (l == 0 || k == K_END_PASS || k == K_PASS) break;
        const u64 *c = w + i + 1;
        if (k == K_RENDER_PIPELINE && l == 3) {
            NSNumber *pm = c[0] ? objc_getAssociatedObject(OBJ(c[0]), &pt_key) : nil;
            written |= pm ? [pm unsignedLongLongValue] : ~0ull;
            if (c[1]) {
                NSNumber *dm = objc_getAssociatedObject(OBJ(c[1]), &pt_key);
                u64 f = dm ? [dm unsignedLongLongValue] : 7;
                if (f & 1) depth_w = 1;
                if (f & 2) depth_r = 1;
                if (f & 4) stencil_u = 1;
            }
        } else if (k == K_DRAW || k == K_DRAW_INDEXED || k == K_DRAW_MESH || k == K_DRAW_GEOMETRY || (k == K_INDIRECT && l == 17 && c[0] != 2)) {
            draws++;
        }
        i += l;
    }
    // What follows the pass: past its end, the barriers (they cannot read an attachment) and chain tags, the next command.
    u64 j = i;
    if (j < words && (w[j] & 0xffff) == K_END_PASS && ((w[j] >> 16) & 0xffff)) j += (w[j] >> 16) & 0xffff;
    int next = 0, bar = 0;  // next: 0 the end, 1 compute, 2 a copy, 3 a pass on other attachments, 4 on the same ones (loads them), 5 (clears them), 6 other
    const u64 *nx = NULL;
    while (j < words) {
        u64 h = w[j], l = (h >> 16) & 0xffff, k = h & 0xffff;
        if (l == 0) { next = 6; break; }
        if (k == K_BARRIER) { bar = 1; j += l; continue; }
        if (k == K_CHAIN) { j += l; continue; }
        if (k == K_PASS) {
            next = 3;
            if (l == 53) nx = w + j + 1;
        } else if (k == K_DISPATCH || k == K_CLEAR_UAV || k == K_SYNC_DEPTH || k == K_AMBIENT || (k == K_INDIRECT && l == 17 && w[j + 1] == 2)) {
            next = 1;
        } else if (k == K_COPY || k == K_FILL || k == K_UPLOAD || k == K_DOWNLOAD || k == K_COPY_TEXTURE) {
            next = 2;
        } else {
            next = 6;
        }
        break;
    }
    if (nx) {
        int same = 1, nclear = 0;
        for (int q = 0; q < 8; q++) if (o[5 * q] != nx[5 * q] || o[5 * q + 1] != nx[5 * q + 1]) same = 0;
        if (o[40] != nx[40] || o[41] != nx[41] || o[44] != nx[44] || o[45] != nx[45]) same = 0;
        if (o[48] != nx[48] || o[49] != nx[49] || o[50] != nx[50] || o[51] != nx[51]) same = 0;
        for (int q = 0; q < 8; q++) if (nx[5 * q] && (nx[5 * q + 2] & 0xff) % 3 == 1) nclear = 1;
        if (nx[40] && (nx[42] & 0xff) % 3 == 1) nclear = 1;
        if (nx[44] && (nx[46] & 0xff) % 3 == 1) nclear = 1;
        if (same) next = nclear ? 5 : 4;
    }
    const uint32_t kinds = pass_draw_kinds(w, words, at + len);
    const int kc = (kinds & 2) ? 3 : (kinds & 1) ? 2 : (kinds & 4) ? 1 : 0;
    const u64 area = o[48] * o[49] * (o[51] > 1 ? o[51] : 1);
    for (int s = 0; s < 10; s++) {
        const u64 *p = s < 8 ? o + 5 * s : s == 8 ? o + 40 : o + 44;
        if (!p[0]) continue;
        const int role = s < 8 ? 0 : s - 7;  // colour, depth, stencil
        __unsafe_unretained id<MTLTexture> t = OBJ(p[0]);
        const NSUInteger pf = t.pixelFormat;
        const u64 b = area * pt_bpp(pf, role == 2) * (t.sampleCount > 1 ? t.sampleCount : 1);
        const int ld = (int)((p[2] & 0xff) % 3), st = (int)((p[2] >> 8 & 0xff) % 2);
        const int untouched = s < 8 ? !(written >> s & 1) : s == 8 ? !depth_w : !stencil_u;
        const int reads = s < 8 ? 0 : s == 8 ? depth_r : stencil_u;
        // Dead: the next pass clears this attachment whole (its own size is the render size), nothing between can read it.
        int dead = 0;
        if (nx && st == 0 && o[48] == nx[48] && o[49] == nx[49] && o[51] == nx[51]) {
            for (int q = (s < 8 ? 0 : s); q < (s < 8 ? 8 : s + 1) && !dead; q++) {
                const u64 *n = q < 8 ? nx + 5 * q : q == 8 ? nx + 40 : nx + 44;
                if (n[0] == p[0] && n[1] == p[1] && (n[2] & 0xff) % 3 == 1) dead = 1;
            }
            if (dead) {
                const NSUInteger level = (NSUInteger)(p[1] & 0xffff);
                u64 aw = (u64)t.width >> level, ah = (u64)t.height >> level;
                if (aw < 1) aw = 1;
                if (ah < 1) ah = 1;
                if (aw != o[48] || ah != o[49]) dead = 0;
            }
        }
        int nl = ld, ns = st;
        if (cmode & 1) ns = 1;
        if ((cmode & 2) && nl == 0) nl = 2;
        if ((dc & 1) && dead) ns = 1;
        if ((dc & 2) && untouched && ld == 0) { ns = 1; if (!reads) nl = 2; }
        if (nl != ld) pl->load[s] = (int8_t)nl;
        if (ns != st) pl->store[s] = (int8_t)ns;
        if (!trace) continue;
        const int f = pt_slot(pf, role == 2);
        pt.fmt[f].n++;
        if (ld == 0) pt.fmt[f].load_b += b;
        if (st == 0) pt.fmt[f].store_b += b;
        pt.role_n[role]++;
        if (ld == 0) pt.role_load[role] += b;
        if (st == 0) pt.role_store[role] += b;
        pt.lact_n[ld]++; pt.lact_b[ld] += b;
        pt.sact_n[st]++; pt.sact_b[st] += b;
        if (dead) { pt.dead_n++; pt.dead_b += b; }
        if (untouched && ld == 0) {
            pt.unt_n[role]++;
            if (st == 0) pt.unt_store_b[role] += b;
            if (!reads) pt.unt_load_b[role] += b;
        }
        if (!draws && st == 0) pt.nodraw_store_b += b;
        if (nl == 0) pt.enc_load_b += b;
        if (ns == 0) pt.enc_store_b += b;
        if (nl != ld || ns != st) pt.enc_changed++;
    }
    if (trace) {
        pt.passes++;
        pt.kind_n[kc]++;
        pt.begin[before]++;
        pt.end[next]++;
        if (bar) pt.end_bar[next]++;
        if (!draws) { pt.nodraw_n++; pt.nodraw_next[next]++; }
        if (next == 4 || next == 5) pt.same_n[bar][next == 5]++;
    }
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
// flags (a render pass): what draws it holds, from pass_draw_kinds (bit 0 mesh, bit 1 geometry, bit 2 vertex).
// mp/mpn (a render pass): its mesh draws' pipelines and how many draws each (direct or ExecuteIndirect), up to 6.
struct gt_rec { uint32_t kind, calls, w, h, gx, gy, gz, tx, ty, tz; u64 pipe; uint32_t bar, flags; u64 mp[6]; uint16_t mpn[6], nmp, chain;  // chain: 1 + chain index * 4 + list type (K_CHAIN), 0 untagged
                // pipes, last_pipe: the compute pipelines an encoder ran.
                uint32_t pipes; u64 last_pipe;
                // What was encoded untimed since the encoder ahead: buffer copies, fills, texture copies (uploads, downloads), and the buffers' bytes.
                uint32_t pre_copies, pre_fills, pre_tex; u64 pre_bytes; };
static int gt_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        on = 0;
        const char *gv = getenv("VICTORY_METAL_GPU_TIMES");
        if (gv && [device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            for (id<MTLCounterSet> cs in device.counterSets)
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                    gt_set = cs;
                    int v = atoi(gv);
                    on = v >= 2 && v <= 4 ? v : 1;
                }
        }
        fprintf(stderr, "victory_metal: GPU timestamps per encoder %s\n", on ? "on" : "off (VICTORY_METAL_GPU_TIMES unset or not supported)");
    }
    return on;
}
static os_unfair_lock gt_lock = OS_UNFAIR_LOCK_INIT;
static struct {
    int clock_set; u64 cpu0, gpu0; double ns_per_tick;
    double ms[3]; u64 enc[3], calls[3], submits, last_ns;
    double top_ms[5]; struct gt_rec top[5];
    // Render passes summed per size (the top five hide how many small ones add up).
    struct { uint32_t w, h; u64 passes, draws; double ms; } sz[32];
    // Compute encoders summed by their first pipeline. With VICTORY_METAL_GPU_TIMES=2 every dispatch
    // gets an encoder of its own (same order: the fence between encoders), so this is GPU time per
    // pipeline, each dispatch's encoder overhead included. With =3 a compute encoder ends where the
    // direct-dispatch pipeline changes: a run of one pipeline's dispatches keeps its concurrency
    // (VICTORY_METAL_SERIAL_COMPUTE=0) and each encoder's time is one pipeline's. With =4 it also
    // splits when a K_INDIRECT compute dispatch changes pipeline, isolating shaders inside indirect chains.
    struct { u64 pipe, enc, calls; double ms; } bp[1024];
    // GPU idle between one encoder's end and the next one's start in the same command buffer, by the pair's kinds
    // (compute, render, blit): every encoder waits for the one before on the fence, so this is what the encoder
    // boundaries cost; n counts the boundaries, over the ones whose next encoder started before the last ended.
    double gap_ms[3][3]; u64 gap_n[3][3], gap_over[3][3];
    // Of the compute -> render boundaries, those whose compute encoder held no title dispatch (only the bridge's own:
    // the pass's indirect-draw clamp, rectangle expansion, depth sync).
    double gap_bridge_ms; u64 gap_bridge_n;
    // ... and of the others, those with no title barrier since the compute encoder began (D3D12 orders nothing
    // between them: the render pass need not wait for that compute encoder).
    double gap_nobar_ms; u64 gap_nobar_n;
    // Render passes by the draws they hold (0 none, 1 vertex only, 2 mesh, 3 geometry): their time, and the gap before
    // them after a compute encoder [0] or a pass [1]. On Apple 7 a pass's start-of-vertex sample may come after its
    // object/mesh stages ran, which would put mesh work in the c>r "gap" (harness mtl/gapbench/gapbench5).
    double cls_ms[4], cls_gap_ms[2][4]; u64 cls_n[4], cls_draws[4], cls_gap_n[2][4];
    // Mesh-stage time by mesh pipeline: a mesh pass's gap before its start-of-vertex sample (its mesh work, gapbench5),
    // split over its mesh draws' pipelines by draw count. Pipelines' IR keys: "mesh pipeline <handle> ir <key>" lines.
    struct { u64 pipe, draws, passes; double ms; } mpt[1024];
    // GPU time by title queue (K_CHAIN tag) and encoder kind.
    double qt_ms[17][3]; u64 qt_n[17][3];
    // Compute encoders summed by their first pipeline: encoders, dispatches, those with more than one pipeline, ms.
    struct { u64 pipe, enc, calls, mixed; double ms; uint32_t gx, gy, gz, tx, ty, tz; } pp[2048];
} gt;
// With VICTORY_METAL_GPU_TIMES: per compute pipeline, back-to-back dispatch pairs (the same pipeline twice with only
// barriers or nothing between) with and without a title barrier between them. A pipeline whose pairs have none may
// run concurrently under D3D12's rules (VICTORY_METAL_CONCURRENT_PIPES); printed with the 5 s report.
static struct { u64 pipe, with_bar, without; } gt_pairs[256];
// Encoder starts in a submission after its first: with a title barrier since the encoder before, or without
// (every encoder waits for the one before on the fence either way).
static _Atomic u64 gt_enc_after_bar, gt_enc_no_bar;
static void gt_pair(u64 pipe, int barrier)
{
    os_unfair_lock_lock(&gt_lock);
    u64 h = (pipe >> 4) * 0x9E3779B97F4A7C15ull;
    for (int j = 0; j < 256; j++) {
        int slot = (int)((h >> 56) + (u64)j) & 255;
        if (gt_pairs[slot].pipe && gt_pairs[slot].pipe != pipe) continue;
        gt_pairs[slot].pipe = pipe;
        if (barrier) gt_pairs[slot].with_bar++; else gt_pairs[slot].without++;
        break;
    }
    os_unfair_lock_unlock(&gt_lock);
}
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
        int pk = -1; uint64_t pend = 0;
        for (int i = 0; i < n; i++) {
            uint64_t a = t[2 * i], b = t[2 * i + 1];
            if (a == ~0ull || b == ~0ull || b < a) { pk = -1; continue; }
            double ms = (double)(b - a) * gt.ns_per_tick / 1e6;
            // GPU_TIMES=2 chains every encoder on the one before, but an encoder's start sample can come before its
            // fence wait ends (the wait then counts as its own time): per pipeline and among the longest, count only
            // what lies after the encoder before ended (pend, same command buffer).
            if (gt_enabled() >= 2 && pk >= 0 && pend > a && b >= pend) ms = (double)(b - pend) * gt.ns_per_tick / 1e6;
            int k = rec[i].kind;
            if (pk >= 0 && pk < 3 && k < 3) {
                gt.gap_n[pk][k]++;
                double g = a >= pend ? (double)(a - pend) * gt.ns_per_tick / 1e6 : 0;
                gt.gap_ms[pk][k] += g;
                if (a < pend) gt.gap_over[pk][k]++;
                if (k == 1 && pk < 2) {
                    int c = (rec[i].flags & 2) ? 3 : (rec[i].flags & 1) ? 2 : (rec[i].flags & 4) ? 1 : 0;
                    gt.cls_gap_n[pk][c]++; gt.cls_gap_ms[pk][c] += g;
                    u64 nd = 0;
                    for (int j = 0; j < rec[i].nmp; j++) nd += rec[i].mpn[j];
                    for (int j = 0; j < rec[i].nmp && nd; j++) {
                        u64 hp = (rec[i].mp[j] >> 4) * 0x9E3779B97F4A7C15ull;
                        for (int q = 0; q < 1024; q++) {
                            int slot = (int)((hp >> 54) + (u64)q) & 1023;
                            if (gt.mpt[slot].pipe && gt.mpt[slot].pipe != rec[i].mp[j]) continue;
                            gt.mpt[slot].pipe = rec[i].mp[j]; gt.mpt[slot].draws += rec[i].mpn[j]; gt.mpt[slot].passes++;
                            gt.mpt[slot].ms += g * (double)rec[i].mpn[j] / (double)nd;
                            break;
                        }
                    }
                }
                if (pk == 0 && k == 1 && rec[i - 1].calls == 0) { gt.gap_bridge_n++; gt.gap_bridge_ms += g; }
                else if (pk == 0 && k == 1 && !rec[i].bar) { gt.gap_nobar_n++; gt.gap_nobar_ms += g; }
            }
            pk = (int)k; pend = b;
            gt.ms[k] += ms; gt.enc[k]++; gt.calls[k] += rec[i].calls;
            if (rec[i].chain < 17 && k < 3) { gt.qt_ms[rec[i].chain][k] += ms; gt.qt_n[rec[i].chain][k]++; }
            if (k == 0 && rec[i].pipe) {
                u64 h = (rec[i].pipe >> 4) * 0x9E3779B97F4A7C15ull;
                for (int j = 0; j < 1024; j++) {
                    int slot = (int)((h >> 54) + (u64)j) & 1023;
                    if (gt.bp[slot].pipe && gt.bp[slot].pipe != rec[i].pipe) continue;
                    gt.bp[slot].pipe = rec[i].pipe; gt.bp[slot].enc++; gt.bp[slot].calls += rec[i].calls; gt.bp[slot].ms += ms;
                    break;
                }
            }
            if (k == 1) {
                int c = (rec[i].flags & 2) ? 3 : (rec[i].flags & 1) ? 2 : (rec[i].flags & 4) ? 1 : 0;
                gt.cls_n[c]++; gt.cls_ms[c] += ms; gt.cls_draws[c] += rec[i].calls;
                int b = -1;
                for (int j = 0; j < 32; j++) if (gt.sz[j].passes && gt.sz[j].w == rec[i].w && gt.sz[j].h == rec[i].h) { b = j; break; }
                if (b < 0) for (int j = 0; j < 32; j++) if (!gt.sz[j].passes) { b = j; gt.sz[j].w = rec[i].w; gt.sz[j].h = rec[i].h; break; }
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
            fprintf(stderr, "victory_metal: gpu times (5 s, %llu submits): compute %.0f ms in %llu encoders (%llu dispatches), render %.0f ms in %llu passes (%llu draws), blit %.0f ms in %llu encoders\n",
                    gt.submits, gt.ms[0], gt.enc[0], gt.calls[0], gt.ms[1], gt.enc[1], gt.calls[1], gt.ms[2], gt.enc[2]);
            for (int j = 0; j < 5; j++) {
                const struct gt_rec *r = &gt.top[j];
                if (gt.top_ms[j] <= 0) continue;
                if (r->kind == 0) fprintf(stderr, "victory_metal:   %6.2f ms compute, %u dispatches, first %ux%ux%u groups of %ux%ux%u, first pipeline %#llx\n", gt.top_ms[j], r->calls, r->gx, r->gy, r->gz, r->tx, r->ty, r->tz, r->pipe);
                else if (r->kind == 2) fprintf(stderr, "victory_metal:   %6.2f ms blit\n", gt.top_ms[j]);
                else fprintf(stderr, "victory_metal:   %6.2f ms render %ux%u, %u draws\n", gt.top_ms[j], r->w, r->h, r->calls);
            }
        }
        if (gt.last_ns) {
            char line[1600]; int n = snprintf(line, sizeof line, "victory_metal: render passes by size (5 s):");
            for (int r = 0; r < 32; r++) {
                int best = -1;
                for (int j = 0; j < 32; j++)
                    if (gt.sz[j].passes && gt.sz[j].ms >= 0 && (best < 0 || gt.sz[j].ms > gt.sz[best].ms)) best = j;
                if (best < 0 || n < 0 || n >= (int)sizeof line - 80) break;
                n += snprintf(line + n, sizeof line - n, " %ux%u %llu passes %llu draws %.0f ms;", gt.sz[best].w, gt.sz[best].h, gt.sz[best].passes, gt.sz[best].draws, gt.sz[best].ms);
                gt.sz[best].ms = -1;
            }
            fprintf(stderr, "%s\n", line);
        }
        if (gt.last_ns) {
            u64 sk = atomic_exchange(&empty_passes_skipped, 0);
            if (sk) fprintf(stderr, "victory_metal: empty render passes skipped (5 s): %llu\n", sk);
        }
        if (gt.last_ns) {
            // Up to 64 pipelines with the most compute time (12 per line for vm-gputimes.py).
            for (int chunk = 0; chunk < 64; chunk += 12) {
                char line[1400]; int n = snprintf(line, sizeof line, "victory_metal: compute by pipeline (5 s):");
                int any = 0;
                for (int r = 0; r < 12 && chunk + r < 64; r++) {
                    int best = -1;
                    for (int j = 0; j < 1024; j++)
                        if (gt.bp[j].pipe && gt.bp[j].ms >= 0 && (best < 0 || gt.bp[j].ms > gt.bp[best].ms)) best = j;
                    if (best < 0 || gt.bp[best].ms < 0.5 || n > (int)sizeof line - 80) break;
                    n += snprintf(line + n, sizeof line - n, " %#llx %.0f ms %llu enc %llu disp;", gt.bp[best].pipe, gt.bp[best].ms,
                                  gt.bp[best].enc, gt.bp[best].calls);
                    gt.bp[best].ms = -1;
                    any = 1;
                }
                if (!any) break;
                fprintf(stderr, "%s\n", line);
            }
        }
        if (gt.last_ns) {
            // The 10 pipelines with the most back-to-back pairs.
            char line[1400]; int n = snprintf(line, sizeof line, "victory_metal: back-to-back dispatch pairs (5 s, with barrier/without):");
            for (int r = 0; r < 10; r++) {
                int best = -1;
                for (int j = 0; j < 256; j++)
                    if (gt_pairs[j].pipe && (best < 0 || gt_pairs[j].with_bar + gt_pairs[j].without > gt_pairs[best].with_bar + gt_pairs[best].without)) best = j;
                if (best < 0 || !(gt_pairs[best].with_bar + gt_pairs[best].without) || n > (int)sizeof line - 60) break;
                n += snprintf(line + n, sizeof line - n, " %#llx %llu/%llu;", gt_pairs[best].pipe, gt_pairs[best].with_bar, gt_pairs[best].without);
                gt_pairs[best].with_bar = gt_pairs[best].without = 0;
            }
            fprintf(stderr, "%s\n", line);
        }
        if (gt.last_ns) {
            u64 sk = atomic_exchange(&empty_passes_skipped, 0);
            if (sk) fprintf(stderr, "victory_metal: empty render passes skipped (5 s): %llu\n", sk);
        }
        memset(gt_pairs, 0, sizeof gt_pairs);
        if (gt.last_ns) {
            static const char kc[3] = {'c', 'r', 'b'};
            char line[700]; int n = snprintf(line, sizeof line, "victory_metal: encoder gaps (5 s):");
            for (int x = 0; x < 3; x++)
                for (int y = 0; y < 3; y++)
                    if (gt.gap_n[x][y] && n < (int)sizeof line - 60)
                        n += snprintf(line + n, sizeof line - n, " %c>%c %llu x %.1f us = %.0f ms (%llu overlapped);", kc[x], kc[y],
                                      gt.gap_n[x][y], gt.gap_ms[x][y] * 1000.0 / (double)gt.gap_n[x][y], gt.gap_ms[x][y], gt.gap_over[x][y]);
            if (gt.gap_bridge_n && n < (int)sizeof line - 80)
                n += snprintf(line + n, sizeof line - n, " c>r after bridge-only compute %llu x %.1f us = %.0f ms;", gt.gap_bridge_n,
                              gt.gap_bridge_ms * 1000.0 / (double)gt.gap_bridge_n, gt.gap_bridge_ms);
            if (rf_on() && n < (int)sizeof line - 80)
                n += snprintf(line + n, sizeof line - n, " relax fence: %llu passes relaxed, %llu clamps split, %llu passes after them, %llu encoders waited for all; passes after compute that waited: barrier %llu, bridge work %llu, waits unknown %llu, no room %llu;",
                              rf_relaxed, rf_split, rf_chain, rf_full, rf_no_bar, rf_no_dep, rf_no_known, rf_no_room);
            if (rf_on() >= 3 && n < (int)sizeof line - 80)
                n += snprintf(line + n, sizeof line - n, " relax fence r>r: %llu passes beside the pass before, %llu after a barrier, %llu sharing an attachment with an unjoined or the last pass;",
                              rf_relaxed_rr, rf_rr_bar, rf_rr_shared);
            rf_relaxed = rf_split = rf_chain = rf_full = rf_no_bar = rf_no_dep = rf_no_known = rf_no_room = 0;
            if (rf_on() && n < (int)sizeof line - 80)
                n += snprintf(line + n, sizeof line - n, " relax fence: %llu passes with a barrier inside waited for all; r>c %llu compute beside the pass before, %llu ended early;",
                              rf_pass_bar, rf_relaxed_rc, rf_rc_ended);
            rf_relaxed_rr = rf_rr_bar = rf_rr_shared = 0;
            rf_pass_bar = rf_relaxed_rc = rf_rc_ended = 0;
            if (clamp_ahead_on() && n < (int)sizeof line - 80)
                n += snprintf(line + n, sizeof line - n, " clamp ahead: %llu clamps took later passes, %llu passes needed none, %llu ran their twins ahead;",
                              atomic_exchange(&clamp_ahead_scans, 0), atomic_exchange(&clamp_ahead_skips, 0), atomic_exchange(&cv_ahead_skips, 0));
            if (indirect_barrier_on() && n < (int)sizeof line - 80)
                n += snprintf(line + n, sizeof line - n, " indirect barrier: %llu dispatch clamps kept their encoder;",
                              atomic_exchange(&indirect_barriers, 0));
            if (gt.gap_nobar_n && n < (int)sizeof line - 80)
                n += snprintf(line + n, sizeof line - n, " c>r with no title barrier %llu x %.1f us = %.0f ms;", gt.gap_nobar_n,
                              gt.gap_nobar_ms * 1000.0 / (double)gt.gap_nobar_n, gt.gap_nobar_ms);
            fprintf(stderr, "%s\n", line);
        }
        if (gt.last_ns) {
            u64 sk = atomic_exchange(&empty_passes_skipped, 0);
            if (sk) fprintf(stderr, "victory_metal: empty render passes skipped (5 s): %llu\n", sk);
        }
        if (gt.last_ns) {
            static const char *cn[4] = {"no draws", "vertex", "mesh", "geometry"};
            char line[700]; int n = snprintf(line, sizeof line, "victory_metal: passes by draw kind (5 s):");
            for (int c = 0; c < 4; c++) if (gt.cls_n[c] && n < (int)sizeof line - 160)
                n += snprintf(line + n, sizeof line - n, " %s %llu passes %llu draws %.0f ms, c>r %llu x %.1f us, r>r %llu x %.1f us;", cn[c],
                              gt.cls_n[c], gt.cls_draws[c], gt.cls_ms[c],
                              gt.cls_gap_n[0][c], gt.cls_gap_n[0][c] ? gt.cls_gap_ms[0][c] * 1000.0 / (double)gt.cls_gap_n[0][c] : 0.0,
                              gt.cls_gap_n[1][c], gt.cls_gap_n[1][c] ? gt.cls_gap_ms[1][c] * 1000.0 / (double)gt.cls_gap_n[1][c] : 0.0);
            fprintf(stderr, "%s\n", line);
        }
        if (gt.last_ns) {
            u64 sk = atomic_exchange(&empty_passes_skipped, 0);
            if (sk) fprintf(stderr, "victory_metal: empty render passes skipped (5 s): %llu\n", sk);
        }
        if (gt.last_ns) {
            char line[1400]; int n = snprintf(line, sizeof line, "victory_metal: mesh-stage time by mesh pipeline (5 s, the gap before each mesh pass split by draws):");
            for (int r = 0; r < 12; r++) {
                int best = -1;
                for (int j = 0; j < 1024; j++)
                    if (gt.mpt[j].pipe && gt.mpt[j].ms >= 0 && (best < 0 || gt.mpt[j].ms > gt.mpt[best].ms)) best = j;
                if (best < 0 || n > (int)sizeof line - 80) break;
                n += snprintf(line + n, sizeof line - n, " %#llx %.0f ms %llu draws %llu passes;", gt.mpt[best].pipe, gt.mpt[best].ms,
                              gt.mpt[best].draws, gt.mpt[best].passes);
                gt.mpt[best].ms = -1;
            }
            fprintf(stderr, "%s\n", line);
        }
        if (gt.last_ns) {
            u64 sk = atomic_exchange(&empty_passes_skipped, 0);
            if (sk) fprintf(stderr, "victory_metal: empty render passes skipped (5 s): %llu\n", sk);
        }
        memset(gt.mpt, 0, sizeof gt.mpt);
        if (gt.last_ns) {
            char line[900]; int n = snprintf(line, sizeof line, "victory_metal: GPU time by title queue (5 s, encoder time):");
            static const char *lt[4] = {"direct", "bundle", "compute", "copy"};
            for (int t = 0; t < 17; t++) {
                if (!(gt.qt_n[t][0] + gt.qt_n[t][1] + gt.qt_n[t][2]) || n > (int)sizeof line - 120) continue;
                if (t) n += snprintf(line + n, sizeof line - n, " chain %d (%s):", (t - 1) / 4, lt[(t - 1) & 3]);
                else n += snprintf(line + n, sizeof line - n, " untagged:");
                n += snprintf(line + n, sizeof line - n, " compute %.0f ms / %llu, render %.0f ms / %llu, blit %.0f ms / %llu;",
                              gt.qt_ms[t][0], gt.qt_n[t][0], gt.qt_ms[t][1], gt.qt_n[t][1], gt.qt_ms[t][2], gt.qt_n[t][2]);
            }
            fprintf(stderr, "%s\n", line);
        }
        if (gt.last_ns) {
            u64 sk = atomic_exchange(&empty_passes_skipped, 0);
            if (sk) fprintf(stderr, "victory_metal: empty render passes skipped (5 s): %llu\n", sk);
        }
        memset(gt.qt_ms, 0, sizeof gt.qt_ms); memset(gt.qt_n, 0, sizeof gt.qt_n);
        if (gt.last_ns) {
            char line[400]; int n = snprintf(line, sizeof line, "victory_metal: ExecuteIndirect (5 s, commands / record slots encoded):");
            static const char *ik[6] = {"draw", "indexed", "dispatch", "mesh", "geometry", "geometry indexed"};
            for (int j = 0; j < 6; j++) {
                u64 c = atomic_exchange(&ind_cmds[j], 0), sl = atomic_exchange(&ind_slots[j], 0);
                if (c && n < (int)sizeof line - 60) n += snprintf(line + n, sizeof line - n, " %s %llu / %llu;", ik[j], c, sl);
            }
            fprintf(stderr, "%s\n", line);
        }
        if (gt.last_ns) {
            u64 sk = atomic_exchange(&empty_passes_skipped, 0);
            if (sk) fprintf(stderr, "victory_metal: empty render passes skipped (5 s): %llu\n", sk);
        }
        id<MTLBuffer> stats_buf = ind_stats_buffer();
        if (stats_buf) {
            static uint32_t prev[12];
            const _Atomic uint32_t *st = (const _Atomic uint32_t *)stats_buf.contents;
            if (gt.last_ns) {
                static const char *ik[6] = {"draw", "indexed", "dispatch", "mesh", "geometry", "geometry indexed"};
                char zline[600]; int zn = snprintf(zline, sizeof zline, "victory_metal: ExecuteIndirect zero-group records (5 s, zero / total):");
                int any = 0;
                for (int j = 0; j < 6; j++) {
                    uint32_t tot_now = atomic_load_explicit(&st[2 * j], memory_order_relaxed);
                    uint32_t zero_now = atomic_load_explicit(&st[2 * j + 1], memory_order_relaxed);
                    uint32_t tot = tot_now - prev[2 * j];
                    uint32_t zero = zero_now - prev[2 * j + 1];
                    prev[2 * j] = tot_now;
                    prev[2 * j + 1] = zero_now;
                    if (tot && zn < (int)sizeof zline - 80) {
                        any = 1;
                        zn += snprintf(zline + zn, sizeof zline - zn, " %s %u / %u (%.1f%%);",
                                       ik[j], zero, tot, 100.0 * (double)zero / (double)tot);
                    }
                }
                if (any) fprintf(stderr, "%s\n", zline);
            } else {
                for (int j = 0; j < 12; j++) prev[j] = atomic_load_explicit(&st[j], memory_order_relaxed);
            }
        }
        memset(gt.cls_ms, 0, sizeof gt.cls_ms); memset(gt.cls_gap_ms, 0, sizeof gt.cls_gap_ms); memset(gt.cls_n, 0, sizeof gt.cls_n);
        memset(gt.cls_draws, 0, sizeof gt.cls_draws); memset(gt.cls_gap_n, 0, sizeof gt.cls_gap_n);
        memset(gt.gap_ms, 0, sizeof gt.gap_ms); memset(gt.gap_n, 0, sizeof gt.gap_n); memset(gt.gap_over, 0, sizeof gt.gap_over);
        gt.gap_bridge_ms = 0; gt.gap_bridge_n = 0; gt.gap_nobar_ms = 0; gt.gap_nobar_n = 0;
        if (gt.last_ns)
            fprintf(stderr, "victory_metal: encoder starts (5 s): %llu after a title barrier, %llu without one\n",
                    atomic_exchange(&gt_enc_after_bar, 0), atomic_exchange(&gt_enc_no_bar, 0));
        memset(gt.bp, 0, sizeof gt.bp);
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
        reap_retired();
        reap_heaps();
        NSMutableArray<id<MTLBuffer>> *visibility_buffers = nil;
        int visibility_buffer_index = -1;
        struct visibility_shadow *visibility = NULL;
        if (shadow_visibility_enabled) {
            struct visibility_plan plan = {0};
            shadow_visibility_plan(&plan, w, a->words);
            if (plan.selected) {
                visibility = calloc(1, sizeof *visibility);
                if (visibility) {
                    visibility->active = -1;
                    visibility->requested = plan.selected;
                    memcpy(visibility->pairs, plan.pairs, plan.selected * sizeof *plan.pairs);
                }
            }
            unsigned rejected = plan.candidates - (visibility ? plan.selected : 0);
            if (rejected || plan.stray_end) {
                shadow_visibility_report((struct visibility_stats){
                    .candidates = rejected, .rejected = rejected, .overlap = plan.overlap, .unpaired = plan.unpaired,
                    .stray_end = plan.stray_end, .boundary = plan.boundary, .capacity = plan.capacity,
                    .invalid = plan.invalid, .allocation = visibility ? 0 : plan.selected,
                });
            }
        }
        rf_enc_in_cb = 0;  // VICTORY_METAL_RELAX_FENCE: =1 relaxes nothing across command buffers (rf_begin's `known`)
        if (rf_on() < 2) rf_last_kind = -1;
        int rf_op_title = 0;
        id<MTLCommandBuffer> commands = nil;
        const int enc_status = enc_status_on();
        int enc_idx = 0;
        // VICTORY_METAL_ERROR_ENCODERS: the encoders' states kept for an error, and what is noted for a labelled one.
        NSMutableDictionary<NSString *, NSMutableString *> *enc_notes = nil;
        NSMutableString *enc_note = nil;
        int enc_is_decode = 0;
        if (enc_status || error_encoders()) {
            MTLCommandBufferDescriptor *cbd = [MTLCommandBufferDescriptor new];
            cbd.retainedReferences = NO;
            cbd.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
            commands = [queue commandBufferWithDescriptor:cbd];
            if (error_encoders()) enc_notes = [NSMutableDictionary new];
        } else {
            commands = [queue commandBufferWithUnretainedReferences];
        }
#define ENC_LABEL(e, letter) if (enc_notes) { (e).label = [NSString stringWithFormat:@"%c%llu k%llu", letter, at, kind]; }
#define ENC_NOTED(e, letter) if (enc_notes) { ENC_LABEL(e, letter) enc_note = [NSMutableString new]; enc_notes[(e).label] = enc_note; }
        id<MTLCounterSampleBuffer> gt_sb = nil;
        static __thread struct gt_rec gt_rec[GT_MAX];  // ~120 KB: off the stack (copied out at commit)
        unsigned cur_chain_tag = 0;  // K_CHAIN: the title queue of the commands being encoded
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
        u64 pair_last = 0; int pair_bar = 0;  // VICTORY_METAL_GPU_TIMES: the last dispatch's pipeline, a barrier since
        int enc_seen = 0, enc_bar = 0;         // VICTORY_METAL_GPU_TIMES: an encoder so far, a barrier since it began
        int start_bar = 1;                     // the newest encoder's start: a title barrier since the one before began
#define GT_ENC_START() do { if (gt_sb) { if (enc_seen) atomic_fetch_add(enc_bar ? &gt_enc_after_bar : &gt_enc_no_bar, 1); start_bar = !enc_seen || enc_bar; enc_seen = 1; enc_bar = 0; } } while (0)
        int cur_ctlab = 0, cur_rtlab[4] = {0, 0, 0, 0};
        u64 cur_rpipe = 0, cur_rpipe_bound = 0, cur_rdstate = ~0ull, cur_rh[4][2] = {{0}};
        int cur_rvbuf_scratch = 0;
        const u64 *pending_mesh_args = NULL;
        const int cv_lean = cv_lean_on();
        u64 cv_bound = 0; int cv_used_in_pass = 0;  // VICTORY_METAL_MESH_CV: the twin pipeline set (0: none); its pool is in use
        int mmg_used_in_pass = 0;                   // VICTORY_METAL_MESH_MERGE: scratch made resident for the twins' table reads
        u64 rargs_toff[4] = {0, 0, 0, 0};           // where the bound K_ARGS of each render stage went in the tlab (~0: set as bytes)
        const u64 *rargs_src[4] = {0, 0, 0, 0};     // and its operands
        u64 cv_next = 0;                         // the K_MESH_CV just seen: the twin's vertex + pixel pipeline
        int cv_next_indexed = 0;                 // whether cv_next draws indexed triangles
        u64 cur_raster[7] = {0}, cur_blend[2] = {0}, cur_sref[2] = {0};
        int cur_has_raster = 0, cur_has_blend = 0, cur_has_sref = 0;
        int compute_dirty = 0, render_dirty = 0, rect_expanded_next = 0;
        int direct_indirect_run = 0;
        // Single, uncounted compute dispatches can read the original arguments
        // without a clamp. Mode 2 uses a fence when this encoder may have written
        // the arguments.
        static int direct_indirect_mode = -1;
        if (direct_indirect_mode < 0) {
            const char *e = getenv("VICTORY_METAL_DIRECT_INDIRECT_COMPUTE");
            int mode = e ? atoi(e) : 0;
            direct_indirect_mode = mode > 0 ? mode : 0;
            if (direct_indirect_mode)
                fprintf(stderr, "victory_metal: single uncounted indirect dispatches run from the title's arguments (VICTORY_METAL_DIRECT_INDIRECT_COMPUTE=%d)\n",
                        direct_indirect_mode);
        }
        const int dic_on = direct_indirect_mode && !(ab_period() && ab_dic_only && !ab_state);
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
        const int reuse_render_args = reuse_render_args_on();
        const u64 *cur_rargs[4] = {0};
        u64 reused_args = 0;
#define RESET_RENDER_CACHE() do { cur_rpipe = 0; cur_rpipe_bound = 0; cur_rdstate = ~0ull; memset(cur_rh, 0, sizeof(cur_rh)); memset(cur_rtlab, 0, sizeof(cur_rtlab)); memset(cur_rargs, 0, sizeof(cur_rargs)); cur_rvbuf_scratch = 0; pending_mesh_args = NULL; cur_has_raster = 0; cur_has_blend = 0; cur_has_sref = 0; cv_bound = 0; cv_used_in_pass = 0; mmg_used_in_pass = 0; } while (0)
// VICTORY_METAL_MESH_CV: the title's pipeline (and any deferred mesh args under MESH_CV_LEAN) back after a twin's draws.
#define CV_RESTORE { \
    if (render && cur_rpipe && (cv_bound || (cv_lean && cur_rpipe_bound != cur_rpipe))) { \
        if (nbg_on()) [render setRenderPipelineState:nbg_pick(cur_rpipe)]; else [render setRenderPipelineState:OBJ(cur_rpipe)]; \
        cur_rpipe_bound = cur_rpipe; cv_bound = 0; \
        if (enc_status) [render insertDebugSignpost:[NSString stringWithFormat:@"pipe %#llx", cur_rpipe]]; \
    } \
    if (pending_mesh_args && render) { \
        const u64 *mo = pending_mesh_args; pending_mesh_args = NULL; \
        if (!reuse_render_args || render_args_changed(&cur_rargs[2], mo)) { \
            const void *mbytes = (const void *)(uintptr_t)mo[1]; \
            int muse_tlab = (tlab_ptr && mo[2] && tlab_used + mo[2] <= tlab_cap); \
            u64 mtoff = 0; \
            if (muse_tlab) { mtoff = tlab_used; memcpy(tlab_ptr + mtoff, mbytes, mo[2]); tlab_used += (mo[2] + 15) & ~15ull; } \
            if (mo[3] && cur_rh[2][0] != mo[3]) { [render setMeshBuffer:OBJ(mo[3]) offset:0 atIndex:0]; cur_rh[2][0] = mo[3]; } \
            if (mo[4] && cur_rh[2][1] != mo[4]) { [render setMeshBuffer:OBJ(mo[4]) offset:0 atIndex:1]; cur_rh[2][1] = mo[4]; } \
            if (muse_tlab) { \
                if (!cur_rtlab[2]) { [render setMeshBuffer:tlab offset:mtoff atIndex:2]; cur_rtlab[2] = 1; } \
                else [render setMeshBufferOffset:mtoff atIndex:2]; \
            } else { [render setMeshBytes:mbytes length:mo[2] atIndex:2]; cur_rtlab[2] = 0; } \
        } else { \
            reused_args++; \
        } \
    } \
}
#define END_COMPUTE if (compute) { rf_c_relaxed = 0; [compute updateFence:fence]; if (rf_on() && rf_last_slot >= 0) [compute updateFence:rf_fence[rf_last_slot]]; [compute endEncoding]; compute = nil; enc_is_decode = 0; compute_dirty = 0; compute_conc = 0; compute_wrote_since_enc = 0; ind_c_saw_barrier = 0; RESET_COMPUTE_CACHE(); }
#define END_BLIT if (blit) { [blit updateFence:fence]; if (rf_on() && rf_last_slot >= 0) [blit updateFence:rf_fence[rf_last_slot]]; [blit endEncoding]; blit = nil; }
#define END_RENDER if (render) { if (visibility) { shadow_visibility_end_encoder(visibility, render); visibility_buffer_index = -1; } [render updateFence:fence afterStages:ALL_RENDER]; if (rf_on() && rf_last_slot >= 0) [render updateFence:rf_fence[rf_last_slot] afterStages:ALL_RENDER]; [render endEncoding]; render = nil; render_dirty = 0; rect_expanded_next = 0; pass_w = 0; pass_h = 0; RESET_RENDER_CACHE(); }
#define COMPUTE if (compute && compute_conc != want_conc) { END_COMPUTE } \
        if (compute && rf_c_relaxed && !rf_op_title) { rf_rc_ended++; END_COMPUTE } \
        if (!compute) { END_BLIT END_RENDER compute_conc = want_conc; atomic_fetch_add(&enc_compute, 1); GT_ENC_START(); \
            if (gt_sb && gt_n < GT_MAX) { \
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor]; \
                cpd.dispatchType = (serial_compute == 1 && !want_conc) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent; \
                cpd.sampleBufferAttachments[0].sampleBuffer = gt_sb; \
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * gt_n; \
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * gt_n + 1; \
                compute = [commands computeCommandEncoderWithDescriptor:cpd]; \
                gt_cur = &gt_rec[gt_n++]; memset(gt_cur, 0, sizeof *gt_cur); GT_PRE(); gt_cur->bar = (uint32_t)start_bar; gt_cur->chain = (uint16_t)cur_chain_tag; \
            } else { \
                gt_cur = NULL; \
                compute = [commands computeCommandEncoderWithDispatchType:(serial_compute == 1 && !want_conc) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent]; \
            } \
            if (enc_status) compute.label = [NSString stringWithFormat:@"compute #%d%s", enc_idx++, compute_conc ? " concurrent" : ""]; \
            ENC_LABEL(compute, 'C') \
            if (rf_on()) rf_c_relaxed = rf_begin(compute, 0, rf_on() >= 4 && rf_op_title && !rf_bar); \
            else [compute waitForFence:fence]; } \
        if (!rf_op_title) rf_c_dep = 1;
#define BLIT if (!blit) { END_COMPUTE END_RENDER GT_ENC_START(); \
            if (gt_sb && gt_n < GT_MAX) { \
                MTLBlitPassDescriptor *bpd = [MTLBlitPassDescriptor blitPassDescriptor]; \
                bpd.sampleBufferAttachments[0].sampleBuffer = gt_sb; \
                bpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * gt_n; \
                bpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * gt_n + 1; \
                blit = [commands blitCommandEncoderWithDescriptor:bpd]; \
                gt_cur = &gt_rec[gt_n++]; memset(gt_cur, 0, sizeof *gt_cur); GT_PRE(); gt_cur->kind = 2; gt_cur->bar = (uint32_t)start_bar; gt_cur->chain = (uint16_t)cur_chain_tag; \
            } else { \
                blit = [commands blitCommandEncoder]; \
            } \
            atomic_fetch_add(&enc_blit, 1); \
            if (enc_status) blit.label = [NSString stringWithFormat:@"blit #%d", enc_idx++]; \
            ENC_LABEL(blit, 'B') \
            if (rf_on()) rf_begin(blit, 2, 0); else [blit waitForFence:fence]; }
#define END_ACCEL if (accel) { [accel updateFence:fence]; if (rf_on() && rf_last_slot >= 0) [accel updateFence:rf_fence[rf_last_slot]]; [accel endEncoding]; accel = nil; gt_cur = NULL; }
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
                gt_cur->chain = (uint16_t)cur_chain_tag; gt_cur->pipe = GT_ACCEL; gt_cur->pipes = 1; gt_cur->last_pipe = GT_ACCEL; \
            } else { \
                gt_cur = NULL; \
                accel = [commands accelerationStructureCommandEncoder]; \
            } \
            if (enc_status) accel.label = [NSString stringWithFormat:@"accel #%d", enc_idx++]; \
            ENC_NOTED(accel, 'A') \
            if (rf_on()) rf_begin(accel, 2, 0); else [accel waitForFence:fence]; }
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
            if (visibility) { \
                shadow_visibility_attach(visibility, visibility_buffers, _pre_cb); \
                visibility_buffers = nil; \
                visibility_buffer_index = -1; \
                if (visibility->active >= 0) visibility->discarded = true; \
            } \
            [_pre_cb addCompletedHandler:^(id<MTLCommandBuffer> done) { \
                atomic_fetch_sub(&cb_inflight, 1); atomic_store(&cb_last_done_ns, now_ns()); \
                if (done.status == MTLCommandBufferStatusError && error_word) { atomic_fetch_add(error_word, 1); report_error(done, 0, nil); } \
                if (gpu_word && done.status == MTLCommandBufferStatusCompleted \
                    && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) \
                    atomic_fetch_add(gpu_word, (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9)); \
            }]; \
            atomic_fetch_add(&cb_inflight, 1); atomic_store(&cb_last_commit_ns, now_ns()); \
            [_pre_cb commit]; \
            if (enc_status || enc_notes) { \
                MTLCommandBufferDescriptor *_cbd = [MTLCommandBufferDescriptor new]; _cbd.retainedReferences = NO; \
                _cbd.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus; \
                commands = [queue commandBufferWithDescriptor:_cbd]; \
            } else commands = [queue commandBufferWithUnretainedReferences]; \
            rf_enc_in_cb = 0; if (rf_on() < 2) rf_last_kind = -1; \
        } while (0)
        // Indirect commands + TLAB arguments: pre-size pooled scratch and TLAB
        // shared buffers in one pass so dispatches/draws use `setBufferOffset:`
        // instead of per-call `setBytes:`.
        u64 indirect = 0, scratch_bytes = 16, tlab_bytes = 0;
        u64 rect_expands = 0, rect_scratch_bytes = 0, cv_records = 0, draw_mesh_total = 0;
        u64 mmg_records = 0, mmg_last_args[3] = {0, 0, 0};  // VICTORY_METAL_MESH_MERGE: K_MESH_MERGEs, the last K_ARGS lengths
        // A hold anywhere in this submission selects native draws for the whole submission.
        // Depth and colour draws in it may otherwise disagree before the next present closes the gate.
        int cv_live_now = atomic_load(&cv_gate_live);
        u64 rt_scratch_bytes = 0, rt_scratch_one = 0, *rt_scratch_serial_slot = NULL;
        for (u64 i = 0; i < a->words;) {
            u64 h = w[i], k = h & 0xffff, l = (h >> 16) & 0xffff;
            if (l == 0) break;
            if (k == K_DISPATCH && l == 12) {
                tlab_bytes += (w[i + 5] + 15) & ~15ull;
            } else if (k == K_ARGS && l == 6) {
                tlab_bytes += (w[i + 3] + 15) & ~15ull;
                if (w[i + 1] == 1 || w[i + 1] == 2) mmg_last_args[w[i + 1]] = w[i + 3];
            } else if (k == K_MESH_MERGE && l == 6) {
                // A run's table (rows, first-group and clamped-offset words, header, arguments, its job) and the twin's
                // arguments, at most once a record.
                mmg_records++;
                scratch_bytes += ((w[i + 2] + w[i + 3] + 3) & ~3ull) + 8 + 64 + sizeof(struct mmg_job);
                tlab_bytes += mmg_last_args[1] + mmg_last_args[2] + 48;
            } else if (k == K_INDIRECT && l == 17) {
                indirect++;
                u64 rec_bytes = (w[i + 1] == 4 || w[i + 1] == 5) ? 32 : 20;
                scratch_bytes += ((w[i + 5] * rec_bytes + 15) & ~15ull) + sizeof(struct clamp_job);
                if (w[i + 1] == 2) tlab_bytes += (w[i + 13] + 15) & ~15ull;
            } else if (k == K_DRAW_MESH && l == 7) {
                draw_mesh_total++;
            } else if (k == K_MESH_CV && l == 8 && cv_live_now) {
                if (w[i + 1]) cv_records++;
                else cv_live_now = 0;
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
        if (cv_live_now) scratch_bytes += cv_records * (sizeof(struct cv_job) + 64 + 16);
        else cv_records = 0;
        if (rt_scratch_bytes) {
            // One private buffer for the submission's builds, reused once the GPU has finished the submission before.
            static u64 rt_serial[8];
            static __strong id<MTLBuffer> rt_buf[8];
            u64 want = rt_scratch_bytes < RT_SCRATCH_MOST ? rt_scratch_bytes : (rt_scratch_one > RT_SCRATCH_MOST ? rt_scratch_one : RT_SCRATCH_MOST);
            u64 rt_done = done_upto();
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
        u64 *clamped_at = NULL, scratch_used = 16, indirect_seen = 0, draw_mesh_seen = 0;
        u64 *mmg_at = NULL;    // VICTORY_METAL_MESH_MERGE: per K_INDIRECT, 1 + its run (the head), ~0 (a member), 0 (none)
        struct mmg_run *mmg_runs = NULL;
        u64 mmg_nruns = 0;
        u64 *cv_at = NULL;     // VICTORY_METAL_MESH_CV: per K_INDIRECT, its twin job's 64 bytes in scratch (0: none)
        u64 *cv_dm_at = NULL;  // VICTORY_METAL_MESH_CV: per K_DRAW_MESH, its twin job's 64 bytes in scratch (0: none)
        int cv_slot = -1;      // and the command buffer's pool
        u64 ahead_until = 0;  // VICTORY_METAL_CLAMP_AHEAD: the passes starting before here were clamped by an earlier one
        u64 cv_ahead_until = 0;  // VICTORY_METAL_CV_AHEAD: the passes starting before here had their twin jobs run by an earlier one
        const int cv_ahead = cv_ahead_on();
        u64 done_serial = (indirect || tlab_bytes || cv_records) ? done_upto() : 0;
        if (indirect || cv_records) {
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
                    if (scratch_slot < 0) retire_buffer(scratch, "indirect-clamp");
                }
            }
            if (scratch) memset(scratch.contents, 0, 16);
            if (indirect) clamped_at = calloc(indirect, sizeof(u64));
            if (mmg_records && mmg_env()) atomic_fetch_add(&mmg_funnel[0], 1);
            if (indirect && mmg_records && (!cv_records || cv_merge_on()) && mmg_env()) {
                atomic_fetch_add(&mmg_funnel[1], 1);
                mmg_at = calloc(indirect, sizeof(u64));
                mmg_runs = calloc(mmg_records / 2 + 1, sizeof(struct mmg_run));
            }
            if (cv_records && indirect) cv_at = calloc(indirect, sizeof(u64));
            if (cv_records && draw_mesh_total) cv_dm_at = calloc(draw_mesh_total, sizeof(u64));
        }
        static u64 tlab_serial[32];
        static __strong id<MTLBuffer> tlab_buf[32];
        id<MTLBuffer> tlab = nil;
        uint8_t *tlab_ptr = NULL;
        u64 tlab_cap = 0, tlab_used = 0;
        int tlab_slot = -1;
        if ((indirect || tlab_bytes) && done_order_diagnostics) {
            u64 sv = event.signaledValue, hc = atomic_load(&hd_contig);
            atomic_fetch_add(&do_checks, 1);
            if (sv > hc) {
                atomic_fetch_add(&do_ahead, 1);
                u64 d = sv - hc, m = atomic_load(&do_ahead_max);
                while (d > m && !atomic_compare_exchange_weak(&do_ahead_max, &m, d)) {}
                for (int i = 0; i < 32; i++) {
                    if (scratch_buf[i] && scratch_serial[i] > hc && scratch_serial[i] <= sv) atomic_fetch_add(&do_slots_early, 1);
                    if (tlab_buf[i] && tlab_serial[i] > hc && tlab_serial[i] <= sv) atomic_fetch_add(&do_slots_early, 1);
                }
            }
            done_order_report();
        }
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
                    if (tlab_slot < 0) retire_buffer(tlab, "tlab");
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
        const int pt_trace = pt_on();  // VICTORY_METAL_PASS_TRAFFIC: what ran before the next pass (pt_track)
        const int mm_trace = mm_report_on();  // VICTORY_METAL_MESH_MERGE=report: how alike neighbouring mesh ExecuteIndirects are (mm_note)
        int pt_enc = 0, pt_bar = 0;
        while (at < a->words) {
            u64 header = w[at];
            u64 kind = header & 0xffff, len = (header >> 16) & 0xffff;
            if (len == 0 || at + len > a->words) { ok = 0; break; }
            const u64 *o = w + at + 1;
            if (kind == K_VISIBILITY_SCOPE) {
                if (len != 5) { ok = 0; break; }
                if (visibility) shadow_visibility_scope(visibility, render, visibility_buffer_index, at, o[0] == 1);
                at += len;
                continue;
            }
            if (visibility && visibility->started &&
                (kind == K_DRAW_MESH || kind == K_DRAW_GEOMETRY || (kind == K_INDIRECT && len == 17 && o[0] != 2)))
                visibility->other_draw_command = true;
            const int previous_direct_indirect = direct_indirect_run;
            direct_indirect_run = 0;
            rf_op_title = kind == K_DISPATCH || kind == K_INDIRECT || kind == K_CLEAR_UAV;
            if (kind != K_PASS && kind != K_END_PASS) {
                if (adj && kind == K_BARRIER) { if (!adj_bar) atomic_fetch_add(&bp_bar, 1); adj_bar = 1; }
                else { adj = 0; adj_bar = 0; }
            }
            if (pt_trace) pt_track(kind, len, o, &pt_enc, &pt_bar);
            if (mm_trace) mm_note(kind, len, o, cur_rpipe, cur_rdstate);
            if (kind != K_DISPATCH && kind != K_BARRIER) pair_last = 0;  // other work between: not back to back
            if (gt_cur && gt_cur->kind == 1 && render
                && (kind == K_DRAW || kind == K_DRAW_INDEXED || kind == K_DRAW_MESH || kind == K_DRAW_GEOMETRY))
                gt_cur->calls++;
            if (gt_cur && gt_cur->kind == 1 && render && cur_rpipe && (kind == K_DRAW_MESH || (kind == K_INDIRECT && len == 17 && o[0] == 3))) {
                int j = 0;
                while (j < gt_cur->nmp && gt_cur->mp[j] != cur_rpipe) j++;
                if (j < gt_cur->nmp) gt_cur->mpn[j]++;
                else if (j < 6) { gt_cur->mp[j] = cur_rpipe; gt_cur->mpn[j] = 1; gt_cur->nmp++; }
            }
            switch (kind) {
            case K_INDIRECT: {
                if (len != 17) { ok = 0; break; }
                FP_COUNT(o[0] == 2 ? o[8] : fp_rp);
                u64 k = indirect_seen++, records = o[4];
                u64 cv_render = cv_next;  // VICTORY_METAL_MESH_CV: the K_MESH_CV just before this one, if any
                int cv_indexed = cv_next_indexed;
                cv_next = 0;
                cv_next_indexed = 0;
                u64 st_k = (o[0] == 6) ? 0 : o[0];
                if (gt_sb && st_k < 6) { atomic_fetch_add(&ind_cmds[st_k], 1); atomic_fetch_add(&ind_slots[st_k], records); }
                if (!records) break;
                u64 off = ~0ull;
                if (o[0] == 2) {
                    if (gt_sb && compute && gt_cur && gt_cur->kind == 0 && gt_cur->pipe && gt_cur->pipe != o[8] && gt_enabled() == 4) { END_COMPUTE }
                    COMPUTE
                    // VICTORY_METAL_DIRECT_INDIRECT_COMPUTE=1 (off by default; after WinMac's switch of the same name,
                    // GPL-3.0-or-later, github.com/sahib453/WinMac): an indirect dispatch of one record and no count
                    // buffer runs from the title's own arguments, with no clamp dispatch ahead of it. A buffer barrier
                    // orders the fetch after this encoder's writes. The clamp it leaves out caps a record's groups, so a
                    // record of garbage is the GPU's to run.
                    const int direct = dic_on && records == 1 && !o[5] && o[1];
                    if (direct) {
                        // =2: the encoder is ended first where its own work may have written the arguments.
                        if (direct_indirect_mode == 2 && (compute_wrote_since_enc || compute_dirty)
                            && (ind_c_saw_barrier || cur_cpipe != o[8])) {
                            END_COMPUTE
                            COMPUTE
                            atomic_fetch_add(&ind_direct_splits, 1);
                        }
                        off = o[2];
                        // Order the argument fetch once per uninterrupted run. A bridge
                        // command such as a UAV clear can also write the next record.
                        if (compute_dirty && !previous_direct_indirect) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    } else if (clamped_at && clamped_at[k]) {
                        off = clamped_at[k];
                    } else if (scratch && clamped_at) {
                        // Batch all consecutive kind-2 K_INDIRECTs up to the next barrier/non-compute command.
                        u64 n_jobs = 0;
                        for (u64 si = at, sk = k; si < a->words;) {
                            u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                            if (sl == 0) break;
                            if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                // (one the direct path takes needs no clamped copy)
                                if (!clamped_at[sk] && w[si + 5] && w[si + 2] && !(dic_on && w[si + 5] == 1 && !w[si + 6])) n_jobs++;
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
                                    if (!clamped_at[sk] && co[4] && co[1] && !(dic_on && co[4] == 1 && !co[5])) {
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
                            if (indirect_barrier_on()) {
                                // VICTORY_METAL_INDIRECT_BARRIER: a buffer barrier orders the fetch on Apple 7;
                                // the clamp's bindings must not be taken for the title's.
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                RESET_COMPUTE_CACHE();
                                atomic_fetch_add(&indirect_barriers, 1);
                            } else {
                                // End and restart the compute encoder so the indirect command
                                // processor waits on the MTLFence before reading clamped args
                                // from `scratch`.
                                END_COMPUTE
                                COMPUTE
                            }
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
                    if (gt_cur && gt_cur->kind == 0 && compute) {  // a title dispatch
                        if (gt_cur->calls++ == 0) {
                            gt_cur->pipe = o[8]; gt_cur->pipes = 1; gt_cur->last_pipe = o[8];
                            gt_cur->tx = (uint32_t)o[13]; gt_cur->ty = (uint32_t)o[14]; gt_cur->tz = (uint32_t)o[15];
                        } else if (gt_cur->last_pipe != o[8]) { gt_cur->pipes++; gt_cur->last_pipe = o[8]; }
                    }
                    if (compute_dirty && serial_compute == 2 && cur_cpipe && cur_cpipe != o[8]) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        atomic_fetch_add(&bar_auto, 1);
                        compute_dirty = 0;
                    }
                    if (cur_cpipe != o[8]) { [compute setComputePipelineState:OBJ(nb_pick(o[8]))]; cur_cpipe = o[8]; }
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
                    __unsafe_unretained id<MTLBuffer> args_buf = scratch;
                    if (direct) args_buf = OBJ(o[1]);
                    for (u64 r = 0; r < records; r++)
                        [compute dispatchThreadgroupsWithIndirectBuffer:args_buf indirectBufferOffset:off + 20 * r
                                                 threadsPerThreadgroup:MTLSizeMake(o[13], o[14], o[15])];
                    direct_indirect_run = direct;
                    compute_dirty = 1;
                    compute_wrote_since_enc = 1;
                    break;
                }
                if (!render) { ok = 0; break; }
                off = clamped_at ? clamped_at[k] : 0;
                if (!off || off == ~0ull) break;
                render_dirty = 1;
                if (mmg_at && o[0] == 3 && mmg_at[k]) {
                    // VICTORY_METAL_MESH_MERGE: a run's first draw draws the whole run as the twin; the others nothing.
                    if (mmg_at[k] == ~0ull) break;
                    struct mmg_run *mr = &mmg_runs[mmg_at[k] - 1];
                    if (!mmg_used_in_pass) {
                        [render useResource:scratch usage:MTLResourceUsageRead stages:MTLRenderStageMesh | MTLRenderStageFragment];
                        mmg_used_in_pass = 1;
                    }
                    [render setRenderPipelineState:nbg_on() ? nbg_pick(mr->twin) : OBJ(mr->twin)];
                    [render setMeshBuffer:tlab offset:mr->tm_off atIndex:2];
                    if (mr->tp_len) [render setFragmentBuffer:tlab offset:mr->tp_off atIndex:2];
                    [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:mr->args_off
                                       threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                                         threadsPerMeshThreadgroup:MTLSizeMake(o[8], o[9], o[10])];
                    atomic_fetch_add(&mmg_drawn, 1);
                    // The title's pipeline and the run's first arguments back, for what follows.
                    if (cur_rpipe) {
                        [render setRenderPipelineState:nbg_on() ? nbg_pick(cur_rpipe) : OBJ(cur_rpipe)];
                        cur_rpipe_bound = cur_rpipe;
                    }
                    for (int st = 1; st <= 2; st++) {
                        if (st == 1 && !mr->tp_len) continue;
                        const u64 *so = rargs_src[st];
                        cur_rargs[st] = NULL;
                        cur_rtlab[st] = 1;
                        if (!so) continue;
                        if (rargs_toff[st] != ~0ull) {
                            if (st == 2) [render setMeshBufferOffset:rargs_toff[st] atIndex:2];
                            else [render setFragmentBufferOffset:rargs_toff[st] atIndex:2];
                        } else {
                            if (st == 2) [render setMeshBytes:(const void *)(uintptr_t)so[1] length:so[2] atIndex:2];
                            else [render setFragmentBytes:(const void *)(uintptr_t)so[1] length:so[2] atIndex:2];
                            cur_rtlab[st] = 0;
                        }
                    }
                    break;
                }
                if (o[0] == 3 && cv_render && cv_at && cv_at[k] && cv_slot >= 0) {
                    // VICTORY_METAL_MESH_CV: what the twin's compute program wrote, as triangles.
                    u64 area = cv_at[k];
                    if (!cv_used_in_pass) {
                        [render useResource:cv_pool[cv_slot] usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                        cv_used_in_pass = 1;
                    }
                    pending_mesh_args = NULL;
                    if ((cv_lean ? cur_rpipe_bound : cv_bound) != cv_render) {
                        [render setRenderPipelineState:nbg_pick(cv_render)];
                        cur_rpipe_bound = cv_render;
                    }
                    cv_bound = cv_render;
                    if (cv_lean && cur_rvbuf_scratch) {
                        [render setVertexBufferOffset:area + 40 atIndex:2];
                    } else {
                        [render setVertexBuffer:scratch offset:area + 40 atIndex:2];
                        cur_rvbuf_scratch = 1;
                    }
                    cur_rtlab[0] = 0;
                    cur_rargs[0] = NULL;  // the twin replaced the title's vertex root arguments
                    if (cv_indexed) {
                        [render drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                            indexType:MTLIndexTypeUInt32
                                          indexBuffer:cv_pool[cv_slot]
                                    indexBufferOffset:0
                                       indirectBuffer:scratch
                                 indirectBufferOffset:area + 16];
                    } else {
                        [render drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:scratch indirectBufferOffset:area + 16];
                    }
                    if (gt_cur && gt_cur->kind == 1) gt_cur->calls++;
                    atomic_fetch_add(&cv_drawn, 1);
                    if (cv_indexed) atomic_fetch_add(&cv_drawn_idx, 1);
                    break;
                }
                if (o[0] == 3 && cv_render) atomic_fetch_add(&cv_left, 1);
                CV_RESTORE
                if (o[0] == 4 || o[0] == 5) {
                    uint32_t vertices = (uint32_t)o[8], prims = (uint32_t)o[9];
                    if (!vertices || !prims) break;
                    if (gt_cur && gt_cur->kind == 1) gt_cur->calls++;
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
                if (gt_cur && gt_cur->kind == 1) gt_cur->calls++;
                for (u64 r = 0; r < records; r++) {
                    u64 rec = off + 20 * r;
                    if (o[0] == 0 || o[0] == 6 || (o[0] == 1 && rect_expanded_next))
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
                if (gt_sb) {
                    if (pair_last == o[0]) gt_pair(o[0], pair_bar);
                    pair_last = o[0]; pair_bar = 0;
                }
                if (gt_sb && compute && gt_enabled() >= 3
                    && ((cur_cpipe && cur_cpipe != o[0])
                        || (gt_enabled() == 4 && gt_cur && gt_cur->kind == 0 && gt_cur->pipe && gt_cur->pipe != o[0]))) END_COMPUTE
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
                if (cur_cpipe != o[0]) {
                    [compute setComputePipelineState:OBJ(nb_pick(o[0]))]; cur_cpipe = o[0];
                    if (enc_status) [compute insertDebugSignpost:[NSString stringWithFormat:@"pipe %#llx %llux%llux%llu", o[0], o[5], o[6], o[7]]];
                }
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
                if (gt_sb && gt_enabled() == 2) END_COMPUTE
                compute_wrote_since_enc = 1;
                break;
            case K_BARRIER:
                pair_bar = 1; enc_bar = 1; rf_bar = 1;
                if (compute && rf_c_relaxed) { rf_rc_ended++; END_COMPUTE }  // VICTORY_METAL_RELAX_FENCE=4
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
                    atomic_fetch_add(&rbar_sent, 1);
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
                if (len != 53) { ok = 0; break; }
                if (!render && skip_empty_pass_on()) {
                    u64 end_i = empty_pass_end(o, w, a->words, at + len);
                    if (end_i) {
                        atomic_fetch_add(&empty_passes_skipped, 1);
                        at = end_i;
                        len = (w[end_i] >> 16) & 0xffff;
                        break;
                    }
                }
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
                // The pass's indirect draws, clamped in one batched compute dispatch before it starts
                // (VICTORY_METAL_CLAMP_AHEAD: and those of the render-only passes after it, see clamp_ahead_end).
                u64 ahead_end = 0;
                int ahead_done = clamp_ahead_on() && at < ahead_until;
                if (clamped_at && scratch && clamp_ahead_on() && !ahead_done) {
                    u64 own_end;
                    ahead_end = clamp_ahead_end(w, a->words, at + len, &own_end);
                    ahead_until = ahead_end;
                    if (ahead_end > own_end) atomic_fetch_add(&clamp_ahead_scans, 1);
                }
#define PASS_SCAN_END(i, h) (ahead_end ? (i) >= ahead_end : (((h) & 0xffff) == K_END_PASS || ((h) & 0xffff) == K_PASS))
                if (ahead_done) atomic_fetch_add(&clamp_ahead_skips, 1);
                // VICTORY_METAL_RELAX_FENCE: a title barrier inside this pass (one that touches no attachment of it keeps
                // the pass open): its later draws may read what any earlier encoder wrote, so it waits for all of them.
                int rf_inner_bar = 0;
                if (rf_on()) {
                    for (u64 i = at + len; i < a->words;) {
                        u64 h = w[i], l = (h >> 16) & 0xffff;
                        if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                        if ((h & 0xffff) == K_BARRIER) { rf_inner_bar = 1; break; }
                        i += l;
                    }
                }
                // VICTORY_METAL_RELAX_FENCE=2: title compute with no barrier since it began is open; the pass needs nothing
                // from it but its clamp, so the clamp gets an encoder of its own beside it (rf_begin).
                if (rf_on() >= 2 && !rf_inner_bar && compute && rf_last_kind == 0 && !rf_bar && !rf_c_dep && rf_last_known && rf_unjoined_n < 8 && rf_enc_in_cb > 0
                    && clamped_at && scratch && !ahead_done) {
                    END_COMPUTE
                    rf_split_pending = 1;
                }
                if (clamped_at && scratch && !ahead_done) {
                    u64 n_jobs = 0;
                    for (u64 i = at + len; i < a->words;) {
                        u64 h = w[i], l = (h >> 16) & 0xffff;
                        if (l == 0 || PASS_SCAN_END(i, h)) break;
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
                            if (l == 0 || PASS_SCAN_END(i, h)) break;
                            if ((h & 0xffff) == K_INDIRECT && l == 17) {
                                const u64 *c = w + i + 1;
                                if (c[0] != 2 && c[4] && c[1]) {
                                    u64 rec_bytes = (c[0] == 4 || c[0] == 5) ? 32 : 20;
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
                                        .vertices = (uint32_t)((c[0] == 4 || c[0] == 5) ? c[8] : 0),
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
                        // VICTORY_METAL_MESH_MERGE: the runs among the draws just clamped (mmg_env notes).
                        int mmg_scan_safe = !cv_records || (cv_merge_on() &&
                            !cv_merge_scan_has_cv(w, a->words, at + len, ahead_end));
                        if (ab_period() && ab_cv_merge_only && cv_records && mmg_at) {
                            atomic_fetch_add(mmg_scan_safe ? &cv_merge_allowed : &cv_merge_excluded, 1);
                        }
                        id<MTLComputePipelineState> mmg_p = (mmg_at && mmg_runs && tlab_ptr && mmg_now() && mmg_scan_safe)
                            ? mmg_prep_pipeline() : nil;
                        if (mmg_p) {
                            atomic_fetch_add(&mmg_funnel[2], 1);
                            enum { MMG_JOBS = 512 };
                            struct mmg_job mjobs[MMG_JOBS];
                            u64 mj = 0;
                            const u64 *pm = NULL, *am = NULL, *ap = NULL;  // the K_MESH_MERGE before the next draw; the last mesh, pixel K_ARGS
                            u64 r_pipe = 0, r_ds = ~0ull;
                            int between = 1;
                            u64 run_n = 0, run_k[256];
                            const u64 *run_pm = NULL, *run_am[256], *run_ap[256], *run_thr = NULL;
                            const u64 maxn = mmg_max();
                            // VICTORY_METAL_MESH_MERGE_DEPTH_SORT: the stretch of depth-only draws being gathered.
                            enum { MMG_SEG = 1024 };
                            static __thread struct mmg_item *seg;
                            const int dsort = mmg_dsort_now();
                            const int depth_buckets = dsort && mmg_depth_buckets_now();
                            uint16_t seg_next[MMG_SEG];
                            if (dsort && !seg) seg = malloc(MMG_SEG * sizeof *seg);
                            u64 seg_n = 0;
                            int seg_dir = 0;
                            // Whether the pass has a depth attachment and no colour attachment (its K_PASS operands).
#define MMG_DEPTH_ONLY(p) ((p)[40] && !((p)[0] | (p)[5] | (p)[10] | (p)[15] | (p)[20] | (p)[25] | (p)[30] | (p)[35]))
                            int pass_ok = dsort && seg && MMG_DEPTH_ONLY(o);
                            const u64 *vp = NULL, *sc = NULL, *rsc = NULL;  // the last viewport, scissor, raster commands
                            // Whether two K_ARGS match past their first `ud` bytes (the user data the table holds).
#define MMG_ARGS_SAME(x, y, ud) ((x) == (y) || ((x) && (y) && (x)[2] == (y)[2] && (x)[3] == (y)[3] && (x)[4] == (y)[4] && (x)[2] >= (ud) \
                                 && !memcmp((const uint8_t *)(uintptr_t)(x)[1] + (ud), (const uint8_t *)(uintptr_t)(y)[1] + (ud), (x)[2] - (ud))))
#define MMG_END_RUN() do { \
                                if (run_n >= 2) { \
                                    const u64 n = run_n, mu = run_pm[1], pu = run_pm[2], at_m = run_pm[3], at_p = run_pm[4]; \
                                    const u64 row = ((mu + pu + 3) & ~3ull) ? ((mu + pu + 3) & ~3ull) : 4; \
                                    const u64 rows_at = (16 + 4 * n + 15) & ~15ull; \
                                    const u64 table_b = (rows_at + n * row + 15) & ~15ull, offs_b = (4 * n + 15) & ~15ull; \
                                    const u64 lm = run_am[0][2], lp = at_p != 0xffffffffull ? (run_ap[0] ? run_ap[0][2] : 0) : 0; \
                                    const u64 tneed = ((lm + 8 + 15) & ~15ull) + (lp ? ((lp + 8 + 15) & ~15ull) : 0); \
                                    if (at_m > lm || mu > lm || (pu && (!run_ap[0] || pu > run_ap[0][2])) \
                                        || (at_p != 0xffffffffull && (!lp || at_p > lp))) atomic_fetch_add(&mmg_short[3], 1); \
                                    else if (scratch_used + table_b + offs_b + 16 > scratch.length) atomic_fetch_add(&mmg_short[0], 1); \
                                    else if (tlab_used + tneed > tlab_cap) atomic_fetch_add(&mmg_short[1], 1); \
                                    else if (mj >= MMG_JOBS) atomic_fetch_add(&mmg_short[2], 1); \
                                    else { \
                                        const u64 table = scratch_used, offs = table + table_b, args = offs + offs_b; \
                                        scratch_used = args + 16; \
                                        uint8_t *base = (uint8_t *)scratch.contents; \
                                        uint32_t *hdr = (uint32_t *)(base + table); \
                                        hdr[0] = (uint32_t)n; hdr[1] = (uint32_t)row; hdr[2] = (uint32_t)rows_at; hdr[3] = (uint32_t)mu; \
                                        uint32_t *ow = (uint32_t *)(base + offs); \
                                        for (u64 q = 0; q < n; q++) { \
                                            uint8_t *r = base + table + rows_at + q * row; \
                                            if (mu) memcpy(r, (const void *)(uintptr_t)run_am[q][1], mu); \
                                            if (pu) memcpy(r + mu, (const void *)(uintptr_t)run_ap[q][1], pu); \
                                            ow[q] = (uint32_t)clamped_at[run_k[q]]; \
                                            mmg_at[run_k[q]] = q ? ~0ull : mmg_nruns + 1; \
                                        } \
                                        u64 addr = scratch.gpuAddress + table; \
                                        struct mmg_run *mr = &mmg_runs[mmg_nruns++]; \
                                        mr->twin = run_pm[0]; mr->args_off = args; mr->n = n; \
                                        mr->tm_off = tlab_used; \
                                        memcpy(tlab_ptr + tlab_used, (const void *)(uintptr_t)run_am[0][1], at_m); \
                                        memcpy(tlab_ptr + tlab_used + at_m, &addr, 8); \
                                        memcpy(tlab_ptr + tlab_used + at_m + 8, (const uint8_t *)(uintptr_t)run_am[0][1] + at_m, lm - at_m); \
                                        tlab_used += (lm + 8 + 15) & ~15ull; \
                                        mr->tp_off = 0; mr->tp_len = 0; \
                                        if (lp) { \
                                            mr->tp_off = tlab_used; mr->tp_len = lp + 8; \
                                            memcpy(tlab_ptr + tlab_used, (const void *)(uintptr_t)run_ap[0][1], at_p); \
                                            memcpy(tlab_ptr + tlab_used + at_p, &addr, 8); \
                                            memcpy(tlab_ptr + tlab_used + at_p + 8, (const uint8_t *)(uintptr_t)run_ap[0][1] + at_p, lp - at_p); \
                                            tlab_used += (lp + 8 + 15) & ~15ull; \
                                        } \
                                        mjobs[mj++] = (struct mmg_job){(uint32_t)table, (uint32_t)n, (uint32_t)args, (uint32_t)offs}; \
                                        atomic_fetch_add(&mmg_runs_n, 1); atomic_fetch_add(&mmg_recs_n, n); \
                                    } \
                                } \
                                run_n = 0; \
                            } while (0)
                            // Whether item x may share a draw with item y, which would head it.
#define MMG_ITEM_SAME(x, y) ((x).pipe == (y).pipe && (x).ds == (y).ds && !memcmp((x).pm, (y).pm, 5 * sizeof(u64)) \
                             && (x).thr[8] == (y).thr[8] && (x).thr[9] == (y).thr[9] && (x).thr[10] == (y).thr[10] \
                             && mmg_same_state((x).vp, (y).vp) && mmg_same_state((x).sc, (y).sc) && mmg_same_state((x).rs, (y).rs) \
                             && MMG_ARGS_SAME((x).am, (y).am, (y).pm[1]) && MMG_ARGS_SAME((x).ap, (y).ap, (y).pm[2]))
                            // The stretch ends: its draws grouped, each group a run headed by its first draw.
#define MMG_SEG_FLUSH() do { \
                                if (seg_n) { \
                                    u64 near_draws = 0, near_len = 0, made = 0; \
                                    int bucketed = depth_buckets && seg_n >= 24; \
                                    if (bucketed) mmg_depth_bucket_links(seg, (uint16_t)seg_n, seg_next); \
                                    for (u64 q = 0; q < seg_n; q++) { \
                                        if (!near_len || near_len >= maxn || !seg[q].adj || !MMG_ITEM_SAME(seg[q], seg[q - near_len])) { near_draws++; near_len = 1; } \
                                        else near_len++; \
                                    } \
                                    for (u64 q = 0; q < seg_n; q++) { \
                                        if (seg[q].used) continue; \
                                        for (u64 e = q; e < seg_n && run_n < maxn; e = bucketed ? seg_next[e] : e + 1) { \
                                            if (seg[e].used || (e != q && !MMG_ITEM_SAME(seg[e], seg[q]))) continue; \
                                            if (!run_n) { run_pm = seg[e].pm; run_thr = seg[e].thr; } \
                                            seg[e].used = 1; \
                                            run_k[run_n] = seg[e].k; run_am[run_n] = seg[e].am; run_ap[run_n] = seg[e].ap; run_n++; \
                                        } \
                                        const u64 members = run_n, before = mmg_nruns; \
                                        MMG_END_RUN(); \
                                        made += mmg_nruns > before ? 1 : members; \
                                    } \
                                    atomic_fetch_add(&mmg_ds_segs, 1); \
                                    atomic_fetch_add(&mmg_ds_draws, made); \
                                    atomic_fetch_add(&mmg_ds_adj, near_draws); \
                                    seg_n = 0; between = 1; \
                                } \
                            } while (0)
                            for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                                u64 h = w[i], l = (h >> 16) & 0xffff, kk = h & 0xffff;
                                if (l == 0 || PASS_SCAN_END(i, h)) break;
                                const u64 *c = w + i + 1;
                                if (dsort) {
                                    // Only these may lie within a stretch (and the mesh indirects, below).
                                    if (kk != K_INDIRECT && kk != K_RENDER_PIPELINE && kk != K_MESH_MERGE && kk != K_VIEWPORTS
                                        && kk != K_SCISSORS && kk != K_RASTER && kk != K_BLEND_COLOR && kk != K_STENCIL_REF
                                        && !(kk == K_ARGS && l == 6 && (c[0] == 1 || c[0] == 2))) MMG_SEG_FLUSH();
                                    if (kk == K_VIEWPORTS) vp = w + i;
                                    else if (kk == K_SCISSORS) sc = w + i;
                                    else if (kk == K_RASTER) rsc = w + i;
                                    else if (kk == K_PASS) { pass_ok = seg && l == 53 && MMG_DEPTH_ONLY(c); vp = sc = rsc = NULL; }
                                    else if (kk == K_END_PASS) pass_ok = 0;
                                }
                                if (kk == K_RENDER_PIPELINE && l == 3) {
                                    if (c[0] != r_pipe || c[1] != r_ds) { between = 1; r_pipe = c[0]; r_ds = c[1]; }
                                } else if (kk == K_ARGS && l == 6 && (c[0] == 1 || c[0] == 2)) {
                                    if (c[0] == 2) am = c; else ap = c;
                                } else if (kk == K_MESH_MERGE && l == 6) {
                                    pm = c;
                                } else if (kk == K_INDIRECT && l == 17) {
                                    int cand = c[0] == 3 && pm && pm[0] && c[4] == 1 && clamped_at[k] && am && r_pipe
                                               && (pm[4] == 0xffffffffull || ap);
                                    if (c[0] == 3) {
                                        int f = 3;
                                        atomic_fetch_add(&mmg_funnel[f++], 1);
                                        if (pm) { atomic_fetch_add(&mmg_funnel[f], 1); f++;
                                        if (pm[0]) { atomic_fetch_add(&mmg_funnel[f], 1); f++;
                                        if (c[4] == 1) { atomic_fetch_add(&mmg_funnel[f], 1); f++;
                                        if (clamped_at[k]) { atomic_fetch_add(&mmg_funnel[f], 1); f++;
                                        if (am) { atomic_fetch_add(&mmg_funnel[f], 1); f++;
                                        if (r_pipe) { atomic_fetch_add(&mmg_funnel[f], 1); f++;
                                        if (pm[4] == 0xffffffffull || ap) atomic_fetch_add(&mmg_funnel[f], 1); } } } } } }
                                    }
                                    if (cand) atomic_fetch_add(&mmg_cands, 1);
                                    // A draw whose place does not matter joins the stretch; any other ends it.
                                    int sorted = 0;
                                    if (cand && pass_ok) {
                                        const int dir = r_ds && r_ds != ~0ull ? [objc_getAssociatedObject(OBJ(r_ds), &mmg_dir_key) intValue] : 0;
                                        if (dir && objc_getAssociatedObject(OBJ(r_pipe), &mmg_clean_key)
                                            && objc_getAssociatedObject(OBJ(pm[0]), &mmg_clean_key)) {
                                            if (seg_n && (dir != seg_dir || seg_n == MMG_SEG)) MMG_SEG_FLUSH();
                                            if (!seg_n) { MMG_END_RUN(); seg_dir = dir; between = 1; }
                                            seg[seg_n++] = (struct mmg_item){k, r_pipe, r_ds, pm, am, ap, c, vp, sc, rsc, !between, 0};
                                            atomic_fetch_add(&mmg_ds_cands, 1);
                                            sorted = 1;
                                        }
                                    }
                                    if (!sorted) {
                                        MMG_SEG_FLUSH();
                                        int cont = cand && run_n && !between && run_n < maxn && !memcmp(pm, run_pm, 5 * sizeof(u64))
                                                   && c[8] == run_thr[8] && c[9] == run_thr[9] && c[10] == run_thr[10]
                                                   && MMG_ARGS_SAME(am, run_am[0], pm[1]) && MMG_ARGS_SAME(ap, run_ap[0], pm[2]);
                                        if (!cont) {
                                            MMG_END_RUN();
                                            if (cand) { run_pm = pm; run_thr = c; }
                                        }
                                        if (cand) { run_k[run_n] = k; run_am[run_n] = am; run_ap[run_n] = ap; run_n++; }
                                    }
                                    pm = NULL;
                                    between = 0;
                                    k++;
                                } else if (kk != K_END_PASS && kk != K_PASS) {
                                    between = 1;
                                } else {
                                    between = 1;
                                }
                                i += l;
                            }
                            MMG_SEG_FLUSH();
                            MMG_END_RUN();
#undef MMG_SEG_FLUSH
#undef MMG_ITEM_SAME
#undef MMG_DEPTH_ONLY
#undef MMG_END_RUN
#undef MMG_ARGS_SAME
                            if (mj) {
                                u64 jobs_at = (scratch_used + 15) & ~15ull;
                                if (jobs_at + mj * sizeof(struct mmg_job) <= scratch.length) {
                                    scratch_used = jobs_at + mj * sizeof(struct mmg_job);
                                    memcpy((uint8_t *)scratch.contents + jobs_at, mjobs, mj * sizeof(struct mmg_job));
                                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    [compute setComputePipelineState:mmg_p];
                                    [compute setBuffer:scratch offset:jobs_at atIndex:0];
                                    [compute setBuffer:scratch offset:0 atIndex:1];
                                    [compute dispatchThreads:MTLSizeMake(mj, 1, 1) threadsPerThreadgroup:MTLSizeMake(mj < 64 ? mj : 64, 1, 1)];
                                    RESET_COMPUTE_CACHE();
                                } else {
                                    // No room for the jobs: undo the runs (their heads and members draw one by one).
                                    for (u64 q = 0; q < indirect; q++) mmg_at[q] = 0;
                                    mmg_nruns = 0;
                                    atomic_fetch_add(&mmg_short[2], 1);
                                }
                            }
                        }
                    }
                    // GPU-side indirect RECTANGLE_LIST vertex expansion right after clamping.
                    if (rect_scratch && rect_offs) {
                        u64 n_rects_pass = 0;
                        for (u64 i = at + len; i < a->words;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff;
                            if (l == 0 || PASS_SCAN_END(i, h)) break;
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
                                if (l == 0 || PASS_SCAN_END(i, h)) break;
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
                // VICTORY_METAL_MESH_CV: the pass's mesh K_INDIRECTs and K_DRAW_MESHes with a twin, up to any barrier
                // in it, run their compute programs now (see cv_job).
                // VICTORY_METAL_CV_AHEAD: and those of the passes the clamp above took, when no barrier lies in them.
                int cv_ahead_done = cv_ahead && at < cv_ahead_until;
                if (cv_ahead_done) atomic_fetch_add(&cv_ahead_skips, 1);
                if ((cv_at || cv_dm_at) && scratch && tlab_ptr && !cv_ahead_done) {
                    u64 cv_end = 0;
                    if (cv_ahead && ahead_end) {
                        cv_end = ahead_end;
                        for (u64 i = at + len; i < ahead_end;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff;
                            if (l == 0 || (h & 0xffff) == K_BARRIER) { cv_end = 0; break; }
                            i += l;
                        }
                        if (cv_end) cv_ahead_until = cv_end;
                    }
#define CV_SCAN_END(i, kk) (cv_end ? (i) >= cv_end : ((kk) == K_END_PASS || (kk) == K_PASS || (kk) == K_BARRIER))
                    u64 n_cv = 0;
                    for (u64 i = at + len; i < a->words;) {
                        u64 h = w[i], l = (h >> 16) & 0xffff, kk = h & 0xffff;
                        if (l == 0 || CV_SCAN_END(i, kk)) break;
                        if (kk == K_MESH_CV && l == 8 && w[i + 1]) n_cv++;
                        i += l;
                    }
                    if (n_cv && cv_slot < 0) cv_slot = cv_pool_get(done_serial);
                    id<MTLComputePipelineState> prep = (n_cv && cv_slot >= 0) ? cv_prep_pipeline() : nil;
                    struct cv_enc *enc = prep ? malloc(n_cv * sizeof *enc) : NULL;
                    if (enc) {
                        u64 jobs_off = scratch_used, ji = 0;
                        scratch_used += n_cv * sizeof(struct cv_job);
                        struct cv_job *jobs = (struct cv_job *)((uint8_t *)scratch.contents + jobs_off);
                        const u64 *pa = NULL, *pcv = NULL;  // the stage 4 K_ARGS and the K_MESH_CV before the next mesh draw
                        for (u64 i = at + len, k = indirect_seen, dm = draw_mesh_seen; i < a->words && ji < n_cv;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff, kk = h & 0xffff;
                            if (l == 0 || CV_SCAN_END(i, kk)) break;
                            const u64 *c = w + i + 1;
                            if (kk == K_END_PASS || kk == K_PASS) { pa = NULL; pcv = NULL; }
                            else if (kk == K_ARGS && l == 6 && c[0] == 4) pa = c;
                            else if (kk == K_MESH_CV && l == 8) pcv = c[0] ? c : NULL;  // pipeline 0: a hold
                            else if (kk == K_INDIRECT && l == 17) {
                                if (pa && pcv && c[0] == 3 && c[4] == 1 && cv_at && clamped_at && clamped_at[k] && clamped_at[k] != ~0ull
                                    && pa[2] && tlab_used + pa[2] <= tlab_cap) {
                                    u64 toff = tlab_used;
                                    memcpy(tlab_ptr + toff, (const void *)(uintptr_t)pa[1], pa[2]);
                                    tlab_used += (pa[2] + 15) & ~15ull;
                                    u64 area = scratch_used;
                                    scratch_used += 64;
                                    jobs[ji] = (struct cv_job){
                                        .rec_gpu = scratch.gpuAddress + clamped_at[k],
                                        .cargs_gpu = tlab.gpuAddress + toff,
                                        .vslot_gpu = scratch.gpuAddress + area + 40,
                                        .block = (uint32_t)pcv[3],
                                        .group_vertices = (uint32_t)pcv[4],
                                        .out_at = (uint32_t)pcv[5],
                                        .disp_off = (uint32_t)area,
                                        .draw_off = (uint32_t)(area + 16),
                                        .vgroup_bytes = (uint32_t)(pcv[6] & 0xffffffffu),
                                        .igroup_bytes = (uint32_t)(pcv[6] >> 32),
                                    };
                                    enc[ji++] = (struct cv_enc){ pcv[0], pa[3], pa[4], toff, pcv[2], area };
                                    cv_at[k] = area;
                                }
                                pa = NULL;
                                pcv = NULL;
                                k++;
                            } else if (kk == K_DRAW_MESH && l == 7) {
                                if (pa && pcv && cv_dm_at && pa[2] && tlab_used + pa[2] <= tlab_cap) {
                                    u64 toff = tlab_used;
                                    memcpy(tlab_ptr + toff, (const void *)(uintptr_t)pa[1], pa[2]);
                                    tlab_used += (pa[2] + 15) & ~15ull;
                                    u64 rec_off = scratch_used;
                                    scratch_used += 16;
                                    uint32_t *rec = (uint32_t *)((uint8_t *)scratch.contents + rec_off);
                                    rec[0] = (uint32_t)c[0];
                                    rec[1] = (uint32_t)c[1];
                                    rec[2] = (uint32_t)c[2];
                                    rec[3] = 0;
                                    u64 area = scratch_used;
                                    scratch_used += 64;
                                    jobs[ji] = (struct cv_job){
                                        .rec_gpu = scratch.gpuAddress + rec_off,
                                        .cargs_gpu = tlab.gpuAddress + toff,
                                        .vslot_gpu = scratch.gpuAddress + area + 40,
                                        .block = (uint32_t)pcv[3],
                                        .group_vertices = (uint32_t)pcv[4],
                                        .out_at = (uint32_t)pcv[5],
                                        .disp_off = (uint32_t)area,
                                        .draw_off = (uint32_t)(area + 16),
                                        .vgroup_bytes = (uint32_t)(pcv[6] & 0xffffffffu),
                                        .igroup_bytes = (uint32_t)(pcv[6] >> 32),
                                    };
                                    enc[ji++] = (struct cv_enc){ pcv[0], pa[3], pa[4], toff, pcv[2], area };
                                    cv_dm_at[dm] = area;
                                }
                                pa = NULL;
                                pcv = NULL;
                                dm++;
                            }
                            i += l;
                        }
                        if (ji) {
                            id<MTLBuffer> pool = cv_pool[cv_slot];
                            COMPUTE
                            // Always a barrier: the clamp batch just above (same concurrent encoder) does not mark the
                            // encoder dirty, and cv_prep reads the records it writes. Without it cv_prep raced the clamp
                            // and read stale scratch: garbage group counts (asks of ~1 TB a command buffer, 20-30 %
                            // overflowed, vbq81-cv2 / vbq82-cv1, 7 Dec 02:55).
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                            compute_dirty = 0;
                            [compute useResource:pool usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                            [compute useResource:tlab usage:MTLResourceUsageWrite];
                            [compute setComputePipelineState:prep];
                            [compute setBuffer:cv_ctr[cv_slot] offset:0 atIndex:1];
                            [compute setBuffer:scratch offset:0 atIndex:2];
                            // Even if every job tries to reserve the whole pool before any clamp,
                            // the 32-bit cursor must not wrap. A large batch is split at this bound.
                            u64 cap = MIN(pool.length / 256, CV_MAX_POOL_UNITS);
                            u64 jobs_per_dispatch = cap ? (UINT32_MAX - cap) / cap : ji;
                            for (u64 start = 0; start < ji;) {
                                if (start) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                uint32_t count = (uint32_t)MIN(ji - start, jobs_per_dispatch);
                                struct cv_pool_info pi = { pool.gpuAddress, pool.length, count, {0, 0, 0} };
                                [compute setBuffer:scratch offset:jobs_off + start * sizeof(struct cv_job) atIndex:0];
                                [compute setBytes:&pi length:sizeof pi atIndex:3];
                                [compute dispatchThreadgroups:MTLSizeMake((count + CV_PREP_THREADS - 1) / CV_PREP_THREADS, 1, 1)
                                        threadsPerThreadgroup:MTLSizeMake(CV_PREP_THREADS, 1, 1)];
                                start += count;
                            }
                            if (indirect_barrier_on()) {
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            } else {
                                // A new encoder, so the indirect fetch waits for what cv_prep wrote.
                                END_COMPUTE
                                COMPUTE
                                [compute useResource:pool usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                            }
                            RESET_COMPUTE_CACHE();
                            for (u64 j = 0; j < ji; j++) {
                                const struct cv_enc *e = &enc[j];
                                if (cur_cpipe != e->pipe) { [compute setComputePipelineState:OBJ(nb_pick(e->pipe))]; cur_cpipe = e->pipe; }
                                if (e->h0 && cur_ch0 != e->h0) { [compute setBuffer:OBJ(e->h0) offset:0 atIndex:0]; cur_ch0 = e->h0; }
                                if (e->h1 && cur_ch1 != e->h1) { [compute setBuffer:OBJ(e->h1) offset:0 atIndex:1]; cur_ch1 = e->h1; }
                                if (!cur_ctlab) { [compute setBuffer:tlab offset:e->toff atIndex:2]; cur_ctlab = 1; }
                                else [compute setBufferOffset:e->toff atIndex:2];
                                [compute dispatchThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:e->area
                                                         threadsPerThreadgroup:MTLSizeMake(e->threads ? e->threads : 1, 1, 1)];
                            }
                            compute_dirty = 1;
                            atomic_fetch_add(&cv_jobs, ji);
                            atomic_fetch_add(&cv_passes, 1);
                        }
                        free(enc);
                    }
#undef CV_SCAN_END
                }
                END_COMPUTE
                rf_split_pending = 0;
                // VICTORY_METAL_PASS_TRAFFIC, PASS_CEILING, PASS_DONTCARE: counts the pass and what they change in its actions.
                struct pt_plan pl;
                memset(&pl, 0xff, sizeof pl);
                if (pt_trace || pt_ceiling() || pt_dontcare()) pt_pass(&pl, w, a->words, at, len, pt_enc == 2 || pt_enc == 5 ? (pt_bar ? 3 : 2) : pt_enc);
                pt_enc = 5;
                pt_bar = 0;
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
                    d.loadAction = loads[pl.load[i] >= 0 ? pl.load[i] : (c[2] & 0xff) % 3];
                    d.storeAction = stores[pl.store[i] >= 0 ? pl.store[i] : (c[2] >> 8 & 0xff) % 2];
                    d.clearColor = MTLClearColorMake(as_float(c[3]), as_float(c[3] >> 32), as_float(c[4]), as_float(c[4] >> 32));
                }
                const u64 *dp = o + 40, *st = o + 44;
                if (dp[0]) {
                    __unsafe_unretained MTLRenderPassDepthAttachmentDescriptor *da = pass.depthAttachment;
                    da.texture = OBJ(dp[0]);
                    da.level = dp[1] & 0xffff;
                    da.slice = dp[1] >> 16 & 0xffff;
                    da.loadAction = loads[pl.load[8] >= 0 ? pl.load[8] : (dp[2] & 0xff) % 3];
                    da.storeAction = stores[pl.store[8] >= 0 ? pl.store[8] : (dp[2] >> 8 & 0xff) % 2];
                    da.clearDepth = as_float(dp[3]);
                }
                if (st[0]) {
                    __unsafe_unretained MTLRenderPassStencilAttachmentDescriptor *sa = pass.stencilAttachment;
                    sa.texture = OBJ(st[0]);
                    sa.level = st[1] & 0xffff;
                    sa.slice = st[1] >> 16 & 0xffff;
                    sa.loadAction = loads[pl.load[9] >= 0 ? pl.load[9] : (st[2] & 0xff) % 3];
                    sa.storeAction = stores[pl.store[9] >= 0 ? pl.store[9] : (st[2] >> 8 & 0xff) % 2];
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
                    gt_cur->kind = 1; gt_cur->w = (uint32_t)o[48]; gt_cur->h = (uint32_t)o[49]; gt_cur->chain = (uint16_t)cur_chain_tag;
                    gt_cur->flags = pass_draw_kinds(w, a->words, at + len);
                } else {
                    gt_cur = NULL;
                }
                if (visibility && shadow_visibility_pass_needed(visibility, w, a->words, at + len)) {
                    // A Reset encoder can clear offsets it never used. Give
                    // each measured encoder its own storage through completion.
                    NSUInteger bytes = visibility->requested * sizeof(u64);
                    id<MTLBuffer> private_result = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                    if (private_result.contents) {
                        if (!visibility_buffers) visibility_buffers = [NSMutableArray new];
                        memset(private_result.contents, 0, bytes);
                        visibility_buffer_index = (int)visibility_buffers.count;
                        [visibility_buffers addObject:private_result];
                        pass.visibilityResultBuffer = private_result;
                    } else if (visibility->active >= 0) {
                        visibility->discarded = true;
                    }
                }
                render = [commands renderCommandEncoderWithDescriptor:pass];
                ENC_LABEL(render, 'R')
                if (!render) { ok = 0; break; }
                shadow_visibility_start(visibility, render, visibility_buffer_index);
                GT_ENC_START();
                if (gt_cur && gt_cur->kind == 1) gt_cur->bar = (uint32_t)start_bar;
                if (enc_status) render.label = [NSString stringWithFormat:@"render #%d %llux%llu", enc_idx++, o[48], o[49]];
                RESET_RENDER_CACHE();
                if (rf_on()) {
                    uintptr_t att[10];
                    int na = 0;
                    for (int i = 0; i < 8; i++) if (o[5 * i]) att[na++] = rf_base(OBJ(o[5 * i]));
                    if (dp[0]) att[na++] = rf_base(OBJ(dp[0]));
                    if (st[0]) att[na++] = rf_base(OBJ(st[0]));
                    int may = !rf_bar && !rf_c_dep;
                    // =3/4: the newest encoder or an unjoined one may be a render pass; one with an attachment in
                    // common must finish first (render target writes keep their order), so the pass waits for all.
                    int shares = rf_shares(att, na);
                    if (rf_last_kind == 1) {
                        // =3: after a render pass, what matters is a title barrier or an attachment in common.
                        may = 0;
                        if (rf_on() >= 3) {
                            if (rf_bar) rf_rr_bar++;
                            else if (shares) rf_rr_shared++;
                            else may = 1;
                        }
                    } else if (shares) {
                        rf_rr_shared++;
                    }
                    if (shares) { may = 0; rf_force_full = 1; }
                    if (rf_inner_bar) { may = 0; rf_force_full = 1; rf_pass_bar++; }
                    rf_begin(render, 1, may);
                    memcpy(rf_att[rf_last_slot], att, sizeof(uintptr_t) * (size_t)na);
                    rf_att_n[rf_last_slot] = na;
                } else {
                    [render waitForFence:fence beforeStages:ALL_RENDER];
                }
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
                if (cv_lean && cv_live_now) {
                    cur_rpipe = o[0];
                } else if (cur_rpipe != o[0] || cv_bound) {
                    cv_bound = 0;
                    if (nbg_on()) [render setRenderPipelineState:nbg_pick(o[0])];
                    else [render setRenderPipelineState:OBJ(o[0])];
                    cur_rpipe = o[0];
                    cur_rpipe_bound = o[0];
                    if (enc_status) [render insertDebugSignpost:[NSString stringWithFormat:@"pipe %#llx", o[0]]];
                }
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
                if (len == 6 && o[0] == 4) break;  // VICTORY_METAL_MESH_CV: a twin's compute arguments (the pass's pre-pass)
                if (len != 6 || !render || o[0] >= 4) { ok = 0; break; }
                if (o[0] == 2 && cv_lean && cv_live_now) {
                    pending_mesh_args = o;
                    break;
                }
                if (reuse_render_args && !render_args_changed(&cur_rargs[o[0]], o)) {
                    reused_args++;
                    break;
                }
                const void *bytes = (const void *)(uintptr_t)o[1];
                int use_tlab = (tlab_ptr && o[2] && tlab_used + o[2] <= tlab_cap);
                u64 toff = 0;
                if (use_tlab) {
                    toff = tlab_used;
                    memcpy(tlab_ptr + toff, bytes, o[2]);
                    tlab_used += (o[2] + 15) & ~15ull;
                }
                if (o[0] < 4) rargs_toff[o[0]] = use_tlab ? toff : ~0ull;
                if (o[0] < 4) rargs_src[o[0]] = o;
                switch (o[0]) {
                case 0:
                    if (o[3] && cur_rh[0][0] != o[3]) { [render setVertexBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[0][0] = o[3]; }
                    if (o[4] && cur_rh[0][1] != o[4]) { [render setVertexBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[0][1] = o[4]; }
                    cur_rvbuf_scratch = 0;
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
                CV_RESTORE
                render_dirty = 1;
                FP_COUNT(fp_rp);
                FP_ADD(fp_rp, o[3]);
                [render drawPrimitives:(MTLPrimitiveType)o[0] vertexStart:o[1] vertexCount:o[2] instanceCount:o[3] baseInstance:o[4]];
                if (visibility && visibility->started && o[2] && o[3]) visibility->drew_direct = true;
                break;
            case K_DRAW_INDEXED:
                if (len != 9 || !render) { ok = 0; break; }
                CV_RESTORE
                render_dirty = 1;
                FP_COUNT(fp_rp);
                FP_ADD(fp_rp, o[5]);
                [render drawIndexedPrimitives:(MTLPrimitiveType)o[0] indexCount:o[1]
                                    indexType:o[2] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                                  indexBuffer:OBJ(o[3]) indexBufferOffset:o[4]
                                instanceCount:o[5] baseVertex:(NSInteger)o[6] baseInstance:o[7]];
                if (visibility && visibility->started && o[1] && o[5]) visibility->drew_direct = true;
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
                // A 14th operand: blit options (1 the depth, 2 the stencil of a depth-stencil texture).
                if (len != 14 && len != 15) { ok = 0; break; }
                FP_COUNT(o[0] | 5);
                BLIT
                gt_pre[2]++;
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[2] sourceLevel:o[1] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toBuffer:OBJ(o[9]) destinationOffset:o[10]
               destinationBytesPerRow:o[11] destinationBytesPerImage:o[12]
                              options:len == 15 ? (MTLBlitOption)o[13] : depth_plane_option(OBJ(o[0]))];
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
                CV_RESTORE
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
            case K_DRAW_MESH: {
                if (len != 7 || !render) { ok = 0; break; }
                u64 dm_k = draw_mesh_seen++;
                u64 cv_render = cv_next;
                int cv_indexed = cv_next_indexed;
                cv_next = 0;
                cv_next_indexed = 0;
                FP_COUNT(fp_rp);
                FP_ADD(fp_rp, o[0] * o[1] * o[2]);
                render_dirty = 1;
                if (cv_render && cv_dm_at && cv_dm_at[dm_k] && cv_slot >= 0) {
                    u64 area = cv_dm_at[dm_k];
                    if (!cv_used_in_pass) {
                        [render useResource:cv_pool[cv_slot] usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                        cv_used_in_pass = 1;
                    }
                    pending_mesh_args = NULL;
                    if ((cv_lean ? cur_rpipe_bound : cv_bound) != cv_render) {
                        [render setRenderPipelineState:nbg_pick(cv_render)];
                        cur_rpipe_bound = cv_render;
                    }
                    cv_bound = cv_render;
                    if (cv_lean && cur_rvbuf_scratch) {
                        [render setVertexBufferOffset:area + 40 atIndex:2];
                    } else {
                        [render setVertexBuffer:scratch offset:area + 40 atIndex:2];
                        cur_rvbuf_scratch = 1;
                    }
                    cur_rtlab[0] = 0;
                    cur_rargs[0] = NULL;  // the twin replaced the title's vertex root arguments
                    if (cv_indexed) {
                        [render drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                            indexType:MTLIndexTypeUInt32
                                          indexBuffer:cv_pool[cv_slot]
                                    indexBufferOffset:0
                                       indirectBuffer:scratch
                                 indirectBufferOffset:area + 16];
                    } else {
                        [render drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:scratch indirectBufferOffset:area + 16];
                    }
                    if (gt_cur && gt_cur->kind == 1) gt_cur->calls++;
                    atomic_fetch_add(&cv_drawn, 1);
                    if (cv_indexed) atomic_fetch_add(&cv_drawn_idx, 1);
                    break;
                }
                if (cv_render) atomic_fetch_add(&cv_left, 1);
                CV_RESTORE
                [render drawMeshThreadgroups:MTLSizeMake(o[0], o[1], o[2])
                 threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(o[3], o[4], o[5])];
                break;
            }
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
                if (o[0] < 7) atomic_fetch_add(&amb_seen[o[0]], 1);
                if (o[0] == 4 && !o[2]) atomic_fetch_add(&amb_seen[7], 1);
                __unsafe_unretained id<MTLComputePipelineState> ap = ambient_pipeline(o[0]);
                if (!ap || !ambient_cells || !ambient_points || !o[4] || !o[5] || !o[6]) break;
                // VICTORY_AMBIENT_REUSE: which of the sharing twins this pass takes, if any.
                __unsafe_unretained id<MTLComputePipelineState> rp = nil;
                if (o[0] == 4) {
                    amb_kept_size = 0;
                    if (amb_re_raise && o[2] && o[8] >= 36 && ambient_reuse_now()) {
                        const uint32_t *ws = (const uint32_t *)(uintptr_t)o[7];  // AmbientSet: width, height at words 7, 8
                        if (ws[7] && ws[8] && ws[7] <= AMB_RE_W && ws[8] <= AMB_RE_H) {
                            rp = amb_re_raise;
                            amb_kept_size = (u64)ws[7] << 32 | ws[8];
                        }
                    }
                } else if (o[0] == 6 && amb_re_hold && ambient_shine && ambient_reuse_now()) {
                    id<MTLTexture> seen_depth = ambient_shine_depth();
                    if (amb_kept_size == ((u64)seen_depth.width << 32 | seen_depth.height)) rp = amb_re_hold;
                }
                static const MTLSize tgs[7] = {
                    {8, 4, 1}, {1, 1, 1}, {8, 4, 1}, {8, 2, 1}, {8, 8, 1}, {8, 8, 2}, {8, 8, 1}
                };
                COMPUTE
                if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [compute setComputePipelineState:rp ?: ap];
                RESET_COMPUTE_CACHE();
                [compute setBuffer:ambient_cells offset:0 atIndex:0];
                [compute setBuffer:ambient_points offset:0 atIndex:1];
                [compute setBytes:(const void *)(uintptr_t)o[7] length:o[8] atIndex:2];
                if (o[1]) [compute setTexture:OBJ(o[1]) atIndex:0];
                if (o[2]) [compute setTexture:OBJ(o[2]) atIndex:1];
                else if (o[0] == 6 && ambient_shine) [compute setTexture:ambient_shine_depth() atIndex:1];
                if (o[0] == 4 && o[2] && ambient_shine) ambient_keep_depth(OBJ(o[2]));
                if (o[3]) [compute setTexture:OBJ(o[3]) atIndex:2];
                if (rp) {
                    [compute setBuffer:amb_sky_kept offset:0 atIndex:4];
                    if (o[0] == 4 && amb_re_terms) {
                        // The half-size shades and sky search first, then the raise that takes them.
                        [compute setBuffer:amb_terms offset:0 atIndex:3];
                        [compute setComputePipelineState:amb_re_terms];
                        [compute dispatchThreadgroups:MTLSizeMake((o[4] + 1) / 2, (o[5] + 1) / 2, 1)
                                threadsPerThreadgroup:tgs[4]];
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [compute setComputePipelineState:rp];
                    }
                }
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
                int clear_counted = 0;  // GPU times: the title's clear counts as its work (set once the encoder is open)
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
                if (!clear_counted && gt_cur && gt_cur->kind == 0 && compute) { gt_cur->calls++; clear_counted = 1; }
                break;
            }
            case K_MESH_CV:
                if (len != 8) { ok = 0; break; }
                if (!o[0]) {
                    // A mesh draw whose pipeline has no twin made: it draws as mesh, and the next frames draw no twins.
                    cv_note_hold();
                    cv_next = 0;
                    cv_next_indexed = 0;
                    break;
                }
                cv_next = cv_live_now ? o[1] : 0;
                cv_next_indexed = (o[6] >> 32) != 0;
                break;
            case K_CHAIN:
                if (len != 4) { ok = 0; break; }
                cur_chain_tag = 1 + (unsigned)(o[0] & 3) * 4 + (unsigned)(o[1] & 3);
                break;
            case K_MESH_MERGE:
                // VICTORY_METAL_MESH_MERGE: read where its pass begins (the run planning); nothing to do here.
                if (len != 6) ok = 0;
                break;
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
        free(mmg_at);
        free(mmg_runs);
        free(cv_at);
        free(cv_dm_at);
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
#undef CV_RESTORE
#undef END_COMPUTE
#undef END_BLIT
#undef END_RENDER
#undef COMPUTE
#undef BLIT
#undef FLUSH_PRE_MFX
        if (!ok) {
            rf_unjoined_n = 0; rf_last_kind = -1;
            // The command buffer is never committed: give back the twin pool it took (left at ~0 it was lost for
            // good, and enough of these left every pass without a pool).
            if (cv_slot >= 0) cv_pool_serial[cv_slot] = 0;
            a->bad = at;
            if (rt_scratch_serial_slot) *rt_scratch_serial_slot = 0;
            if (visibility) {
                unsigned failed = visibility->requested - visibility->sealed;
                if (failed) shadow_visibility_report((struct visibility_stats){ .candidates = failed, .failed = failed });
                free(visibility);
            }
            pthread_mutex_unlock(&submit_lock);
            return 0;
        }
        if (reused_args) atomic_fetch_add(&render_args_reused, reused_args);
        os_unfair_lock_lock(&residency_lock);
        drain_pending_residency();
        release_wait_reap_locked();  // VICTORY_METAL_FREE_AFTER_COMMIT=2/3
        if (residency_dirty) {
            u64 rc0 = rs_on() ? now_ns() : 0;
            u64 began = commit_begin();
            [residency commit];
            if (keep_ms() || detach_on()) keep_resident();
            residency_dirty = 0;
            free_committed_locked();
            fm_note_rs_commit();
            if (rc0) { atomic_fetch_add(&rs_ns[2], now_ns() - rc0); atomic_fetch_add(&rs_n[2], 1); }
            commit_took(began, "submit");
        }
        if (heap_free_after_commit.count) [heap_free_after_commit removeAllObjects];  // VICTORY_METAL_RETIRE_HEAPS
        os_unfair_lock_unlock(&residency_lock);
        u64 serial = ++last_serial;
        if (scratch_slot >= 0) scratch_serial[scratch_slot] = serial;
        if (cv_slot >= 0) cv_pool_serial[cv_slot] = serial;
        if (cv_records || atomic_load(&cv_holds)) cv_report();
        if (tlab_slot >= 0) tlab_serial[tlab_slot] = serial;
        if (rt_scratch_serial_slot) *rt_scratch_serial_slot = serial;
        if (done_order_mode != 5 || done_order_diagnostics) [commands encodeSignalEvent:event value:serial];
        if (done_order_mode == 5) {
            [commands encodeSignalEvent:ring_ev[serial & 255] value:serial];
        }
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
        if (visibility) {
            shadow_visibility_attach(visibility, visibility_buffers, commands);
            unsigned lost = visibility->requested - visibility->sealed;
            if (lost) shadow_visibility_report((struct visibility_stats){ .candidates = lost, .lost = lost });
            free(visibility);
        }
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            hd_note(serial);  // in-order completion (VICTORY_METAL_DONE_ORDER)
            if (done_order_mode == 5) {  // a failed command buffer may not have reached its ring signal
                id<MTLSharedEvent> re = ring_ev[serial & 255];
                if (re && re.signaledValue < serial) re.signaledValue = serial;
            }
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
            if (ab_period() && done.status == MTLCommandBufferStatusCompleted && done.GPUEndTime > done.GPUStartTime
                && (done.GPUEndTime - done.GPUStartTime) < 60.0)
                atomic_fetch_add(&ab_gpu_ns, (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9));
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
            u64 to = done_order_mode == 1 ? atomic_load(&hd_contig) : serial;
            if (done_order_mode == 5) { u64 hc = atomic_load(&hd_contig), gc = gpu_contig(); to = hc > gc ? hc : gc; }
            u64 seen = atomic_load(completion_word);
            while (seen < to && !atomic_compare_exchange_weak(completion_word, &seen, to)) {}
        }];
        if (fm_on()) atomic_store(&fm_cb_commit_ns[serial % FM_CBS], now_ns());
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
        if (done_order_mode == 5) {
            // In-order completion from the ring events: wait for each serial not yet signalled, up to ours.
            u64 limit = t0 + a->timeout_ms * 1000000ull;
            for (;;) {
                u64 c = gpu_contig(), now = now_ns();
                if (c >= a->serial || now >= limit) break;
                [ring_ev[(c + 1) & 255] waitUntilSignaledValue:c + 1 timeoutMS:(limit - now) / 1000000ull + 1];
            }
            if (completion_word) {
                u64 c = gpu_contig(), seen = atomic_load(completion_word);
                while (seen < c && !atomic_compare_exchange_weak(completion_word, &seen, c)) {}
            }
        } else {
            [event waitUntilSignaledValue:a->serial timeoutMS:a->timeout_ms];
            static int early = -1;
            if (early < 0) { const char *e = getenv("VICTORY_METAL_COMPLETION_EARLY"); early = !(e && strcmp(e, "0") == 0); }
            if (completion_word && early && done_order_mode != 1 && event.signaledValue >= a->serial) {
                // Keep early shared-event signalling for the diagnostic modes.
                u64 sig = event.signaledValue, seen = atomic_load(completion_word);
                while (seen < sig && !atomic_compare_exchange_weak(completion_word, &seen, sig)) {}
            } else if (completion_word && getenv("VICTORY_METAL_COMPLETION_SPIN") == NULL) {
                // Wait for the completed handler without spinning on the completion word.
                u64 limit = t0 + a->timeout_ms * 1000000ull;
                while (atomic_load(completion_word) < a->serial && now_ns() < limit) usleep(30);
            }
        }
        a->done = done_order_mode == 1 ? atomic_load(&hd_contig) : done_order_mode == 5 ? gpu_contig() : event.signaledValue;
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

// VICTORY_METAL_RETIRE_HEAPS=1. An empty heap was taken out of the residency set and freed at once. Command buffers
// keep unretained references, and the GPU faults seen in the opening cutscene's streaming burst (cb 4084-4109 in
// vb5-nf-b and vb17-rf2-a: kIOGPUCommandBufferCallbackErrorPageFault; vb5-sc0-b: Invalid Resource on every command
// buffer in flight) each came as the buffer heaps' count changed. With the switch an empty heap leaves the pool at
// once (nothing new lands in it) but stays resident and alive until the GPU has passed the serial after the one being
// encoded (reap_heaps, at each submission); it is then taken out of the residency set and freed after the next
// residency commit.
static os_unfair_lock heap_grave_lock = OS_UNFAIR_LOCK_INIT;
static __strong id<MTLHeap> heap_grave[256];
static u64 heap_grave_serial[256];
static int heap_grave_n;
static _Atomic u64 heaps_retired;
static int retire_heaps_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("VICTORY_METAL_RETIRE_HEAPS"); on = e && strcmp(e, "0") != 0; }
    return on;
}
static void reap_heaps(void)
{
    if (!retire_heaps_on()) return;
    os_unfair_lock_lock(&heap_grave_lock);
    if (heap_grave_n) {
        u64 done = done_upto();
        int w = 0;
        for (int i = 0; i < heap_grave_n; i++) {
            if (heap_grave_serial[i] <= done) {
                fm_note_release(heap_grave[i]);
                os_unfair_lock_lock(&residency_lock);
                drain_pending_residency();
                [residency removeAllocation:heap_grave[i]];
                residency_dirty = 1;
                if (!heap_free_after_commit) heap_free_after_commit = [NSMutableArray new];
                [heap_free_after_commit addObject:heap_grave[i]];
                os_unfair_lock_unlock(&residency_lock);
                heap_grave[i] = nil;
            } else {
                if (w != i) { heap_grave[w] = heap_grave[i]; heap_grave_serial[w] = heap_grave_serial[i]; heap_grave[i] = nil; }
                w++;
            }
        }
        heap_grave_n = w;
    }
    os_unfair_lock_unlock(&heap_grave_lock);
}

// Bytes of empty heaps given back since the start (the governor's line, entry 20).
static _Atomic u64 pruned_bytes;
static void prune_heap_pool_locked(NSMutableArray<id<MTLHeap>> *pool, NSUInteger keep)
{
    if (!pool || pool.count <= keep) return;
    for (NSInteger k = (NSInteger)pool.count - 1; k >= 0 && pool.count > keep; k--) {
        id<MTLHeap> eh = pool[(NSUInteger)k];
        if (eh.usedSize == 0 && retire_heaps_on()) {
            os_unfair_lock_lock(&heap_grave_lock);
            int room = heap_grave_n < 256;
            if (room) {
                u64 serial = atomic_load_explicit(&last_serial, memory_order_relaxed) + 2;
                heap_grave[heap_grave_n] = eh; heap_grave_serial[heap_grave_n] = serial; heap_grave_n++;
                u64 nret = atomic_fetch_add(&heaps_retired, 1);
                if (nret < 20)
                    fprintf(stderr, "victory_metal: empty heap of %.0f MB retired until serial %llu (%d waiting)\n",
                            eh.size / 1048576.0, serial, heap_grave_n);
            }
            os_unfair_lock_unlock(&heap_grave_lock);
            if (room) [pool removeObjectAtIndex:(NSUInteger)k];
            continue;
        }
        if (eh.usedSize == 0) {
            fm_note_release(eh);
            atomic_fetch_add(&pruned_bytes, (u64)eh.size);
            if (!free_after_commit_on()) unresident(eh);
            else {
                os_unfair_lock_lock(&residency_lock);
                drain_pending_residency();
                [residency removeAllocation:eh];
                residency_dirty = 1;
                hold_until_commit_locked(eh);
                os_unfair_lock_unlock(&residency_lock);
            }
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
        u64 fm_t0 = fm_on() ? now_ns() : 0;
        id<MTLHeap> h = [device newHeapWithDescriptor:hd];
        if (h) {
            fm_note_made(h, fm_t0);
            make_resident(h);
            [pool addObject:h];
            t = [h newTextureWithDescriptor:d];
        }
    }
    os_unfair_lock_unlock(&tex_heap_lock);
    return t;
}

// VICTORY_METAL_STANDALONE_TEXTURES=1|2|3: textures the title feeds from its memory (1), render targets and
// shader-written textures (2), or both (3) get an allocation of their own instead of a slot in a texture heap. A heap
// slot keeps every byte of the texture that held it before (M1 Max readback, 5 Dec: 262144 of 262144 prior bytes),
// so a part that no upload or title write covers shows another texture; an allocation of its own starts as zeros.
static int standalone_texture(MTLTextureUsage usage)
{
    static dispatch_once_t once;
    static int mode;
    dispatch_once(&once, ^{
        const char *e = getenv("VICTORY_METAL_STANDALONE_TEXTURES");
        mode = e ? atoi(e) & 3 : 0;
        if (mode) fprintf(stderr, "victory_metal: standalone texture allocations (mode %d)\n", mode);
    });
    const int target = (usage & (MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite)) != 0;
    return (mode & (target ? 2 : 1)) != 0;
}

// VICTORY_METAL_RESIDENCY_NOW=1|2 (off by default): a new standalone texture is committed to the residency set as it
// is made (2: and the set's residency is requested again) instead of at the next submit. Descriptor-heap slots are
// written in place as the title writes them, so work already committed can reach a texture made after it was
// committed (6 Dec, vb72-beach-nbgab: a page fault inside a live 1024x1024 BC7 texture, in the opening streaming
// burst); this tests whether that work then finds it resident.
static int residency_now(void)
{
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("VICTORY_METAL_RESIDENCY_NOW");
        int m = e ? atoi(e) : 0;
        if (m < 0 || m > 2) m = 0;
        if (m) fprintf(stderr, "victory_metal: VICTORY_METAL_RESIDENCY_NOW=%d: new textures are committed to the residency set as they are made%s\n",
                       m, m == 2 ? ", and its residency is requested again" : "");
        mode = m;
    }
    return mode;
}
static void commit_texture_now(void)
{
    int mode = residency_now();
    if (!mode) return;
    os_unfair_lock_lock(&residency_lock);
    drain_pending_residency();
    if (residency_dirty) {
        [residency commit];
        residency_dirty = 0;
        free_committed_locked();
        fm_note_rs_commit();
    }
    if (mode == 2) [residency requestResidency];
    os_unfair_lock_unlock(&residency_lock);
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
        u64 fm_t0 = fm_on() ? now_ns() : 0;
        if (a->storage == MTLStorageModePrivate && !standalone_texture(d.usage)) {
            t = alloc_private_texture(d);
            pooled = (t != nil);
        }
        if (!t) t = [device newTextureWithDescriptor:d];
        if (!t) return 0;
        fm_note_made(t, fm_t0);
        if (!pooled) { make_resident(t); commit_texture_now(); atomic_fetch_add(&mem_tex, (long long)t.allocatedSize); }
        a->resource_id = t.gpuResourceID._impl;
        note_texture_id(a->resource_id);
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
        note_texture_id(a->resource_id);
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
        note_texture_id(a->resource_id);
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
        u64 fm_t0 = fm_on() ? now_ns() : 0;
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
                    u64 fm_t0h = fm_on() ? now_ns() : 0;
                    id<MTLHeap> h = [device newHeapWithDescriptor:hd];
                    if (h) {
                        fm_note_made(h, fm_t0h);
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
        fm_note_made(b, fm_t0);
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
    char line[4096]; int n = snprintf(line, sizeof line, "victory_metal: cpu in calls (5 s):");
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
    n += snprintf(line + n, sizeof line - n, " | dispatches %llu barriers sent %llu skipped %llu render barriers %llu at a pipeline change %llu",
                  atomic_exchange(&disp_n, 0), atomic_exchange(&bar_sent, 0), atomic_exchange(&bar_skipped, 0),
                  atomic_exchange(&rbar_sent, 0), atomic_exchange(&bar_auto, 0));
    u64 reused_args = atomic_exchange(&render_args_reused, 0);
    if (reused_args)
        n += snprintf(line + n, sizeof line - n, " | reused render args %llu", reused_args);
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
sh "$fg_dir/emit.sh" tail >>"$fg_source"
/usr/bin/clang -arch x86_64 -mmacosx-version-min=15.0 -O2 -g -fobjc-arc -fvisibility=hidden \
    -Wall -Wno-unused-function -dynamiclib -install_name @rpath/victory_metal.so -o "$so" \
    -x objective-c "$fg_source" -framework Metal -framework QuartzCore -framework Foundation -framework ImageIO -framework CoreGraphics -framework AppKit -weak_framework MetalFX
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
