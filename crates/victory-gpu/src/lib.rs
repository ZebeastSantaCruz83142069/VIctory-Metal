//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees, `external` host
//! libraries recording into title lists. Planned:
//! `present` (swap chain).

// mac: `VICTORY_AB`, one switch flipped while the game runs; plain std,
// so its tests run everywhere.
// Condition variable waits a lost wake cannot hold forever (VICTORY_CV_SLICES; from the
// VIctory-macOS M1 Max work). Plain std, so its tests run everywhere.
pub mod cv;
#[cfg(windows)]
mod cv_cache;
mod ab;
#[cfg(windows)]
mod ambient;
#[cfg(windows)]
mod ambient_estimate;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ambient_estimate_set;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ambient_set;
#[cfg(windows)]
mod alias;
// mac: `VICTORY_ALPHA_LIGHT=0|<scale>`, off by default.
#[cfg(windows)]
mod alpha_light;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod alpha_light_set;
// mac: stage 2's GPU side (`VICTORY_ALIAS_PHYSICAL=gpu`).
#[cfg(windows)]
mod alias_physical;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod alias_plan;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod batch;
#[cfg(windows)]
mod bindless;
// mac (`VICTORY_METAL_RT`): the title's calls into its ray-tracing structure builder, observed.
#[cfg(windows)]
pub mod bvh;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(any(windows, test))]
mod caption;
#[cfg(any(windows, test))]
mod census_fast;
#[cfg(any(windows, test))]
mod census_maps;
#[cfg(windows)]
mod composite;
#[cfg(windows)]
mod compute;
pub mod console;
// mac: `VICTORY_COPY_BACK_RACE_COUNT=1`, a count only; plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod copy_back_race;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
// mac: `VICTORY_HEAP_PROFILE=1`, a diagnostic: who holds our own heap.
pub mod heapprof;
// mac: `VICTORY_DEPTH_TOUCH_LOG=1`, log only.
mod depth_touch;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
// mac: `VICTORY_MASK_COUNT=1`, log only.
mod mask_count;
// mac: `VICTORY_RENDER_SIZE_LOG=1`, log only; plain std, so its tests run
// everywhere.
mod render_size;
// mac (`VICTORY_METAL_RT`): the title's descriptions of its ray-tracing structures, read at its calls.
#[cfg(windows)]
mod rt;
// mac: `VICTORY_EXPOSURE_REALTIME`; plain std, so its tests run everywhere.
mod exposure_rate;
// The defaults of the switches that name the title's shader programs: the
// title profile's.
pub mod title_defaults;
#[cfg(windows)]
pub mod external;
pub mod fence;
// mac: plain std, so its tests run everywhere.
#[cfg(windows)]
mod heap_worker;
#[cfg(any(windows, test))]
mod flights;
// mac: `VICTORY_FLICKER_WATCH`; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod flicker;
// mac: `VICTORY_PLACED_AT_ONCE=read`; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod placed_read;
pub mod frame;
mod hold;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod indirect;
pub mod list;
#[cfg(all(windows, test))]
mod list_bench;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod native_metal;
// mac: the recorder's `format reads` reason, worked out per bind
// (`VICTORY_METAL_TYPED`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod native_format_reads;
// mac: where the recorder's value writes go and what became of the buffer
// over it; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod native_write_dests;
#[cfg(windows)]
pub(crate) mod metal;
// Streamed mip levels on the card only, under handles (`VICTORY_MIPS_ON_CARD`).
pub mod mips;
// mac: the settings menu's panel and what it changes while the title runs; plain std, so their tests run everywhere.
pub mod live;
pub mod overlay;

/// mac, diagnostics (`VICTORY_METAL_HITCH_STACKS`): has `dump` called while
/// a frame is overdue on the native Metal backend (`metal::watch_hitches`).
#[cfg(windows)]
pub fn watch_hitches(dump: fn()) {
    metal::watch_hitches(dump);
}
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod placement;
#[cfg(windows)]
mod primitive;
// mac: a sampling profile of the process's threads (`VICTORY_PROFILE`).
pub mod profile;
pub mod query;
pub mod queue;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod physical_runs;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ranges;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ray_skip;
// Its rules are plain std, so their tests run everywhere.
#[cfg(any(windows, test))]
mod uav_watch;
// mac: `VICTORY_SHADER_NAMES=1`, log only; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod shader_names;
#[cfg(any(windows, test))]
mod recent;
// Its rules are plain std, so their tests run everywhere.
#[cfg(any(windows, test))]
mod release_copies;
// The capture format is plain std: read, and tested, everywhere.
pub mod replay;
pub mod resource;
pub mod root;
/// mac: the title's write-combined heap committed as it is used.
#[cfg(windows)]
pub mod wcdemand;
/// mac: ranges the title declared final (`VICTORY_FINAL_RANGES`),
/// and the streamed chunks that are (`VICTORY_STREAM_CENSUS` counts them).
#[cfg(windows)]
pub mod finals;
#[cfg(windows)]
pub mod streamed;
/// mac: the layer's allocator in the title's pager's place
/// (`VICTORY_PAGER_ARENA`).
#[cfg(windows)]
pub mod pager;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
mod shader_ab;
mod stream_times;
/// mac: replacement shaders in place of a named program's
/// translation (`VICTORY_SHADER_REPLACE`).
#[cfg(any(windows, test))]
mod shader_replace;
#[cfg(windows)]
mod shadow;
#[cfg(any(windows, test))]
mod copy_back_spans;
#[cfg(any(windows, test))]
mod snapshot_spans;
pub mod signature;
// mac: the serial path's clocks, log only;
// plain std, so its tests run everywhere.
mod serial_clocks;
// mac: the lists' slot steps, counted, and `VICTORY_SLOT_STEPS`.
#[cfg(any(windows, test))]
mod slot_steps;
// The copies into host copies, counted, and
// `VICTORY_NMT_COPIES`; plain std, so its tests
// run everywhere.
#[cfg(any(windows, test))]
mod nmt_copies;
// The texture refreshes and the eviction pass, split and
// paced (`VICTORY_NMT_TEX`, `notes/prep-nmt-tex.md`); plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod nmt_tex;
// Fewer guarded pages, and the title's write faults
// counted by what holds the page (`VICTORY_NMT_PAGES`,
// `notes/prep-nmt-pages.md`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod nmt_pages;
// mac: three cuts of the preparing at the cell (`VICTORY_PREP_FLUSH`,
// `VICTORY_PREP_NULLS`, `VICTORY_PREP_GATHER`, `notes/prep-cut.md`), and
// their line; plain std, so its tests run everywhere.
mod prep_cut;
mod mac_switches;
// mac (prep115): the read and write marks' switches (`VICTORY_READ_MARKS`,
// `VICTORY_WRITE_MARKS`) and the read marks the host sets; plain std, so
// its tests run everywhere.
#[cfg(any(windows, test))]
mod marks;
mod memory_kinds;
mod sync_census;
mod switch;
#[cfg(windows)]
mod tdr;
mod wait_probe;
mod whole_changed;
mod hot_pages;
// Its rules are plain std, so their tests run everywhere.
#[cfg(any(windows, test))]
mod texback;
#[cfg(windows)]
mod texture;
// mac: stage 2's tile plan (`VICTORY_ALIAS_PHYSICAL`); plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod tile_plan;
#[cfg(windows)]
mod twin;
// mac: stage 2's verify mode (`VICTORY_ALIAS_PHYSICAL=verify`): the compare
// over the tile plan in plain std, so its tests run everywhere; the hooks on
// Windows.
#[cfg(any(windows, test))]
mod verify_plan;
// mac: title ranges carved out of aliasing for withheld writes
// (`VICTORY_WITHHELD_COPIES`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod carve_set;
// mac: stage 2's one-range rule (one GPU range per physical page while views
// reach it); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod one_range;
#[cfg(windows)]
mod alias_verify;
#[cfg(windows)]
mod watch;
// mac: exceptions by kind and by the instruction that took them (`VICTORY_METAL_EXCEPTIONS`).
mod exception_sites;
#[cfg(windows)]
mod widened;
// Whether the host opens heaps over process memory (ignored by default).
#[cfg(all(windows, test))]
mod inplace_probe;
// mac: whether a reserved buffer tiled from CPU-visible memory is that
// memory, and the nearest alternatives (ignored by default).
#[cfg(all(windows, test))]
mod tile_probe;

/// mac: the title's descriptor stores report the slots they write
/// (`VICTORY_HEAP_REPORTS`, `descriptor::reports`): what the launcher and
/// the import resolver need of it.
#[cfg(windows)]
pub mod heap_reports {
    pub use crate::descriptor::reports::{MARKS_LEN, Mode, hooked, import, marks_address, mode, wanted};
}

#[cfg(all(windows, feature = "diagnostics"))]
pub use copystat::CountingAlloc;
#[cfg(windows)]
pub use alias::{
    alias_region, committed as alias_committed, enabled as alias_buffers, unalias_region,
    uncommitted as alias_uncommitted,
};
// mac: in every build (`VICTORY_ALIAS_PHYSICAL=cpu`).
#[cfg(windows)]
pub use alias::{MetalPhysicalHeap, PhysicalHeap, metal_detach_view, metal_physical_heaps, physical_heap};

/// Registers a direct-mapped Metal physical-page reservation `[base, base + len)`
/// with the write watch so vetting needs no `VirtualQuery` syscalls.
#[cfg(windows)]
pub fn metal_physical_reserved(base: usize, len: usize) {
    watch::metal_physical_reserved(base, len);
}

/// The Mac's mouse and trackpad as the Metal bridge sees them (`VICTORY_MOUSE_PAD`,
/// `VICTORY_TRACKPAD_PRESSURE`, which nothing reads now): input's mouse look polls it. `None` without a Metal backend made, or until its
/// window's monitor is in.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalMouse {
    /// Relative motion in points since the last poll (right and down positive).
    pub dx: f64,
    pub dy: f64,
    pub scroll_y: f64,
    /// Held or pressed since the last poll: bit 0 left, 1 right, 2 middle.
    pub buttons: u32,
    pub captured: bool,
    /// The click held: its Force Touch pressure 0..1 and stage, once it had a pressure event.
    pub pressure: Option<(f64, u32)>,
    /// The click held came from a pressure device (a Force Touch trackpad, not a plain mouse).
    pub pressure_device: bool,
}

#[cfg(windows)]
pub fn metal_poll_mouse() -> Option<MetalMouse> {
    // Said once each: why the mouse has no answer yet, and when it first has one.
    static SAID: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let say = |bit: u8, what: &str| {
        if SAID.fetch_or(bit, std::sync::atomic::Ordering::Relaxed) & bit == 0 {
            tracing::info!("mouse look: {what}");
        }
    };
    let Some(m) = metal::made() else {
        say(1, "no Metal backend made yet");
        return None;
    };
    let Some(a) = m.poll_mouse() else {
        say(2, "the bridge's window monitor is not in yet");
        return None;
    };
    say(4, "the bridge answers");
    Some(MetalMouse {
        dx: a.dx,
        dy: a.dy,
        scroll_y: a.scroll_y,
        buttons: a.buttons as u32,
        captured: a.captured != 0,
        pressure: (a.pressure_seen != 0).then_some((a.pressure, a.stage as u32)),
        pressure_device: a.pressure_capable != 0,
    })
}

/// Removes the direct-mapped Metal physical-page reservation starting at `base`.
#[cfg(windows)]
pub fn metal_physical_released(base: usize) {
    watch::metal_physical_released(base);
}
#[cfg(windows)]
pub use host::{MeshSupport, host_mesh_support, on_failure};
#[cfg(windows)]
pub use physical_runs::{
    mapped as physical_mapped, mapped_metal as physical_mapped_metal, unmapped as physical_unmapped,
};

/// Wraps committed title memory `[at, at + len)` for Metal (`VICTORY_GPU=metal`).
#[cfg(windows)]
pub fn title_memory_committed(at: usize, len: usize) {
    if metal::on() && at != 0 {
        metal::memory::wrap(at, len);
    }
}

/// Unwraps title memory `[at, at + len)` before it is freed or unmapped under Metal.
#[cfg(windows)]
pub fn metal_memory_unmapping(at: usize, len: usize) {
    if metal::on() && at != 0 {
        metal::memory::unwrap(at, len);
    }
}

/// Defers the GPU wait when unmapping an XMem view backed by a `MetalPhysicalHeap`.
#[cfg(windows)]
pub fn metal_memory_unmapping_physical(at: usize, len: usize) -> Option<u64> {
    if metal::on() && at != 0 {
        metal::memory::unwrap_deferred(at, len)
    } else {
        None
    }
}

/// `VICTORY_WATCH_STRIPES`: whether XMem gives the
/// remap and alias notices of a range it maps over a direct Metal
/// reservation once for the range, not once a view.
#[cfg(windows)]
pub fn remaps_together() -> bool {
    watch::tracks_together()
}

/// Whether the views of one unmap are released
/// together (`VICTORY_METAL_UNMAP_BATCH`, [`metal_memory_unmapping_physical_batch`]).
#[cfg(windows)]
pub fn metal_unmap_batch() -> bool {
    metal::on() && metal::memory::unmap_batch()
}

/// [`metal_memory_unmapping_physical`] of every view `(start, length)` of one
/// unmap in one hold of the wraps' locks: the serial to wait for, if any.
#[cfg(windows)]
pub fn metal_memory_unmapping_physical_batch(ranges: &[(usize, usize)]) -> Option<u64> {
    if metal::on() && !ranges.is_empty() {
        metal::memory::unwrap_deferred_batch(ranges)
    } else {
        None
    }
}

/// Waits until the Metal GPU has finished `serial` (no-op when Metal is off).
#[cfg(windows)]
pub fn metal_wait_serial(serial: u64) {
    if metal::on() && serial != 0 {
        metal::memory::wait_for_serial(serial);
    }
}
// mac: stage 2's counts (`notes/alias-physical-design.md`, I0).
#[cfg(windows)]
pub use physical_runs::{
    counting as physical_counts, mapped_in as physical_mapped_in,
    pages_changed as physical_pages_changed, reserved as physical_reserved,
    section as physical_section, shown_changed as physical_shown_changed,
    shown_delta as physical_shown_delta, tally_call as physical_tally_call,
    view_remap_retried as physical_view_remap_retried,
};
// mac: stage 2's GPU side (`notes/alias-physical-design.md`, I3b).
#[cfg(windows)]
pub use alias_physical::{
    flush_now as alias_physical_flush_now, mapped as alias_physical_mapped,
    reserved as alias_physical_reserved, tile_at as alias_physical_tile_at,
    unmapped as alias_physical_unmapped,
};
#[cfg(windows)]
pub use physical_runs::gpu_mode as physical_gpu_mode;
// mac: the alias pool's reservation and pages (`metal::poolheap`).
#[cfg(windows)]
pub use metal::poolheap::{
    LAZY_PAGES as ALIAS_POOL_LAZY_PAGES, MappedPages as AliasPoolPages, lazy_section as alias_pool_lazy_section,
    mapped_pages_from as alias_pool_pages_from, reservation as alias_pool_reservation,
};
// mac: `VICTORY_MEMORY_KINDS`.
pub use memory_kinds::{on as memory_kinds, region as memory_kind_region};
#[cfg(windows)]
pub use native_metal::{
    on as native_metal_on, private_committed as native_private_committed, private_released as native_private_released,
    section_dropped as native_section_dropped, section_made as native_section_made,
};
#[cfg(windows)]
pub use watch::{
    Writing as KernelWrite, fault_tracking, rosetta, stores_need_patching, title_memory_aliased,
    title_memory_aliased_many, title_memory_remapped, title_memory_written_pages, writing as kernel_will_write,
};

/// [`shader_cache::under_wine`], asked once: it looks `wine_get_version` up
/// in ntdll, which takes Wine's loader lock, and draws ask it per descriptor,
/// barrier and heap write. Not in `shader_cache`, whose bytes key the
/// translation caches.
#[cfg(windows)]
pub(crate) fn under_wine() -> bool {
    static WINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WINE.get_or_init(shader_cache::under_wine)
}

/// A whole file, read without asking for its size or other metadata.
/// `std::fs::read` and `read_to_end` call `File::metadata()`, which Wine
/// answers with `NtQueryVolumeInformationFile`: an ioctl to its mount
/// manager whose completion runs as a system APC inside Wine's virtual
/// memory lock. Under Rosetta a thread was paused there by SIGUSR1 with
/// the lock held, and every other thread then waited on it for good.
/// The shader cache read files this way on the pipeline workers.
pub fn read_file(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut out = Vec::new();
    let mut chunk = vec![0u8; 1 << 16];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => return Ok(out),
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

#[cfg(windows)]
pub use victory_pipeline::make_dir;

/// Promotes the calling macOS thread to `QOS_CLASS_USER_INTERACTIVE` (and
/// optionally Mach real-time `THREAD_TIME_CONSTRAINT_POLICY`) via the Metal
/// Unix bridge so real-time audio threads stay on performance cores.
#[cfg(windows)]
pub fn promote_current_thread_qos(realtime: bool) -> (bool, i32, i64, i64) {
    metal::bridge::promote_current_thread_qos(realtime)
}

#[cfg(test)]
mod read_file_tests {
    #[test]
    fn whole_files_come_back_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        for len in [0usize, 1, 65_535, 65_536, 65_537, 300_000] {
            let path = dir.path().join(format!("f{len}"));
            let data: Vec<u8> = (0..len).map(|i| (i * 7) as u8).collect();
            std::fs::write(&path, &data).unwrap();
            assert_eq!(super::read_file(&path).unwrap(), data, "{len} bytes");
        }
        assert!(super::read_file(&dir.path().join("missing")).is_err());
    }
}
