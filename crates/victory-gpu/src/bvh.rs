//! mac (`VICTORY_METAL_RT=1`): the console's ray-tracing structure
//! builder (`XboxBvhBuilder.dll`) at its API boundary: the title's calls into it, hooked at
//! The title's imports (`apps/victory` places them).
//!
//! The DLL's prebuild, build, rehydrate and copy are still called when the host has ray
//! tracing, and the title's structure memory does not become the layer's: the
//! hooks observe (the roadmap's *beside* mode, `docs/metal/ray-tracing-roadmap.md` 2.6): each
//! calls the DLL's own function as the title's import was bound, so the console's structures
//! are built as without the switch, and the layer reads the same description for a Metal
//! structure of its own. The title's two structure-memory functions are not detoured: a Metal
//! structure is an object with no address in a buffer, so the title's memory stays the
//! title's. The four imports are placed together or not at all (`apps/victory`,
//! `bvh_builder`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// The bytes of an index buffer in the console's
/// packed format (DXGI format 53 in a geometry description), at `ib`, as the builder's
/// triangle loaders read it (`ReloadTriangles.ll`, `LoadTriangles.ll`): a 12-byte header whose
/// first dword's low 17 bits count 16-byte block records after it, then a dword per triangle
/// (the second header dword counts them), then 16-bit indices, which a block record places at
/// up to 2 x 0x1FFFF bytes and a triangle's dword up to 254 bytes further. The end is taken
/// from the block records (all of them read); 0 if the header cannot be read. Title memory is
/// read where it is, not from a system copy of a piece's address.
pub(crate) fn packed_indices(ib: u64) -> u64 {
    let (Some(d0), Some(d1)) = (crate::rt::read::<u32>(ib), crate::rt::read::<u32>(ib + 4)) else {
        return 0;
    };
    let blocks = u64::from(d0 & 0x1FFFF);
    let mut records = vec![0u8; (blocks * 16) as usize];
    if records.is_empty() || crate::host::read_into((ib + 12) as *const u8, &mut records) {
        packed_indices_len(d0, d1, &records)
    } else {
        // The records could not be read: the furthest placement falls back
        // to the format's maximum.
        packed_indices_len(d0, d1, &[])
    }
}

/// The header and block-record arithmetic of [`packed_indices`], pure: the length of a
/// packed index buffer with header dwords `d0`, `d1` and its block records read (empty where
/// there are none or they could not be read, in which case the furthest placement is the
/// format's maximum).
fn packed_indices_len(d0: u32, d1: u32, records: &[u8]) -> u64 {
    let blocks = u64::from(d0 & 0x1FFFF);
    let triangles = 12 + 16 * blocks;
    let indices = triangles + 4 * u64::from(d1);
    let mut furthest = 0u64;
    for r in records.chunks_exact(16) {
        let x = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
        let y = u32::from_le_bytes([r[4], r[5], r[6], r[7]]);
        furthest = furthest.max(u64::from(((x << 2) & 0x1_0000) | (y & 0xFFFF)));
    }
    if records.is_empty() {
        furthest = 0x1FFFF;
    }
    indices + 2 * furthest + 256 + 4
}

/// Set once the four are in place.
static HOOKED: AtomicBool = AtomicBool::new(false);

/// The DLL's four functions as the title's imports were bound: prebuild, build, rehydrate,
/// copy.
static CONSOLE: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];

/// Whether the hooks are wanted: `VICTORY_METAL_RT=1` with the builder running
/// (`VICTORY_BVH_BUILDER=1`) on the Metal backend.
pub fn wanted() -> bool {
    crate::mac_switches::metal_rt() && crate::metal::on()
}

/// Whether the calls are hooked: only then are Metal structures built.
pub(crate) fn hooked() -> bool {
    HOOKED.load(Ordering::Relaxed)
}

/// The DLL's function `which` of [`CONSOLE`].
fn console(which: usize) -> usize {
    CONSOLE[which].load(Ordering::Acquire)
}

/// Beside `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo(inputs, stream,
/// info)`: the DLL answers `info` (result, scratch and update scratch sizes, 24 bytes), as
/// The title's structure memory is the console's; the inputs are read for the counts of what
/// a build would refuse (`crate::rt`).
pub extern "system" fn prebuild(this: usize, inputs: *const u8, stream: *const u8, info: *mut u8) {
    // SAFETY: the DLL's function as the title's import was bound (set before any call reaches
    // this hook), called as the title calls it.
    let dll: extern "system" fn(usize, *const u8, *const u8, *mut u8) = unsafe { std::mem::transmute(console(0)) };
    // `VICTORY_METAL_RT=only`: the DLL is not asked; the title is told Metal's sizes.
    // `VICTORY_METAL_RT_PREBUILD=console` (a diagnostic for `only`): the DLL answers the prebuild, as beside
    // it, and nothing else of it is called: what the title does with the console's sizes and Metal's structures.
    static CONSOLE_SIZES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let console_sizes = *CONSOLE_SIZES.get_or_init(|| {
        let on = crate::mac_switches::metal_rt_only() && std::env::var("VICTORY_METAL_RT_PREBUILD").is_ok_and(|v| v.trim() == "console");
        if on {
            tracing::warn!("VICTORY_METAL_RT_PREBUILD=console: the console builder answers the prebuilds; its other functions are not called");
        }
        on
    });
    if crate::mac_switches::metal_rt_only() && !console_sizes {
        let sizes = crate::rt::prebuild(inputs as u64, stream as u64);
        if !info.is_null() {
            // SAFETY: the title's 24 bytes for the answer, as the DLL writes them.
            unsafe { info.cast::<[u64; 3]>().write_unaligned(sizes) };
        }
        return;
    }
    dll(this, inputs, stream, info);
    crate::rt::prebuild_seen(inputs as u64, stream as u64);
    // Beside the DLL: its answer and Metal's for the same inputs, summed for the counters' line.
    if (crate::mac_switches::metal_rt_sizes() || console_sizes) && !info.is_null() {
        // SAFETY: the 24 bytes the DLL just answered.
        let console = unsafe { info.cast::<[u64; 3]>().read_unaligned() };
        crate::rt::prebuild_compared(inputs as u64, console);
    }
}

/// Beside `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X(list, count,
/// descs)`: the DLL records its builds, then the layer reads the same descriptions and
/// records Metal builds on the same list (`crate::rt`, `crate::metal::rt`).
pub extern "system" fn build(this: usize, list: usize, count: u32, descs: *const u8) {
    // SAFETY: as in `prebuild`.
    let dll: extern "system" fn(usize, usize, u32, *const u8) = unsafe { std::mem::transmute(console(1)) };
    if !crate::mac_switches::metal_rt_only() {
        dll(this, list, count, descs);
    }
    crate::rt::built(list, count, descs);
}

/// Beside `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X(list, count,
/// descs, cpu addresses of the sources)`: the DLL's HRESULT is the title's answer; the layer
/// builds Metal structures from the descriptions' inputs.
pub extern "system" fn rehydrate(this: usize, list: usize, count: u32, descs: *const u8, cpu: *const u64) -> i32 {
    // SAFETY: as in `prebuild`.
    let dll: extern "system" fn(usize, usize, u32, *const u8, *const u64) -> i32 = unsafe { std::mem::transmute(console(2)) };
    // `only`: the DLL's rehydrate is not called; its answer is success (S_OK).
    // `VICTORY_METAL_RT_REHYDRATE_FIRST=1` (a diagnostic, beside the builder): the descriptions are read and the
    // Metal builds recorded ahead of the DLL's call, as `only` reads them: what the DLL's call does to them.
    static FIRST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let first = *FIRST.get_or_init(|| std::env::var("VICTORY_METAL_RT_REHYDRATE_FIRST").is_ok_and(|v| v.trim() == "1"));
    if first && !crate::mac_switches::metal_rt_only() {
        crate::rt::rehydrated(list, count, descs);
        return dll(this, list, count, descs, cpu);
    }
    let answer = if crate::mac_switches::metal_rt_only() { 0 } else { dll(this, list, count, descs, cpu) };
    REHYDRATE_ANSWERS[0].fetch_add(1, Ordering::Relaxed);
    if answer != 0 {
        REHYDRATE_ANSWERS[1].fetch_add(1, Ordering::Relaxed);
        REHYDRATE_ANSWERS[2].store(answer as u32 as usize, Ordering::Relaxed);
    }
    crate::rt::rehydrated(list, count, descs);
    answer
}

/// Beside `XboxBvhBuilder::CopyRaytracingAccelerationStructure(list, destination, source,
/// mode)` (the title compacts with it): the destination names the source's Metal structure.
pub extern "system" fn copy(this: usize, list: usize, dest: u64, source: u64, mode: u32) {
    // SAFETY: as in `prebuild`.
    let dll: extern "system" fn(usize, usize, u64, u64, u32) = unsafe { std::mem::transmute(console(3)) };
    if !crate::mac_switches::metal_rt_only() {
        dll(this, list, dest, source, mode);
    }
    crate::rt::copied(list, dest, source, mode);
}

/// The rehydrate calls' answers since the start: calls, those the DLL did not answer with success, and
/// the last such answer (for the counters' line: `only` answers success to all).
static REHYDRATE_ANSWERS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

pub(crate) fn rehydrate_answers() -> [usize; 3] {
    std::array::from_fn(|i| REHYDRATE_ANSWERS[i].load(Ordering::Relaxed))
}

/// Whether the title's two functions of structure memory are to be observed
/// (`VICTORY_METAL_RT_FREE=1`): `apps/victory` detours them before the title runs.
pub fn frees_wanted() -> bool {
    crate::mac_switches::metal_rt_free()
}

/// The title's `g_mem_bvh_arena_q`, in the image (0: not known).
static ARENA: AtomicUsize = AtomicUsize::new(0);

/// The address of the title's `g_mem_bvh_arena_q`.
pub fn arena_at(global: usize) {
    ARENA.store(global, Ordering::Release);
}

/// The title's allocation-failure counts of structure memory
/// (`g_mem_bvh_alloc_fail_count_q`, two qwords), in the image (0: not known for this build).
static FAILURES: AtomicUsize = AtomicUsize::new(0);

pub fn alloc_failures_at(at: usize) {
    FAILURES.store(at, Ordering::Release);
}

/// The title's count of failed allocations of structure memory since its start (the larger of
/// its two qwords); `None` where not known.
pub(crate) fn alloc_failures() -> Option<u64> {
    let at = FAILURES.load(Ordering::Acquire) as u64;
    if at == 0 {
        return None;
    }
    Some(crate::rt::read::<u64>(at)?.max(crate::rt::read::<u64>(at + 8)?))
}

/// The title's arena object and its vtable entry at `slot`; `None` without one (not known for
/// this build, none made yet, or after the device's end).
fn arena_entry(slot: u64) -> Option<(u64, u64)> {
    let global = ARENA.load(Ordering::Acquire) as u64;
    let arena = crate::rt::read::<u64>(global).filter(|&a| a != 0)?;
    let entry = crate::rt::read::<u64>(crate::rt::read::<u64>(arena)? + slot).filter(|&f| f != 0)?;
    Some((arena, entry))
}

/// The size of the range the title's structure arena handed out at `at` (on its 256 bytes), 0
/// for an address it did not hand out or without an arena. By the allocator's own size entry
/// (its vtable's +0x48, (this, address)), which takes a lock of the title's: call it with no
/// lock of the layer held.
pub(crate) fn handed_out(at: u64) -> u64 {
    let Some((arena, entry)) = arena_entry(0x48) else { return 0 };
    // SAFETY: the title's allocator's size entry, called as the title calls it.
    let size: extern "system" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(entry as usize) };
    size(arena, at)
}

/// Whether `at` lies in the title's structure arena's block (its vtable's +0xC0, (this,
/// address), what `xmem_free_bvh` asks); false without an arena. A title lock, as
/// [`handed_out`].
pub(crate) fn in_arena(at: u64) -> bool {
    let Some((arena, entry)) = arena_entry(0xC0) else { return false };
    // SAFETY: the title's allocator's owns entry, called as `xmem_free_bvh` calls it.
    let owns: extern "system" fn(u64, u64) -> u8 = unsafe { std::mem::transmute(entry as usize) };
    owns(arena, at) != 0
}

/// Beside `xmem_alloc_wc_256_or_break(size)`, which returned `at`: a block of the title's
/// structure memory, remembered with its size so that its free ends what is named in it.
/// The block is not a buffer of the layer's: it stays the title's.
pub fn structure_block(at: u64, size: u64) {
    crate::metal::rt::block(at, size);
}

/// Beside `xmem_free_bvh(memory)`, ahead of the title's own function: the Metal structures
/// named in the memory given back end (`crate::metal::rt::freed`).
pub fn structure_freed(at: u64) {
    crate::metal::rt::freed(at);
}

/// The hooks are in place (`apps/victory` wrote the title's imports); `console` is what each
/// import was bound to (prebuild, build, rehydrate, copy), which every hook calls.
pub fn now_hooked(console: [usize; 4]) {
    for (slot, entry) in CONSOLE.iter().zip(console) {
        slot.store(entry, Ordering::Release);
    }
    HOOKED.store(true, Ordering::Release);
    if crate::mac_switches::metal_rt_only() {
        tracing::info!("VICTORY_METAL_RT=only: the title's calls into the ray-tracing structure builder are taken (prebuild, build, rehydrate, copy); the builder's own functions are not called");
    } else {
        tracing::info!(
            "VICTORY_METAL_RT=1: the title's calls into the ray-tracing structure builder are observed (prebuild, build, \
             rehydrate, copy); the builder's own functions still run"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::packed_indices_len;

    /// A 16-byte block record: `x` and `y` as the loaders read them.
    fn record(x: u32, y: u32) -> [u8; 16] {
        let mut r = [0u8; 16];
        r[0..4].copy_from_slice(&x.to_le_bytes());
        r[4..8].copy_from_slice(&y.to_le_bytes());
        r
    }

    /// A packed index buffer the old 4096-record cap handled correctly:
    /// every record is inside the scanned window, so the length is unchanged by the full scan.
    #[test]
    fn packed_indices_len_preserved_within_old_cap() {
        let blocks = 100u32;
        let d1 = 50u32;
        let mut records = Vec::new();
        for i in 0..blocks {
            // Record 30 places its indices furthest, inside the old window.
            records.extend_from_slice(&record(0, if i == 30 { 0x1234 } else { 0 }));
        }
        // 12 header + 16*blocks triangles + 4*d1 indices + 2*furthest + 256 + 4.
        let expected = 12 + 16 * u64::from(blocks) + 4 * u64::from(d1) + 2 * 0x1234 + 256 + 4;
        assert_eq!(packed_indices_len(blocks, d1, &records), expected);
    }

    /// A packed index buffer larger than the old cap: the furthest
    /// placement sits in record 4500, past the first 4096 records the old scan read. The
    /// capped scan missed it and returned 120272, under-sizing the copy; the full scan
    /// returns 251342.
    #[test]
    fn packed_indices_len_scans_past_4096_records() {
        let blocks = 5000u32;
        let d1 = 10000u32;
        let mut records = Vec::new();
        for i in 0..blocks {
            records.extend_from_slice(&record(0, if i == 4500 { 0xFFFF } else { 0 }));
        }
        let expected = 12 + 16 * u64::from(blocks) + 4 * u64::from(d1) + 2 * 0xFFFF + 256 + 4;
        assert_eq!(expected, 251342);
        assert_eq!(packed_indices_len(blocks, d1, &records), expected);
    }
}
