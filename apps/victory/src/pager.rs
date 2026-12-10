//! macOS port: the title's streaming pager's entry points replaced whole by
//! the layer's allocator (`VICTORY_PAGER_ARENA=1`, with
//! `VICTORY_MIPS_ON_CARD`; off unless set). The mechanism is
//! `victory_gpu::pager`; this places its replacements in the title.
//!
//! Each entry is the function's first whole
//! instructions, compared before the replacement's jump is written over
//! them; all are placed or none.
//!
//! Notes:
//! - It is a switch, and needs the mip streaming's replacement placed
//!   first (`crate::mips`): the title's own mip functions ask the pager's
//!   allocator for ranges and map pool pages, and with this there is no
//!   pool.
//! - The readback's destination: what the GPU wrote is put back into title
//!   memory itself (`victory_gpu` `texback`), so a texture the card writes is
//!   read where it lies, as any other; no block of the layer's is made for
//!   it.
//! - No second range is reserved.
//!
//! The table (the functions' offsets and entries, the globals') is the
//! profile's `[pager]`, else `victory_game::pager` (`crate::tables::pager`).

use std::sync::OnceLock;

use victory_game::pager::{Entry, Pager};

/// The switch.
pub const SWITCH: &str = "VICTORY_PAGER_ARENA";


/// The image's base and the pager's table ([`install`]).
static BASE: OnceLock<usize> = OnceLock::new();
static TABLE: OnceLock<&'static Pager> = OnceLock::new();

fn t() -> &'static Pager {
    TABLE.get().expect("set before the replacements are placed")
}

fn base() -> usize {
    *BASE.get().expect("set before the replacements are placed")
}

/// In place of `xmem_pager_init(window_size, pool_size)`: the arena of the
/// layer's allocator, of the window's size (the prereserved window's, which
/// overrides the argument as in the title's code), in the title's window's
/// address range (XMem flags 0x21: from 4 GiB to 2^40), published as the
/// CPU window, with a second reservation as the GPU window where the
/// runtime can show one Metal buffer's pages in both (else the
/// arena is both windows); no pool, no pool view, no queue. 0 if the
/// windows are set already, or the arena cannot be reserved (said).
extern "system" fn pager_init(window_size: u64, _pool_size: u64) -> u64 {
    let at = |rva: usize| base() + rva;
    // SAFETY: the title's globals, eight bytes each, in its mapped image.
    let read = |at: usize| unsafe { (at as *const u64).read_volatile() };
    if read(at(t().window_a)) != 0 {
        return 0;
    }
    let (pre, pre_size) = (read(at(t().prereserved)), read(at(t().prereserved_size)));
    let size = if pre != 0 && pre_size != 0 { pre_size } else { window_size } as usize;
    const MEM_RESERVE: u32 = 0x2000;
    const PAGE_READWRITE: u32 = 4;
    // mac: reserved as the title reserves its own windows, a reservation of
    // 64 KiB pages with no commit (XMem's 0x2040_0000), which the runtime
    // makes one it can show Metal buffers' pages in where the Metal
    // backend keeps physical pages so; else plain memory.
    const PAGES_64K: u32 = 0x2040_0000;
    let kind = if victory_gpu::metal_physical_heaps() { MEM_RESERVE | PAGES_64K } else { MEM_RESERVE };
    let arena = victory_hle::modules::xmem::XMemVirtualAlloc(std::ptr::null_mut(), size, kind, 0x21, PAGE_READWRITE);
    if arena.is_null() {
        victory_gpu::pager::not_reserved(size);
        return 0;
    }
    let direct = victory_hle::modules::xmem::is_direct_reservation(arena as usize);
    // mac: a GPU window of its own, as the title's pager has (else
    // the arena is published as both): the GPU's chunks are shown in both.
    // Only when asked (`VICTORY_PAGER_ARENA_WINDOWS=2`): one run with it
    // had the picture black for most of the scene and seven failed command
    // buffers, where the arena as both windows had none.
    let window_b = if direct && std::env::var("VICTORY_PAGER_ARENA_WINDOWS").is_ok_and(|v| v == "2") {
        let b = victory_hle::modules::xmem::XMemVirtualAlloc(std::ptr::null_mut(), size, kind, 0x21, PAGE_READWRITE);
        if victory_hle::modules::xmem::is_direct_reservation(b as usize) { b as usize } else { 0 }
    } else {
        0
    };
    victory_gpu::pager::open(arena as usize, size, direct, window_b);
    let gpu_window = if window_b != 0 { window_b } else { arena as usize };
    // SAFETY: the title's globals, as above; no title thread reads them
    // before the init returns.
    unsafe {
        (at(t().window_size) as *mut u64).write_volatile(size as u64);
        (at(t().window_b) as *mut u64).write_volatile(gpu_window as u64);
        (at(t().window_a) as *mut u64).write_volatile(arena as u64);
    }
    1
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`.
extern "system" fn pager_alloc_map(_cmds: usize, map: *mut u8) -> u64 {
    // SAFETY: the title's resource map, alive for the call.
    u64::from(unsafe { victory_gpu::pager::alloc_map(map) })
}

/// In place of `xmem_pager_free_resource_map(cmds, map)`.
extern "system" fn pager_free_map(_cmds: usize, map: *mut u8) {
    // SAFETY: as above.
    unsafe { victory_gpu::pager::free_map(map) }
}

/// In place of `xmem_pager_span_encode(address, size)`: no span of pool
/// pages, so every read names its destination by address.
extern "system" fn pager_span_encode(_address: u64, _size: u64) -> u64 {
    0
}

/// In place of `xmem_readback_item_alloc_dest_q(item)` (read
/// in its disassembly): it sizes the item and says where the CPU
/// reads the texture, as the title's does with two differences. The copy
/// into a block of the general heap is made whenever
/// `tex_readback_copy_wanted_q` says so (the title's test that window A is
/// not window B is gone: with one arena for both it would never copy); and
/// the texture's address is taken as it is (the title moves one in window B
/// into window A; the allocator's arena is both windows).
///
/// The item (`rage_tex_readback_item`): +8 its descriptor (width +8, height
/// +0xA, depth +0xC, dimension +0xE, format +0xF), +0x18 the CPU's source,
/// +0x24 the size, +0x30 the texture, +0x38 the getter, +0x40 the mip
/// (eight bytes copied), +0x48 the kind, +0x50 the copy's destination,
/// +0x58 the row pitch. The texture (`rage_gpu_resource`): +8 the count,
/// +0xC the stride (low 12 bits), +0xE the bind flags, +0x10 the memory
/// flags, +0x18 the memory, +0x20 the resource, +0x30 the attribute list,
/// +0x38 its descriptor, whose byte +0xC (+0x44) holds the flags.
extern "system" fn readback_dest(item: *mut u8) -> u64 {
    let at = |rva: usize| base() + rva;
    // SAFETY: the title's functions at their offsets in this build, with
    // the signatures read in their disassembly.
    let (substitute, blocks, bits, getter, set_getter, copy_wanted, new16, plain_size) = unsafe {
        (
            std::mem::transmute::<usize, extern "system" fn(u32) -> u32>(at(t().substitute)),
            std::mem::transmute::<usize, extern "system" fn(u32, u32, u32) -> u32>(at(t().blocks)),
            std::mem::transmute::<usize, extern "system" fn(u32) -> u32>(at(t().bits)),
            std::mem::transmute::<usize, extern "system" fn(*mut u8) -> usize>(at(t().getter)),
            std::mem::transmute::<usize, extern "system" fn(*mut u8, usize)>(at(t().set_getter)),
            std::mem::transmute::<usize, extern "system" fn(usize, u8) -> u64>(at(t().copy_wanted)),
            std::mem::transmute::<usize, extern "system" fn(u64) -> u64>(at(t().new16)),
            std::mem::transmute::<usize, extern "system" fn(*mut u8) -> u32>(at(t().plain_size)),
        )
    };
    // SAFETY: the item the title passed and its texture, alive for the call,
    // at the offsets above.
    unsafe {
        let mut format = u32::from(item.add(0xF).read());
        if (format <= 0x37 && (0x0080_0100_0010_0000u64 >> format) & 1 != 0) || format == 0x76 {
            format = substitute(format);
            item.add(0xF).write(format as u8);
        }
        let texture = item.add(0x30).cast::<*mut u8>().read_unaligned();
        // Block-compressed formats (BC1 to BC5, BC6H and BC7, and 121 to 124):
        // a row of blocks is four rows of pixels.
        let bc = (format.wrapping_sub(0x46) as u8) < 0xF
            || (format.wrapping_sub(0x5E) as u8) < 6
            || (format.wrapping_sub(0x79) as u8) < 4;
        let shift = u32::from(bc) * 2;
        let width = blocks(u32::from(item.add(8).cast::<u16>().read_unaligned()), format, 0);
        let height = blocks(u32::from(item.add(0xA).cast::<u16>().read_unaligned()), format, 0);
        // Bits times width, in bytes (per row of blocks for a compressed
        // format), on 256 bytes, at least 256.
        let row = (bits(format).wrapping_mul(width) >> ((shift ^ 3) & 31)).wrapping_add(0xFF) & 0xFFFF_FF00;
        let pitch = if row >= 0x101 { row } else { 0x100 };
        item.add(0x58).cast::<u32>().write_unaligned(pitch);
        let depth =
            if item.add(0xE).read() == 3 { u32::from(item.add(0xC).cast::<u16>().read_unaligned()) } else { 1 };
        item.add(0x24).cast::<u32>().write_unaligned(depth.wrapping_mul(height).wrapping_mul(pitch >> shift));
        item.add(0x50).cast::<u64>().write_unaligned(0);
        // The getter's block: the texture's descriptor (its first 14
        // bytes), the memory flags' low two bits, the item's mip (eight
        // bytes), the bind flags, the kind. The title leaves byte 15 and
        // the last three as its stack held them; here they are 0.
        let mut block = [0u64; 4];
        let b = block.as_mut_ptr().cast::<u8>();
        b.cast::<u64>().write_unaligned(texture.add(0x38).cast::<u64>().read_unaligned());
        b.add(6).cast::<u64>().write_unaligned(texture.add(0x3E).cast::<u64>().read_unaligned());
        b.add(0xE).write(texture.add(0x10).read() & 3);
        b.add(0x10).cast::<u64>().write_unaligned(item.add(0x40).cast::<u64>().read_unaligned());
        b.add(0x18).cast::<u32>().write_unaligned(u32::from(texture.add(0xE).cast::<u16>().read_unaligned()));
        b.add(0x1C).write(item.add(0x48).read());
        set_getter(item, getter(b));
        let mut memory = texture.add(0x18).cast::<u64>().read_unaligned();
        if memory == 0 {
            // The resource's GPU address (its vtable's +88).
            let resource = texture.add(0x20).cast::<*mut usize>().read_unaligned();
            let vtable = resource.read() as *const usize;
            let gpu_address: extern "system" fn(*mut usize) -> u64 = std::mem::transmute(vtable.add(11).read());
            memory = gpu_address(resource);
        }
        let bytes = u32::from(texture.add(0xC).cast::<u16>().read_unaligned() & 0xFFF)
            .wrapping_mul(texture.add(8).cast::<u32>().read_unaligned());
        if copy_wanted(texture.add(0x30).cast::<usize>().read_unaligned(), texture.add(0x44).read()) != 0 {
            memory = new16(u64::from(bytes));
            item.add(0x50).cast::<u64>().write_unaligned(memory);
        }
        item.add(0x18).cast::<u64>().write_unaligned(memory);
        let size = if bytes != 0 { bytes } else { plain_size(item.add(8)) };
        item.add(0x24).cast::<u32>().write_unaligned(size);
        u64::from(size)
    }
}

/// Whether the switch asks for the arena.
pub fn asked() -> bool {
    std::env::var(SWITCH).is_ok_and(|v| v != "0")
}

/// Replaces the streaming pager's entry points in the image at `base` with
/// the layer's allocator (`victory_gpu::pager`). All or none: every entry is
/// compared before the first is written. `budget`: the pool budget the
/// launch asked for in the title's place, in bytes
/// (`VICTORY_STREAM_BUDGET`; the budget's own detour of the init is not
/// placed with this). `table`: the profile's `[pager]` or the built-in one
/// (`crate::tables::pager`). Call before the title runs, after the mip
/// streaming's replacement, which must be in place.
pub fn install(base: usize, budget: Option<u64>, table: &'static Pager) -> Result<(), String> {
    if !victory_gpu::mips::on() {
        return Err("it needs the mip streaming replaced (VICTORY_MIPS_ON_CARD=1 with VICTORY_GPU=metal): the title's \
                    own asks the pager for ranges of a pool this does not make"
            .into());
    }
    let mut replacements: Vec<(&Entry, usize)> = vec![
        (&table.init, pager_init as *const () as usize),
        (&table.alloc_map, pager_alloc_map as *const () as usize),
        (&table.free_map, pager_free_map as *const () as usize),
        (&table.span_encode, pager_span_encode as *const () as usize),
    ];
    // The readback's destination stays the title's unless asked for
    // (`VICTORY_PAGER_ARENA_READBACK=copy`): see [`readback_dest`].
    if std::env::var("VICTORY_PAGER_ARENA_READBACK").is_ok_and(|v| v == "copy") {
        replacements.push((&table.readback_dest, readback_dest as *const () as usize));
    }
    // SAFETY: the image is mapped at `base`; each entry's bytes are read.
    let differs = replacements
        .iter()
        .find(|(f, _)| unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != f.entry);
    if let Some((f, _)) = differs {
        return Err(format!("{} at title+{:#x} is not the code expected", f.name, f.rva));
    }
    let _ = BASE.set(base);
    let _ = TABLE.set(table);
    victory_gpu::pager::install(
        victory_gpu::pager::Title {
            lock: base + t().lock,
            lock_fn: base + t().lock_fn,
            unlock_fn: base + t().unlock_fn,
            used: base + t().used,
            budget: base + t().budget,
            starved: base + t().starved,
            peak: base + t().peak,
            categories: base + t().categories,
        },
        budget,
    );
    for (f, hook) in replacements {
        // SAFETY: the image's entries match the table (compared above), mapped at
        // `base`, its entries compared above, and no title code runs yet.
        if let Err(e) = unsafe { victory_loader::replace(base + f.rva, f.entry, hook) } {
            // With some replaced and not all, hand-outs and releases would
            // go to two allocators.
            panic!("{} at title+{:#x} not replaced after its entry was compared: {e}; the pager would be half replaced", f.name, f.rva);
        }
    }
    Ok(())
}
