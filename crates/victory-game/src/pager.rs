//! The title's streaming pager: the functions `apps/victory` `pager.rs`
//! replaces whole (`VICTORY_PAGER_ARENA`), the title functions its
//! replacements call and the title's globals they use, by offset in the
//! image. The replacements are there; this is their built-in table, which
//! the profile's `[pager]` takes the place of (`apps/victory` `tables.rs`).
//!
//! Only offsets and short byte patterns of the build are stored here
//! (docs/asset-policy.md).

/// A title function replaced whole: its name (for what is said), its
/// offset and its first instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    pub name: &'static str,
    pub rva: usize,
    pub entry: &'static [u8],
}

/// The pager's functions and globals. A function is grouped with the
/// globals and functions it is said with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pager {
    /// `xmem_pager_init(window_size, pool_size) -> bool`: four pushes (r15,
    /// r14, r13, r12).
    pub init: Entry,
    /// `xmem_pager_alloc_resource_map(cmds, map) -> bool`: four pushes (r14,
    /// rsi, rdi, rbx).
    pub alloc_map: Entry,
    /// `xmem_pager_free_resource_map(cmds, map)`: three pushes (r15, r14, r13).
    pub free_map: Entry,
    /// `xmem_pager_span_encode(address, size) -> u64`: four pushes (r14, rsi,
    /// rdi, rbx).
    pub span_encode: Entry,
    /// `xmem_readback_item_alloc_dest_q(item) -> i64`: six pushes (r15, r14,
    /// rsi, rdi, rbp, rbx).
    pub readback_dest: Entry,
    /// Title functions the readback's destination calls, by offset: the format
    /// substitution, the blocks of a dimension, the bits per element, the
    /// getter's make and set, whether a copy is wanted, `xmem_new16`, the size
    /// of a plain texture.
    pub substitute: usize,
    pub blocks: usize,
    pub bits: usize,
    pub getter: usize,
    pub set_getter: usize,
    pub copy_wanted: usize,
    pub new16: usize,
    pub plain_size: usize,
    /// `g_xmem_pager_lock` and the functions that take and give it.
    pub lock: usize,
    pub lock_fn: usize,
    pub unlock_fn: usize,
    /// `g_mem_stream_pool_used`, `g_mem_stream_pool_budget`,
    /// `g_mem_stream_starved`, the used count's peak, and
    /// `g_mem_stream_category_budgets`.
    pub used: usize,
    pub budget: usize,
    pub starved: usize,
    pub peak: usize,
    pub categories: usize,
    /// `g_mem_pager_window_A_prereserved` and its size: the windows the boot
    /// reserved, whose size overrides the init's argument.
    pub prereserved: usize,
    pub prereserved_size: usize,
    /// The windows' bases and size.
    pub window_a: usize,
    pub window_size: usize,
    pub window_b: usize,
}

const PAGER: Pager = Pager {
    init: Entry { name: "xmem_pager_init", rva: 0x1E6_C110, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54] },
    alloc_map: Entry { name: "xmem_pager_alloc_resource_map", rva: 0x14_C640, entry: &[0x41, 0x56, 0x56, 0x57, 0x53] },
    free_map: Entry { name: "xmem_pager_free_resource_map", rva: 0x4F8_ED40, entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55] },
    span_encode: Entry { name: "xmem_pager_span_encode", rva: 0x4FF_D920, entry: &[0x41, 0x56, 0x56, 0x57, 0x53] },
    readback_dest: Entry { name: "xmem_readback_item_alloc_dest_q", rva: 0x97_99E0, entry: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53], },
    substitute: 0x248_4B20,
    blocks: 0x515_1F10,
    bits: 0x4D9_F3C0,
    getter: 0x97_9BC0,
    set_getter: 0x19_C380,
    copy_wanted: 0x4F6_68F0,
    new16: 0x4F9_7130,
    plain_size: 0x97_9820,
    lock: 0x71B_FAD8,
    lock_fn: 0x4B40,
    unlock_fn: 0x4D9_DAB0,
    used: 0x98D_26D8,
    budget: 0x9C3_E060,
    starved: 0x98D_26D0,
    peak: 0x75D_DB98,
    categories: 0x98D_26E0,
    prereserved: 0x71B_F970,
    prereserved_size: 0x71B_F980,
    window_a: 0x9E1_DAC0,
    window_size: 0x9E1_DAC8,
    window_b: 0x9E1_DAD0,
};

/// The built-in table. Every entry is compared before anything is written
/// (`apps/victory` `pager.rs`), so it is used only where the executable
/// matches it.
pub fn pager() -> &'static Pager {
    &PAGER
}
