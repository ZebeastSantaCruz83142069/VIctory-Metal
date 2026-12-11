//! The sections of a title profile (`victory_core::profile`): what each
//! subsystem reads from the user's file as its table.
//!
//! Where a section names a function or a global it gives its name in the
//! profile's `[functions]` or `[globals]`, which carry the offsets (and a
//! replaced function's first instructions), so that the profile's own checks
//! cover them. The recording threads' tables carry their offsets inline:
//! every byte they would change is compared before any is (`apps/victory`
//! `subrender.rs`).
//!
//! A `u64` that TOML cannot hold as an integer is a hex string.

use serde::{Deserialize, Serialize};

/// Bytes of the title's code at an offset: what is there before a patch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Code {
    pub rva: u32,
    pub bytes: Vec<u8>,
}

/// `[bvh]`: the ray-tracing structures' memory (`VICTORY_METAL_RT_FREE`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bvh {
    /// Functions detoured (with entries).
    pub alloc: String,
    pub free: String,
    /// Globals: the structure arena and the failed allocations' counter.
    pub arena: String,
    pub alloc_fail: Option<String>,
}

/// `[pager]`: the streaming pager replaced by the layer's allocator
/// (`VICTORY_PAGER_ARENA`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pager {
    /// Functions replaced whole (with entries).
    pub init: String,
    pub alloc_map: String,
    pub free_map: String,
    pub span_encode: String,
    pub readback_dest: String,
    /// Functions the replacements call.
    pub substitute: String,
    pub blocks: String,
    pub bits: String,
    pub getter: String,
    pub set_getter: String,
    pub copy_wanted: String,
    pub new16: String,
    pub plain_size: String,
    pub lock_fn: String,
    pub unlock_fn: String,
    /// Globals.
    pub lock: String,
    pub used: String,
    pub budget: String,
    pub starved: String,
    pub peak: String,
    pub categories: String,
    pub prereserved: String,
    pub prereserved_size: String,
    pub window_a: String,
    pub window_size: String,
    pub window_b: String,
}

/// Structs whose every field names a function or a global.
macro_rules! names {
    ($(#[$meta:meta])* $name:ident { $($field:ident),* $(,)? }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(deny_unknown_fields)]
        pub struct $name {
            $(pub $field: String,)*
        }
    };
}

names! {
    /// `[mips.calls]`: the title functions the mip streaming's replacements
    /// call (`victory_game::mips::Calls`).
    MipsCalls {
        pool_release, round_size, file_offset, file_object, read, issued_seq, create_texture, name_hash,
        take_storage, release_ref, set_min_mip, slot_set_min_mip, level_bytes, requested_bytes, push_free,
        d3d_desc, view_alloc, create_srv, view_desc, create_placed_srv, publish_record, dict_ready,
        texture_by_hash, readback_item, item_free_dest, item_free, bits_per_element, linear_offset, tls_init,
        place_base, needs_state_track, alloc_state_track, plain_size, create_resource, view_init,
        view_params_clamp, cpu_address_of, release_parts, readback_sync_level, new16, item_free_source,
        array_reserve, row_pitch, slice_pitch, level_extent, level_depth, archetype_drawable, alloc_aligned, free,
    }
}

names! {
    /// `[mips.globals]`: the title's globals they use
    /// (`victory_game::mips::Globals` but for `readback_hash`, a value).
    MipsGlobals {
        classes, slots, jobs_pending, jobs_reading, jobs_reading_tail, tracked, readback_done, readback_dict,
        readback_texture, readback_item, readback_table, tls_index, loaded_vtable, view_params_all, virtual_free,
        view_layouts, layout_vtable, default_view, files,
    }
}

/// `[mips]`: the mip streaming replaced (`VICTORY_MIPS_ON_CARD`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mips {
    /// Functions replaced whole (with entries): the streamed mips' stage.
    pub residency_update: String,
    pub release_levels: String,
    pub release_ready: String,
    pub drop_ready: String,
    pub swap_in: String,
    pub slot_free_memory: String,
    pub gpu_address: String,
    pub write_view: String,
    pub rewrite_view: String,
    pub readback_once: String,
    /// The loaded textures' stage.
    pub init_loaded: String,
    pub release: String,
    pub bc_level0: String,
    pub wind_levels: String,
    pub rows_from_memory: String,
    pub fills: Vec<ViewFill>,
    pub ramp_address: Code,
    pub ramp_layout: Code,
    /// The name hash the readback finds its texture by, hex.
    pub readback_hash: String,
    pub calls: MipsCalls,
    pub globals: MipsGlobals,
}

/// A CPU sampler view's fill (`victory_game::mips::ViewFill`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewFill {
    /// The fill, replaced (with its entry), and the view's global.
    pub function: String,
    pub view: String,
    pub texture: ViewTexture,
    pub layout: ViewLayout,
}

/// Where a fill finds its texture: `{ global = "..." }` or
/// `{ getter = { call = "...", thrice = true } }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ViewTexture {
    Global(String),
    Getter { call: String, thrice: bool },
}

/// `{ fixed = 8 }` or `{ by_height = { height = ..., at = ..., otherwise = ... } }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ViewLayout {
    Fixed(usize),
    ByHeight { height: u16, at: usize, otherwise: usize },
}

/// What a table of the recording threads is addressed by
/// (`victory_game::subrender::By`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum By {
    Slot,
    Worker,
    Thread,
    Rank,
}

/// What an added thread's element starts as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fill {
    Zero,
    Ones,
    Copy,
}

/// What is done for the added elements after a building call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Act {
    Call,
    Copy,
}

/// A static table with an element per recording thread
/// (`victory_game::subrender::Table`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Table {
    pub rva: u32,
    pub len: usize,
    pub stride: usize,
    pub rows: Vec<usize>,
    pub by: By,
    pub fill: Fill,
    pub sites: u32,
    pub extra: Vec<u32>,
    /// `[displacement's offset, its value]`.
    pub fields: Vec<(u32, i32)>,
    pub fix: Vec<usize>,
}

/// A call that builds an array element by element, on its last element.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Built {
    pub call: Code,
    pub stride: usize,
    pub by: By,
    pub act: Act,
    pub rows: Vec<isize>,
    pub into: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlotViewports {
    pub table: usize,
    pub create: u32,
    pub refresh: u32,
    pub allocate: u32,
    pub size: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AsyncQueue {
    pub alloc: Code,
    pub free: Code,
    pub size: usize,
    pub construct: Code,
    pub events_at: usize,
    pub event_create: u32,
}

/// An object's size site and the size that holds the added elements.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grown {
    pub site: Code,
    pub size: u32,
}

/// A particle array inside its manager: offset, element size, fill byte.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParticleArray {
    pub offset: usize,
    pub element: usize,
    pub fill: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Particles {
    pub alloc: Code,
    pub free: Code,
    pub size: usize,
    pub constructor: u32,
    pub arrays: Vec<ParticleArray>,
    /// `[displacement's offset, which array]`.
    pub uses: Vec<(u32, usize)>,
}

/// `[subrender]`: more recording threads (`VICTORY_SUBRENDER_WORKERS`),
/// field for field `victory_game::subrender::Subrender`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Subrender {
    pub tables: Vec<Table>,
    pub wait_semaphores: usize,
    pub semaphore_create: u32,
    /// `[function, dirty bits]`.
    pub replay: Vec<(u32, u32)>,
    pub dirty_words: usize,
    pub run_phases: u32,
    pub count: Code,
    pub index_store: Code,
    pub tag_index: Code,
    pub rank_bounds: Vec<Code>,
    pub async_compute: Code,
    pub async_queue: AsyncQueue,
    pub context_slots: Code,
    pub track_slots: Vec<Code>,
    pub shadow_views: Vec<Code>,
    pub track_made: Code,
    pub built: Vec<Built>,
    pub slot_viewports: SlotViewports,
    pub grown: Vec<Grown>,
    /// The function that resets a table, and the table.
    pub reset_function: u32,
    pub reset_table: usize,
    pub particles: Particles,
    pub flag_at: usize,
    pub index_at: usize,
    pub added: Vec<u8>,
}

/// A store of the title's descriptor-table fillers
/// (`victory_loader::descriptor_sites::Site`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DescriptorSite {
    pub window: u32,
    pub store: usize,
    pub len: usize,
    pub bytes: Vec<u8>,
}

/// `[descriptor_sites]` (`VICTORY_HEAP_REPORTS`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DescriptorSites {
    pub sites: Vec<DescriptorSite>,
}

/// `[map_budget]` (`VICTORY_MAPDATA_BUDGET`): the governor's limits and
/// where their immediates lie in the site.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MapBudget {
    pub site: Code,
    pub upper_at: Vec<usize>,
    pub lower_at: usize,
    pub above_lower_at: usize,
    pub upper: u32,
    pub lower: u32,
}

/// `[probe_guard]` (`VICTORY_GUARD_LOOKUP`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProbeGuard {
    pub site: Code,
    pub loop_head: Code,
    pub epilogue: Code,
}

/// A float of the title's read-only data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Float {
    pub rva: u32,
    pub value: f32,
}

/// `[time_step]` (`VICTORY_TIME_STEP_MAX`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TimeStep {
    /// The loads of the cap, and the offset of the displacement in each.
    pub sites: Vec<Code>,
    pub disp_at: usize,
    /// The cap itself, and the longer steps the loads can be aimed at.
    pub stock: Code,
    pub longer: Vec<Float>,
}

/// `[stream_budget]` (`VICTORY_STREAM_BUDGET`, `VICTORY_STREAM_POOL`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamBudget {
    /// The pager's init (a function with its entry), the pool's budget
    /// and the category budgets (globals).
    pub init: String,
    pub pool: String,
    pub category_budgets: String,
    pub categories: usize,
    pub sites: Vec<Code>,
}

/// `[shaders]`: the programs switches apply to, as the switch takes them.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shaders {
    pub uav_size_level0: Option<String>,
    pub halves_whole_wave_lds: Option<String>,
    pub no_depth_write: Option<String>,
    pub texture_back: Option<String>,
    pub exposure: Option<Exposure>,
}

/// The program whose step `VICTORY_EXPOSURE_REALTIME` replaces.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Exposure {
    pub program: String,
    pub step_byte: u32,
}

/// `[resolution]` (`VICTORY_OUTPUT`): where the title hands its saved output
/// size to its screen size, and what must change with a smaller one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Resolution {
    /// The block that applies the saved size (`victory_loader::resolution`
    /// says the instructions it must hold).
    pub output: Code,
    /// The back buffers' pool check: `cmp rax, imm32 ; jbe +1 ; int3`.
    pub pool_check: Code,
    /// A divide by a count a smaller output can make zero:
    /// `div dword [rdi + disp32]`.
    pub divide: Code,
    /// Unused `int3` padding in the title's code, 15 bytes or more, for the
    /// divide's guard.
    pub padding: Code,
    /// The sizes the title has a display mode for, `[width, height]`.
    pub modes: Vec<[u32; 2]>,
}
