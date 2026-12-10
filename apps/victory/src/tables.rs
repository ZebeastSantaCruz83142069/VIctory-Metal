//! Where each patch of the title's code takes its table from: the section
//! of the user's title profile (`victory_core::profile`, its offsets checked
//! against the executable when it was read), else the table built in, until
//! the built-in tables are taken out. A section that is there but cannot be
//! read, or names a function or a global the profile does not have, is said
//! and its patch is not placed: it does not fall back.
//!
//! Every table is still checked by its patch against what that patch is
//! written for, and compared with the image before anything is written.

use std::fmt;

use victory_core::profile::{self, Profile};
use victory_game::profile as sec;
use victory_loader::{map_budget, probe_guard, resolution, stream_budget, time_step};

/// Where a table came from, for the start-up lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    Profile,
    BuiltIn,
}

impl fmt::Display for Origin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Origin::Profile => "from the profile",
            Origin::BuiltIn => "built in",
        })
    }
}

/// A function to detour or replace: its offset, its first whole
/// instructions, and the offsets of their RIP-relative displacements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub rva: usize,
    pub entry: Vec<u8>,
    pub rip_relative: Vec<usize>,
}

impl From<&victory_game::hooks::Function> for Entry {
    fn from(f: &victory_game::hooks::Function) -> Self {
        Entry { rva: f.rva, entry: f.entry.to_vec(), rip_relative: f.rip_relative.to_vec() }
    }
}

/// The function named `name` in `profile`, with its entry (one to detour
/// or replace has one).
fn entry(profile: &Profile, name: &str) -> Result<Entry, String> {
    let f = profile.function(name).ok_or_else(|| format!("no function {name} in [functions]"))?;
    if f.entry.is_empty() {
        return Err(format!("function {name} has no entry"));
    }
    Ok(Entry { rva: f.rva as usize, entry: f.entry.clone(), rip_relative: f.rip_relative.clone() })
}

/// The offset of the global named `name` in `profile`.
fn global(profile: &Profile, name: &str) -> Result<u32, String> {
    profile.global(name).ok_or_else(|| format!("no global {name} in [globals]"))
}

fn code(c: sec::Code) -> (u32, Vec<u8>) {
    (c.rva, c.bytes)
}

/// The section `name` read and made a table by `make`, from `profile` (the
/// one in use when `None` is given); `None` where there is no profile or it
/// has no such section.
fn from_profile<T>(
    profile: Option<&Profile>,
    name: &str,
    make: impl FnOnce(&Profile) -> Option<Result<T, String>>,
) -> Option<Result<T, String>> {
    let p = profile.or(profile::get())?;
    Some(make(p)?.map_err(|e| format!("the profile's [{name}]: {e}")))
}

/// The table from `profile` (the one in use if `None`), else the built-in.
fn choose<T>(found: Option<Result<T, String>>, built_in: impl FnOnce() -> T) -> Result<(T, Origin), String> {
    match found {
        Some(table) => table.map(|t| (t, Origin::Profile)),
        None => Ok((built_in(), Origin::BuiltIn)),
    }
}

/// `VICTORY_GUARD_LOOKUP` (`victory_loader::probe_guard`).
pub fn probe_guard(profile: Option<&Profile>) -> Result<(probe_guard::Table, Origin), String> {
    let found = from_profile(profile, "probe_guard", |p| {
        Some(p.section::<sec::ProbeGuard>("probe_guard")?.map(|s| probe_guard::Table {
            site: code(s.site),
            loop_head: code(s.loop_head),
            epilogue: code(s.epilogue),
        }))
    });
    choose(found, probe_guard::built_in)
}

/// `VICTORY_MAPDATA_BUDGET` (`victory_loader::map_budget`).
pub fn map_budget(profile: Option<&Profile>) -> Result<(map_budget::Table, Origin), String> {
    let found = from_profile(profile, "map_budget", |p| {
        Some(p.section::<sec::MapBudget>("map_budget")?.map(|s| map_budget::Table {
            site: s.site.rva,
            bytes: s.site.bytes,
            upper_at: s.upper_at,
            lower_at: s.lower_at,
            above_lower_at: s.above_lower_at,
            upper: s.upper,
            lower: s.lower,
        }))
    });
    choose(found, map_budget::built_in)
}

/// `VICTORY_TIME_STEP_MAX` (`victory_loader::time_step`).
pub fn time_step(profile: Option<&Profile>) -> Result<(time_step::Table, Origin), String> {
    let found = from_profile(profile, "time_step", |p| {
        Some(p.section::<sec::TimeStep>("time_step")?.map(|s| time_step::Table {
            sites: s.sites.into_iter().map(code).collect(),
            disp_at: s.disp_at,
            stock: code(s.stock),
            longer: s.longer.into_iter().map(|f| (f.rva, f.value)).collect(),
        }))
    });
    choose(found, time_step::built_in)
}

/// `VICTORY_OUTPUT` (`victory_loader::resolution`).
pub fn resolution(profile: Option<&Profile>) -> Result<(resolution::Table, Origin), String> {
    let found = from_profile(profile, "resolution", |p| {
        Some(p.section::<sec::Resolution>("resolution")?.map(|s| resolution::Table {
            output: code(s.output),
            pool_check: code(s.pool_check),
            divide: code(s.divide),
            padding: code(s.padding),
            modes: s.modes.into_iter().map(|[w, h]| (w, h)).collect(),
        }))
    });
    choose(found, resolution::built_in)
}

/// `VICTORY_STREAM_BUDGET` (`victory_loader::stream_budget`): the pager's
/// init and the budgets by name.
pub fn stream_budget(profile: Option<&Profile>) -> Result<(stream_budget::Table, Origin), String> {
    let found = from_profile(profile, "stream_budget", |p| {
        let s = match p.section::<sec::StreamBudget>("stream_budget")? {
            Ok(s) => s,
            Err(e) => return Some(Err(e)),
        };
        Some((|| {
            let init = entry(p, &s.init)?;
            Ok(stream_budget::Table {
                init: init.rva as u32,
                init_entry: init.entry,
                init_rip_relative: init.rip_relative,
                pool: global(p, &s.pool)?,
                category_budgets: global(p, &s.category_budgets)?,
                categories: s.categories,
                sites: s.sites.into_iter().map(code).collect(),
            })
        })())
    });
    choose(found, stream_budget::built_in)
}

/// `VICTORY_HEAP_REPORTS` (`victory_loader::descriptor_sites`): the stores,
/// owned; `victory_loader::descriptor_sites::Site` borrows from them.
pub fn descriptor_sites(profile: Option<&Profile>) -> Result<(Vec<sec::DescriptorSite>, Origin), String> {
    let found = from_profile(profile, "descriptor_sites", |p| {
        Some(p.section::<sec::DescriptorSites>("descriptor_sites")?.map(|s| s.sites))
    });
    choose(found, || {
        victory_loader::descriptor_sites::SITES
            .iter()
            .map(|s| sec::DescriptorSite { window: s.window as u32, store: s.store, len: s.len, bytes: s.bytes.to_vec() })
            .collect()
    })
}

/// The ray-tracing structures' memory (`VICTORY_METAL_RT_FREE`): the two
/// functions detoured, the structure arena and the failures' counter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bvh {
    pub alloc: Entry,
    pub free: Entry,
    pub arena: usize,
    pub alloc_fail: Option<usize>,
}

/// The `[bvh]` table; `Ok(None)` where the built-in table has none.
pub fn bvh(profile: Option<&Profile>) -> Result<Option<(Bvh, Origin)>, String> {
    let found = from_profile(profile, "bvh", |p| {
        let s = match p.section::<sec::Bvh>("bvh")? {
            Ok(s) => s,
            Err(e) => return Some(Err(e)),
        };
        Some((|| {
            Ok(Bvh {
                alloc: entry(p, &s.alloc)?,
                free: entry(p, &s.free)?,
                arena: global(p, &s.arena)? as usize,
                alloc_fail: s.alloc_fail.as_deref().map(|name| global(p, name)).transpose()?.map(|at| at as usize),
            })
        })())
    });
    match found {
        Some(table) => table.map(|t| Some((t, Origin::Profile))),
        None => {
            let h = victory_game::hooks::hooks();
            Ok(match (&h.bvh_alloc, &h.bvh_free, h.bvh_arena) {
                (Some(alloc), Some(free), Some(arena)) => Some((
                    Bvh { alloc: alloc.into(), free: free.into(), arena, alloc_fail: h.bvh_alloc_fail },
                    Origin::BuiltIn,
                )),
                _ => None,
            })
        }
    }
}

/// A function of `profile` to replace or detour, as the built-in tables
/// hold one: its entry and RIP-relative offsets borrowed from the profile,
/// which lives as long as the run.
fn replaced(profile: &'static Profile, name: &str) -> Result<victory_game::hooks::Function, String> {
    let f = profile.function(name).ok_or_else(|| format!("no function {name} in [functions]"))?;
    if f.entry.is_empty() {
        return Err(format!("function {name} has no entry"));
    }
    Ok(victory_game::hooks::Function { rva: f.rva as usize, entry: &f.entry, rip_relative: &f.rip_relative })
}

/// The offset of a function of `profile` that is only called.
fn called(profile: &Profile, name: &str) -> Result<usize, String> {
    profile.function(name).map(|f| f.rva as usize).ok_or_else(|| format!("no function {name} in [functions]"))
}

/// The mip streaming's replacement (`VICTORY_MIPS_ON_CARD`, `crate::mips`).
/// Called once, before the title runs: a table made from the profile is
/// kept for the run.
pub fn mips(profile: Option<&'static Profile>) -> Result<(&'static victory_game::mips::Mips, Origin), String> {
    use victory_game::mips::{CallSite, Calls, Globals, Mips, ViewFill, ViewLayout, ViewTexture};
    let Some(p) = profile.or(profile::get()) else { return Ok((victory_game::mips::mips(), Origin::BuiltIn)) };
    let s = match p.section::<sec::Mips>("mips") {
        None => return Ok((victory_game::mips::mips(), Origin::BuiltIn)),
        Some(read) => read.map_err(|e| format!("the profile's [mips]: {e}"))?,
    };
    let made = (|| -> Result<Mips, String> {
        let f = |name: &str| replaced(p, name);
        let c = |name: &str| called(p, name);
        let g = |name: &str| global(p, name).map(|at| at as usize);
        let call_site = |code: &sec::Code| -> Result<CallSite, String> {
            let bytes: [u8; 5] = code.bytes.as_slice().try_into().map_err(|_| format!("the call at {:#x} is not five bytes", code.rva))?;
            Ok(CallSite { rva: code.rva as usize, bytes })
        };
        let fills: Vec<ViewFill> = s
            .fills
            .iter()
            .map(|fill| {
                Ok(ViewFill {
                    function: f(&fill.function)?,
                    view: g(&fill.view)?,
                    texture: match &fill.texture {
                        sec::ViewTexture::Global(name) => ViewTexture::Global(g(name)?),
                        sec::ViewTexture::Getter { call, thrice } => ViewTexture::Getter { call: c(call)?, thrice: *thrice },
                    },
                    layout: match fill.layout {
                        sec::ViewLayout::Fixed(at) => ViewLayout::Fixed(at),
                        sec::ViewLayout::ByHeight { height, at, otherwise } => ViewLayout::ByHeight { height, at, otherwise },
                    },
                })
            })
            .collect::<Result<_, String>>()?;
        let fills: [ViewFill; 8] = fills.try_into().map_err(|v: Vec<ViewFill>| format!("{} view fills, not 8", v.len()))?;
        let readback_hash = u64::from_str_radix(s.readback_hash.trim().trim_start_matches("0x"), 16)
            .map_err(|_| format!("readback_hash {} is not hex", s.readback_hash))?;
        let (k, n) = (&s.calls, &s.globals);
        Ok(Mips {
            residency_update: f(&s.residency_update)?,
            release_levels: f(&s.release_levels)?,
            release_ready: f(&s.release_ready)?,
            drop_ready: f(&s.drop_ready)?,
            swap_in: f(&s.swap_in)?,
            slot_free_memory: f(&s.slot_free_memory)?,
            gpu_address: f(&s.gpu_address)?,
            write_view: f(&s.write_view)?,
            rewrite_view: f(&s.rewrite_view)?,
            readback_once: f(&s.readback_once)?,
            init_loaded: f(&s.init_loaded)?,
            release: f(&s.release)?,
            fills,
            bc_level0: f(&s.bc_level0)?,
            wind_levels: f(&s.wind_levels)?,
            rows_from_memory: f(&s.rows_from_memory)?,
            ramp_address: call_site(&s.ramp_address)?,
            ramp_layout: call_site(&s.ramp_layout)?,
            calls: Calls {
                pool_release: c(&k.pool_release)?,
                round_size: c(&k.round_size)?,
                file_offset: c(&k.file_offset)?,
                file_object: c(&k.file_object)?,
                read: c(&k.read)?,
                issued_seq: c(&k.issued_seq)?,
                create_texture: c(&k.create_texture)?,
                name_hash: c(&k.name_hash)?,
                take_storage: c(&k.take_storage)?,
                release_ref: c(&k.release_ref)?,
                set_min_mip: c(&k.set_min_mip)?,
                slot_set_min_mip: c(&k.slot_set_min_mip)?,
                level_bytes: c(&k.level_bytes)?,
                requested_bytes: c(&k.requested_bytes)?,
                push_free: c(&k.push_free)?,
                d3d_desc: c(&k.d3d_desc)?,
                view_alloc: c(&k.view_alloc)?,
                create_srv: c(&k.create_srv)?,
                view_desc: c(&k.view_desc)?,
                create_placed_srv: c(&k.create_placed_srv)?,
                publish_record: c(&k.publish_record)?,
                dict_ready: c(&k.dict_ready)?,
                texture_by_hash: c(&k.texture_by_hash)?,
                readback_item: c(&k.readback_item)?,
                item_free_dest: c(&k.item_free_dest)?,
                item_free: c(&k.item_free)?,
                bits_per_element: c(&k.bits_per_element)?,
                linear_offset: c(&k.linear_offset)?,
                tls_init: c(&k.tls_init)?,
                place_base: c(&k.place_base)?,
                needs_state_track: c(&k.needs_state_track)?,
                alloc_state_track: c(&k.alloc_state_track)?,
                plain_size: c(&k.plain_size)?,
                create_resource: c(&k.create_resource)?,
                view_init: c(&k.view_init)?,
                view_params_clamp: c(&k.view_params_clamp)?,
                cpu_address_of: c(&k.cpu_address_of)?,
                release_parts: c(&k.release_parts)?,
                readback_sync_level: c(&k.readback_sync_level)?,
                new16: c(&k.new16)?,
                item_free_source: c(&k.item_free_source)?,
                array_reserve: c(&k.array_reserve)?,
                row_pitch: c(&k.row_pitch)?,
                slice_pitch: c(&k.slice_pitch)?,
                level_extent: c(&k.level_extent)?,
                level_depth: c(&k.level_depth)?,
                archetype_drawable: c(&k.archetype_drawable)?,
                alloc_aligned: c(&k.alloc_aligned)?,
                free: c(&k.free)?,
            },
            globals: Globals {
                classes: g(&n.classes)?,
                slots: g(&n.slots)?,
                jobs_pending: g(&n.jobs_pending)?,
                jobs_reading: g(&n.jobs_reading)?,
                jobs_reading_tail: g(&n.jobs_reading_tail)?,
                tracked: g(&n.tracked)?,
                readback_done: g(&n.readback_done)?,
                readback_dict: g(&n.readback_dict)?,
                readback_texture: g(&n.readback_texture)?,
                readback_item: g(&n.readback_item)?,
                readback_table: g(&n.readback_table)?,
                readback_hash,
                tls_index: g(&n.tls_index)?,
                loaded_vtable: g(&n.loaded_vtable)?,
                view_params_all: g(&n.view_params_all)?,
                virtual_free: g(&n.virtual_free)?,
                view_layouts: g(&n.view_layouts)?,
                layout_vtable: g(&n.layout_vtable)?,
                default_view: g(&n.default_view)?,
                files: g(&n.files)?,
            },
        })
    })()
    .map_err(|e| format!("the profile's [mips]: {e}"))?;
    Ok((Box::leak(Box::new(made)), Origin::Profile))
}

/// The pager's replacement (`VICTORY_PAGER_ARENA`, `crate::pager`). Called
/// once, before the title runs: a table made from the profile is kept for
/// the run. The functions keep the built-in table's names for what is said.
pub fn pager(profile: Option<&'static Profile>) -> Result<(&'static victory_game::pager::Pager, Origin), String> {
    use victory_game::pager::{Entry, Pager};
    let built_in = victory_game::pager::pager();
    let Some(p) = profile.or(profile::get()) else { return Ok((built_in, Origin::BuiltIn)) };
    let s = match p.section::<sec::Pager>("pager") {
        None => return Ok((built_in, Origin::BuiltIn)),
        Some(read) => read.map_err(|e| format!("the profile's [pager]: {e}"))?,
    };
    let made = (|| -> Result<Pager, String> {
        let e = |label: &'static str, name: &str| -> Result<Entry, String> {
            let f = replaced(p, name)?;
            Ok(Entry { name: label, rva: f.rva, entry: f.entry })
        };
        let c = |name: &str| called(p, name);
        let g = |name: &str| global(p, name).map(|at| at as usize);
        Ok(Pager {
            init: e(built_in.init.name, &s.init)?,
            alloc_map: e(built_in.alloc_map.name, &s.alloc_map)?,
            free_map: e(built_in.free_map.name, &s.free_map)?,
            span_encode: e(built_in.span_encode.name, &s.span_encode)?,
            readback_dest: e(built_in.readback_dest.name, &s.readback_dest)?,
            substitute: c(&s.substitute)?,
            blocks: c(&s.blocks)?,
            bits: c(&s.bits)?,
            getter: c(&s.getter)?,
            set_getter: c(&s.set_getter)?,
            copy_wanted: c(&s.copy_wanted)?,
            new16: c(&s.new16)?,
            plain_size: c(&s.plain_size)?,
            lock: g(&s.lock)?,
            lock_fn: c(&s.lock_fn)?,
            unlock_fn: c(&s.unlock_fn)?,
            used: g(&s.used)?,
            budget: g(&s.budget)?,
            starved: g(&s.starved)?,
            peak: g(&s.peak)?,
            categories: g(&s.categories)?,
            prereserved: g(&s.prereserved)?,
            prereserved_size: g(&s.prereserved_size)?,
            window_a: g(&s.window_a)?,
            window_size: g(&s.window_size)?,
            window_b: g(&s.window_b)?,
        })
    })()
    .map_err(|e| format!("the profile's [pager]: {e}"))?;
    Ok((Box::leak(Box::new(made)), Origin::Profile))
}

/// A slice kept for the run (a table made from the profile is made once).
fn kept_slice<T>(items: Vec<T>) -> &'static [T] {
    Box::leak(items.into_boxed_slice())
}

/// A site of the recording threads' table, its bytes borrowed from the
/// section, which is kept for the run.
fn subrender_site(code: &'static sec::Code) -> victory_game::subrender::Site {
    victory_game::subrender::Site { rva: code.rva as usize, old: &code.bytes }
}

/// `N` sites, or why not.
fn subrender_sites<const N: usize>(what: &str, codes: &'static [sec::Code]) -> Result<[victory_game::subrender::Site; N], String> {
    let sites: Vec<_> = codes.iter().map(subrender_site).collect();
    sites.try_into().map_err(|v: Vec<_>| format!("{} {what}, not {N}", v.len()))
}

/// A direct call of five bytes.
fn subrender_call(code: &sec::Code) -> Result<victory_game::subrender::CallSite, String> {
    let bytes: [u8; 5] = code.bytes.as_slice().try_into().map_err(|_| format!("the call at {:#x} is not five bytes", code.rva))?;
    Ok(victory_game::subrender::CallSite { rva: code.rva as usize, bytes })
}

/// The recording threads (`VICTORY_SUBRENDER_WORKERS`, `crate::subrender`):
/// the profile's `[subrender]`, its offsets inline (every byte it would
/// change is compared before any is). Called once, before the image's code
/// is changed: a table made from the profile is kept for the run.
pub fn subrender(profile: Option<&'static Profile>) -> Result<(&'static victory_game::subrender::Subrender, Origin), String> {
    use victory_game::subrender as w;
    let Some(p) = profile.or(profile::get()) else { return Ok((w::subrender(), Origin::BuiltIn)) };
    let s: &'static sec::Subrender = match p.section::<sec::Subrender>("subrender") {
        None => return Ok((w::subrender(), Origin::BuiltIn)),
        Some(read) => Box::leak(Box::new(read.map_err(|e| format!("the profile's [subrender]: {e}"))?)),
    };
    let by = |b: sec::By| match b {
        sec::By::Slot => w::By::Slot,
        sec::By::Worker => w::By::Worker,
        sec::By::Thread => w::By::Thread,
        sec::By::Rank => w::By::Rank,
    };
    let made = (|| -> Result<w::Subrender, String> {
        let tables = s
            .tables
            .iter()
            .map(|t| w::Table {
                rva: t.rva as usize,
                len: t.len,
                stride: t.stride,
                rows: &t.rows,
                by: by(t.by),
                fill: match t.fill {
                    sec::Fill::Zero => w::Fill::Zero,
                    sec::Fill::Ones => w::Fill::Ones,
                    sec::Fill::Copy => w::Fill::Copy,
                },
                sites: t.sites,
                extra: &t.extra,
                fields: &t.fields,
                fix: &t.fix,
            })
            .collect();
        let built = s
            .built
            .iter()
            .map(|b| {
                Ok(w::Built {
                    call: subrender_call(&b.call)?,
                    stride: b.stride,
                    by: by(b.by),
                    act: match b.act {
                        sec::Act::Call => w::Act::Call,
                        sec::Act::Copy => w::Act::Copy,
                    },
                    rows: &b.rows,
                    into: b.into,
                })
            })
            .collect::<Result<_, String>>()?;
        let q = &s.async_queue;
        let pa = &s.particles;
        let arrays: [(usize, usize, u8); 3] = pa
            .arrays
            .iter()
            .map(|a| (a.offset, a.element, a.fill))
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|v: Vec<_>| format!("{} particle arrays, not 3", v.len()))?;
        Ok(w::Subrender {
            tables: kept_slice(tables),
            wait_semaphores: s.wait_semaphores,
            semaphore_create: s.semaphore_create as usize,
            replay: kept_slice(s.replay.iter().map(|&(at, dirty)| (at as usize, dirty)).collect()),
            dirty_words: s.dirty_words,
            run_phases: s.run_phases as usize,
            count: subrender_site(&s.count),
            index_store: subrender_site(&s.index_store),
            tag_index: subrender_site(&s.tag_index),
            rank_bounds: subrender_sites("rank bounds", &s.rank_bounds)?,
            async_compute: subrender_site(&s.async_compute),
            async_queue: w::AsyncQueue {
                alloc: subrender_site(&q.alloc),
                free: subrender_site(&q.free),
                size: q.size,
                construct: subrender_call(&q.construct)?,
                events_at: q.events_at,
                event_create: q.event_create as usize,
            },
            context_slots: subrender_site(&s.context_slots),
            track_slots: subrender_sites("track slots", &s.track_slots)?,
            shadow_views: subrender_sites("shadow views", &s.shadow_views)?,
            track_made: subrender_call(&s.track_made)?,
            built: kept_slice(built),
            slot_viewports: w::SlotViewports {
                table: s.slot_viewports.table,
                create: s.slot_viewports.create as usize,
                refresh: s.slot_viewports.refresh as usize,
                allocate: s.slot_viewports.allocate as usize,
                size: s.slot_viewports.size,
            },
            grown: kept_slice(s.grown.iter().map(|g| (subrender_site(&g.site), g.size)).collect()),
            reset: (s.reset_function as usize, s.reset_table),
            particles: w::Particles {
                alloc: subrender_site(&pa.alloc),
                free: subrender_site(&pa.free),
                size: pa.size,
                constructor: pa.constructor as usize,
                arrays,
                uses: kept_slice(pa.uses.iter().map(|&(at, array)| (at as usize, array)).collect()),
            },
            flag_at: s.flag_at,
            index_at: s.index_at,
            added: &s.added,
        })
    })()
    .map_err(|e| format!("the profile's [subrender]: {e}"))?;
    Ok((Box::leak(Box::new(made)), Origin::Profile))
}

/// The defaults of the switches that name the title's shader programs
/// (`victory_gpu::title_defaults`): the profile's `[shaders]`, else the
/// built-in values.
pub fn shaders(profile: Option<&Profile>) -> Result<(victory_gpu::title_defaults::Defaults, Origin), String> {
    let found = from_profile(profile, "shaders", |p| {
        Some(p.section::<sec::Shaders>("shaders")?.map(|s| victory_gpu::title_defaults::Defaults {
            uav_size_level0: s.uav_size_level0,
            halves_whole_wave_lds: s.halves_whole_wave_lds,
            no_depth_write: s.no_depth_write,
            texture_back: s.texture_back,
            exposure: s.exposure.map(|e| (e.program, e.step_byte)),
        }))
    });
    choose(found, victory_gpu::title_defaults::built_in)
}

/// The same defaults for a command other than `run`, which has no
/// executable to check a profile against: the `[shaders]` of the profile
/// `VICTORY_TITLE_PROFILE` or `title_profile` names (read, not checked), else
/// the built-in values, so that a cache `translate` warms keys as a run's.
pub fn shaders_for_tools(cfg: &victory_core::Config) -> victory_gpu::title_defaults::Defaults {
    let source = profile::source(std::env::var_os(profile::SWITCH), cfg.title_profile.as_deref(), &cfg.data_dir);
    if let profile::Source::File(path) = source {
        match profile::read(&path).and_then(|p| shaders(Some(&p))) {
            Ok((defaults, _)) => return defaults,
            Err(why) => tracing::warn!("{}: {why}: the shader switches take the built-in defaults", path.display()),
        }
    }
    victory_gpu::title_defaults::built_in()
}

/// A patch site: its offset, the bytes there, the bytes put there.
pub type PatchSite = (u32, Vec<u8>, Vec<u8>);

/// The hang watchdog's patches (`VICTORY_NO_HANG_WATCHDOG`): the profile's
/// `[patches.hang_watchdog]`, else the built-in ones.
pub fn hang_watchdog(profile: Option<&Profile>) -> (Vec<PatchSite>, Origin) {
    match profile.or(profile::get()).and_then(|p| p.patches("hang_watchdog")) {
        Some(patches) => (patches.sites.iter().map(|s| (s.rva, s.old.clone(), s.new.clone())).collect(), Origin::Profile),
        None => (
            victory_game::KNOWN_BUILD
                .hang_watchdog
                .iter()
                .map(|p| (p.rva, p.original.to_vec(), p.replacement.to_vec()))
                .collect(),
            Origin::BuiltIn,
        ),
    }
}

/// The archive the title needs during startup: the profile's `[image]
/// startup_archive`, else the built-in name.
pub fn startup_archive(profile: Option<&Profile>) -> (String, Origin) {
    match profile.or(profile::get()).and_then(|p| p.image.startup_archive.clone()) {
        Some(name) => (name, Origin::Profile),
        None => (victory_game::KNOWN_BUILD.startup_archive.to_owned(), Origin::BuiltIn),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// A profile of the built-in tables, written here (offsets the tables'
    /// own, invented names, a made-up hash: nothing is checked against an
    /// executable).
    fn profile(extra: &str) -> Profile {
        let pg = probe_guard::built_in();
        let mb = map_budget::built_in();
        let ts = time_step::built_in();
        let sb = stream_budget::built_in();
        let h = victory_game::hooks::hooks();
        let (alloc, free) = (h.bvh_alloc.unwrap(), h.bvh_free.unwrap());
        let bytes = |b: &[u8]| format!("{b:?}");
        let code = |(at, b): &(u32, Vec<u8>)| format!("{{ rva = {at}, bytes = {} }}", bytes(b));
        let text = format!(
            r#"
format = 1
[image]
unverified = true
startup_archive = "other.rpf"

[functions]
init = {{ rva = {init}, entry = {init_entry} }}
alloc = {{ rva = {alloc_rva}, entry = {alloc_entry} }}
free = {{ rva = {free_rva}, entry = {free_entry} }}

[globals]
pool = {pool}
categories = {categories}
arena = {arena}

[patches.hang_watchdog]
sites = [ {{ rva = 16, old = [1, 2], new = [3, 4] }} ]

[probe_guard]
site = {site}
loop_head = {loop_head}
epilogue = {epilogue}

[map_budget]
site = {{ rva = {mb_site}, bytes = {mb_bytes} }}
upper_at = {upper_at:?}
lower_at = {lower_at}
above_lower_at = {above}
upper = {upper}
lower = {lower}

[time_step]
sites = [{ts_sites}]
disp_at = {disp_at}
stock = {stock}
longer = [{longer}]

[stream_budget]
init = "init"
pool = "pool"
category_budgets = "categories"
categories = 10
sites = [{sb_sites}]

[bvh]
alloc = "alloc"
free = "free"
arena = "arena"
{extra}"#,
            init = sb.init,
            init_entry = bytes(&sb.init_entry),
            alloc_rva = alloc.rva,
            alloc_entry = bytes(alloc.entry),
            free_rva = free.rva,
            free_entry = bytes(free.entry),
            pool = sb.pool,
            categories = sb.category_budgets,
            arena = h.bvh_arena.unwrap(),
            site = code(&pg.site),
            loop_head = code(&pg.loop_head),
            epilogue = code(&pg.epilogue),
            mb_site = mb.site,
            mb_bytes = bytes(&mb.bytes),
            upper_at = mb.upper_at,
            lower_at = mb.lower_at,
            above = mb.above_lower_at,
            upper = mb.upper,
            lower = mb.lower,
            ts_sites = ts.sites.iter().map(code).collect::<Vec<_>>().join(", "),
            disp_at = ts.disp_at,
            stock = code(&ts.stock),
            longer = ts.longer.iter().map(|(at, v)| format!("{{ rva = {at}, value = {v:?} }}")).collect::<Vec<_>>().join(", "),
            sb_sites = sb.sites.iter().map(code).collect::<Vec<_>>().join(", "),
        );
        Profile::parse(&text, Path::new("profile.toml")).unwrap()
    }

    #[test]
    fn a_profiles_tables_are_the_ones_it_gives() {
        let p = profile("");
        assert_eq!(probe_guard(Some(&p)).unwrap(), (probe_guard::built_in(), Origin::Profile));
        assert_eq!(map_budget(Some(&p)).unwrap(), (map_budget::built_in(), Origin::Profile));
        assert_eq!(time_step(Some(&p)).unwrap(), (time_step::built_in(), Origin::Profile));
        assert_eq!(stream_budget(Some(&p)).unwrap(), (stream_budget::built_in(), Origin::Profile));
        let (bvh_table, origin) = bvh(Some(&p)).unwrap().unwrap();
        assert_eq!(origin, Origin::Profile);
        assert_eq!(bvh_table.alloc, (&victory_game::hooks::hooks().bvh_alloc.unwrap()).into());
        assert_eq!(bvh_table.alloc_fail, None);
        assert_eq!(hang_watchdog(Some(&p)), (vec![(16, vec![1, 2], vec![3, 4])], Origin::Profile));
        assert_eq!(startup_archive(Some(&p)), ("other.rpf".to_owned(), Origin::Profile));
        assert_eq!(fits_all(&p), Ok(()));
    }

    fn fits_all(p: &Profile) -> Result<(), &'static str> {
        probe_guard::fits(&probe_guard(Some(p)).unwrap().0)?;
        map_budget::fits(&map_budget(Some(p)).unwrap().0)?;
        time_step::fits(&time_step(Some(p)).unwrap().0)?;
        stream_budget::fits(&stream_budget(Some(p)).unwrap().0)
    }

    /// A profile that lives as long as the run, as the installed one does.
    fn kept(text: &str) -> &'static Profile {
        Box::leak(Box::new(Profile::parse(text, Path::new("profile.toml")).unwrap()))
    }

    /// The built-in pager table written as a profile (invented names for
    /// its functions and globals) gives the built-in table back.
    #[test]
    fn the_pagers_table_comes_back_from_a_profile() {
        let b = victory_game::pager::pager();
        let entries = [&b.init, &b.alloc_map, &b.free_map, &b.span_encode, &b.readback_dest];
        let called = [
            ("substitute", b.substitute),
            ("blocks", b.blocks),
            ("bits", b.bits),
            ("getter", b.getter),
            ("set_getter", b.set_getter),
            ("copy_wanted", b.copy_wanted),
            ("new16", b.new16),
            ("plain_size", b.plain_size),
            ("lock_fn", b.lock_fn),
            ("unlock_fn", b.unlock_fn),
        ];
        let globals = [
            ("lock", b.lock),
            ("used", b.used),
            ("budget", b.budget),
            ("starved", b.starved),
            ("peak", b.peak),
            ("categories", b.categories),
            ("prereserved", b.prereserved),
            ("prereserved_size", b.prereserved_size),
            ("window_a", b.window_a),
            ("window_size", b.window_size),
            ("window_b", b.window_b),
        ];
        let roles = ["init", "alloc_map", "free_map", "span_encode", "readback_dest"];
        let mut text = String::from("format = 1\n[image]\nunverified = true\n[functions]\n");
        for (role, e) in roles.iter().zip(entries) {
            text += &format!("f_{role} = {{ rva = {}, entry = {:?} }}\n", e.rva, e.entry);
        }
        for (role, at) in called {
            text += &format!("f_{role} = {{ rva = {at} }}\n");
        }
        text += "[globals]\n";
        for (role, at) in globals {
            text += &format!("g_{role} = {at}\n");
        }
        text += "[pager]\n";
        for role in roles.iter().chain(called.iter().map(|(r, _)| r)) {
            text += &format!("{role} = \"f_{role}\"\n");
        }
        for (role, _) in globals {
            text += &format!("{role} = \"g_{role}\"\n");
        }
        let (table, origin) = pager(Some(kept(&text))).unwrap();
        assert_eq!((table, origin), (b, Origin::Profile));
        // A function named that the profile lacks refuses the table.
        let missing = text.replace("init = \"f_init\"", "init = \"absent\"");
        assert!(pager(Some(kept(&missing))).unwrap_err().contains("no function absent"));
        // So does a function to replace that has no entry.
        let bare = text.replace(&format!("entry = {:?}", b.free_map.entry), "rip_relative = []");
        assert!(pager(Some(kept(&bare))).unwrap_err().contains("has no entry"));
    }

    /// A profile written by `cargo xtask export-profile` from the same build
    /// gives every table the built-in one: `VICTORY_TEST_PROFILE=<file>` and
    /// `-- --ignored` (the file is the user's own; none is shipped).
    #[test]
    #[ignore = "needs VICTORY_TEST_PROFILE, a profile of the build the built-in tables are for"]
    fn an_exported_profile_gives_the_built_in_tables() {
        let path = std::env::var("VICTORY_TEST_PROFILE").expect("VICTORY_TEST_PROFILE names a profile");
        let p = kept(&std::fs::read_to_string(&path).unwrap());
        let same = |what: &str, mine: String, built: String| assert_eq!(mine, built, "{what}");
        let (m, origin) = mips(Some(p)).unwrap();
        assert_eq!(origin, Origin::Profile);
        same("mips", format!("{m:?}"), format!("{:?}", victory_game::mips::mips()));
        let (pg, origin) = pager(Some(p)).unwrap();
        assert_eq!((pg, origin), (victory_game::pager::pager(), Origin::Profile));
        assert_eq!(probe_guard(Some(p)).unwrap(), (probe_guard::built_in(), Origin::Profile));
        assert_eq!(map_budget(Some(p)).unwrap(), (map_budget::built_in(), Origin::Profile));
        assert_eq!(time_step(Some(p)).unwrap(), (time_step::built_in(), Origin::Profile));
        assert_eq!(stream_budget(Some(p)).unwrap(), (stream_budget::built_in(), Origin::Profile));
        let (sites, origin) = descriptor_sites(Some(p)).unwrap();
        assert_eq!(origin, Origin::Profile);
        same("descriptor sites", format!("{sites:?}"), format!("{:?}", descriptor_sites(None).unwrap().0));
        let (b, origin) = bvh(Some(p)).unwrap().unwrap();
        let h = victory_game::hooks::hooks();
        assert_eq!(origin, Origin::Profile);
        assert_eq!(b.alloc, (&h.bvh_alloc.unwrap()).into());
        assert_eq!(b.free, (&h.bvh_free.unwrap()).into());
        assert_eq!((b.arena, b.alloc_fail), (h.bvh_arena.unwrap(), h.bvh_alloc_fail));
        let (sub, origin) = subrender(Some(p)).unwrap();
        assert_eq!(origin, Origin::Profile);
        same("subrender", format!("{sub:?}"), format!("{:?}", victory_game::subrender::subrender()));
        assert_eq!(shaders(Some(p)).unwrap(), (victory_gpu::title_defaults::built_in(), Origin::Profile));
        assert_eq!(hang_watchdog(Some(p)).0, hang_watchdog(None).0);
        assert_eq!(startup_archive(Some(p)).0, victory_game::KNOWN_BUILD.startup_archive);
    }

    #[test]
    fn a_section_the_profile_lacks_is_the_built_in_one() {
        let p = Profile::parse("format = 1\n[image]\nunverified = true\n", Path::new("p.toml")).unwrap();
        assert_eq!(probe_guard(Some(&p)).unwrap().1, Origin::BuiltIn);
        assert_eq!(descriptor_sites(Some(&p)).unwrap().0.len(), victory_loader::descriptor_sites::SITES.len());
        assert_eq!(hang_watchdog(Some(&p)).1, Origin::BuiltIn);
        assert_eq!(startup_archive(Some(&p)).0, victory_game::KNOWN_BUILD.startup_archive);
        assert_eq!(bvh(Some(&p)).unwrap().unwrap().1, Origin::BuiltIn);
    }

    #[test]
    fn the_output_size_comes_from_the_profile_else_built_in() {
        let none = Profile::parse("format = 1\n[image]\nunverified = true\n", Path::new("p.toml")).unwrap();
        assert_eq!(resolution(Some(&none)), Ok((victory_loader::resolution::built_in(), Origin::BuiltIn)));
        let text = "format = 1\n[image]\nunverified = true\n[resolution]\n\
                    output = { rva = 0x10, bytes = [1, 2] }\npool_check = { rva = 0x20, bytes = [3] }\n\
                    divide = { rva = 0x30, bytes = [4] }\npadding = { rva = 0x40, bytes = [0xcc] }\n\
                    modes = [[1280, 720], [1920, 1080]]\n";
        let p = Profile::parse(text, Path::new("p.toml")).unwrap();
        let (t, origin) = resolution(Some(&p)).unwrap();
        assert_eq!(origin, Origin::Profile);
        assert_eq!((t.output, t.padding), ((0x10, vec![1, 2]), (0x40, vec![0xcc])));
        assert_eq!(t.modes, vec![(1280, 720), (1920, 1080)]);
        let bad = Profile::parse(&text.replace("modes", "sizes"), Path::new("p.toml")).unwrap();
        assert!(resolution(Some(&bad)).unwrap_err().contains("[resolution]"));
    }

    #[test]
    fn a_section_that_cannot_be_used_is_refused_not_replaced() {
        // A key the section does not have.
        let text = "format = 1\n[image]\nunverified = true\n[map_budget]\nsite = { rva = 1, bytes = [1] }\n\
                    upper_at = []\nlower_at = 0\nabove_lower_at = 0\nupper = 1\nlower = 1\nextra = 1\n";
        let p = Profile::parse(text, Path::new("p.toml")).unwrap();
        assert!(map_budget(Some(&p)).unwrap_err().contains("[map_budget]"));
        // A name the profile does not define.
        let missing = Profile::parse(
            "format = 1\n[image]\nunverified = true\n[bvh]\nalloc = \"a\"\nfree = \"b\"\narena = \"c\"\n",
            Path::new("p.toml"),
        )
        .unwrap();
        assert!(bvh(Some(&missing)).unwrap_err().contains("no function a"));
    }
}
