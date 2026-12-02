//! The native Metal backend's bridge (docs/metal/): with `VICTORY_METAL=1`,
//! a connection to `victory-metal-host`, the Mac-side dylib that
//! `tools/macos/victory.sh` injects into Wine's process, and the title's
//! physical memory as Metal buffers there.
//!
//! Each physical section (`xmem`) gets one canonical buffer, made without a
//! copy over `xmem`'s own view of the whole section and kept resident; the
//! title's views of it are recorded, so any title address in them resolves
//! to (canonical buffer, section offset) (`victory_metal_proto::registry`;
//! DECISIONS D7). The D3D12 path stays the one drawing; nothing is routed
//! here yet (MIGRATION_PLAN M2).

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Duration;
use victory_metal_proto::registry::{Registry, Resolved};
use victory_metal_proto::{Client, Record};

const WAIT: Duration = Duration::from_secs(10);

struct State {
    client: Client,
    registry: Registry,
    next: u32,
    /// Where the Mac side answers each canonical buffer's GPU address.
    gpu: HashMap<u32, Box<u64>>,
    bytes: usize,
    /// Title ranges a span buffer was refused over ([`span`]), not tried
    /// again until their views change.
    refused_spans: std::collections::HashSet<(usize, usize)>,
}

/// Span buffers made, and refused by Metal (`Registry::add_span`).
static SPANS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A buffer over title range `[at, at + len)` that views of several
/// sections show one after another (`Registry::views_over`), so that a
/// view of a resource there has one buffer: a resource the title placed
/// across physical sections (a 174 MB UAV under every differing shadow
/// sample on ottco-dev#35). NoCopy over the title's own view mapping;
/// section views are not write-watched. It aliases the sections'
/// canonical buffers, over the same pages while the views stay, and goes
/// when a view under it changes ([`free_spans`]). Whether one is there.
fn span(s: &mut State, at: usize, len: usize) -> bool {
    let Some((start, bytes)) = s.registry.views_over(at, len) else {
        return false;
    };
    if s.refused_spans.contains(&(start, bytes)) {
        return false;
    }
    let id = s.next;
    s.next += 1;
    let reply = Box::new(0u64);
    let reply_at = &*reply as *const u64 as u64;
    s.client.push(&Record::make_buffer_reply(
        id,
        start as u64,
        bytes as u64,
        reply_at,
    ));
    s.client.push(&Record::resident(id, true));
    s.gpu.insert(id, reply);
    s.registry.add_span(start, bytes, id);
    let fence = s.client.commit();
    let made = s.client.wait(fence, WAIT).is_ok()
        // SAFETY: the Mac side wrote the answer before the wait ended.
        && s.gpu.get(&id).is_some_and(|g| unsafe { std::ptr::read_volatile(&**g) } != 0);
    if !made {
        s.registry.take_spans(start, bytes);
        s.client.push(&Record::free_buffer(id));
        s.gpu.remove(&id);
        s.refused_spans.insert((start, bytes));
        SPANS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return false;
    }
    let n = SPANS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let (spans, total) = s.registry.span_counts();
        tracing::info!(
            spans,
            mb = total >> 20,
            made = n,
            refused = SPANS[1].load(std::sync::atomic::Ordering::Relaxed),
            "native Metal: span buffers over views of several sections"
        );
    }
    true
}

/// Ranges [`resolve`] found no buffer for, by what holds their first and
/// last byte (0 nothing, 1 a view, 2 a private region), and the first ones
/// logged: what spans would have to cover.
fn note_unresolved(s: &State, at: usize, len: usize) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static KINDS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let kind = |a: usize| {
        if s.registry.is_region(a) {
            2
        } else if s.registry.run(a).is_some() {
            1
        } else {
            0
        }
    };
    let (first, last) = (kind(at), kind(at + len.max(1) - 1));
    let n = KINDS[first * 3 + last].fetch_add(1, Relaxed) + 1;
    if LOGGED.fetch_add(1, Relaxed) < 12 || n.is_power_of_two() && n >= 1024 {
        let k: Vec<u64> = KINDS.iter().map(|c| c.load(Relaxed)).collect();
        tracing::info!(
            at = format_args!("{at:#x}"),
            len = format_args!("{len:#x}"),
            first,
            last,
            first_run = ?s.registry.run(at),
            last_run = ?s.registry.run(at + len.max(1) - 1),
            "native Metal: no buffer for a range (first/last: 0 nothing, 1 views, 2 a region); by kind {k:?}"
        );
    }
}

/// Frees span buffers `gone` (views under them changed): after a commit,
/// since a buffer keeps the pages it was made over (DECISIONS D6); and the
/// refused spans may be tried again.
fn free_spans(s: &mut State, gone: Vec<u32>) {
    s.refused_spans.clear();
    if gone.is_empty() {
        return;
    }
    s.client.commit();
    for id in gone {
        s.client.push(&Record::resident(id, false));
        s.client.push(&Record::free_buffer(id));
        s.gpu.remove(&id);
    }
}

static STATE: OnceLock<Option<Mutex<State>>> = OnceLock::new();

/// Connects once, when `VICTORY_METAL=1`; a failure is logged and leaves the
/// bridge off. Called from the first memory hook or from host start-up,
/// whichever is first (the title maps physical memory before it makes a
/// device).
pub(crate) fn connect() {
    STATE.get_or_init(|| {
        if !crate::switch::on("VICTORY_METAL") {
            return None;
        }
        match Client::connect(Duration::from_secs(5)) {
            Ok(client) => {
                tracing::info!(device = %client.shared().device(), "native Metal bridge connected");
                Some(Mutex::new(State {
                    client,
                    registry: Registry::default(),
                    next: 1,
                    gpu: HashMap::new(),
                    bytes: 0,
                    refused_spans: Default::default(),
                }))
            }
            Err(e) => {
                tracing::warn!("native Metal bridge off: {e}");
                None
            }
        }
    });
}

fn state() -> Option<MutexGuard<'static, State>> {
    connect();
    STATE
        .get()?
        .as_ref()
        .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Whether the bridge is on (connecting the first time).
pub fn on() -> bool {
    connect();
    STATE.get().is_some_and(Option::is_some)
}

/// `xmem` made section `key` of `size` bytes, and maps all of it at `whole`
/// for itself while the section lives.
pub fn section_made(key: usize, whole: usize, size: usize) {
    let Some(mut s) = state() else { return };
    let id = s.next;
    s.next += 1;
    let reply = Box::new(0u64);
    let reply_at = &*reply as *const u64 as u64;
    s.client.push(&Record::make_buffer_reply(
        id,
        whole as u64,
        size as u64,
        reply_at,
    ));
    s.client.push(&Record::resident(id, true));
    s.gpu.insert(id, reply);
    s.registry.add_section(key, size, id);
    s.bytes += size;
    let (sections, _) = s.registry.counts();
    tracing::info!(
        size,
        whole = format_args!("{whole:#x}"),
        sections,
        total_mb = s.bytes >> 20,
        "native Metal: canonical buffer for a physical section"
    );
}

/// `xmem` is dropping section `key` (its views are gone): its buffer goes,
/// and the GPU is done with it before `xmem` unmaps the memory.
pub fn section_dropped(key: usize) {
    let Some(mut s) = state() else { return };
    // Its views go with it, wherever they were.
    changed(0, usize::MAX);
    let gone = s.registry.take_spans(0, usize::MAX);
    free_spans(&mut s, gone);
    let Some(id) = s.registry.remove_section(key) else {
        return;
    };
    s.client.push(&Record::resident(id, false));
    s.client.push(&Record::free_buffer(id));
    s.gpu.remove(&id);
    let fence = s.client.commit();
    if let Err(e) = s.client.wait(fence, WAIT) {
        tracing::warn!("native Metal: freeing a section's buffer: {e}");
    }
}

/// A buffer's GPU address from its reply word: 0 until the Mac side
/// answers (and while a lift's handshake words are there).
fn answer(g: &u64) -> u64 {
    // SAFETY: the Mac side writes the word once (after the handshake).
    let v = unsafe { std::ptr::read_volatile(g) };
    if v >= victory_metal_proto::LIFT_TAKEN { 0 } else { v }
}

/// `VICTORY_METAL_LIFT=1` (off by default): commits over Wine's write-watched
/// memory wait for their buffer, made with the watch lifted for a moment.
fn lift_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_LIFT"))
}

/// The title committed `[at, at + len)` of private memory (read-write,
/// whole 64 KiB pages): a buffer over it, replacing those over earlier
/// commits it overlaps (which may have been decommitted in between: a
/// buffer keeps the pages it was made over).
pub fn private_committed(at: usize, len: usize) {
    let Some(mut s) = state() else { return };
    let id = s.next;
    s.next += 1;
    let reply = Box::new(0u64);
    let reply_at = &*reply as *const u64 as u64;
    // The runs there before (regions it replaces may reach past it).
    let before = [at, at + len - 1].map(|a| s.registry.run(a));
    let gone = s.registry.add_region(at, len, id);
    changed(at, len);
    for (start, len) in before.into_iter().flatten() {
        changed(start, len);
    }
    if !gone.is_empty() {
        // The old and the new buffer over the same pages must not meet in one
        // command buffer (DECISIONS D6).
        s.client.commit();
        for old in gone {
            s.client.push(&Record::resident(old, false));
            s.client.push(&Record::free_buffer(old));
            s.gpu.remove(&old);
        }
    }
    if lift_on() {
        // The range is fresh and the title does not have it yet: the Mac
        // side may lift Wine's write watch over it for a moment (#35), while
        // we wait.
        // SAFETY: our own box, 8-aligned, alive in `s.gpu` below (a `Box`
        // keeps its address when moved).
        let word = unsafe { &*(reply_at as *const std::sync::atomic::AtomicU64) };
        word.store(victory_metal_proto::LIFT_WAITING, std::sync::atomic::Ordering::Release);
        s.client.push(&Record::make_buffer_lift(id, at as u64, len as u64, reply_at));
        s.client.push(&Record::resident(id, true));
        let fence = s.client.commit();
        let waited = s.client.wait(fence, WAIT);
        // Not answered in time: take the word back so the Mac side won't
        // lift once the title has the range; if it already took it, it is
        // lifting now, and the answer comes soon.
        if waited.is_err()
            && word
                .compare_exchange(
                    victory_metal_proto::LIFT_WAITING,
                    0,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                )
                .is_err()
        {
            let fence = s.client.commit();
            let _ = s.client.wait(fence, WAIT);
        }
        if let Err(e) = waited {
            tracing::warn!("native Metal: a private commit's buffer was not answered in time: {e}");
        }
    } else {
        s.client.push(&Record::make_buffer_reply(id, at as u64, len as u64, reply_at));
        s.client.push(&Record::resident(id, true));
    }
    s.gpu.insert(id, reply);
    let (regions, bytes) = s.registry.region_counts();
    if regions.is_power_of_two() {
        tracing::info!(
            regions,
            mb = bytes >> 20,
            "native Metal: private regions as buffers"
        );
    }
}

/// The title released the reservation at `at`.
pub fn private_released(at: usize) {
    let Some(mut s) = state() else { return };
    if let Some((start, len)) = s.registry.run(at) {
        changed(start, len);
    }
    if let Some(id) = s.registry.remove_region(at) {
        s.client.push(&Record::resident(id, false));
        s.client.push(&Record::free_buffer(id));
        s.gpu.remove(&id);
    }
}

/// The title mapped `[at, at + len)` to `section`'s bytes from `offset`.
pub(crate) fn view_mapped(at: usize, len: usize, section: usize, offset: usize) {
    if let Some(mut s) = state()
        && {
            let gone = s.registry.take_spans(at, len);
            free_spans(&mut s, gone);
            let known = s.registry.add_view(at, len, section, offset);
            // The run it is now part of (runs either side may join it).
            let (start, len) = s.registry.run(at).unwrap_or((at, len));
            changed(start, len);
            !known
        }
    {
        tracing::debug!(
            at = format_args!("{at:#x}"),
            len,
            "native Metal: view of an unknown section"
        );
    }
}

/// The title unmapped the view at `at`.
pub(crate) fn view_unmapped(at: usize) {
    if let Some(mut s) = state() {
        // The run it was part of (which it splits).
        let run = s.registry.run(at);
        if let Some((start, len)) = run {
            changed(start, len);
        }
        let (start, len) = run.unwrap_or((at, 1));
        let gone = s.registry.take_spans(start, len);
        free_spans(&mut s, gone);
        s.registry.remove_view(at);
    }
}

/// `[at, at + len)` of title memory as a canonical buffer, an offset, and the
/// GPU address of that byte; `None` outside physical memory.
#[allow(dead_code)] // M2: bindings and heap entries resolve through it
pub(crate) fn resolve(at: usize, len: usize) -> Option<(Resolved, u64)> {
    let mut s = state()?;
    let r = match s.registry.resolve(at, len) {
        Some(r) => r,
        // Views of several sections, one after another: a span over them.
        None if span(&mut s, at, len) => s.registry.resolve(at, len)?,
        None => {
            note_unresolved(&s, at, len);
            return None;
        }
    };
    let read = |s: &State| {
        s.gpu.get(&r.buffer).map_or(0, |g| answer(g))
    };
    let mut gpu = read(&s);
    if gpu == 0 {
        let fence = s.client.commit();
        s.client.wait(fence, WAIT).ok()?;
        gpu = read(&s);
    }
    (gpu != 0).then_some((r, gpu + r.offset))
}

/// Whether the native copies of pipelines are made (`VICTORY_METAL_PIPELINES=1`):
/// they are only counted so far, and converting thousands while the title
/// loads cost 73 s of loading in the prison-cell run (N12; 7 min before the
/// ring stopped waiting), so they are off unless asked for.
pub(crate) fn pipelines_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_PIPELINES"))
}

/// Compute pipelines sent to the Mac side, with where each answers
/// (1 made, 2 refused): counted in the census line.
static PIPELINES: Mutex<Vec<Box<u64>>> = Mutex::new(Vec::new());

/// Has the Mac side convert and make compute pipeline `dxil` with the host
/// root signature (`pipeline::host`), when the bridge is on.
pub(crate) fn compute_pipeline(
    key: usize,
    params: &[windows::Win32::Graphics::Direct3D12::D3D12_ROOT_PARAMETER1],
    samplers: &[windows::Win32::Graphics::Direct3D12::D3D12_STATIC_SAMPLER_DESC],
    dxil: &[u8],
) {
    if !pipelines_on() {
        return;
    }
    let Some(mut s) = state() else { return };
    let (params, samplers) = root_signature(params, samplers);
    let id = s.next;
    s.next += 1;
    let answer = Box::new(0u64);
    // The heap flags, as the host root signature sets them (compute: no input layout).
    // Never at the title's expense: with the ring full, the copy is left out.
    let record = Record::make_compute_dxil(
        id,
        0xc00,
        &params,
        &samplers,
        dxil,
        &*answer as *const u64 as u64,
    );
    dump(&record);
    if !s.client.try_push(&record) {
        LEFT_OUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    ANSWERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, &*answer as *const u64 as usize);
    IDS.lock().unwrap_or_else(|e| e.into_inner()).insert(key, id);
    PIPELINES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(answer);
}

/// Each host pipeline's native id (`Cmd::MakeComputeDxil`'s, `MakeRender`'s),
/// by the host pipeline's address.
static IDS: Mutex<std::collections::BTreeMap<usize, u32>> = Mutex::new(std::collections::BTreeMap::new());

/// Host pipeline `key`'s native id, once its copy was sent.
pub(crate) fn native_id(key: usize) -> Option<u32> {
    IDS.lock().unwrap_or_else(|e| e.into_inner()).get(&key).copied()
}

/// Where each host pipeline's native copy answers, by the host pipeline's
/// address (the boxes stay in `PIPELINES` and `RENDERS` for the run).
static ANSWERS: Mutex<std::collections::BTreeMap<usize, usize>> =
    Mutex::new(std::collections::BTreeMap::new());

/// Whether the native copy of host pipeline `key` was made.
pub(crate) fn pipeline_made(key: usize) -> bool {
    pipeline_answer(key) == Some(1)
}

/// The canonical buffer and offset of title range `[at, at + len)`, if one
/// buffer holds all of it (`Registry::resolve`) and Metal made it: a buffer
/// whose GPU address is 0 (refused, as over write-watched pages, or not
/// answered yet) is none, since native work through it lands nowhere. Never
/// waits.
pub(crate) fn resolve_buffer(at: usize, len: usize) -> Option<(u32, u64)> {
    let s = state()?;
    let r = s.registry.resolve(at, len)?;
    let gpu = s.gpu.get(&r.buffer).map_or(0, |g| answer(g));
    (gpu != 0).then_some((r.buffer, r.offset))
}

/// What the native side has over title range `[at, at + len)` for a value
/// write: which memory it is and what became of its buffer
/// (`native_write_dests`). Never waits; [`Dest::usable`] is
/// [`resolve_buffer`] having an answer.
///
/// [`Dest::usable`]: crate::native_write_dests::Dest::usable
pub(crate) fn write_destination(at: usize, len: usize) -> crate::native_write_dests::Dest {
    use crate::native_write_dests::{Buffer, Dest, Memory};
    let none = Dest { memory: Memory::Unregistered, buffer: Buffer::Missing, id: None, run: None };
    let Some(s) = state() else { return none };
    let Some(r) = s.registry.resolve(at, len) else {
        return none;
    };
    let memory = if s.registry.is_region(at) {
        Memory::Region
    } else if s.registry.views_over(at, len).is_some() {
        Memory::Span
    } else {
        Memory::Section
    };
    let buffer = s.gpu.get(&r.buffer).map_or(Buffer::Missing, |g| {
        // SAFETY: the Mac side writes the word once (after the handshake).
        Buffer::of_reply(unsafe { std::ptr::read_volatile(&**g) }, victory_metal_proto::LIFT_TAKEN)
    });
    Dest { memory, buffer, id: Some(r.buffer), run: s.registry.run(at) }
}

/// Whether a value write to `[at, at + len)` can be stored by the native
/// side now (an answered Mac-side buffer over it), counted by destination
/// (`native_write_dests`): the recorder's `immediate writes` reason.
pub(crate) fn write_destination_usable(at: usize, len: usize) -> bool {
    let dest = write_destination(at, len);
    crate::native_write_dests::note(at, len, dest, || describe_memory(at));
    dest.usable()
}

/// What Windows says about the memory at `at`, for the log: its type
/// (private, mapped, image), state, protection and allocation.
fn describe_memory(at: usize) -> String {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: a plain structure of integers, filled by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a query of the address space; it reads no memory at `at`.
    let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
    if got == 0 {
        return "VirtualQuery has no answer".into();
    }
    let kind = match info.Type {
        0x20000 => "private",
        0x40000 => "mapped",
        0x100_0000 => "image",
        _ => "no type (free)",
    };
    format!(
        "{kind}, state {:#x}, protection {:#x}, region of {:#x} bytes at {:#x}, allocation base {:#x} (protection {:#x})",
        info.State, info.Protect, info.RegionSize, info.BaseAddress as usize, info.AllocationBase as usize, info.AllocationProtect
    )
}

/// Bottom-of-pipe value writes `(address, what, bytes)` (`HostList`'s
/// deferred writes) as the native backend stores them (`Cmd::WriteValues`),
/// in order, and how many it cannot: those with no registry buffer over the
/// address, and those whose buffer the Mac side has not answered or refused
/// (a write to it would name a buffer the Mac side does not have). Timestamps
/// are left out of all three: the CPU writes them once the fence passes, as
/// the D3D12 path does.
pub(crate) fn value_writes(
    writes: &[(usize, crate::queue::Written, usize)],
) -> (Vec<victory_metal_proto::ValueWrite>, usize, usize) {
    let Some(s) = state() else {
        return (Vec::new(), writes.len(), 0);
    };
    let mut out = Vec::with_capacity(writes.len());
    let (mut unresolved, mut unanswered) = (0, 0);
    for &(at, what, bytes) in writes {
        let crate::queue::Written::Value(value) = what else {
            continue;
        };
        match s.registry.resolve(at, bytes) {
            Some(r) if s.gpu.get(&r.buffer).is_some_and(|g| answer(g) != 0) => {
                out.push(victory_metal_proto::ValueWrite {
                    buffer: r.buffer,
                    bytes: bytes as u32,
                    offset: r.offset,
                    value,
                })
            }
            Some(_) => unanswered += 1,
            None => unresolved += 1,
        }
    }
    (out, unresolved, unanswered)
}

/// What became of host pipeline `key`'s native copy: 1 made, 2 or more
/// refused (`Cmd::MakeRender`'s reasons), 0 not answered yet; `None` if no
/// copy was sent (copies off, or left out with the ring full).
fn pipeline_answer(key: usize) -> Option<u64> {
    let at = *ANSWERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)?;
    // SAFETY: the address of a boxed answer that lives for the run; the Mac
    // side writes it once.
    Some(unsafe { std::ptr::read_volatile(at as *const u64) })
}

/// Graphics stages sent to the Mac side, by `IRShaderStage`, with their
/// answers: counted in the census line.
static STAGES: Mutex<Vec<(u32, Box<u64>)>> = Mutex::new(Vec::new());

/// Has the Mac side convert graphics stage `dxil` (D3D12's `visibility`
/// names the stage) with the host root signature (M3; counted only).
pub(crate) fn graphics_stage(
    visibility: windows::Win32::Graphics::Direct3D12::D3D12_SHADER_VISIBILITY,
    params: &[windows::Win32::Graphics::Direct3D12::D3D12_ROOT_PARAMETER1],
    samplers: &[windows::Win32::Graphics::Direct3D12::D3D12_STATIC_SAMPLER_DESC],
    inputs: &[windows::Win32::Graphics::Direct3D12::D3D12_INPUT_ELEMENT_DESC],
    dxil: &[u8],
    emulation: bool,
) -> Option<u32> {
    use windows::Win32::Graphics::Direct3D12::*;
    let stage = match visibility {
        D3D12_SHADER_VISIBILITY_VERTEX => 1,
        D3D12_SHADER_VISIBILITY_PIXEL => 2,
        D3D12_SHADER_VISIBILITY_MESH => victory_metal_proto::STAGE_MESH,
        D3D12_SHADER_VISIBILITY_AMPLIFICATION => victory_metal_proto::STAGE_AMPLIFICATION,
        _ => return None,
    };
    send_stage(stage, params, samplers, inputs, dxil, emulation)
}

/// Has the Mac side convert the geometry stage `dxil` of a pipeline (VIctory's
/// rectangle or vertex-value geometry shaders) for emulation by a mesh pipeline.
pub(crate) fn geometry_stage(
    params: &[windows::Win32::Graphics::Direct3D12::D3D12_ROOT_PARAMETER1],
    samplers: &[windows::Win32::Graphics::Direct3D12::D3D12_STATIC_SAMPLER_DESC],
    dxil: &[u8],
) -> Option<u32> {
    send_stage(
        victory_metal_proto::STAGE_GEOMETRY,
        params,
        samplers,
        &[],
        dxil,
        true,
    )
}

fn send_stage(
    stage: u32,
    params: &[windows::Win32::Graphics::Direct3D12::D3D12_ROOT_PARAMETER1],
    samplers: &[windows::Win32::Graphics::Direct3D12::D3D12_STATIC_SAMPLER_DESC],
    inputs: &[windows::Win32::Graphics::Direct3D12::D3D12_INPUT_ELEMENT_DESC],
    dxil: &[u8],
    emulation: bool,
) -> Option<u32> {
    if !pipelines_on() {
        return None;
    }
    let mut s = state()?;
    let (params, samplers) = root_signature(params, samplers);
    let id = s.next;
    s.next += 1;
    let answer = Box::new(0u64);
    // The host root signature's flags for graphics: input layout and both heaps.
    let layout = (stage == 1)
        .then(|| input_layout(inputs))
        .unwrap_or_default();
    let elements: Vec<victory_metal_proto::InputElement<'_>> = layout
        .iter()
        .map(|e| victory_metal_proto::InputElement {
            name: &e.0,
            index: e.1,
            format: e.2,
            slot: e.3,
            offset: e.4,
            step_rate: e.5,
            class: e.6,
        })
        .collect();
    let reply = &*answer as *const u64 as u64;
    let flags = 0xc01
        | if emulation {
            victory_metal_proto::FLAG_EMULATION
        } else {
            0
        };
    let record = if elements.is_empty() {
        Record::make_stage_dxil(id, stage, flags, &params, &samplers, dxil, reply)
    } else {
        Record::make_vertex_dxil(id, flags, &params, &samplers, &elements, dxil, reply)
    };
    dump(&record);
    if !s.client.try_push(&record) {
        LEFT_OUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return None;
    }
    STAGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((stage, answer));
    Some(id)
}

/// The bytes of a DXGI format's element in a vertex buffer.
fn format_bytes(dxgi: u32) -> u32 {
    match dxgi {
        2..=4 => 16,
        5..=7 => 12,
        10..=14 | 16..=18 => 8,
        24..=32 | 33..=38 | 41..=43 | 87 | 88 => 4,
        48..=52 | 53..=59 => 2,
        60..=65 => 1,
        _ => 4,
    }
}

/// A pipeline's input layout as (semantic name, index, format, slot, byte
/// offset, step rate, class), the offsets worked out where D3D12 lets them
/// follow the element before (`D3D12_APPEND_ALIGNED_ELEMENT`).
fn input_layout(
    inputs: &[windows::Win32::Graphics::Direct3D12::D3D12_INPUT_ELEMENT_DESC],
) -> Vec<(String, u32, u32, u32, u32, u32, u32)> {
    let mut next = [0u32; 16];
    inputs
        .iter()
        .take(victory_metal_proto::MAX_INPUTS)
        .map(|e| {
            let slot = e.InputSlot.min(15);
            let offset = if e.AlignedByteOffset == u32::MAX {
                next[slot as usize]
            } else {
                e.AlignedByteOffset
            };
            let format = e.Format.0 as u32;
            next[slot as usize] = offset + format_bytes(format);
            // SAFETY: the title's pipeline stream names its semantics for the creation call.
            let name = unsafe { e.SemanticName.to_string() }.unwrap_or_default();
            (
                name,
                e.SemanticIndex,
                format,
                slot,
                offset,
                e.InstanceDataStepRate,
                e.InputSlotClass.0 as u32,
            )
        })
        .collect()
}

/// `VICTORY_METAL_DUMP=<folder>`: every pipeline, stage and render record
/// the title makes is appended, as the ring holds it, to `<folder>/ring.bin`
/// (reply addresses are the run's; a replay patches them). The Mac-native
/// replay tool (`tools/metal/replay`) converts and builds them without Wine.
fn dump(record: &Record) {
    use std::io::Write;
    static FILE: Mutex<Option<Option<std::fs::File>>> = Mutex::new(None);
    let mut file = FILE.lock().unwrap_or_else(|e| e.into_inner());
    let file = file.get_or_insert_with(|| {
        let dir = std::env::var_os("VICTORY_METAL_DUMP")?;
        std::fs::create_dir_all(&dir).ok()?;
        std::fs::File::create(std::path::Path::new(&dir).join("ring.bin")).ok()
    });
    if let Some(f) = file {
        let _ = f.write_all(&record.to_bytes());
    }
}

/// Native copies of pipelines and stages left out because the ring was full:
/// the title's pipeline threads never wait for the native side.
static LEFT_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Render pipelines sent to the Mac side, with their answers (1 made, else
/// `Cmd::MakeRender`'s reason): counted in the census line.
static RENDERS: Mutex<Vec<Box<u64>>> = Mutex::new(Vec::new());

/// Has the Mac side make the render pipeline of stage functions `first`
/// (vertex or mesh) and `fragment` (from [`graphics_stage`]) with the host
/// pipeline's state (M3; counted only).
#[allow(clippy::too_many_arguments)] // the D3D12 state, as `pipeline::host` holds it
pub(crate) fn render_pipeline(
    key: usize,
    mesh: bool,
    first: Option<u32>,
    fragment: Option<u32>,
    targets: &windows::Win32::Graphics::Direct3D12::D3D12_RT_FORMAT_ARRAY,
    blend: &windows::Win32::Graphics::Direct3D12::D3D12_BLEND_DESC,
    depth: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    samples: u32,
    topology: windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    inputs: bool,
    geometry: Option<u32>,
) {
    let Some(first) = first.filter(|_| pipelines_on()) else {
        return;
    };
    let Some(mut s) = state() else { return };
    let mut d = victory_metal_proto::RenderDesc {
        id: s.next,
        mesh,
        first,
        fragment: fragment.unwrap_or(0),
        targets: targets.NumRenderTargets.min(8),
        depth: depth.0 as u32,
        samples,
        topology: topology.0 as u32,
        inputs,
        geometry: geometry.is_some(),
        gs: geometry.unwrap_or(0),
        ..Default::default()
    };
    s.next += 1;
    for k in 0..8 {
        d.formats[k] = targets.RTFormats[k].0 as u32;
        let t = &blend.RenderTarget[if blend.IndependentBlendEnable.as_bool() {
            k
        } else {
            0
        }];
        d.blend[k] = [
            t.BlendEnable.as_bool() as u32,
            t.SrcBlend.0 as u32,
            t.DestBlend.0 as u32,
            t.BlendOp.0 as u32,
            t.SrcBlendAlpha.0 as u32,
            t.DestBlendAlpha.0 as u32,
            t.BlendOpAlpha.0 as u32,
            u32::from(t.RenderTargetWriteMask),
        ];
    }
    let answer = Box::new(0u64);
    let record = Record::make_render(&d, &*answer as *const u64 as u64);
    dump(&record);
    if !s.client.try_push(&record) {
        LEFT_OUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    ANSWERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, &*answer as *const u64 as usize);
    IDS.lock().unwrap_or_else(|e| e.into_inner()).insert(key, d.id);
    RENDERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(answer);
}

/// Render pipelines sent, and their answers by code (index 1 made, 2 Metal
/// refused, 3 format, 4 input layout, 5 geometry shader, 6 stage missing).
fn render_counts() -> (usize, [usize; 7]) {
    let list = RENDERS.lock().unwrap_or_else(|e| e.into_inner());
    let mut by = [0; 7];
    for a in list.iter() {
        // SAFETY: the Mac side writes each answer once.
        let v = unsafe { std::ptr::read_volatile(&**a) } as usize;
        by[v.min(6)] += 1;
    }
    (list.len(), by)
}

/// A graphics pipeline's depth and stencil state on the Mac side
/// (`Cmd::MakeDepthStencil`, M3; counted only): one per distinct
/// description, shared by the pipelines that have it.
pub(crate) struct DepthStencil {
    /// Its id on the Mac side, for a native draw's render state.
    pub(crate) id: u32,
    /// 1 once made, 2 if it could not be.
    answer: Box<u64>,
}

type DepthStates = HashMap<victory_metal_proto::DepthStencilDesc, &'static DepthStencil>;
static DEPTHS: Mutex<Option<DepthStates>> = Mutex::new(None);
/// Graphics pipelines with the depth bounds test on, which Metal has no
/// counterpart for (counted in the census line).
static DEPTH_BOUNDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `desc` in [`victory_metal_proto::DepthStencilDesc`]'s words for a target
/// of DSV format `format`: what the format has no room for is off, and
/// what is off is zero, so equal tests are one state.
pub(crate) fn depth_stencil_words(
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_DESC,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
) -> victory_metal_proto::DepthStencilDesc {
    use windows::Win32::Graphics::Dxgi::Common::*;
    let has_depth = format != DXGI_FORMAT_UNKNOWN;
    let has_stencil = matches!(format, DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_D32_FLOAT_S8X24_UINT);
    let mut w = [0u32; 14];
    if has_depth && desc.DepthEnable.as_bool() {
        w[0] = 1;
        w[1] = desc.DepthWriteMask.0 as u32;
        w[2] = desc.DepthFunc.0 as u32;
    }
    if has_stencil && desc.StencilEnable.as_bool() {
        w[3] = 1;
        w[4] = u32::from(desc.StencilReadMask);
        w[5] = u32::from(desc.StencilWriteMask);
        for (k, f) in [desc.FrontFace, desc.BackFace].iter().enumerate() {
            w[6 + 4 * k..10 + 4 * k].copy_from_slice(&[
                f.StencilFailOp.0 as u32,
                f.StencilDepthFailOp.0 as u32,
                f.StencilPassOp.0 as u32,
                f.StencilFunc.0 as u32,
            ]);
        }
    }
    w
}

/// The depth and stencil state of a graphics pipeline with `desc` over DSV
/// format `format`, sent to the Mac side once per distinct description;
/// `None` without native pipelines or with the ring full.
pub(crate) fn depth_stencil(
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_DESC,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    bounds: bool,
) -> Option<&'static DepthStencil> {
    if !pipelines_on() {
        return None;
    }
    if bounds {
        DEPTH_BOUNDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let words = depth_stencil_words(desc, format);
    let mut states = DEPTHS.lock().unwrap_or_else(|e| e.into_inner());
    let states = states.get_or_insert_with(HashMap::new);
    if let Some(d) = states.get(&words) {
        return Some(d);
    }
    let id = states.len() as u32 + 1;
    let answer = Box::new(0u64);
    let record = Record::make_depth_stencil(id, &words, &*answer as *const u64 as u64);
    if !state()?.client.try_push(&record) {
        LEFT_OUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return None;
    }
    let d: &'static DepthStencil = Box::leak(Box::new(DepthStencil { id, answer }));
    states.insert(words, d);
    Some(d)
}

/// What a graphics pipeline's rasterizer state asks that a Metal render
/// encoder can't do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RasterRefused {
    /// Conservative rasterization: Apple GPUs have none.
    Conservative,
    /// A forced sample count (target-independent rasterization).
    ForcedSamples,
    /// A fill or cull mode D3D12 doesn't define.
    Mode,
}

/// A graphics pipeline's rasterizer state as a native render encoder sets
/// it. D3D12's depth bias is in the depth format's units; on a D24 target,
/// which Metal holds as 32-bit float, the same value is a different offset
/// (counted in the census line as `on D24`).
pub(crate) fn raster(
    r: &windows::Win32::Graphics::Direct3D12::D3D12_RASTERIZER_DESC,
) -> Result<victory_metal_proto::Raster, RasterRefused> {
    use windows::Win32::Graphics::Direct3D12::*;
    if r.ConservativeRaster != D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF {
        return Err(RasterRefused::Conservative);
    }
    if r.ForcedSampleCount > 1 {
        return Err(RasterRefused::ForcedSamples);
    }
    Ok(victory_metal_proto::Raster {
        fill: match r.FillMode {
            D3D12_FILL_MODE_SOLID => 0,
            D3D12_FILL_MODE_WIREFRAME => 1,
            _ => return Err(RasterRefused::Mode),
        },
        cull: match r.CullMode {
            D3D12_CULL_MODE_NONE => 0,
            D3D12_CULL_MODE_FRONT => 1,
            D3D12_CULL_MODE_BACK => 2,
            _ => return Err(RasterRefused::Mode),
        },
        winding: u32::from(r.FrontCounterClockwise.as_bool()),
        clip: u32::from(!r.DepthClipEnable.as_bool()),
        bias: r.DepthBias as f32,
        slope: r.SlopeScaledDepthBias,
        clamp: r.DepthBiasClamp,
    })
}

/// Graphics pipelines by their rasterizer state: [refused conservative,
/// refused forced samples, refused mode, wireframe, no culling, depth
/// clamped, depth bias, depth bias on D24].
static RASTERS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// [`raster`] for a graphics pipeline over DSV format `format`, counted.
pub(crate) fn native_raster(
    r: &windows::Win32::Graphics::Direct3D12::D3D12_RASTERIZER_DESC,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
) -> Option<victory_metal_proto::Raster> {
    use std::sync::atomic::Ordering::Relaxed;
    if !pipelines_on() {
        return None;
    }
    let count = |k: usize| RASTERS[k].fetch_add(1, Relaxed);
    match raster(r) {
        Err(why) => {
            count(why as usize);
            None
        }
        Ok(m) => {
            if m.fill == 1 {
                count(3);
            }
            if m.cull == 0 {
                count(4);
            }
            if m.clip == 1 {
                count(5);
            }
            if m.bias != 0.0 || m.slope != 0.0 {
                count(6);
                if format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D24_UNORM_S8_UINT {
                    count(7);
                }
            }
            Some(m)
        }
    }
}

/// Depth and stencil states sent, made and refused.
fn depth_counts() -> (usize, usize, usize) {
    let states = DEPTHS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(states) = states.as_ref() else {
        return (0, 0, 0);
    };
    // SAFETY: the Mac side writes each answer once.
    let of = |v| states.values().filter(|d| unsafe { std::ptr::read_volatile(&*d.answer) } == v).count();
    (states.len(), of(1), of(2))
}

/// Per stage (vertex, pixel, mesh, amplification): sent, made, refused.
fn stage_counts() -> [(usize, usize, usize); 4] {
    let list = STAGES.lock().unwrap_or_else(|e| e.into_inner());
    std::array::from_fn(|k| {
        let stage = [1, 2, 5, 6][k];
        let of: Vec<u64> = list
            .iter()
            .filter(|(s, _)| *s == stage)
            // SAFETY: the Mac side writes each answer once.
            .map(|(_, a)| unsafe { std::ptr::read_volatile(&**a) })
            .collect();
        (
            of.len(),
            of.iter().filter(|&&v| v == 1).count(),
            of.iter().filter(|&&v| v == 2).count(),
        )
    })
}

/// The host root signature (`pipeline::host`) as the ring carries it.
fn root_signature(
    params: &[windows::Win32::Graphics::Direct3D12::D3D12_ROOT_PARAMETER1],
    samplers: &[windows::Win32::Graphics::Direct3D12::D3D12_STATIC_SAMPLER_DESC],
) -> (Vec<victory_metal_proto::RootParam>, Vec<[u32; 13]>) {
    use victory_metal_proto::RootParam;
    use windows::Win32::Graphics::Direct3D12::D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    let params: Vec<RootParam> = params
        .iter()
        .map(|p| {
            // SAFETY: the union member the parameter's type names.
            let (register, space, value) = unsafe {
                if p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS {
                    let c = p.Anonymous.Constants;
                    (c.ShaderRegister, c.RegisterSpace, c.Num32BitValues)
                } else {
                    let d = p.Anonymous.Descriptor;
                    (d.ShaderRegister, d.RegisterSpace, d.Flags.0 as u32)
                }
            };
            RootParam {
                kind: p.ParameterType.0 as u32,
                register,
                space,
                value,
                visibility: p.ShaderVisibility.0 as u32,
            }
        })
        .collect();
    let samplers: Vec<[u32; 13]> = samplers
        .iter()
        // SAFETY: D3D12's static sampler description is 13 four-byte fields.
        .map(|d| unsafe { std::ptr::from_ref(d).cast::<[u32; 13]>().read() })
        .collect();
    (params, samplers)
}

/// Compute pipelines sent, made and refused on the Mac side so far.
fn pipeline_counts() -> (usize, usize, usize) {
    let list = PIPELINES.lock().unwrap_or_else(|e| e.into_inner());
    let answered = |v: u64| {
        list.iter()
            // SAFETY: the Mac side writes each answer once.
            .filter(|a| unsafe { std::ptr::read_volatile(&***a) } == v)
            .count()
    };
    (list.len(), answered(1), answered(2))
}

/// The bridge, when connected.
#[allow(dead_code)] // M2
pub(crate) fn with_client<T>(f: impl FnOnce(&mut Client) -> T) -> Option<T> {
    state().map(|mut s| f(&mut s.client))
}

/// Pushes `rec` and waits (up to [`WAIT`]) until the Mac side has done it
/// and the work before it: for records whose answer the caller reads
/// right away. Whether it was done in time.
fn push_and_wait(rec: &Record) -> bool {
    let Some(mut s) = state() else { return false };
    s.client.push(rec);
    let fence = s.client.commit();
    s.client.wait(fence, WAIT).is_ok()
}

/// Texture identity, step 1 (`VICTORY_METAL_TEXTURES=1`, ottco-dev#29 item
/// 1): each host texture is made inside a key window in the ring header
/// (`Shared::open_texture_window`), so the Mac side can tell which
/// `MTLTexture` D3DMetal makes for it (`victory-metal-host`'s `identity`).
/// Count only: the PE side counts the windows it opened, the Mac side what
/// was made in them.
pub(crate) mod textures {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Mutex, OnceLock};
    use victory_metal_proto::{Shared, TextureDesc};

    /// The shared memory's base when the probe is on (bridge connected and
    /// `VICTORY_METAL_TEXTURES=1`).
    fn base() -> Option<usize> {
        static BASE: OnceLock<Option<usize>> = OnceLock::new();
        *BASE.get_or_init(|| {
            if !crate::switch::on("VICTORY_METAL_TEXTURES") || !super::on() {
                return None;
            }
            super::with_client(|c| c.shared().base() as usize)
        })
    }

    /// One window at a time: the key in the header names one creation.
    static WINDOW: Mutex<()> = Mutex::new(());
    /// Keys, which are bridge texture ids: below 2^32.
    static NEXT: AtomicU64 = AtomicU64::new(1);

    /// A new bridge texture id: what each key window gets, and what any
    /// other texture the bridge makes (#34's `MakeTexture`) takes, so one
    /// table on the Mac side holds them all.
    pub(crate) fn new_id() -> u32 {
        NEXT.fetch_add(1, Relaxed) as u32
    }

    /// A host texture's bridge texture (`victory-metal-host`'s `identity`):
    /// its id, and the `gpuResourceID` of D3DMetal's `MTLTexture` for it.
    /// The Mac side keeps that texture until this is dropped (with the host
    /// texture).
    #[derive(Debug)]
    pub(crate) struct Native {
        pub(crate) id: u32,
        pub(crate) resource: u64,
        /// The host texture's description, for telling views of all of it
        /// from views of part of it (`mirror`'s texture entries).
        pub(crate) desc: TextureDesc,
        /// The `MTLTextureType` D3DMetal made it with, if the Mac side said.
        pub(crate) mtl_type: Option<u32>,
        /// Its texture views made so far (bridge texture id and
        /// `gpuResourceID`, 0 if refused), by what they show.
        views: Mutex<HashMap<(u32, u32, u32, u32, u32), (u32, u64)>>,
    }

    impl Native {
        /// A texture view of it showing `s`, made on the Mac side the first
        /// time (waiting for it there: few distinct views, each made once):
        /// its bridge texture id and `gpuResourceID`; `None` if Metal
        /// refused it.
        pub(crate) fn view(&self, s: &super::mirror::Shape) -> Option<(u32, u64)> {
            let mut views = self.views.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&(id, resource)) = views.get(&s.key()) {
                return (resource != 0).then_some((id, resource));
            }
            let id = new_id();
            let reply = Box::new(0u64);
            let v = victory_metal_proto::TextureView {
                view: id,
                texture: self.id,
                texture_type: s.texture_type,
                first_mip: s.first_mip,
                mips: s.mips,
                first_slice: s.first_slice,
                slices: s.slices,
            };
            let at = std::ptr::from_ref::<u64>(&reply) as u64;
            super::push_and_wait(&victory_metal_proto::Record::make_texture_view(&v, at));
            // SAFETY: the Mac side wrote the answer before the wait ended
            // (or never: 0).
            let resource = unsafe { std::ptr::read_volatile(&*reply) };
            views.insert(s.key(), (id, resource));
            (resource != 0).then_some((id, resource))
        }
    }

    /// Whether the Mac side keeps the textures the bridge holds resident
    /// through a residency set on its queue (`VICTORY_METAL_TEXTURE_RESIDENCY=1`,
    /// read there too), so a shader that indexes the heap itself reads
    /// textures no table names without a `useResource` each pass.
    pub(crate) fn residency_set() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TEXTURE_RESIDENCY") && base().is_some())
    }

    /// Whether typed buffer views get texture buffer views
    /// (`VICTORY_METAL_TYPED=1`, bridge on).
    pub(crate) fn typed_enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_TYPED") && super::on())
    }

    /// Whether views that need a fold (a start off Metal's 16-byte grid)
    /// get an entry too (`VICTORY_METAL_TYPED_FOLD=1`): only for shaders that
    /// add the view's gap to their typed indices (`Options::typed_gap`,
    /// built with the same switch; the gap is in the native view-stride
    /// table, `Mirror::write`).
    pub(crate) fn fold_allowed() -> bool {
        crate::mac_switches::typed_gap()
    }

    /// Texture buffer views asked of the Mac side, by their buffer, offset
    /// in it, format and elements.
    type BufferViews = HashMap<(u32, u64, u32, u32), BufferView>;
    static BUFFER_VIEWS: Mutex<Option<BufferViews>> = Mutex::new(None);

    /// What became of a texture buffer view asked for.
    enum BufferView {
        /// Pushed, not yet answered: the Mac side writes its `gpuResourceID`
        /// and gap here (kept while the Mac side may still write).
        Asked(Box<[u64; 2]>),
        /// Answered: its `gpuResourceID` and gap (resource 0: refused).
        Done(u64, u32),
    }

    /// Typed views by what became of them: asked, served, left alone for
    /// needing a fold that is not allowed, refused (Metal), and the round
    /// trips the asks took ([`settle`]).
    pub(crate) static BUFFER_VIEW_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    /// Metal's offset alignment for texture buffers on Apple GPUs; the Mac
    /// side's answer has the gap it really made.
    const TEXEL_ALIGN: u64 = 16;

    /// A texture buffer view asked for: what its entry waits on.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) struct Ask {
        key: (u32, u64, u32, u32),
        /// The gap the answer should have (`texel::gap`): known without it,
        /// for the native view-stride table.
        pub(crate) gap: u32,
    }

    /// What asking for the texture buffer view of a typed view came to.
    pub(crate) enum Asked {
        /// Not served: the switch is off, the view has no registry buffer
        /// or format, or it needs a fold that is not allowed.
        No,
        /// Served: the `gpuResourceID` and the gap.
        Served(u64, u32),
        /// Metal refused it.
        Refused,
        /// Pushed to the Mac side, to be answered at the next [`settle`].
        Pending(Ask),
    }

    /// The texture buffer view of a typed buffer view of title memory
    /// `[start, start + bytes)` in `DXGI_FORMAT` `format`. A view not asked
    /// before is pushed to the Mac side without waiting ([`Asked::Pending`]):
    /// the asks of a heap's slots, made one by one, take one round trip
    /// together ([`settle`], when the heap is next read).
    pub(crate) fn ask_buffer_view(start: u64, bytes: u64, format: u32) -> Asked {
        if !typed_enabled() {
            return Asked::No;
        }
        let Some(f) = victory_metal_proto::texel::format(format) else {
            return Asked::No;
        };
        let Ok(elements) = u32::try_from(bytes / u64::from(f.bytes)) else {
            return Asked::No;
        };
        let Some((buffer, offset)) = super::resolve_buffer(start as usize, bytes as usize) else {
            return Asked::No;
        };
        if elements == 0 || (offset % TEXEL_ALIGN != 0 && !fold_allowed()) {
            BUFFER_VIEW_COUNTS[2].fetch_add(1, Relaxed);
            return Asked::No;
        }
        let Some(gap) = victory_metal_proto::texel::gap(offset, f.bytes, TEXEL_ALIGN as u32) else {
            BUFFER_VIEW_COUNTS[3].fetch_add(1, Relaxed);
            return Asked::Refused;
        };
        let ask = Ask { key: (buffer, offset, format, elements), gap };
        let mut views = BUFFER_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        match views.get_or_insert_default().entry(ask.key) {
            std::collections::hash_map::Entry::Occupied(e) => match e.get() {
                BufferView::Done(0, _) => Asked::Refused,
                &BufferView::Done(resource, misalign) => Asked::Served(resource, misalign),
                BufferView::Asked(_) => Asked::Pending(ask),
            },
            std::collections::hash_map::Entry::Vacant(e) => {
                BUFFER_VIEW_COUNTS[0].fetch_add(1, Relaxed);
                let reply = Box::new([0u64; 2]);
                let at = std::ptr::from_ref(&*reply) as u64;
                let id = new_id();
                let pushed = super::with_client(|c| {
                    c.push(&victory_metal_proto::Record::make_buffer_view(
                        id, buffer, format, elements, offset, at,
                    ));
                });
                if pushed.is_none() {
                    return Asked::No;
                }
                e.insert(BufferView::Asked(reply));
                Asked::Pending(ask)
            }
        }
    }

    /// The answer to `ask`, once [`settle`] has had it: its `gpuResourceID`
    /// and gap; `None` while unanswered, refused, or answered with another
    /// gap than the one its entry's table has.
    pub(crate) fn answer(ask: Ask) -> Option<(u64, u32)> {
        let views = BUFFER_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        match views.as_ref()?.get(&ask.key)? {
            &BufferView::Done(resource, misalign) if resource != 0 && misalign == ask.gap => {
                Some((resource, misalign))
            }
            _ => None,
        }
    }

    /// Waits once for every ask pushed and not yet answered (the Mac side
    /// does its records in order, so one fence covers them all) and takes
    /// the answers. Whether there was anything to wait for.
    pub(crate) fn settle() -> bool {
        let mut views = BUFFER_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(views) = views.as_mut() else { return false };
        if !views.values().any(|v| matches!(v, BufferView::Asked(_))) {
            return false;
        }
        let waited = super::with_client(|c| {
            let fence = c.commit();
            c.wait(fence, super::WAIT).is_ok()
        })
        .unwrap_or(false);
        BUFFER_VIEW_COUNTS[4].fetch_add(1, Relaxed);
        for v in views.values_mut() {
            let BufferView::Asked(reply) = v else { continue };
            if !waited {
                // Refused, not asked again; the Mac side may still write,
                // so the memory stays.
                BUFFER_VIEW_COUNTS[3].fetch_add(1, Relaxed);
                std::mem::forget(std::mem::replace(v, BufferView::Done(0, 0)));
                continue;
            }
            // SAFETY: the Mac side wrote the answer before the wait ended
            // (or never: zeros).
            let [resource, misalign] = unsafe { std::ptr::read_volatile(&**reply) };
            BUFFER_VIEW_COUNTS[if resource == 0 { 3 } else { 1 }].fetch_add(1, Relaxed);
            *v = BufferView::Done(resource, misalign as u32);
        }
        true
    }

    impl Drop for Native {
        fn drop(&mut self) {
            let views = std::mem::take(self.views.get_mut().unwrap_or_else(|e| e.into_inner()));
            super::with_client(|c| {
                for (id, resource) in views.into_values() {
                    if resource != 0 {
                        c.push(&victory_metal_proto::Record::forget_texture(id));
                    }
                }
                c.push(&victory_metal_proto::Record::forget_texture(self.id));
            });
            FORGOTTEN.fetch_add(1, Relaxed);
        }
    }

    /// Windows that got a texture, and bridge textures let go of.
    static MATCHED: AtomicU64 = AtomicU64::new(0);
    static FORGOTTEN: AtomicU64 = AtomicU64::new(0);

    /// Runs `make`, the creation of a host texture of description `d`,
    /// inside a key window (or just runs it when the probe is off), and
    /// the bridge texture the Mac side matched in it, if it did.
    /// shortcut: creations wait for each other while the probe is on.
    pub(crate) fn window<R>(d: TextureDesc, make: impl FnOnce() -> R) -> (R, Option<Native>) {
        let Some(base) = base() else {
            return (make(), None);
        };
        // SAFETY: the bridge's shared memory, mapped for the process's life.
        let shared = unsafe { Shared::new(base as *mut u8) };
        let _one = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
        let key = u64::from(new_id());
        shared.open_texture_window(key, &d);
        let made = make();
        let native = shared.texture_resource().map(|resource| Native {
            id: key as u32,
            resource,
            desc: d,
            mtl_type: shared.texture_type(),
            views: Mutex::default(),
        });
        shared.close_texture_window();
        if native.is_some() {
            MATCHED.fetch_add(1, Relaxed);
        }
        if key.is_power_of_two() {
            tracing::info!(
                windows = key,
                matched = MATCHED.load(Relaxed),
                let_go = FORGOTTEN.load(Relaxed),
                "native Metal: texture identity windows opened"
            );
        }
        (made, native)
    }
}

/// What the title's descriptor slots hold, as the native backend would see
/// them (MIGRATION_PLAN M2): raw and structured buffers it can serve from the
/// registry now, typed buffers and textures it needs Metal textures for (M3),
/// and buffers outside every registered range. Counted per slot made, and
/// logged every 5 s while slots are made.
pub(crate) mod census {
    use crate::descriptor::View;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    #[derive(Clone, Copy)]
    enum C {
        BufferResolved,
        BufferUnresolved,
        Typed,
        Texture,
        DefaultView,
        Sampler,
        Other,
    }
    const NAMES: [&str; 7] = [
        "buffers resolved",
        "buffers outside the registry",
        "typed buffers",
        "textures",
        "buffers in their own default view",
        "samplers",
        "other",
    ];
    static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);

    /// Whether a buffer view is raw or structured, from its description's
    /// words (D3D12's layout). Both kinds keep the flags in word 8; the
    /// structure stride is word 7 for a shader resource view (after
    /// `NumElements` in word 6) and word 5 for an unordered access view
    /// (before `CounterOffsetInBytes` in words 6 and 7).
    pub(super) fn raw_or_structured(desc: &[u32], unordered: bool) -> bool {
        let stride = if unordered { desc[5] } else { desc[7] };
        desc[8] & 1 != 0 || stride != 0
    }

    #[cfg(test)]
    mod tests {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;

        fn words<T>(desc: &T) -> [u32; 10] {
            assert_eq!(size_of::<T>(), 40);
            // SAFETY: 40 bytes of a plain description.
            unsafe { std::ptr::from_ref(desc).cast::<[u32; 10]>().read_unaligned() }
        }

        fn srv(format: DXGI_FORMAT, elements: u32, stride: u32, flags: D3D12_BUFFER_SRV_FLAGS) -> [u32; 10] {
            words(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 3,
                        NumElements: elements,
                        StructureByteStride: stride,
                        Flags: flags,
                    },
                },
            })
        }

        fn uav(format: DXGI_FORMAT, stride: u32, counter: u64, flags: D3D12_BUFFER_UAV_FLAGS) -> [u32; 10] {
            words(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 3,
                        NumElements: 1000,
                        StructureByteStride: stride,
                        CounterOffsetInBytes: counter,
                        Flags: flags,
                    },
                },
            })
        }

        #[test]
        fn shader_resource_views() {
            let none = D3D12_BUFFER_SRV_FLAG_NONE;
            // A typed view with any element count stays typed.
            assert!(!super::raw_or_structured(&srv(DXGI_FORMAT_R32_FLOAT, 1000, 0, none), false));
            assert!(super::raw_or_structured(&srv(DXGI_FORMAT_UNKNOWN, 1000, 16, none), false));
            let raw = D3D12_BUFFER_SRV_FLAG_RAW;
            assert!(super::raw_or_structured(&srv(DXGI_FORMAT_R32_TYPELESS, 1000, 0, raw), false));
        }

        #[test]
        fn unordered_access_views() {
            let none = D3D12_BUFFER_UAV_FLAG_NONE;
            assert!(!super::raw_or_structured(&uav(DXGI_FORMAT_R32_UINT, 0, 0, none), true));
            // A counter offset is not a stride.
            assert!(!super::raw_or_structured(&uav(DXGI_FORMAT_R32_UINT, 0, 4096, none), true));
            assert!(super::raw_or_structured(&uav(DXGI_FORMAT_UNKNOWN, 12, 0, none), true));
            let raw = D3D12_BUFFER_UAV_FLAG_RAW;
            assert!(super::raw_or_structured(&uav(DXGI_FORMAT_R32_TYPELESS, 0, 0, raw), true));
        }
    }

    fn buffer(at: u64, len: u64) -> C {
        if super::resolves(at as usize, len as usize) {
            C::BufferResolved
        } else {
            C::BufferUnresolved
        }
    }

    fn classify(view: &View) -> C {
        let resource_view = |resource: usize, desc: &Option<[u32; 10]>, unordered: bool| {
            let this = resource as crate::object::This;
            if crate::resource::host_copy(this).is_some() {
                return C::Texture;
            }
            match (crate::resource::buffer_bytes(this), desc) {
                (Some((data, len)), Some(d)) if raw_or_structured(d, unordered) => {
                    buffer(data as u64, len)
                }
                (Some(_), Some(_)) => C::Typed,
                (Some(_), None) => C::DefaultView,
                _ => C::Other,
            }
        };
        match view {
            &View::Constant(at, size) => buffer(at, u64::from(size)),
            View::Shader(r, d) => resource_view(*r, d, false),
            View::Unordered(r, _, d) => resource_view(*r, d, true),
            View::Sampler(_) | View::ConsoleSampler(_) => C::Sampler,
            // A view of memory with a resource description: a texture, or a
            // buffer whose width and address the words hold
            // (`descriptor::host::make`).
            View::Placed(unordered, resource, desc) => {
                if resource[0] != 1 {
                    return C::Texture;
                }
                let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                match <&[u32; 10]>::try_from(&desc[..10]) {
                    Ok(words) if raw_or_structured(words, *unordered) => buffer(at, len),
                    Ok(_) => C::Typed,
                    Err(_) => C::Other,
                }
            }
        }
    }

    /// Whether `view` is a typed buffer view (the census's `typed buffers`
    /// class), for the per-bind format check (`native_format_reads`).
    pub(crate) fn is_typed(view: &View) -> bool {
        matches!(classify(view), C::Typed)
    }

    /// Render target changes the host list really made (after the bind
    /// cache), and clears: each change ends a Metal render pass, a clear
    /// before a pass's first draw becomes its load action (docs/metal/RENDER_PATH.md).
    static PASSES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    /// Counts a target change (`kind` 0) or a clear (1 color, 2 depth).
    pub(crate) fn pass(kind: usize) {
        if on() {
            PASSES[kind].fetch_add(1, Relaxed);
        }
    }

    /// The pass plan's counts, in [`PassPlan`]'s order: passes, draws in
    /// them, clears folded into a load action, clears as passes of their
    /// own, passes broken by a dispatch, passes broken by a clear of one of
    /// their targets, target changes with no draw before the next.
    static PLAN: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
    const PASSES_MADE: usize = 0;
    const PASS_DRAWS: usize = 1;
    const FOLDED: usize = 2;
    const STANDALONE: usize = 3;
    const BY_DISPATCH: usize = 4;
    const BY_CLEAR: usize = 5;
    const UNUSED: usize = 6;
    /// Of the clears as passes of their own: before a dispatch, at the list's close.
    const BEFORE_DISPATCH: usize = 7;
    const AT_CLOSE: usize = 8;
    /// Draws whose pipeline's rasterizer state has no native counterpart
    /// (`native_raster`: conservative rasterization), lists with any, and
    /// lists with draws.
    const RASTER_DRAWS: usize = 9;
    const RASTER_LISTS: usize = 10;
    const DRAW_LISTS: usize = 11;

    /// A list's Metal render passes as they would be cut, beside the D3D12
    /// path (docs/metal/RENDER_PATH.md): a pass holds the draws between two
    /// target changes, a dispatch or a clear of one of its targets ends it,
    /// and a clear before a pass's first draw becomes its load action when
    /// it clears one of the pass's targets, or a pass of its own otherwise.
    #[derive(Default)]
    pub(crate) struct PassPlan {
        /// The targets set: render targets, then depth (title resources).
        targets: Vec<usize>,
        /// A pass with draws is open on `targets`.
        open: bool,
        draws: u64,
        /// Resources cleared since the last pass began.
        cleared: Vec<usize>,
        /// Counted since the list was opened, added to the census when
        /// it is closed.
        counts: [u64; 12],
    }

    impl PassPlan {
        fn end(&mut self) {
            if self.open {
                self.counts[PASSES_MADE] += 1;
                self.counts[PASS_DRAWS] += self.draws;
                (self.open, self.draws) = (false, 0);
            }
        }

        /// Pending clears run before the work that follows: as passes of
        /// their own.
        fn flush(&mut self, why: usize) {
            self.counts[STANDALONE] += self.cleared.len() as u64;
            self.counts[why] += self.cleared.len() as u64;
            self.cleared.clear();
        }

        /// The list set render targets `rtvs` and depth `depth` (0: none).
        pub(crate) fn targets(&mut self, rtvs: &[usize], depth: usize) {
            if !(cfg!(test) || on()) {
                return;
            }
            let mut t = rtvs.to_vec();
            if depth != 0 {
                t.push(depth);
            }
            if t == self.targets {
                return;
            }
            if self.open {
                self.end();
            } else if !self.targets.is_empty() {
                self.counts[UNUSED] += 1;
            }
            self.targets = t;
        }

        /// The list cleared `resource` (a render target or depth view's).
        pub(crate) fn clear(&mut self, resource: usize) {
            if !(cfg!(test) || on()) {
                return;
            }
            if self.open && self.targets.contains(&resource) {
                self.end();
                self.counts[BY_CLEAR] += 1;
            }
            self.cleared.push(resource);
        }

        /// A draw (`compute` false) or dispatch; `refused`: a draw whose
        /// rasterizer state has no native counterpart.
        pub(crate) fn work(&mut self, compute: bool, refused: bool) {
            if !(cfg!(test) || on()) {
                return;
            }
            if compute {
                if self.open {
                    self.end();
                    self.counts[BY_DISPATCH] += 1;
                }
                self.flush(BEFORE_DISPATCH);
                return;
            }
            if !self.open {
                self.open = true;
                let targets = &self.targets;
                let folded = self.cleared.iter().filter(|r| targets.contains(r)).count();
                self.counts[FOLDED] += folded as u64;
                self.counts[STANDALONE] += (self.cleared.len() - folded) as u64;
                self.cleared.clear();
            }
            self.draws += 1;
            if self.counts[DRAW_LISTS] == 0 {
                self.counts[DRAW_LISTS] = 1;
            }
            if refused {
                self.counts[RASTER_DRAWS] += 1;
                self.counts[RASTER_LISTS] = 1;
            }
        }

        /// What [`close`](Self::close) would add to the census (tests).
        #[cfg(test)]
        pub(crate) fn counts(mut self) -> [u64; 12] {
            self.end();
            self.flush(AT_CLOSE);
            self.counts
        }

        /// The list was closed.
        pub(crate) fn close(&mut self) {
            if !(cfg!(test) || on()) {
                return;
            }
            self.end();
            self.flush(AT_CLOSE);
            self.targets.clear();
            for (c, n) in PLAN.iter().zip(std::mem::take(&mut self.counts)) {
                c.fetch_add(n, Relaxed);
            }
        }
    }

    /// Indirect executions by kind (draw, indexed draw, dispatch, mesh
    /// dispatch): calls, records at most (the max counts), calls with a
    /// count buffer, calls whose records all lie in one registry buffer,
    /// calls whose count does, calls whose stride is the record's own size
    /// (Metal's indirect layouts are D3D12's for all four kinds).
    static INDIRECT: [[AtomicU64; 6]; 4] = [const { [const { AtomicU64::new(0) }; 6] }; 4];
    /// Executions of signatures of more than one argument, or of a kind
    /// none of the four (VIctory runs none of them).
    static INDIRECT_OTHER: AtomicU64 = AtomicU64::new(0);

    /// Counts an indirect execution of one-argument signature `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch).
    pub(crate) fn indirect(kind: u32, stride: u32, max: u32, arguments: u64, count: Option<u64>) {
        if !on() {
            return;
        }
        let (k, size) = match kind {
            0 => (0, 16),
            1 => (1, 20),
            2 => (2, 12),
            10 => (3, 12),
            _ => {
                INDIRECT_OTHER.fetch_add(1, Relaxed);
                return;
            }
        };
        let c = &INDIRECT[k];
        c[0].fetch_add(1, Relaxed);
        c[1].fetch_add(u64::from(max), Relaxed);
        let len = (u64::from(stride) * u64::from(max.max(1))) as usize;
        if super::resolves(arguments as usize, len) {
            c[3].fetch_add(1, Relaxed);
        }
        if let Some(at) = count {
            c[2].fetch_add(1, Relaxed);
            if super::resolves(at as usize, 4) {
                c[4].fetch_add(1, Relaxed);
            }
        }
        if stride == size || max <= 1 {
            c[5].fetch_add(1, Relaxed);
        }
    }

    /// Runs of indirect calls between barriers (one `Cmd::ClampIndirectRun`
    /// each): runs, calls in them, and runs of 1, 2-7, 8-63, 64 or more.
    static RUNS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

    /// A list's indirect calls since its last barrier: what one
    /// `Cmd::ClampIndirectRun` would clamp before them.
    #[derive(Default)]
    pub(crate) struct IndirectRuns {
        calls: u64,
    }

    impl IndirectRuns {
        pub(crate) fn call(&mut self) {
            if on() {
                self.calls += 1;
            }
        }
        /// A barrier or the list's close ends the run.
        pub(crate) fn end(&mut self) {
            let n = std::mem::take(&mut self.calls);
            if n == 0 {
                return;
            }
            RUNS[0].fetch_add(1, Relaxed);
            RUNS[1].fetch_add(n, Relaxed);
            let bucket = match n {
                1 => 2,
                2..=7 => 3,
                8..=63 => 4,
                _ => 5,
            };
            RUNS[bucket].fetch_add(1, Relaxed);
        }
    }

    /// Counts an indirect execution VIctory doesn't run (see [`INDIRECT_OTHER`]).
    pub(crate) fn indirect_other() {
        if on() {
            INDIRECT_OTHER.fetch_add(1, Relaxed);
        }
    }

    /// Draws (0) and dispatches (1) by what became of their host pipeline's
    /// native copy: made, refused, no copy.
    static BY_PIPELINE: [[AtomicU64; 3]; 2] = [const { [const { AtomicU64::new(0) }; 3] }; 2];

    /// Counts a draw or dispatch (`compute`) of host pipeline `key`.
    pub(crate) fn draw(key: usize, compute: bool) {
        if !on() {
            return;
        }
        let kind = match super::pipeline_answer(key) {
            Some(1) => 0,
            Some(_) => 1,
            None => 2,
        };
        BY_PIPELINE[usize::from(compute)][kind].fetch_add(1, Relaxed);
    }

    static SUBMISSIONS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static WORK: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    /// Counts a submission by its lists' (draws, dispatches): nothing,
    /// compute only, draws only, or both; with the dispatches in each kind.
    /// Compute-only submissions can go to the native queue whole, without
    /// any ordering against D3DMetal's (MIGRATION_PLAN M2).
    /// Whether the census runs (`VICTORY_METAL_CENSUS=1`, or the pipeline
    /// copies, whose counts it logs): it takes the registry's lock for every
    /// descriptor slot made, about 250,000 a second in the prison cell, which
    /// slowed loading; so it is off unless asked for.
    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            super::on() && (crate::switch::on("VICTORY_METAL_CENSUS") || super::pipelines_on())
        })
    }

    pub(crate) fn submission(lists: impl Iterator<Item = (u64, u64)>) {
        if !on() {
            return;
        }
        let (draws, dispatches) = lists.fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        let kind = match (draws, dispatches) {
            (0, 0) => 0,
            (0, _) => 1,
            (_, 0) => 2,
            _ => 3,
        };
        SUBMISSIONS[kind].fetch_add(1, Relaxed);
        WORK[kind].fetch_add(dispatches, Relaxed);
    }

    /// Submissions with bottom-of-pipe value writes, those whose writes the
    /// native side can all store (`Cmd::WriteValues`: each with an answered
    /// Mac-side buffer), and the writes: stored natively, left out for no
    /// registry buffer, left out for a registry buffer the Mac side has not
    /// answered or refused; last, the submissions whose writes all have a
    /// registry buffer (what the census counted before the answer was asked).
    static WRITES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

    /// Counts a submission's lists' native value writes ([`super::value_writes`]).
    pub(crate) fn writes(
        lists: impl Iterator<Item = (Vec<victory_metal_proto::ValueWrite>, usize, usize)>,
    ) {
        if !on() {
            return;
        }
        let (native, none, unanswered) = lists.fold((0, 0, 0), |a, (w, n, u)| (a.0 + w.len(), a.1 + n, a.2 + u));
        if native + none + unanswered == 0 {
            return;
        }
        WRITES[0].fetch_add(1, Relaxed);
        if none + unanswered == 0 {
            WRITES[1].fetch_add(1, Relaxed);
        }
        WRITES[2].fetch_add(native as u64, Relaxed);
        WRITES[3].fetch_add(none as u64, Relaxed);
        WRITES[4].fetch_add(unanswered as u64, Relaxed);
        if none == 0 {
            WRITES[5].fetch_add(1, Relaxed);
        }
    }

    /// Submissions with title copies, those whose copies the native side
    /// can all do (`Cmd::CopyBuffers`), and the copies: native, without a
    /// registry buffer over a range, and of the native ones those not
    /// 4-byte aligned (the byte-copy kernel's).
    static COPIES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

    /// Counts a submission's lists' native title copies
    /// (`HostList::native_copies`: copies, unresolved, unaligned of them).
    pub(crate) fn copies(
        lists: impl Iterator<Item = (Vec<victory_metal_proto::BufferCopy>, usize, usize)>,
    ) {
        if !on() {
            return;
        }
        let (native, unresolved, unaligned) =
            lists.fold((0, 0, 0), |a, (c, u, n)| (a.0 + c.len(), a.1 + u, a.2 + n));
        if native + unresolved == 0 {
            return;
        }
        COPIES[0].fetch_add(1, Relaxed);
        if unresolved == 0 {
            COPIES[1].fetch_add(1, Relaxed);
        }
        COPIES[2].fetch_add(native as u64, Relaxed);
        COPIES[3].fetch_add(unresolved as u64, Relaxed);
        COPIES[4].fetch_add(unaligned as u64, Relaxed);
    }

    /// Counts slot `view` (when the bridge is on).
    pub(crate) fn note(view: &View) {
        if !on() {
            return;
        }
        COUNTS[classify(view) as usize].fetch_add(1, Relaxed);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_none_or(|t| t.elapsed().as_secs() >= 5) {
            *last = Some(Instant::now());
            let counts: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
            let total: u64 = counts.iter().sum();
            let text = NAMES
                .iter()
                .zip(&counts)
                .filter(|(_, n)| **n > 0)
                .map(|(name, n)| format!("{name} {n}"))
                .collect::<Vec<_>>()
                .join(", ");
            tracing::info!("native Metal census of descriptor slots made, {total} in all: {text}");
            let s: Vec<u64> = SUBMISSIONS.iter().map(|c| c.load(Relaxed)).collect();
            let w: Vec<u64> = WORK.iter().map(|c| c.load(Relaxed)).collect();
            tracing::info!(
                "native Metal census of submissions: {} empty, {} compute only ({} dispatches), {} draws only, {} both ({} dispatches)",
                s[0],
                s[1],
                w[1],
                s[2],
                s[3],
                w[3]
            );
            tracing::info!(
                "native Metal census of value writes: {} submissions with writes, {} of them all storable natively (an answered Mac-side buffer over each), {} with a registry buffer over each; writes {} natively, {} without a registry buffer, {} in the registry without an answered Mac-side buffer",
                WRITES[0].load(Relaxed),
                WRITES[1].load(Relaxed),
                WRITES[5].load(Relaxed),
                WRITES[2].load(Relaxed),
                WRITES[3].load(Relaxed),
                WRITES[4].load(Relaxed)
            );
            tracing::info!("{}", crate::native_write_dests::line());
            tracing::info!(
                "native Metal census of title copies: {} submissions with copies, {} of them all native-able; copies {} native-able, {} without a registry buffer; of the native-able {} not 4-byte aligned (byte-copy kernel)",
                COPIES[0].load(Relaxed),
                COPIES[1].load(Relaxed),
                COPIES[2].load(Relaxed),
                COPIES[3].load(Relaxed),
                COPIES[4].load(Relaxed)
            );
            tracing::info!(
                "native Metal census of passes: {} render target changes, {} color clears, {} depth clears",
                PASSES[0].load(Relaxed),
                PASSES[1].load(Relaxed),
                PASSES[2].load(Relaxed)
            );
            let i: Vec<Vec<u64>> = INDIRECT.iter().map(|k| k.iter().map(|c| c.load(Relaxed)).collect()).collect();
            let kind = |n: &str, c: &[u64]| {
                format!(
                    "{n} {} calls ({} records at most, {} with a count, arguments in one registry buffer {}, count {}, stride the record's size {})",
                    c[0], c[1], c[2], c[3], c[4], c[5]
                )
            };
            tracing::info!(
                "native Metal indirect executions: {}; {}; {}; {}; {} of other signatures",
                kind("draws", &i[0]),
                kind("indexed draws", &i[1]),
                kind("dispatches", &i[2]),
                kind("mesh dispatches", &i[3]),
                INDIRECT_OTHER.load(Relaxed)
            );
            let r: Vec<u64> = RUNS.iter().map(|c| c.load(Relaxed)).collect();
            tracing::info!(
                "native Metal indirect runs between barriers: {} runs of {} calls ({:.1} each); of 1 call {}, 2-7 {}, 8-63 {}, 64 or more {}",
                r[0],
                r[1],
                r[1] as f64 / r[0].max(1) as f64,
                r[2],
                r[3],
                r[4],
                r[5]
            );
            let p: Vec<u64> = PLAN.iter().map(|c| c.load(Relaxed)).collect();
            tracing::info!(
                "native Metal pass plan: {} passes ({:.1} draws each), ended by a dispatch {}, by a clear of a target {}; clears as load actions {}, as passes of their own {} ({} before a dispatch, {} at a list's close, the rest for other targets); {} target changes with no draw; {} draws of a refused rasterizer state, in {} of {} lists with draws",
                p[PASSES_MADE],
                p[PASS_DRAWS] as f64 / p[PASSES_MADE].max(1) as f64,
                p[BY_DISPATCH],
                p[BY_CLEAR],
                p[FOLDED],
                p[STANDALONE],
                p[BEFORE_DISPATCH],
                p[AT_CLOSE],
                p[UNUSED],
                p[RASTER_DRAWS],
                p[RASTER_LISTS],
                p[DRAW_LISTS]
            );
            let by =
                |k: usize| std::array::from_fn::<u64, 3, _>(|i| BY_PIPELINE[k][i].load(Relaxed));
            let (d, c) = (by(0), by(1));
            tracing::info!(
                "native Metal census of binds by native copy of the pipeline (made, refused, none): draws {}/{}/{}, dispatches {}/{}/{}",
                d[0],
                d[1],
                d[2],
                c[0],
                c[1],
                c[2]
            );
            let (sent, made, refused) = super::pipeline_counts();
            tracing::info!(
                "native Metal compute pipelines from DXIL: {sent} sent, {made} made, {refused} refused"
            );
            let st = super::stage_counts();
            tracing::info!(
                "native Metal graphics stages from DXIL (sent, made, refused): vertex {:?}, pixel {:?}, mesh {:?}, amplification {:?}",
                st[0],
                st[1],
                st[2],
                st[3]
            );
            let (with, zero, part, past, typed) = super::mirror::counts();
            tracing::info!(
                "native Metal mirror heaps: {with} entries written with a buffer address ({part} of views showing part of their buffer, {typed} of typed views), {zero} as zero ({past} views running past their buffer; {})",
                super::mirror::zero_counts()
            );
            if super::textures::typed_enabled() {
                let c = &super::textures::BUFFER_VIEW_COUNTS;
                tracing::info!(
                    "native Metal typed buffer views (asked of the Mac side, served, left alone for needing a fold, refused; round trips for the asks): {}, {}, {}, {}; {}",
                    c[0].load(Relaxed),
                    c[1].load(Relaxed),
                    c[2].load(Relaxed),
                    c[3].load(Relaxed),
                    c[4].load(Relaxed)
                );
            }
            let (made, left) = super::mirror::sampler_counts();
            tracing::info!(
                "native Metal mirror sampler heaps: {made} sampler entries written, {left} samplers left without one"
            );
            let t = super::mirror::texture_counts();
            tracing::info!(
                "native Metal mirror texture views: {} written with the bridge texture, {} with a texture view; not yet: no bridge texture {}, mips past the texture's {}, slices past it {}, another format {}, a swizzle {}, another dimension or plane {}, no host texture {}, view refused {}",
                t[8],
                t[9],
                t[0],
                t[1],
                t[2],
                t[3],
                t[4],
                t[5],
                t[6],
                t[7]
            );
            let g = super::target_counts();
            tracing::info!(
                "native Metal render target and depth views checked (VICTORY_METAL_NATIVE_DRAWS): {} attached as the whole bridge texture, {} as a texture view of one mip or slice; not attached: no bridge texture {}, layers {}, samples {}, volume {}, another dimension or out of range {}, view refused {}",
                g[0],
                g[1],
                g[2],
                g[3],
                g[4],
                g[5],
                g[6],
                g[7]
            );
            let (n, by) = super::render_counts();
            tracing::info!(
                "native Metal render pipelines: {n} sent, {} made, {} refused by Metal, {} for a format, {} for an input layout, {} for a geometry shader, {} for a stage, {} not answered yet; {} pipelines or stages left out (ring full)",
                by[1],
                by[2],
                by[3],
                by[4],
                by[5],
                by[6],
                by[0],
                super::LEFT_OUT.load(std::sync::atomic::Ordering::Relaxed)
            );
            let (n, made, refused) = super::depth_counts();
            tracing::info!(
                "native Metal depth and stencil states: {n} sent, {made} made, {refused} refused; {} graphics pipelines with the depth bounds test",
                super::DEPTH_BOUNDS.load(std::sync::atomic::Ordering::Relaxed)
            );
            let r = super::RASTERS.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
            tracing::info!(
                "native Metal rasterizer states: refused {} conservative, {} forced sample count, {} mode; {} wireframe, {} not culled, {} depth clamped, {} depth biased ({} on D24)",
                r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]
            );
        }
    }
}

/// The count-only recorder (`VICTORY_METAL_RECORD=1`, RENDER_PATH.md step
/// 3): which submissions could run on the native queue whole as things
/// stand, and what stops the others. Nothing it sees changes what goes to
/// D3D12.
pub(crate) mod recorder {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    /// A draw or dispatch whose pipeline has no native copy (refused, or
    /// not answered yet).
    pub(crate) const PIPELINE: u32 = 1 << 0;
    /// A draw with render targets or depth: not native textures yet.
    pub(crate) const TARGETS: u32 = 1 << 1;
    /// A stage reading texture or sampler descriptors.
    pub(crate) const TEXTURES: u32 = 1 << 2;
    /// An indirect execution the native side can't clamp (#32): a
    /// signature of more than one argument, or records or a count outside
    /// the registry.
    pub(crate) const INDIRECT: u32 = 1 << 3;
    /// A title buffer copy or move with a range outside the registry
    /// (the others are `Cmd::CopyBuffers`, #28).
    pub(crate) const COPY: u32 = 1 << 4;
    /// A value write to memory with no answered Mac-side buffer over it:
    /// outside the registry, or in a region Metal refused or has not answered
    /// (the others are `Cmd::WriteValues`, #26; timestamps stay a CPU write
    /// after the fence, and so do these with `VICTORY_METAL_CPU_WRITES=1`).
    pub(crate) const WRITE: u32 = 1 << 5;
    /// A UAV clear.
    pub(crate) const CLEAR: u32 = 1 << 6;
    /// A draw or dispatch whose native top-level argument buffer is not
    /// whole (#22), or every one without `VICTORY_METAL_ARGS`.
    pub(crate) const ROOT_ARGS: u32 = 1 << 7;
    /// A pass of VIctory's own that the native side has no copy of (the
    /// ambient estimate, `crate::ambient`).
    pub(crate) const OWN: u32 = 1 << 8;
    /// A stage reading or writing a buffer with a format: its typed view's
    /// texture is not in the mirror (raw and structured reads go through the
    /// entry's GPU address, typed views' too).
    pub(crate) const FORMAT: u32 = 1 << 9;
    /// Render state or a clear the native pass encoder can't take: a draw
    /// without a viewport, scissor, depth state or rasterizer settings of
    /// its own, an adjacency or patch topology, rectangles, a partial clear
    /// (`VICTORY_METAL_NATIVE_DRAWS`). Mesh draws are no longer one: they are
    /// recorded with zero object and mesh threads, the Mac side's pipeline's
    /// own (reflection of the converted mesh stage). A mesh pipeline with an
    /// amplification stage does not reach here: no host pipeline is made.
    pub(crate) const PASSES: u32 = 1 << 10;

    /// How a list's programs write: heap UAVs, root UAVs, title memory
    /// (`crate::memory`), with write marks, any stage reading title memory.
    pub(crate) const WRITES_HEAP: u32 = 1 << 0;
    pub(crate) const WRITES_ROOT: u32 = 1 << 1;
    pub(crate) const WRITES_MEMORY: u32 = 1 << 2;
    pub(crate) const WRITES_MARKS: u32 = 1 << 3;
    pub(crate) const WRITES_READS_MEMORY: u32 = 1 << 4;

    pub(crate) fn writes_text(bits: u32) -> String {
        let names = ["heap UAVs", "root UAVs", "title memory", "write marks", "reads title memory"];
        let v: Vec<&str> = names.iter().enumerate().filter(|&(i, _)| bits & 1 << i != 0).map(|(_, n)| *n).collect();
        if v.is_empty() { "nothing marked".into() } else { v.join(", ") }
    }
    const REASONS: usize = 11;
    const NAMES: [&str; REASONS] = [
        "pipeline",
        "render targets",
        "textures",
        "indirect",
        "title copies",
        "immediate writes",
        "UAV clears",
        "root arguments",
        "VIctory's own passes",
        "format reads",
        "render state",
    ];

    /// One command of a list's native copy, in the list's order (#35, step
    /// 1: recorded beside the host list, nothing pushed).
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) enum NativeOp {
        /// A dispatch: native pipeline id (none if no copy was sent), group
        /// counts, its argument buffer's GPU address (none if not whole).
        /// The textures it reads or writes through the heap are in
        /// `textures`.
        Dispatch {
            pipeline: Option<u32>,
            groups: [u32; 3],
            args: Option<u64>,
            textures: Vec<victory_metal_proto::TextureUse>,
        },
        /// An indirect dispatch: pipeline, the record's title address, the
        /// argument buffer, textures.
        DispatchIndirect {
            pipeline: Option<u32>,
            record: u64,
            args: Option<u64>,
            textures: Vec<victory_metal_proto::TextureUse>,
        },
        /// A title buffer copy or move, both ranges in the registry.
        Copy(victory_metal_proto::BufferCopy),
        /// A title barrier (ends a run of indirect clamps).
        Barrier,
        /// Render targets, clears and draws (`VICTORY_METAL_NATIVE_DRAWS`),
        /// as the encoder takes them.
        Render(victory_metal_proto::native::ListOp),
    }

    /// Lists whose recorder said whole, and of them: those whose native
    /// copy holds as many dispatches as the host list got, and those
    /// whose every dispatch has a pipeline and an argument buffer; native
    /// ops in whole lists; dispatches with no pipeline id, with no
    /// argument buffer.
    static COPIES: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

    /// A whole list's native copy, checked against its host list's counts.
    pub(crate) fn copy_of(ops: &[NativeOp], dispatches: u64) {
        if !on() {
            return;
        }
        // The host counts its direct dispatches only.
        let (mut n, mut no_id, mut no_args) = (0u64, 0u64, 0u64);
        for op in ops {
            if let NativeOp::Dispatch { pipeline, args, .. } | NativeOp::DispatchIndirect { pipeline, args, .. } = op {
                n += u64::from(matches!(op, NativeOp::Dispatch { .. }));
                no_id += u64::from(pipeline.is_none());
                no_args += u64::from(args.is_none());
            }
        }
        COPIES[0].fetch_add(1, Relaxed);
        if n == dispatches {
            COPIES[1].fetch_add(1, Relaxed);
        }
        if no_id == 0 && no_args == 0 {
            COPIES[2].fetch_add(1, Relaxed);
        }
        COPIES[3].fetch_add(ops.len() as u64, Relaxed);
        COPIES[4].fetch_add(no_id, Relaxed);
        COPIES[5].fetch_add(no_args, Relaxed);
    }

    /// Native execution (#35 step 3, `VICTORY_METAL_NATIVE_EXEC=1`, with
    /// the recorder): whole lists' copies are encoded as ring records
    /// (`victory_metal_proto::native`) and counted. Nothing is pushed yet:
    /// D3D12 still runs every list until memory coherence (step 2) is
    /// settled.
    pub(crate) fn exec_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| on() && crate::switch::on("VICTORY_METAL_NATIVE_EXEC"))
    }

    /// Whole lists encoded, their records and record bytes; lists refused
    /// for an indirect record outside the registry (or no scratch), an
    /// argument buffer outside the ring, no dispatch, a dispatch with no
    /// pipeline or argument buffer; indirect dispatches in the lists tried.
    /// Beyond those: whole lists with draws encoded, refused for a vertex or
    /// index buffer outside the registry, for a draw with no target.
    static ENCODED: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

    /// What `VICTORY_METAL_NATIVE_DRAWS` asks of the recorder (it needs
    /// `VICTORY_METAL_NATIVE_EXEC`): 0 off; 1 draw lists recorded and
    /// encoded, texture and sampler descriptors still stopping a list; 2
    /// (`census`) the same with them not stopping it, to see how far the
    /// encoder gets on real lists. Nothing is pushed either way.
    pub(crate) fn draws_mode() -> u8 {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            if !exec_on() {
                return 0;
            }
            match std::env::var("VICTORY_METAL_NATIVE_DRAWS").as_deref() {
                Ok("census") => 2,
                Ok(v) if crate::switch::value_is_on(Some(std::ffi::OsStr::new(v))) => 1,
                _ => 0,
            }
        })
    }

    /// Whether draws, targets and clears are recorded as native ops.
    pub(crate) fn draws_on() -> bool {
        draws_mode() > 0
    }

    /// Whether the `format reads` reason is worked out per bind, from the
    /// typed views the mirror holds for the buffers a shader reads
    /// (`native_format_reads`): with `VICTORY_METAL_TYPED=1`, which serves
    /// them. Without it every shader with format accesses keeps the reason.
    pub(crate) fn format_per_bind() -> bool {
        on() && super::textures::typed_enabled()
    }

    /// Whether a value write with no usable Mac-side buffer stays a CPU
    /// store after the list has run instead of stopping the list
    /// (`VICTORY_METAL_CPU_WRITES=1`, off by default): the store the host
    /// does for every list today (`HostList::defer_write`) and for timestamps
    /// natively. Nothing native can read or write such memory, so a store
    /// after the list's fence is what the title would see in order.
    pub(crate) fn cpu_writes() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| on() && crate::switch::on("VICTORY_METAL_CPU_WRITES"))
    }

    /// Encodes a whole list's native copy (`exec_on`): its records, counted
    /// when `count`.
    pub(crate) fn encode(
        ops: &[NativeOp],
        writes: &[victory_metal_proto::ValueWrite],
        count: bool,
    ) -> Option<Vec<victory_metal_proto::Record>> {
        let add = |i: usize, n: u64| {
            if count {
                ENCODED[i].fetch_add(n, Relaxed);
            }
        };
        use victory_metal_proto::native::{Env, ListOp, Refused, records};
        let mut list = Vec::with_capacity(ops.len());
        for op in ops {
            if let NativeOp::Render(r) = op {
                list.push(r.clone());
                continue;
            }
            list.push(match op {
                NativeOp::Dispatch { pipeline: Some(pipeline), groups, args: Some(args), textures } => {
                    ListOp::Dispatch { pipeline: *pipeline, groups: *groups, args: *args, textures: textures.clone() }
                }
                NativeOp::Dispatch { .. } => {
                    add(6, 1);
                    return None;
                }
                NativeOp::DispatchIndirect { pipeline: Some(pipeline), record, args: Some(args), textures } => {
                    ListOp::DispatchIndirect { pipeline: *pipeline, record: *record, args: *args, textures: textures.clone() }
                }
                NativeOp::DispatchIndirect { .. } => {
                    add(6, 1);
                    return None;
                }
                NativeOp::Copy(c) => ListOp::Copy(*c),
                NativeOp::Barrier => ListOp::Barrier,
                NativeOp::Render(_) => unreachable!("taken above"),
            });
        }
        let indirect = list.iter().filter(|o| victory_metal_proto::native::scratch_needed(std::slice::from_ref(o)) > 0).count() as u64;
        let env = Env {
            scratch: if indirect > 0 { super::args::scratch(victory_metal_proto::native::scratch_needed(&list)) } else { None },
            widest: crate::indirect::widest(),
            ..Env::default()
        };
        add(7, indirect);
        let drawn = list.iter().any(|o| matches!(o, ListOp::Draw(_)));
        match records(&list, writes, env, super::args::locate, super::locate_title) {
            Ok(r) => {
                add(0, 1);
                add(8, u64::from(drawn));
                add(1, r.len() as u64);
                add(2, r.iter().map(|r| r.size() as u64).sum());
                Some(r)
            }
            Err(why) => {
                let i = match why {
                    Refused::Record | Refused::Scratch => 3,
                    Refused::Unlocated => 4,
                    Refused::Empty => 5,
                    Refused::Buffer => 9,
                    Refused::Targets => 10,
                };
                add(i, 1);
                None
            }
        }
    }

    /// Whether it runs (`VICTORY_METAL_RECORD=1`, bridge on). The switch
    /// is read first, so lists never connect to the bridge through it.
    pub(crate) fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_RECORD") && super::on())
    }

    /// Draws and dispatches: all, and with nothing of their own in the way
    /// (pipeline made, no targets, no textures); per reason, how many it
    /// stopped.
    static BINDS: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];
    static BIND_REASONS: [[AtomicU64; REASONS]; 2] = [const { [const { AtomicU64::new(0) }; REASONS] }; 2];

    /// Why a bind's texture or sampler descriptors are not all served
    /// natively (`VICTORY_METAL_NATIVE_DRAWS=1`'s per-bind check; the first
    /// that the bind's stages hit). Each is a counted reason in the census
    /// line.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum TextureBlock {
        /// A texture or sampler read through something that is not a table
        /// of a bound heap (a root value, or a table outside the bound heaps).
        Unmapped = 0,
        /// The heap it is read from has no mirror (`VICTORY_METAL_MIRROR`
        /// off).
        NoMirror = 1,
        /// A texture slot with no native entry: unwritten, a texture without
        /// a bridge texture (the mirror's own counts say why), or a buffer's
        /// entry where a texture is read.
        NoTexture = 2,
        /// A sampler slot with no native entry: unwritten, or a sampler
        /// Metal has none like (`mirror::sampler_counts`).
        NoSampler = 3,
    }

    const TEXTURE_BLOCKS: usize = 4;
    const TEXTURE_BLOCK_NAMES: [&str; TEXTURE_BLOCKS] = [
        "a slot outside the bound heaps",
        "a heap with no mirror",
        "a texture slot with no native texture",
        "a sampler slot with no native sampler",
    ];

    /// Binds that read textures or samplers: all, served natively; per
    /// [`TextureBlock`], those stopped by it; textures declared in use in
    /// the served binds; binds of shaders that index the heap itself
    /// (their textures are not declared).
    static TEXTURE_BINDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static TEXTURE_BLOCKED: [AtomicU64; TEXTURE_BLOCKS] = [const { AtomicU64::new(0) }; TEXTURE_BLOCKS];
    static TEXTURES_DECLARED: AtomicU64 = AtomicU64::new(0);
    static BINDLESS_BINDS: AtomicU64 = AtomicU64::new(0);

    /// What the per-bind check made of a bind that reads textures or
    /// samplers: the textures it declares, or what stopped it.
    pub(crate) fn texture_bind(found: Result<usize, TextureBlock>) {
        TEXTURE_BINDS[0].fetch_add(1, Relaxed);
        match found {
            Ok(n) => {
                TEXTURE_BINDS[1].fetch_add(1, Relaxed);
                TEXTURES_DECLARED.fetch_add(n as u64, Relaxed);
            }
            Err(why) => {
                TEXTURE_BLOCKED[why as usize].fetch_add(1, Relaxed);
            }
        }
    }

    /// A bind of shaders that index the heap itself (bindless): the
    /// textures they reach that way are not named by any table.
    pub(crate) fn bindless_bind() {
        BINDLESS_BINDS.fetch_add(1, Relaxed);
    }

    /// A draw or dispatch (`compute`) of host pipeline `key` in `list`.
    pub(crate) fn bind(
        list: &crate::host::HostList,
        key: usize,
        compute: bool,
        targets: bool,
        textures: bool,
        format: bool,
    ) {
        let mut bits = 0;
        if super::pipeline_answer(key) != Some(1) {
            bits |= PIPELINE;
        }
        if targets {
            bits |= TARGETS;
        }
        if textures {
            bits |= TEXTURES;
        }
        if format {
            bits |= FORMAT;
        }
        let c = usize::from(compute);
        BINDS[c][0].fetch_add(1, Relaxed);
        if bits == 0 {
            BINDS[c][1].fetch_add(1, Relaxed);
        }
        for (i, r) in BIND_REASONS[c].iter().enumerate() {
            if bits & 1 << i != 0 {
                r.fetch_add(1, Relaxed);
            }
        }
        list.block_native(bits);
    }

    /// Submissions with work: all, native whole; per reason, those it is
    /// in, and those it alone stops (what solving it would free).
    static SUBMISSIONS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static WORK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static IN: [AtomicU64; REASONS] = [const { AtomicU64::new(0) }; REASONS];
    static ALONE: [AtomicU64; REASONS] = [const { AtomicU64::new(0) }; REASONS];
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);

    /// A submission: per list its (draws, dispatches) and reasons.
    pub(crate) fn submission(lists: impl Iterator<Item = ((u64, u64), u32)>) {
        if !on() {
            return;
        }
        let (work, bits) = lists.fold((0, 0), |a, ((d, c), b)| (a.0 + d + c, a.1 | b));
        if work == 0 {
            return;
        }
        SUBMISSIONS[0].fetch_add(1, Relaxed);
        WORK[0].fetch_add(work, Relaxed);
        if bits == 0 {
            SUBMISSIONS[1].fetch_add(1, Relaxed);
            WORK[1].fetch_add(work, Relaxed);
        }
        for i in 0..REASONS {
            if bits & 1 << i != 0 {
                IN[i].fetch_add(1, Relaxed);
                if bits == 1 << i {
                    ALONE[i].fetch_add(1, Relaxed);
                }
            }
        }
        report();
    }

    fn report() {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|t| t.elapsed().as_secs() < 5) {
            return;
        }
        *last = Some(Instant::now());
        let load = |a: &[AtomicU64]| a.iter().map(|c| c.load(Relaxed)).collect::<Vec<_>>();
        let (s, w, inn, alone) = (load(&SUBMISSIONS), load(&WORK), load(&IN), load(&ALONE));
        let reasons = NAMES
            .iter()
            .enumerate()
            .map(|(i, n)| format!("{n} {}/{}", inn[i], alone[i]))
            .collect::<Vec<_>>()
            .join(", ");
        tracing::info!(
            "native Metal recorder: {} of {} submissions with work could run natively whole ({} of {} draws and dispatches); in / alone stopping: {reasons}",
            s[1],
            s[0],
            w[1],
            w[0]
        );
        let line = |c: usize| {
            let b = load(&BINDS[c]);
            let r = load(&BIND_REASONS[c]);
            let by = NAMES
                .iter()
                .enumerate()
                .filter(|&(i, _)| i < 3 || 1 << i == FORMAT)
                .map(|(i, n)| format!("{n} {}", r[i]))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{} of {} clear ({by})", b[1], b[0])
        };
        tracing::info!("native Metal recorder, per bind: draws {}; dispatches {}", line(0), line(1));
        if format_per_bind() {
            tracing::info!("{}", crate::native_format_reads::line());
        }
        if draws_mode() == 1 {
            let n = load(&TEXTURE_BINDS);
            let by = TEXTURE_BLOCK_NAMES
                .iter()
                .zip(load(&TEXTURE_BLOCKED))
                .map(|(name, n)| format!("{name} {n}"))
                .collect::<Vec<_>>()
                .join(", ");
            let bindless = if super::textures::residency_set() {
                "their textures are kept resident by the Mac side's residency set"
            } else {
                "their textures are not declared"
            };
            tracing::info!(
                "native Metal texture binds (per-bind check): {} draws and dispatches read textures or samplers, {} served natively ({} textures declared in use); stopped by: {by}; {} binds index the heap itself ({bindless})",
                n[0],
                n[1],
                TEXTURES_DECLARED.load(Relaxed),
                BINDLESS_BINDS.load(Relaxed)
            );
            crate::draw::native_slots::report();
        }
        let c = load(&COPIES);
        tracing::info!(
            "native Metal list copies: {} whole lists, {} with every dispatch copied, {} with every dispatch's pipeline and arguments; {} native ops; dispatches without a pipeline id {}, without an argument buffer {}",
            c[0], c[1], c[2], c[3], c[4], c[5]
        );
        if super::compare::on() {
            super::compare::report();
        }
        if exec_on() {
            let e = load(&ENCODED);
            tracing::info!(
                "native Metal execution (encode only, nothing pushed): {} whole lists encoded as {} records ({} bytes); refused: {} indirect record outside the registry, {} argument buffer outside the ring, {} no dispatch, copy or write, {} a dispatch with no pipeline or arguments; {} indirect dispatches clamped in runs; {} of the lists encoded have draws, refused for a vertex or index buffer outside the registry {}, a draw with no target {}",
                e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8], e[9], e[10]
            );
        }
    }
}

/// The registry buffer and offset of title address `at` (12 bytes: an
/// indirect dispatch record), for a native record to name.
pub(crate) fn locate_title(at: u64) -> Option<(u32, u64)> {
    let r = state()?.registry.resolve(at as usize, 12)?;
    Some((r.buffer, r.offset))
}

/// Why a render target or depth view is not attached natively (counted, in
/// [`target_counts`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TargetWhy {
    /// Its texture has no host texture or no bridge texture (made outside a
    /// key window, or `VICTORY_METAL_TEXTURES` is off).
    NoBridge = 0,
    /// A view of more than one slice (layered rendering), or the default view
    /// of an array texture.
    Array = 1,
    /// A multisampled texture or view.
    Multisample = 2,
    /// A 3D texture or view.
    Volume = 3,
    /// Another dimension, a plane, or a mip or slice past the texture's.
    Dimension = 4,
    /// Metal refused the texture view of the mip or slice.
    Refused = 5,
}

const TARGET_WHY: usize = 6;

/// Render target and depth views checked: attached as the whole bridge
/// texture, attached as a texture view of one mip or slice, then those not
/// attached by [`TargetWhy`].
static TARGET_VIEWS: [std::sync::atomic::AtomicU64; TARGET_WHY + 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; TARGET_WHY + 2];

/// The counts of [`TARGET_VIEWS`], for the census line.
pub(crate) fn target_counts() -> [u64; TARGET_WHY + 2] {
    std::array::from_fn(|k| TARGET_VIEWS[k].load(std::sync::atomic::Ordering::Relaxed))
}

/// The bridge texture a native render pass attaches for a render target or
/// depth view of title texture `resource` showing `subresources` (`(mip,
/// first slice, slices)`, `RtvRecord::subresources`): its id and the size
/// of the subresource. The bridge texture is D3DMetal's own `MTLTexture` of
/// the host texture (`textures`), attached itself when the view is the
/// whole of a one-layer 2D texture's mip 0; one mip or slice is a texture
/// view of it (`Cmd::MakeTextureView`, made the first time). Layers,
/// samples and volumes are refused, by [`TargetWhy`].
pub(crate) fn target_view(
    resource: crate::object::This,
    subresources: Result<(u32, u32, u32), TargetWhy>,
) -> Result<(u32, u32, u32), TargetWhy> {
    let made = (|| {
        let (mip, first, slices) = subresources?;
        let host = crate::resource::host_copy(resource).ok_or(TargetWhy::NoBridge)?;
        let n = host.native.as_ref().ok_or(TargetWhy::NoBridge)?;
        let d = &n.desc;
        // `D3D12_RESOURCE_DIMENSION_TEXTURE2D` is 3, the 3D texture 4.
        match d.dimension {
            3 => {}
            4 => return Err(TargetWhy::Volume),
            _ => return Err(TargetWhy::Dimension),
        }
        if d.samples > 1 {
            return Err(TargetWhy::Multisample);
        }
        let (mips, layers) = mirror::extent(d);
        if mip >= mips || first >= layers {
            return Err(TargetWhy::Dimension);
        }
        if slices == u32::MAX && layers > 1 || slices != u32::MAX && slices != 1 {
            return Err(TargetWhy::Array);
        }
        let size = (d.width.checked_shr(mip).unwrap_or(0).max(1), d.height.checked_shr(mip).unwrap_or(0).max(1));
        if (mip, first, layers) == (0, 0, 1) {
            return Ok((n.id, size, false));
        }
        // `MTLTextureType2D`.
        let shape = mirror::Shape { texture_type: 2, first_mip: mip, mips: 1, first_slice: first, slices: 1, min_lod: 0 };
        let (view, _) = n.view(&shape).ok_or(TargetWhy::Refused)?;
        Ok((view, size, true))
    })();
    let k = match made {
        Ok((_, _, view)) => usize::from(view),
        Err(why) => 2 + why as usize,
    };
    TARGET_VIEWS[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    made.map(|(id, (w, h), _)| (id, w, h))
}

/// Whether `[at, at + len)` lies in one registered buffer.
fn resolves(at: usize, len: usize) -> bool {
    state().is_some_and(|s| s.registry.resolve(at, len).is_some())
}

/// The native backend's mirror of a host descriptor heap: an array of Metal
/// Shader Converter descriptor table entries (`IRDescriptorTableEntry`: GPU
/// address, texture view id, metadata; 24 bytes) per slot, in shared memory
/// the GPU reads (`VICTORY_METAL_MIRROR=1`). Buffer slots hold
/// `{gpuVA, 0, byte length}` from the registry (the format `tools/metal/msc-smoke`
/// proves); texture slots `{0, textureViewID, LOD clamp}` of D3DMetal's own
/// `MTLTexture` or a view of it (`VICTORY_METAL_TEXTURES=1`), typed buffers a
/// texture buffer view (`VICTORY_METAL_TYPED=1`); sampler heaps are mirrored
/// too, `{sampler gpuResourceID, 0, LOD bias}` per slot. Anything the native
/// side has nothing for stays zero, and the recorder's per-bind check
/// refuses a draw that reads it.
pub(crate) mod mirror {
    use crate::descriptor::View;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Bytes of one table entry.
    pub(crate) const ENTRY: usize = 24;

    /// Whether heaps are mirrored (`VICTORY_METAL_MIRROR=1`, bridge on).
    pub(crate) fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| super::on() && crate::switch::on("VICTORY_METAL_MIRROR"))
    }

    /// Entries written: with a buffer address, and zero (null, texture,
    /// typed buffer, or a buffer outside the registry).
    static WRITTEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    /// Native-only slots of registry runs: made for root views
    /// ([`Mirror::title_slot`]), pairs made for the native page table
    /// ([`Mirror::run_pair`]), refused because the slots ran out.
    pub(crate) static TITLE_SLOTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    /// The native-only slots of a mirror, taken from the top down (`low`
    /// is the lowest taken), while the host's view pairs grow from below
    /// up to `host` (`HostHeap::pair`): the two never meet. Those made, by
    /// registry run (start, length, GPU address).
    #[derive(Default)]
    struct NativeSlots {
        low: u32,
        host: u32,
        slots: std::collections::HashMap<(usize, usize, u64), u32>,
        /// Pairs of slots (raw SRV, raw UAV) of registry runs for the
        /// native title-memory page table ([`Mirror::run_pair`]), by run.
        pairs: std::collections::HashMap<(usize, usize, u64), u32>,
        /// The null pair entries without a run name ([`Mirror::null_pair`]).
        null: Option<u32>,
    }

    impl NativeSlots {
        /// The lowest of `count` native-only slots taken from the top, or
        /// `None` when they would reach the host's.
        fn take(&mut self, count: u32) -> Option<u32> {
            if self.low < self.host + count {
                TITLE_SLOTS[2].fetch_add(1, Relaxed);
                return None;
            }
            self.low -= count;
            Some(self.low)
        }
    }

    /// One heap's mirror memory, registered with the bridge as a region.
    pub(crate) struct Mirror {
        base: usize,
        len: usize,
        native: std::sync::Mutex<NativeSlots>,
        /// Typed entries waiting for their texture buffer view's answer
        /// ([`Mirror::settle`]): slot, the ask, the entry written meanwhile.
        pending: std::sync::Mutex<Vec<(u32, super::textures::Ask, [u64; 3])>>,
        /// The GPU address of entry 0.
        #[allow(dead_code)] // read by the native recorder (M3)
        pub(crate) gpu: u64,
        /// Its canonical buffer and the offset of entry 0 in it.
        buffer: (u32, u64),
        /// Per slot, the bridge texture its entry names (twice its id, plus
        /// one if shaders write it; 0 for the entries that name none), for
        /// the native pass to declare in use ([`Mirror::texture`]).
        textures: Box<[std::sync::atomic::AtomicU32]>,
    }

    /// The largest bridge texture id a slot's word holds.
    const MAX_TEXTURE_ID: u32 = u32::MAX >> 1;

    /// A slot's word for the texture its entry names (twice the id, plus one
    /// if shaders write it); 0 for none. An id past the word's range is no
    /// texture: the slot reads as one the native side has nothing for (ids
    /// count from 1, so 0 is never one).
    fn texture_word(t: Option<victory_metal_proto::TextureUse>) -> u32 {
        t.filter(|t| (1..=MAX_TEXTURE_ID).contains(&t.texture))
            .map_or(0, |t| t.texture << 1 | u32::from(t.write))
    }

    /// The texture a slot's word names ([`texture_word`]).
    fn texture_of(word: u32) -> Option<victory_metal_proto::TextureUse> {
        (word != 0).then_some(victory_metal_proto::TextureUse { texture: word >> 1, write: word & 1 != 0 })
    }

    impl Mirror {
        /// Memory for `slots` entries, made into a canonical buffer; `None`
        /// when mirroring is off or the memory or buffer cannot be made.
        pub(crate) fn new(slots: u32) -> Option<Mirror> {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
            };
            if !enabled() {
                return None;
            }
            tracing::info!(slots, "native Metal: mirror heap");
            let len = (slots as usize * ENTRY).next_multiple_of(64 << 10);
            // SAFETY: a plain allocation, checked.
            let base = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    len,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            } as usize;
            if base == 0 {
                tracing::warn!(len, "native Metal: mirror heap memory refused");
                return None;
            }
            super::private_committed(base, len);
            let Some((r, gpu)) = super::resolve(base, len) else {
                tracing::warn!(len, error = ?super::with_client(|c| c.shared().error()).flatten(), "native Metal: mirror heap has no buffer");
                super::private_released(base);
                return None;
            };
            Some(Mirror {
                base,
                len,
                gpu,
                buffer: (r.buffer, r.offset),
                native: Default::default(),
                pending: Default::default(),
                textures: (0..slots).map(|_| std::sync::atomic::AtomicU32::new(0)).collect(),
            })
        }

        /// Completes the typed entries still waiting for their texture
        /// buffer views: one round trip for all the asks since the last
        /// ([`super::textures::settle`]), then each slot not rewritten
        /// meanwhile gets its entry. Before the GPU reads the heap.
        pub(crate) fn settle(&self) {
            let pending = {
                let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
                if p.is_empty() {
                    return;
                }
                std::mem::take(&mut *p)
            };
            super::textures::settle();
            for (index, ask, waiting) in pending {
                let Some((resource, misalign)) = super::textures::answer(ask) else {
                    continue;
                };
                let slot = (self.base + index as usize * ENTRY) as *mut [u64; 3];
                // SAFETY: the slot is inside our committed memory (checked
                // when it was written); a plain read and write.
                unsafe {
                    if slot.read_volatile() == waiting {
                        let bytes = waiting[2] & 0xffff_ffff;
                        slot.write_volatile(victory_metal_proto::texel::entry(
                            waiting[0], resource, misalign, bytes, true,
                        ));
                    }
                }
            }
        }

        /// The buffer and offset to bind at Metal Shader Converter's
        /// descriptor heap bind point (`kIRDescriptorHeapBindPoint`, index
        /// 0) for shaders that index this heap: the host root signature
        /// indexes heaps directly (`CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`), so
        /// translated shaders reach every view through it, not through the
        /// top-level argument buffer.
        pub(crate) fn native_buffer(&self) -> (u32, u64) {
            self.settle();
            self.buffer
        }

        /// Writes slot `index`'s entry from `view` (none: cleared).
        /// Whether slot `index` has a native entry now (a buffer or a
        /// texture): for the recorder, a bind whose slots all have one
        /// reads nothing natively missing. Neither the zero entry nor a
        /// typed buffer's without its texture buffer view (the typed bit,
        /// bit 63 of the metadata, with `textureViewID` 0) is one.
        pub(crate) fn written(&self, index: u32) -> bool {
            if (index as usize + 1) * ENTRY > self.len {
                return false;
            }
            self.settle();
            // SAFETY: the slot is inside our committed memory; a plain read.
            let entry = unsafe {
                ((self.base + index as usize * ENTRY) as *const [u64; 3]).read_volatile()
            };
            entry != [0; 3] && !(entry[2] >> 63 == 1 && entry[1] == 0)
        }

        /// Slot `index`'s entry as the GPU reads it (`{gpuVA, textureViewID,
        /// metadata}`), once the typed asks pending have their answers
        /// ([`Mirror::settle`]); `None` past the mirror. For the recorder's
        /// per-bind format check (`native_format_reads::slot`).
        pub(crate) fn entry_words(&self, index: u32) -> Option<[u64; 3]> {
            if (index as usize + 1) * ENTRY > self.len {
                return None;
            }
            self.settle();
            // SAFETY: the slot is inside our committed memory; a plain read.
            Some(unsafe { ((self.base + index as usize * ENTRY) as *const [u64; 3]).read_volatile() })
        }

        /// The bridge texture slot `index`'s entry names, and whether shaders
        /// write it: `None` for an entry that names none (a buffer, zero, or
        /// a texture the native side has no identity for).
        pub(crate) fn texture(&self, index: u32) -> Option<victory_metal_proto::TextureUse> {
            texture_of(self.textures.get(index as usize)?.load(Relaxed))
        }

        /// Writes slot `index`'s entry for `view`; the view's gap in elements
        /// (a typed view's texture buffer view starts that many before it;
        /// 0 for the rest), for the native view-stride table.
        pub(crate) fn write(&self, index: u32, view: Option<&View>) -> u32 {
            if (index as usize + 1) * ENTRY > self.len {
                return 0;
            }
            let (mut ask, mut texture) = (None, None);
            let entry = view.and_then(|v| entry(v, &mut ask, &mut texture)).unwrap_or([0; 3]);
            WRITTEN[usize::from(entry == [0; 3])].fetch_add(1, Relaxed);
            if let Some(word) = self.textures.get(index as usize) {
                word.store(texture_word(texture), Relaxed);
            }
            if let Some(ask) = ask {
                self.pending.lock().unwrap_or_else(|e| e.into_inner()).push((index, ask, entry));
            }
            // SAFETY: the slot is inside our committed memory; entries are
            // plain words the GPU reads between submissions.
            unsafe {
                ((self.base + index as usize * ENTRY) as *mut [u64; 3]).write_volatile(entry)
            };
            ask.map_or_else(|| gap_of(&entry), |a| a.gap)
        }

        /// A native-only slot viewing the registry run of title memory that
        /// holds `at` (`Registry::run`), and `at`'s offset in it: for root
        /// views the shader reads through a view (`draw.rs`), whose host
        /// slot views the host's copy. The slots lie past the host heap's
        /// own (title and dynamic slots), where shaders may index but the
        /// host makes nothing; each run gets one, made the first time.
        /// `None` when the run has no buffer address yet or the slots ran out.
        pub(crate) fn title_slot(&self, at: u64) -> Option<(u32, u32)> {
            let (start, len, gpu) = super::run_of(at as usize)?;
            let offset = u32::try_from(at as usize - start).ok()?;
            let mut n = self.native.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&slot) = n.slots.get(&(start, len, gpu)) {
                return Some((slot, offset));
            }
            let slot = n.take(1)?;
            n.slots.insert((start, len, gpu), slot);
            TITLE_SLOTS[0].fetch_add(1, Relaxed);
            // SAFETY: the slot is below the end `native_slots` set, inside
            // our committed memory.
            unsafe {
                ((self.base + slot as usize * ENTRY) as *mut [u64; 3])
                    .write_volatile([gpu, 0, len as u64])
            };
            Some((slot, offset))
        }

        /// A pair of native-only slots, a raw SRV and a raw UAV, both
        /// viewing registry run `[start, start + len)` at GPU address `gpu`:
        /// what the native title-memory page table names for the pages in
        /// it (`crate::memory`), where the host's names the view pair of a
        /// host copy. Each run gets one, made the first time; `None` when
        /// the slots ran out.
        pub(crate) fn run_pair(&self, start: usize, len: usize, gpu: u64) -> Option<u32> {
            let mut n = self.native.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&slot) = n.pairs.get(&(start, len, gpu)) {
                return Some(slot);
            }
            let slot = n.take(2)?;
            n.pairs.insert((start, len, gpu), slot);
            TITLE_SLOTS[1].fetch_add(1, Relaxed);
            for k in 0..2 {
                // SAFETY: the slots are below the end `native_slots` set,
                // inside our committed memory.
                unsafe {
                    ((self.base + (slot + k) as usize * ENTRY) as *mut [u64; 3])
                        .write_volatile([gpu, 0, len as u64])
                };
            }
            Some(slot)
        }

        /// The native page table's null pair: two zero entries (reads give
        /// 0, writes are dropped), made once.
        pub(crate) fn null_pair(&self) -> Option<u32> {
            let mut n = self.native.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = n.null {
                return Some(slot);
            }
            let slot = n.take(2)?;
            n.null = Some(slot);
            for k in 0..2 {
                // SAFETY: as in `run_pair`.
                unsafe {
                    ((self.base + (slot + k) as usize * ENTRY) as *mut [u64; 3])
                        .write_volatile([0; 3])
                };
            }
            Some(slot)
        }

        /// The host heap's title and dynamic slots end at `first`; native-only
        /// slots may go up to `end` (exclusive), taken from the top.
        pub(crate) fn native_slots(&self, first: u32, end: u32) {
            let mut n = self.native.lock().unwrap_or_else(|e| e.into_inner());
            n.host = first;
            n.low = end.min((self.len / ENTRY) as u32).max(first);
        }

        /// The host takes its view pairs up to slot `upto` (exclusive): true,
        /// and the native slots stay above, unless they already reach there.
        pub(crate) fn reserve_host(&self, upto: u32) -> bool {
            let mut n = self.native.lock().unwrap_or_else(|e| e.into_inner());
            if n.low == 0 {
                // `native_slots` not called: no native slots.
                return true;
            }
            if upto > n.low {
                return false;
            }
            n.host = n.host.max(upto);
            true
        }
    }

    impl Drop for Mirror {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            super::private_released(self.base);
            // SAFETY: our allocation, no longer named by the bridge.
            unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// The gap a typed entry carries (`texel::entry`: its misalignment, in
    /// the metadata's bits 32-39, only with a texture buffer view).
    fn gap_of(entry: &[u64; 3]) -> u32 {
        if entry[2] & TYPED_BUFFER != 0 && entry[1] != 0 {
            (entry[2] >> 32) as u32 & 0xff
        } else {
            0
        }
    }

    /// The `{gpuVA, 0, byte length}` entry of a raw or structured buffer
    /// view the registry resolves; `None` for anything else.
    fn entry(
        view: &View,
        asked: &mut Option<super::textures::Ask>,
        texture: &mut Option<victory_metal_proto::TextureUse>,
    ) -> Option<[u64; 3]> {
        let unordered_view = matches!(view, View::Unordered(..) | View::Placed(true, ..));
        let buffer = |at: u64, len: u64| match super::resolve(at as usize, len.max(1) as usize) {
            Some((_, gpu)) => {
                if unordered_view {
                    keep_uav(at as usize, len as usize);
                }
                Some([gpu, 0, len])
            }
            None => {
                zero(unordered_view, Zero::Unresolved, Some((at as usize, len as usize)));
                None
            }
        };
        // A view of the buffer at `at` (`len` bytes): the part it shows,
        // the title range the host's views read too
        // (`descriptor::host::buffer_range`: from `FirstElement` for
        // `NumElements`, elements of the format's size for a typed view);
        // none past the buffer's end. Metal Shader Converter's entry for a
        // buffer view, `{gpuVA, textureViewID, metadata}`, serves raw and
        // structured reads through the address and format reads through
        // `textureViewID`. Typed views get the address and the typed bit
        // for now; their texture buffer view, for shaders that read them
        // with a format (typed views stay typed on the host:
        // `descriptor::host`), is not made yet.
        let mut part = |at: u64, len: u64, typed: Option<u32>| {
            let (start, bytes) = crate::descriptor::host::buffer_range(view)?;
            if start < at || start.checked_add(bytes)? > at.saturating_add(len) {
                VIEWS_PAST_END.fetch_add(1, Relaxed);
                zero(unordered_view, Zero::PastEnd, Some((at as usize, len as usize)));
                return None;
            }
            if start != at || bytes != len {
                VIEWS_PART.fetch_add(1, Relaxed);
            }
            let mut entry = buffer(start, bytes)?;
            if let Some(format) = typed {
                // The converter's typed-buffer bit: raw reads have the
                // address. With `VICTORY_METAL_TYPED=1` a texture buffer
                // view gives format reads (`textures::buffer_view`); without
                // one `textureViewID` stays 0 and `Mirror::written` says the
                // slot is not done.
                entry[2] |= TYPED_BUFFER;
                VIEWS_TYPED.fetch_add(1, Relaxed);
                match super::textures::ask_buffer_view(start, bytes, format) {
                    super::textures::Asked::Served(resource, misalign) => {
                        entry = victory_metal_proto::texel::entry(
                            entry[0],
                            resource,
                            misalign,
                            bytes,
                            super::textures::fold_allowed(),
                        );
                    }
                    // Unfinished until the answer: `Mirror::settle`.
                    super::textures::Asked::Pending(ask) => *asked = Some(ask),
                    super::textures::Asked::No | super::textures::Asked::Refused => {}
                }
            }
            Some(entry)
        };
        match view {
            &View::Constant(at, size) => buffer(at, u64::from(size)),
            View::Shader(r, Some(d)) | View::Unordered(r, _, Some(d)) => {
                let unordered = matches!(view, View::Unordered(..));
                let this = *r as crate::object::This;
                if let Some(t) = crate::resource::host_copy(this) {
                    return texture_entry(t.native.as_ref(), d, unordered, texture);
                }
                if crate::resource::texture_desc(this).is_some() {
                    TEXTURE_VIEWS[TextureWhy::NoHost as usize].fetch_add(1, Relaxed);
                    zero(unordered, Zero::None, None);
                    return None;
                }
                let Some((data, len)) = crate::resource::buffer_bytes(this) else {
                    zero(unordered, Zero::None, None);
                    return None;
                };
                part(
                    data as u64,
                    len,
                    (!super::census::raw_or_structured(d, unordered)).then_some(d[0]),
                )
            }
            View::Placed(unordered, resource, desc) if resource[0] == 1 => {
                let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                // The plain view description comes first, as for `Shader` and
                // `Unordered` (`descriptor::host` reads it the same way).
                part(
                    at,
                    len,
                    (!super::census::raw_or_structured(desc, *unordered)).then_some(desc[0]),
                )
            }
            // A sampler of a sampler heap: the converter's entry for its
            // sampler state, made on the Mac side the first time.
            View::Sampler(words) => sampler(words),
            View::ConsoleSampler(words) => {
                let host = crate::host::host()?;
                let desc = crate::sampler::console(words, crate::sampler::aniso_point_mip(&host.device));
                // SAFETY: a `D3D12_SAMPLER_DESC` is 13 four-byte fields.
                sampler(&unsafe { std::ptr::from_ref(&desc).cast::<[u32; 13]>().read_unaligned() })
            }
            // A texture the title placed in memory itself: the entry of its
            // host texture's view, once that is made (a draw's table read
            // makes it and writes the slot again, `HostHeap::mirror`); a heap
            // sync leaves the slot as it is until then, and this makes
            // nothing.
            View::Placed(unordered, resource, desc)
                if resource[0] != 1 && crate::resource::placed_made(u64::from(desc[10]) | u64::from(desc[11]) << 32, resource) =>
            {
                let Some(host) = crate::descriptor::host::placed_texture(view) else {
                    TEXTURE_VIEWS[TextureWhy::NoHost as usize].fetch_add(1, Relaxed);
                    zero(*unordered, Zero::None, None);
                    return None;
                };
                entry(&host, asked, texture)
            }
            View::Unordered(..) => {
                zero(true, Zero::None, None);
                None
            }
            _ => {
                zero(false, Zero::None, None);
                None
            }
        }
    }

    /// The entry of a sampler given as a `D3D12_SAMPLER_DESC`'s 13 words
    /// (the host's layout, in its sampler heaps); `None` if Metal has no
    /// such sampler (a border color it lacks, an address mode or filter it
    /// refuses).
    fn sampler(desc: &[u32; 13]) -> Option<[u64; 3]> {
        let entry = static_sampler(desc).and_then(super::args::sampler_entry);
        SAMPLERS[usize::from(entry.is_none())].fetch_add(1, Relaxed);
        if entry.is_none() {
            zero(false, Zero::None, None);
        }
        entry
    }

    /// Sampler entries written, and samplers left without one.
    static SAMPLERS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    /// The sampler entries written, and the samplers left without one.
    pub(crate) fn sampler_counts() -> (u64, u64) {
        (SAMPLERS[0].load(Relaxed), SAMPLERS[1].load(Relaxed))
    }

    /// A `D3D12_SAMPLER_DESC`'s words (the host's sampler heaps) as a
    /// `D3D12_STATIC_SAMPLER_DESC`'s, which the Mac side makes sampler states
    /// from: the border color is one of three in the static description
    /// (transparent black, opaque black, opaque white), a color of four
    /// floats in the heap's. `None` for a border color of any other value
    /// where an address mode uses it.
    fn static_sampler(d: &[u32; 13]) -> Option<[u32; 13]> {
        const BORDER_MODE: u32 = 4;
        let color = [d[7], d[8], d[9], d[10]].map(f32::from_bits);
        let border = if !d[1..4].contains(&BORDER_MODE) || color == [0.0; 4] {
            // Never read, or transparent black.
            0
        } else if color == [0.0, 0.0, 0.0, 1.0] {
            1
        } else if color == [1.0; 4] {
            2
        } else {
            return None;
        };
        // Filter, addresses, bias, anisotropy, comparison, border, LOD range;
        // then the register, space and visibility, which only place it.
        Some([d[0], d[1], d[2], d[3], d[4], d[5], d[6], border, d[11], d[12], 0, 0, 0])
    }

    /// Why a view's entry is written as zero (shadow compare, #35).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Zero {
        /// No view (cleared), a texture view the texture path left out, or
        /// no buffer behind it.
        None = 0,
        /// A view past its buffer's end.
        PastEnd = 1,
        /// Memory with no buffer address (outside the registry, or not made).
        Unresolved = 2,
    }
    const ZEROS: usize = 3;
    const ZERO_NAMES: [&str; ZEROS] = ["none", "past the end", "no buffer address"];

    /// Zero entries by reason: of SRVs, of UAVs.
    static ZERO_BY: [[AtomicU64; ZEROS]; 2] = [const { [const { AtomicU64::new(0) }; ZEROS] }; 2];

    /// Title ranges of UAVs written as zero for a reason other than none
    /// (start, bytes, reason), the latest few: a shadow compare names the
    /// one under a byte native left alone.
    static ZERO_UAVS: std::sync::Mutex<std::collections::VecDeque<(usize, usize, Zero)>> =
        std::sync::Mutex::new(std::collections::VecDeque::new());
    const ZERO_UAVS_KEPT: usize = 8192;

    /// Title ranges of UAVs written with a buffer address, the latest few:
    /// a shadow compare names those at or nearest a byte native left alone.
    static UAVS: std::sync::Mutex<std::collections::VecDeque<(usize, usize)>> =
        std::sync::Mutex::new(std::collections::VecDeque::new());

    /// Pushes `item` on the bounded list unless it is there.
    fn keep<T: PartialEq>(list: &std::sync::Mutex<std::collections::VecDeque<T>>, item: T) {
        let mut l = list.lock().unwrap_or_else(|e| e.into_inner());
        if !l.contains(&item) {
            if l.len() == ZERO_UAVS_KEPT {
                l.pop_front();
            }
            l.push_back(item);
        }
    }

    fn keep_uav(at: usize, len: usize) {
        keep(&UAVS, (at, len));
    }

    /// The UAVs with an address covering `at` (start, bytes); with none, the
    /// nearest one ending at or below it and the nearest starting above it.
    pub(crate) fn uavs_near(at: usize) -> (Vec<(usize, usize)>, Option<(usize, usize)>, Option<(usize, usize)>) {
        let u = UAVS.lock().unwrap_or_else(|e| e.into_inner());
        let end = |x: &&(usize, usize)| x.0.saturating_add(x.1);
        let over: Vec<_> = u.iter().filter(|x| x.0 <= at && at < end(x)).copied().collect();
        let below = u.iter().filter(|x| end(x) <= at).max_by_key(|x| end(x)).copied();
        let above = u.iter().filter(|x| x.0 > at).min_by_key(|x| x.0).copied();
        (over, below, above)
    }

    /// The zeroed UAVs covering title address `at` (start, bytes, reason).
    pub(crate) fn zero_uavs_at(at: usize) -> Vec<(usize, usize, Zero)> {
        let z = ZERO_UAVS.lock().unwrap_or_else(|e| e.into_inner());
        z.iter().filter(|z| z.0 <= at && at < z.0.saturating_add(z.1)).copied().collect()
    }

    /// Counts one zero entry of an SRV or UAV, and keeps a UAV's range.
    fn zero(unordered: bool, why: Zero, range: Option<(usize, usize)>) {
        ZERO_BY[usize::from(unordered)][why as usize].fetch_add(1, Relaxed);
        if unordered && why != Zero::None && let Some((at, len)) = range {
            keep(&ZERO_UAVS, (at, len, why));
        }
    }

    /// The zero entries by reason, for the census line.
    pub(crate) fn zero_counts() -> String {
        (0..2)
            .map(|u| {
                let by = ZERO_NAMES
                    .iter()
                    .enumerate()
                    .map(|(i, n)| format!("{n} {}", ZERO_BY[u][i].load(Relaxed)))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("{}: {by}", ["SRVs", "UAVs"][u])
            })
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Buffer views whose range runs past their buffer (written as zero),
    /// and those that show only part of it (a start or length of their own).
    static VIEWS_PAST_END: AtomicU64 = AtomicU64::new(0);
    static VIEWS_PART: AtomicU64 = AtomicU64::new(0);
    /// Typed buffer views given a buffer entry (its address, for raw reads).
    static VIEWS_TYPED: AtomicU64 = AtomicU64::new(0);

    /// The typed-buffer bit of a buffer entry's metadata (the converter's
    /// `kIRTypedBufferOffset`).
    pub(crate) const TYPED_BUFFER: u64 = 1 << 63;

    /// Entries written with an address and as zero, views showing part of
    /// their buffer, and views past their buffer's end (among the zero
    /// ones), for the census line.
    pub(crate) fn counts() -> (u64, u64, u64, u64, u64) {
        (
            WRITTEN[0].load(Relaxed),
            WRITTEN[1].load(Relaxed),
            VIEWS_PART.load(Relaxed),
            VIEWS_PAST_END.load(Relaxed),
            VIEWS_TYPED.load(Relaxed),
        )
    }

    /// Texture views (`VICTORY_METAL_TEXTURES=1`): not written, by
    /// [`TextureWhy`]; then written with the bridge texture itself, and
    /// with a texture view of it.
    static TEXTURE_VIEWS: [AtomicU64; TextureWhy::KINDS + 2] =
        [const { AtomicU64::new(0) }; TextureWhy::KINDS + 2];

    /// Why a texture view's entry is not written (yet).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum TextureWhy {
        /// Its host texture has no bridge texture (made outside a key
        /// window, or the probe is off).
        NoBridge = 0,
        /// Mips past the texture's.
        Mips = 1,
        /// Slices past the texture's, or depth slices of a 3D texture.
        Slices = 2,
        /// Another format than the texture's.
        Format = 3,
        /// A component mapping other than the identity.
        Swizzle = 4,
        /// A plane other than the first, or a dimension with no view.
        Dimension = 5,
        /// A title texture with no host texture (one the host could not
        /// make).
        NoHost = 6,
        /// Metal (or our check of its rules) refused the texture view.
        Refused = 7,
    }

    impl TextureWhy {
        pub(crate) const KINDS: usize = 8;
    }

    /// What a texture view shows, in Metal's terms: `MTLTextureType`, mips
    /// and slices (cubes six a cube, 3D textures one), and the minimum LOD
    /// clamp's bits (what the converter's entry carries as metadata).
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) struct Shape {
        pub(crate) texture_type: u32,
        pub(crate) first_mip: u32,
        pub(crate) mips: u32,
        pub(crate) first_slice: u32,
        pub(crate) slices: u32,
        pub(crate) min_lod: u32,
    }

    impl Shape {
        /// The same view without its LOD clamp (which is in the entry, not
        /// in the texture view).
        pub(crate) fn key(&self) -> (u32, u32, u32, u32, u32) {
            (
                self.texture_type,
                self.first_mip,
                self.mips,
                self.first_slice,
                self.slices,
            )
        }
    }

    /// `MTLTextureType`s.
    const TYPE_CUBE: u32 = 5;
    const TYPE_CUBE_ARRAY: u32 = 6;

    /// The mips and slices a texture of description `t` has, in Metal's
    /// terms (3D textures have one slice).
    pub(crate) fn extent(t: &victory_metal_proto::TextureDesc) -> (u32, u32) {
        let mips = if t.mips == 0 {
            32 - t.width.max(t.height).max(1).leading_zeros()
        } else {
            t.mips
        };
        let slices = if t.dimension == 4 {
            1
        } else {
            t.depth_or_array.max(1)
        };
        (mips, slices)
    }

    /// What texture view `d` (D3D12's description words) shows of a texture
    /// of description `t`, or why it can't be shown natively yet.
    pub(crate) fn view_shape(
        d: &[u32; 10],
        unordered: bool,
        t: &victory_metal_proto::TextureDesc,
    ) -> Result<Shape, TextureWhy> {
        use TextureWhy::*;
        let (total_mips, total_slices) = extent(t);
        if d[0] != t.format {
            return Err(Format);
        }
        // (type, first mip, mips or MAX, first slice, slices or MAX, plane,
        // LOD clamp word).
        let (ty, first_mip, mips, first_slice, slices, plane, lod) = if unordered {
            // D3D12_UAV_DIMENSION: one mip, `MipSlice` in word 2.
            match d[1] {
                2 => (0, d[2], 1, 0, 1, 0, None),
                3 => (1, d[2], 1, d[3], d[4], 0, None),
                4 => (2, d[2], 1, 0, 1, d[3], None),
                5 => (3, d[2], 1, d[3], d[4], d[5], None),
                6 => (4, 0, 1, 0, 1, 0, None),
                7 => (8, 0, 1, d[2], d[3], 0, None),
                // 3D: `FirstWSlice`, `WSize`; Metal views take all of it.
                8 if d[3] == 0 && (d[4] == u32::MAX || d[4] == t.depth_or_array.max(1)) => {
                    (7, d[2], 1, 0, 1, 0, None)
                }
                8 => return Err(Slices),
                _ => return Err(Dimension),
            }
        } else {
            // D3D12_SRV_DIMENSION; `Shader4ComponentMapping` in word 2,
            // `MostDetailedMip` and `MipLevels` in words 4 and 5.
            const IDENTITY: u32 = 0x1688;
            if d[2] != IDENTITY {
                return Err(Swizzle);
            }
            match d[1] {
                2 => (0, d[4], d[5], 0, 1, 0, Some(6)),
                3 => (1, d[4], d[5], d[6], d[7], 0, Some(8)),
                4 => (2, d[4], d[5], 0, 1, d[6], Some(7)),
                5 => (3, d[4], d[5], d[6], d[7], d[8], Some(9)),
                6 => (4, 0, 1, 0, 1, 0, None),
                7 => (8, 0, 1, d[4], d[5], 0, None),
                8 => (7, d[4], d[5], 0, 1, 0, Some(6)),
                9 => (TYPE_CUBE, d[4], d[5], 0, 6, 0, Some(6)),
                // `First2DArrayFace`, `NumCubes`.
                10 => {
                    let cubes = if d[7] == u32::MAX {
                        total_slices.saturating_sub(d[6]) / 6
                    } else {
                        d[7]
                    };
                    (TYPE_CUBE_ARRAY, d[4], d[5], d[6], 6 * cubes, 0, Some(8))
                }
                _ => return Err(Dimension),
            }
        };
        if plane != 0 {
            return Err(Dimension);
        }
        let mips = if mips == u32::MAX {
            total_mips.saturating_sub(first_mip)
        } else {
            mips
        };
        let slices = if slices == u32::MAX {
            total_slices.saturating_sub(first_slice)
        } else {
            slices
        };
        if mips == 0 || first_mip.saturating_add(mips) > total_mips {
            return Err(Mips);
        }
        if slices == 0 || first_slice.saturating_add(slices) > total_slices {
            return Err(Slices);
        }
        Ok(Shape {
            texture_type: ty,
            first_mip,
            mips,
            first_slice,
            slices,
            min_lod: lod.map_or(0, |w| d[w]),
        })
    }

    /// Whether `s` shows all of a texture of description `t` as it is: its
    /// own `MTLTextureType` `mtl_type`, every mip, every slice.
    pub(crate) fn whole(s: &Shape, t: &victory_metal_proto::TextureDesc, mtl_type: u32) -> bool {
        let (mips, slices) = extent(t);
        s.texture_type == mtl_type
            && s.first_mip == 0
            && s.mips == mips
            && s.first_slice == 0
            && s.slices == slices
    }

    /// The `{gpuVA = 0, textureViewID, metadata = LOD clamp}` entry Metal
    /// Shader Converter reads for a texture: D3DMetal's `MTLTexture` itself
    /// when `d` views all of the bridge texture `native` as it is, else a
    /// texture view of it (made on the Mac side the first time); none when
    /// it can't be shown natively yet, counted by why.
    ///
    /// `texture` gets the bridge texture the entry names (the texture itself
    /// or its view) and whether the view writes it, for the native pass to
    /// declare it in use (`Cmd::UseTextures`).
    fn texture_entry(
        native: Option<&super::textures::Native>,
        d: &[u32; 10],
        unordered: bool,
        texture: &mut Option<victory_metal_proto::TextureUse>,
    ) -> Option<[u64; 3]> {
        let entry = (|| -> Result<([u64; 3], usize, u32), TextureWhy> {
            let n = native.ok_or(TextureWhy::NoBridge)?;
            let s = view_shape(d, unordered, &n.desc)?;
            if n.mtl_type.is_some_and(|ty| whole(&s, &n.desc, ty)) {
                return Ok(([0, n.resource, u64::from(s.min_lod)], TextureWhy::KINDS, n.id));
            }
            let (view, resource) = n.view(&s).ok_or(TextureWhy::Refused)?;
            Ok(([0, resource, u64::from(s.min_lod)], TextureWhy::KINDS + 1, view))
        })();
        let k = match entry {
            Ok((_, k, _)) => k,
            Err(why) => why as usize,
        };
        TEXTURE_VIEWS[k].fetch_add(1, Relaxed);
        let (entry, id) = entry.ok().map(|(e, _, id)| (e, id))?;
        *texture = Some(victory_metal_proto::TextureUse { texture: id, write: unordered });
        Some(entry)
    }

    /// Texture view entries not written, by [`TextureWhy`], then written
    /// with the bridge texture itself and with a texture view.
    pub(crate) fn texture_counts() -> [u64; TextureWhy::KINDS + 2] {
        std::array::from_fn(|k| TEXTURE_VIEWS[k].load(Relaxed))
    }

    #[cfg(test)]
    mod tests {
        use super::NativeSlots;
        use super::{Shape, TextureWhy, static_sampler, texture_of, texture_word, view_shape, whole};
        use victory_metal_proto::TextureUse;
        use victory_metal_proto::TextureDesc;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;

        fn words<T>(desc: &T) -> [u32; 10] {
            assert!(size_of::<T>() <= 40);
            let mut w = [0u32; 10];
            // SAFETY: a plain description of at most 40 bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    std::ptr::from_ref(desc).cast::<u8>(),
                    w.as_mut_ptr().cast(),
                    size_of::<T>(),
                )
            };
            w
        }

        /// What a slot's word keeps of the texture its entry names, for the
        /// per-bind check's residency list.
        #[test]
        fn a_slots_word_names_its_texture_and_whether_it_is_written() {
            let t = |texture, write| Some(TextureUse { texture, write });
            assert_eq!(texture_of(0), None);
            assert_eq!(texture_of(texture_word(t(1, false))), t(1, false));
            assert_eq!(texture_of(texture_word(t(1, true))), t(1, true));
            assert_eq!(texture_of(texture_word(t(u32::MAX >> 1, true))), t(u32::MAX >> 1, true));
            // No texture, id 0 (never given out) and an id the word cannot
            // hold are slots with none.
            assert_eq!(texture_word(None), 0);
            assert_eq!(texture_word(t(0, false)), 0);
            assert_eq!(texture_word(t((u32::MAX >> 1) + 1, false)), 0);
            // Read and write words differ, so a slot rewritten from an SRV to
            // a UAV of the same texture says so.
            assert_ne!(texture_word(t(7, false)), texture_word(t(7, true)));
        }

        /// A sampler heap's `D3D12_SAMPLER_DESC` as the static description
        /// the Mac side makes sampler states from: the border color is one of
        /// Metal's three where an address mode uses it.
        #[test]
        fn heap_samplers_become_static_ones() {
            // Filter, U, V, W, bias, anisotropy, comparison, border x4, LOD range.
            let desc = |address: u32, border: [f32; 4]| {
                let b = border.map(f32::to_bits);
                [0x15, address, address, address, 1.5f32.to_bits(), 16, 1, b[0], b[1], b[2], b[3], 0, 1000f32.to_bits()]
            };
            let want = |border: u32, address: u32| {
                [0x15, address, address, address, 1.5f32.to_bits(), 16, 1, border, 0, 1000f32.to_bits(), 0, 0, 0]
            };
            // Wrap: the border color is never read, whatever it holds.
            assert_eq!(static_sampler(&desc(1, [0.25; 4])), Some(want(0, 1)));
            // Border addressing: transparent black, opaque black, opaque white.
            assert_eq!(static_sampler(&desc(4, [0.0; 4])), Some(want(0, 4)));
            assert_eq!(static_sampler(&desc(4, [0.0, 0.0, 0.0, 1.0])), Some(want(1, 4)));
            assert_eq!(static_sampler(&desc(4, [1.0; 4])), Some(want(2, 4)));
            // Any other border color has no Metal counterpart.
            assert_eq!(static_sampler(&desc(4, [0.5, 0.5, 0.5, 1.0])), None);
            // One of the three addresses is enough to need it.
            let mut d = desc(1, [0.5; 4]);
            d[3] = 4;
            assert_eq!(static_sampler(&d), None);
        }

        fn texture(dimension: u32, layers: u32, mips: u32) -> TextureDesc {
            TextureDesc {
                dimension,
                width: 256,
                height: 128,
                depth_or_array: layers,
                mips,
                format: DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32,
                samples: 1,
                flags: 0,
            }
        }

        fn srv_2d(most_detailed: u32, levels: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
            D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MostDetailedMip: most_detailed,
                        MipLevels: levels,
                        PlaneSlice: 0,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            }
        }

        fn shape(texture_type: u32, mips: (u32, u32), slices: (u32, u32)) -> Shape {
            Shape {
                texture_type,
                first_mip: mips.0,
                mips: mips.1,
                first_slice: slices.0,
                slices: slices.1,
                min_lod: 0,
            }
        }

        /// What D3D12 views show in Metal's terms, which of them show a
        /// whole texture as it is, and why the rest can't be shown yet.
        #[test]
        fn texture_views_take_their_shape() {
            let t = texture(3, 1, 8);
            let full = view_shape(&words(&srv_2d(0, u32::MAX)), false, &t).unwrap();
            assert_eq!(full, shape(2, (0, 8), (0, 1)));
            assert!(whole(&full, &t, 2));
            // A whole view of a texture D3DMetal made as another type is not.
            assert!(!whole(&full, &t, 3));
            // 0 mips in the description: the full chain (256 wide: 9).
            assert!(whole(
                &view_shape(&words(&srv_2d(0, 9)), false, &texture(3, 1, 0)).unwrap(),
                &texture(3, 1, 0),
                2
            ));
            // Some of the mips: a view.
            let lower = view_shape(&words(&srv_2d(2, u32::MAX)), false, &t).unwrap();
            assert_eq!(lower, shape(2, (2, 6), (0, 1)));
            assert!(!whole(&lower, &t, 2));
            assert_eq!(
                view_shape(&words(&srv_2d(4, 5)), false, &t),
                Err(TextureWhy::Mips)
            );
            let mut clamped = srv_2d(0, u32::MAX);
            // SAFETY: the 2D member of a 2D view.
            unsafe { clamped.Anonymous.Texture2D.ResourceMinLODClamp = 2.0 };
            assert_eq!(
                view_shape(&words(&clamped), false, &t).unwrap().min_lod,
                2.0f32.to_bits()
            );
            let mut srgb = srv_2d(0, u32::MAX);
            srgb.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
            assert_eq!(
                view_shape(&words(&srgb), false, &t),
                Err(TextureWhy::Format)
            );
            let mut swizzled = srv_2d(0, u32::MAX);
            swizzled.Shader4ComponentMapping = 0;
            assert_eq!(
                view_shape(&words(&swizzled), false, &t),
                Err(TextureWhy::Swizzle)
            );
            // A 2D view of an array: slice 0 of it.
            let arr = texture(3, 6, 8);
            assert_eq!(
                view_shape(&words(&srv_2d(0, u32::MAX)), false, &arr).unwrap(),
                shape(2, (0, 8), (0, 1))
            );
            let array = |first: u32, size: u32| D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: 0,
                        MipLevels: u32::MAX,
                        FirstArraySlice: first,
                        ArraySize: size,
                        PlaneSlice: 0,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            };
            let all = view_shape(&words(&array(0, u32::MAX)), false, &arr).unwrap();
            assert_eq!(all, shape(3, (0, 8), (0, 6)));
            assert!(whole(&all, &arr, 3));
            assert_eq!(
                view_shape(&words(&array(2, 1)), false, &arr).unwrap(),
                shape(3, (0, 8), (2, 1))
            );
            assert_eq!(
                view_shape(&words(&array(5, 2)), false, &arr),
                Err(TextureWhy::Slices)
            );
            // A cube view of an array of six.
            let cube = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    TextureCube: D3D12_TEXCUBE_SRV {
                        MostDetailedMip: 0,
                        MipLevels: u32::MAX,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            };
            let c = view_shape(&words(&cube), false, &arr).unwrap();
            assert_eq!(c, shape(5, (0, 8), (0, 6)));
            assert!(whole(&c, &arr, 5) && !whole(&c, &arr, 3));
            // Unordered access: one mip.
            let uav = |slice: u32| D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV {
                        MipSlice: slice,
                        PlaneSlice: 0,
                    },
                },
            };
            assert!(whole(
                &view_shape(&words(&uav(0)), true, &texture(3, 1, 1)).unwrap(),
                &texture(3, 1, 1),
                2
            ));
            assert_eq!(
                view_shape(&words(&uav(3)), true, &t).unwrap(),
                shape(2, (3, 1), (0, 1))
            );
            let volume = |first: u32, size: u32| D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture3D: D3D12_TEX3D_UAV {
                        MipSlice: 0,
                        FirstWSlice: first,
                        WSize: size,
                    },
                },
            };
            let v = texture(4, 32, 1);
            assert!(whole(
                &view_shape(&words(&volume(0, u32::MAX)), true, &v).unwrap(),
                &v,
                7
            ));
            assert_eq!(
                view_shape(&words(&volume(4, 8)), true, &v),
                Err(TextureWhy::Slices)
            );
        }

        /// Native-only slots come from the top, single or in pairs, and
        /// stop before the host's; with no `native_slots` there are none.
        #[test]
        fn native_slots_come_from_the_top_and_stop_at_the_host() {
            let mut n = NativeSlots {
                low: 10,
                host: 5,
                ..Default::default()
            };
            assert_eq!(n.take(1), Some(9));
            assert_eq!(n.take(2), Some(7));
            assert_eq!(n.take(2), Some(5));
            assert_eq!(n.take(1), None);
            let mut none = NativeSlots::default();
            assert_eq!(none.take(1), None);
            assert_eq!(none.take(2), None);
        }
    }
}

/// The registry run around `at` (start, length) and its start's GPU
/// address, if its canonical buffer's address is already known.
fn run_of(at: usize) -> Option<(usize, usize, u64)> {
    let s = state()?;
    let (start, len) = s.registry.run(at)?;
    let r = s.registry.resolve(start, len)?;
    let gpu = s.gpu.get(&r.buffer).map_or(0, |g| {
        answer(g)
    });
    (gpu != 0).then_some((start, len, gpu + r.offset))
}

/// Changes to the registry's runs (views, private regions) since the
/// bridge started, the last [`CHANGES_KEPT`] of them by range: a native
/// page table names the runs as they were at its last rewrite
/// (`crate::memory`), and walks again only the host copies a change since
/// then touches.
struct Changes {
    count: u64,
    /// (change number, start, length).
    kept: std::collections::VecDeque<(u64, usize, usize)>,
}

const CHANGES_KEPT: usize = 4096;

static CHANGES: Mutex<Changes> = Mutex::new(Changes {
    count: 0,
    kept: std::collections::VecDeque::new(),
});

fn changes() -> MutexGuard<'static, Changes> {
    CHANGES.lock().unwrap_or_else(|e| e.into_inner())
}

/// The runs in `[at, at + len)` changed.
fn changed(at: usize, len: usize) {
    let mut c = changes();
    c.count += 1;
    let n = c.count;
    if c.kept.len() == CHANGES_KEPT {
        c.kept.pop_front();
    }
    c.kept.push_back((n, at, len));
}

/// How many times the registry's runs have changed so far.
pub(crate) fn registry_changes() -> u64 {
    changes().count
}

/// The ranges changed after change `seen` (start, length), and the count
/// now; `None` when the oldest of them is no longer kept.
pub(crate) fn changes_since(seen: u64) -> (u64, Option<Vec<(usize, usize)>>) {
    let c = changes();
    if seen >= c.count {
        return (c.count, Some(Vec::new()));
    }
    let kept = c.kept.front().is_some_and(|f| f.0 <= seen + 1);
    let ranges = kept.then(|| {
        c.kept
            .iter()
            .filter(|k| k.0 > seen)
            .map(|k| (k.1, k.2))
            .collect()
    });
    (c.count, ranges)
}

/// The registry runs that hold title range `[at, at + len)` (start, length,
/// the start's GPU address), added to `runs`; the spans of it that lie in
/// no run go into `outside` (start, length, and whether a run is there but
/// its buffer has no address yet). Never waits for the Mac side; one lock
/// of the registry for the whole range, skipping straight to the next view
/// or region past memory no run holds (unmapped 64 KiB pages, GBs of them).
pub(crate) fn runs_over(
    at: usize,
    len: usize,
    runs: &mut Vec<(usize, usize, u64)>,
    outside: &mut Vec<(usize, usize, bool)>,
) {
    let Some(s) = state() else { return };
    let end = at.saturating_add(len);
    let mut next = at;
    let mut out = |from: usize, to: usize, refused: bool| match outside.last_mut() {
        Some(o) if o.0 + o.1 == from && o.2 == refused => o.1 += to - from,
        _ => outside.push((from, to - from, refused)),
    };
    while next < end {
        match s.registry.run(next) {
            Some((start, len)) => {
                let to = (start + len).max(next + 1);
                let gpu = s.registry.resolve(start, len).map_or(0, |r| {
                    s.gpu.get(&r.buffer).map_or(0, |g| {
                        let gpu = answer(g);
                        if gpu == 0 { 0 } else { gpu + r.offset }
                    })
                });
                if gpu == 0 {
                    out(next, to.min(end), true);
                } else if runs.last().is_none_or(|r| r.0 != start) {
                    runs.push((start, len, gpu));
                }
                next = to;
            }
            None => {
                let to = s
                    .registry
                    .next_start(next)
                    .map_or(end, |n| n.clamp(next + 1, end));
                out(next, to, false);
                next = to;
            }
        }
    }
}

/// The GPU address of title range `[at, at + len)` if its canonical buffer's
/// address is already known; never waits for the Mac side (per-draw use).
fn resolve_now(at: usize, len: usize) -> Option<u64> {
    let s = state()?;
    let r = s.registry.resolve(at, len)?;
    let gpu = s.gpu.get(&r.buffer).map_or(0, |g| {
        answer(g)
    });
    (gpu != 0).then_some(gpu + r.offset)
}

/// The top-level argument buffer of each draw and dispatch, filled beside
/// the D3D12 path (`VICTORY_METAL_ARGS=1`; docs/metal/RENDER_PATH.md step 2,
/// BINDING_SYNC.md §5). Each bind that `draw.rs` makes for the host list
/// also lays its root arguments out as Metal Shader Converter's top-level
/// argument buffer (constants first, 4-byte aligned, then 8 bytes per root
/// view, in the host root signature's order) in a ring of shared memory
/// the bridge has a buffer over, so it has a GPU address to bind at index 2.
/// A root view on title memory gets its address through the registry;
/// VIctory's own views have no native copy yet, and are counted by kind:
/// the census line says how many draws and dispatches resolve whole, and
/// for the others what was first missing. Nothing changes for D3D12.
pub(crate) mod args {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};
    pub(crate) use victory_metal_proto::TopLevel;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_ROOT_PARAMETER1,
    };

    /// Whether argument buffers are filled (`VICTORY_METAL_ARGS=1`, bridge on).
    pub(crate) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| super::on() && crate::switch::on("VICTORY_METAL_ARGS"))
    }

    /// The top-level argument buffer of the host root signature `params`,
    /// with or without static samplers (Metal Shader Converter's layout,
    /// `victory_metal_proto::TopLevel`, checked against the converter).
    pub(crate) fn layout(params: &[D3D12_ROOT_PARAMETER1], static_samplers: bool) -> TopLevel {
        TopLevel::new(
            params.iter().map(|p| {
                if p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS {
                    // SAFETY: the union member the type names.
                    (TopLevel::CONSTANTS, unsafe {
                        p.Anonymous.Constants.Num32BitValues
                    })
                } else {
                    (TopLevel::VIEW, 0)
                }
            }),
            static_samplers,
        )
    }

    /// Why a draw's argument buffer is not whole: the first parameter that
    /// could not be filled.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Missing {
        /// Constants that hold host values: heap slots or offsets of the
        /// host's own copies (fresh tables, root views read through views).
        HostConstants = 0,
        /// A root view on memory the registry has no buffer over (yet).
        Unresolved = 1,
        /// A root view the title did not set.
        NotSet = 2,
        /// VIctory's view-mark table, with no native copy (heap without one).
        Marks = 3,
        /// VIctory's view stride table.
        Strides = 4,
        /// VIctory's table of view addresses.
        ViewAddresses = 5,
        /// VIctory's title-memory page table and its dirty bitmap.
        Memory = 6,
        /// Static samplers whose table is not written (yet): sampler states
        /// the Mac side has not made (`sampler_table`).
        Samplers = 7,
        /// VIctory's written-pages bitmap of views (`VIEW_WRITES`), with no
        /// native copy (`shadow::native_view_writes` could not make one).
        WriteBitmap = 8,
    }
    const KINDS: usize = 9;

    /// One draw's or dispatch's argument buffer, as the bind fills it.
    pub(crate) struct Args<'a> {
        offsets: &'a [u32],
        bytes: Vec<u8>,
        missing: Option<Missing>,
        /// Every kind missing (bit per [`Missing`]).
        all: u32,
        /// The kinds of host values in constants (bit per [`HostValue`]).
        host_kinds: u32,
    }

    /// Native title-memory page tables (`crate::memory`): tables written,
    /// registry runs they named, runs left out (no pair: the slots ran
    /// out), bytes of host copies in no registry run (unmapped pages) and
    /// in runs whose buffer has no address yet, rewrites for registry
    /// changes (or such runs) alone, microseconds spent walking copies and
    /// building tables, and copies walked.
    pub(crate) static MEMORY: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

    /// Root views read through views at the draw: native slot found, the
    /// heap has no mirror, no native slot (no registry buffer address, or
    /// the slots ran out), a null root view.
    pub(crate) static ROOT_SLOTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    /// What a constant holding a host value is ([`Missing::HostConstants`]).
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum HostValue {
        /// The offset of a table made afresh in the host heap's dynamic slots.
        FreshTable = 0,
        /// The heap slot of the view the host makes of its copy holding a
        /// root view, which the shader reads through that view.
        RootViewSlot = 1,
        /// A root view's offset in that copy.
        RootViewOffset = 2,
    }

    impl<'a> Args<'a> {
        /// For a pipeline with `layout` ([`layout`]'s result) and its
        /// static sampler table ([`sampler_table`]).
        pub(crate) fn new(layout: &'a TopLevel, samplers: Option<&Samplers>) -> Args<'a> {
            let mut a = Args {
                offsets: &layout.offsets,
                bytes: vec![0; layout.size as usize],
                missing: None,
                all: 0,
                host_kinds: 0,
            };
            if let Some(at) = layout.samplers {
                let at = at as usize;
                match samplers.and_then(Samplers::gpu) {
                    Some(gpu) => a.bytes[at..at + 8].copy_from_slice(&gpu.to_le_bytes()),
                    None => a.miss(Missing::Samplers),
                }
            }
            a
        }

        fn at(&mut self, param: u32, len: usize) -> Option<&mut [u8]> {
            let at = *self.offsets.get(param as usize)? as usize;
            self.bytes.get_mut(at..at + len)
        }

        fn miss(&mut self, why: Missing) {
            self.missing.get_or_insert(why);
            self.all |= 1 << why as u32;
        }

        /// Notes a constant holding a host value of kind `kind`.
        pub(crate) fn host_value(&mut self, kind: HostValue) {
            self.host_kinds |= 1 << kind as u32;
        }

        /// Dword `index` of constants parameter `param` holds `value` in the
        /// native buffer (a native slot or offset in place of the host's).
        pub(crate) fn dword(&mut self, param: u32, index: usize, value: u32) {
            let Some(&at) = self.offsets.get(param as usize) else {
                return;
            };
            let at = at as usize + 4 * index;
            if let Some(b) = self.bytes.get_mut(at..at + 4) {
                b.copy_from_slice(&value.to_le_bytes());
            }
        }

        /// Constants `values` of root parameter `param`; `host`: some of
        /// them are the host's own slots or offsets.
        pub(crate) fn constants(&mut self, param: u32, values: &[u32], host: bool) {
            if let Some(b) = self.at(param, 4 * values.len()) {
                for (d, v) in b.chunks_exact_mut(4).zip(values) {
                    d.copy_from_slice(&v.to_le_bytes());
                }
            }
            if host {
                self.miss(Missing::HostConstants);
            }
        }

        /// Root view `param` on title address `address`.
        pub(crate) fn title_view(&mut self, param: u32, address: u64) {
            match super::resolve_now(address as usize, 1) {
                Some(gpu) => {
                    if let Some(b) = self.at(param, 8) {
                        b.copy_from_slice(&gpu.to_le_bytes());
                    }
                }
                None => self.miss(Missing::Unresolved),
            }
        }

        /// Root parameter `param` holds a view with no native copy yet.
        pub(crate) fn missing(&mut self, why: Missing) {
            self.miss(why);
        }

        /// Root view `param` on one of VIctory's native tables ([`Table`]),
        /// or `why` is missing when there is none.
        pub(crate) fn table(&mut self, param: u32, gpu: Option<u64>, why: Missing) {
            match gpu {
                Some(gpu) => {
                    if let Some(b) = self.at(param, 8) {
                        b.copy_from_slice(&gpu.to_le_bytes());
                    }
                }
                None => self.miss(why),
            }
        }

        /// Puts the buffer in the ring and counts it; its GPU address if it
        /// is whole.
        pub(crate) fn finish(self, compute: bool, native_pipeline: bool) -> Option<u64> {
            let whole = self.missing.is_none();
            let ring = Ring::get();
            let written = ring.map(|r| r.put(&self.bytes));
            let address = ring.zip(written).filter(|_| whole).map(|(r, at)| r.gpu + at as u64);
            let c = &COUNTS;
            c.bound[usize::from(compute)].fetch_add(1, Relaxed);
            if native_pipeline {
                c.native.fetch_add(1, Relaxed);
            }
            match self.missing {
                None => c.whole.fetch_add(1, Relaxed),
                Some(m) => c.missing[m as usize].fetch_add(1, Relaxed),
            };
            let host_alone = self.all == 1 << Missing::HostConstants as u32;
            for k in 0..3 {
                if self.host_kinds & 1 << k != 0 {
                    c.host_kinds[k].fetch_add(1, Relaxed);
                    if host_alone {
                        c.host_kinds_alone[k].fetch_add(1, Relaxed);
                    }
                }
            }
            for k in 0..KINDS {
                if self.all & 1 << k != 0 {
                    c.any[k].fetch_add(1, Relaxed);
                    if self.all == 1 << k {
                        c.only[k].fetch_add(1, Relaxed);
                    }
                }
            }
            if written.is_some() {
                c.bytes.fetch_add(self.bytes.len() as u64, Relaxed);
            } else {
                c.no_ring.fetch_add(1, Relaxed);
            }
            report();
            address
        }
    }

    struct Counts {
        /// Draws, dispatches.
        bound: [AtomicU64; 2],
        /// Of them with a native copy of their pipeline made.
        native: AtomicU64,
        whole: AtomicU64,
        missing: [AtomicU64; KINDS],
        /// Binds missing each kind at all, and missing that kind alone.
        any: [AtomicU64; KINDS],
        only: [AtomicU64; KINDS],
        /// Binds with each [`HostValue`], and of them those missing nothing
        /// but host values.
        host_kinds: [AtomicU64; 3],
        host_kinds_alone: [AtomicU64; 3],
        bytes: AtomicU64,
        no_ring: AtomicU64,
    }

    static COUNTS: Counts = Counts {
        bound: [const { AtomicU64::new(0) }; 2],
        native: AtomicU64::new(0),
        whole: AtomicU64::new(0),
        missing: [const { AtomicU64::new(0) }; KINDS],
        any: [const { AtomicU64::new(0) }; KINDS],
        only: [const { AtomicU64::new(0) }; KINDS],
        host_kinds: [const { AtomicU64::new(0) }; 3],
        host_kinds_alone: [const { AtomicU64::new(0) }; 3],
        bytes: AtomicU64::new(0),
        no_ring: AtomicU64::new(0),
    };

    /// The census line, every 5 s while draws are bound.
    fn report() {
        static LAST: Mutex<Option<Instant>> = Mutex::new(None);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        match *last {
            Some(t) if now.duration_since(t) < Duration::from_secs(5) => return,
            None => {
                *last = Some(now);
                return;
            }
            _ => *last = Some(now),
        }
        let c = &COUNTS;
        let m = |k: Missing| c.missing[k as usize].load(Relaxed);
        tracing::info!(
            "native Metal arguments: {} draws and {} dispatches bound ({} with a native pipeline); whole {}; first missing: static samplers {}, host values in constants {}, root view outside the registry {}, root view not set {}, view-mark table {}, write bitmap {}, view strides {}, view addresses {}, title memory {}; {:.1} MB written, {} without the ring",
            c.bound[0].load(Relaxed),
            c.bound[1].load(Relaxed),
            c.native.load(Relaxed),
            c.whole.load(Relaxed),
            m(Missing::Samplers),
            m(Missing::HostConstants),
            m(Missing::Unresolved),
            m(Missing::NotSet),
            m(Missing::Marks),
            m(Missing::WriteBitmap),
            m(Missing::Strides),
            m(Missing::ViewAddresses),
            m(Missing::Memory),
            c.bytes.load(Relaxed) as f64 / 1e6,
            c.no_ring.load(Relaxed)
        );
        let pair = |k: Missing| {
            (
                c.any[k as usize].load(Relaxed),
                c.only[k as usize].load(Relaxed),
            )
        };
        tracing::info!(
            "native Metal arguments, each kind missing (in all, alone): static samplers {:?}, host values in constants {:?}, root view outside the registry {:?}, root view not set {:?}, view-mark table {:?}, write bitmap {:?}, view strides {:?}, view addresses {:?}, title memory {:?}",
            pair(Missing::Samplers),
            pair(Missing::HostConstants),
            pair(Missing::Unresolved),
            pair(Missing::NotSet),
            pair(Missing::Marks),
            pair(Missing::WriteBitmap),
            pair(Missing::Strides),
            pair(Missing::ViewAddresses),
            pair(Missing::Memory)
        );
        let host = |k: HostValue| {
            (
                c.host_kinds[k as usize].load(Relaxed),
                c.host_kinds_alone[k as usize].load(Relaxed),
            )
        };
        tracing::info!(
            "native Metal arguments, host values in constants by kind (in all, with nothing else missing): fresh tables {:?}, root view slots {:?}, root view offsets {:?}; native slots of registry runs: {:?} made, {:?} refused (slots ran out); root views at the draw: {:?} native, {:?} without a mirror, {:?} without a native slot, {:?} null; native page tables: {} written ({} for registry changes alone; {:.1} ms walking {} copies, {:.1} ms building), {} registry runs named, {} without a pair, page-table pairs made {}; bytes of host copies in no run {}, in runs without an address {}",
            host(HostValue::FreshTable),
            host(HostValue::RootViewSlot),
            host(HostValue::RootViewOffset),
            super::mirror::TITLE_SLOTS[0].load(Relaxed),
            super::mirror::TITLE_SLOTS[2].load(Relaxed),
            ROOT_SLOTS[0].load(Relaxed),
            ROOT_SLOTS[1].load(Relaxed),
            ROOT_SLOTS[2].load(Relaxed),
            ROOT_SLOTS[3].load(Relaxed),
            MEMORY[0].load(Relaxed),
            MEMORY[5].load(Relaxed),
            MEMORY[6].load(Relaxed) as f64 / 1e3,
            MEMORY[8].load(Relaxed),
            MEMORY[7].load(Relaxed) as f64 / 1e3,
            MEMORY[1].load(Relaxed),
            MEMORY[2].load(Relaxed),
            super::mirror::TITLE_SLOTS[1].load(Relaxed),
            MEMORY[3].load(Relaxed),
            MEMORY[4].load(Relaxed)
        );
    }

    /// One of VIctory's per-slot tables that shaders read as a root view
    /// (view strides, view marks), copied into shared memory the bridge has
    /// a buffer over, so native argument buffers can point at it. Written
    /// beside the host's table, slot by slot.
    pub(crate) struct Table {
        base: usize,
        len: usize,
        gpu: u64,
    }

    impl Table {
        /// `bytes` of table, every byte `fill`; `None` when argument buffers
        /// are off or the memory or its buffer cannot be made.
        pub(crate) fn new(bytes: usize, fill: u8) -> Option<Table> {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
            };
            if !enabled() {
                return None;
            }
            let len = bytes.next_multiple_of(64 << 10);
            // SAFETY: a plain allocation, checked.
            let base = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    len,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            } as usize;
            if base == 0 {
                return None;
            }
            // SAFETY: our fresh allocation of `len` bytes.
            unsafe { std::ptr::write_bytes(base as *mut u8, fill, len) };
            super::private_committed(base, len);
            let Some((_, gpu)) = super::resolve(base, len) else {
                super::private_released(base);
                // SAFETY: our allocation, which the bridge does not name.
                unsafe {
                    windows_sys::Win32::System::Memory::VirtualFree(
                        base as *mut _,
                        0,
                        windows_sys::Win32::System::Memory::MEM_RELEASE,
                    )
                };
                return None;
            };
            Some(Table { base, len, gpu })
        }

        /// Writes dword `index`.
        pub(crate) fn write(&self, index: usize, value: u32) {
            if (index + 1) * 4 <= self.len {
                // SAFETY: inside our committed memory; plain words the GPU
                // reads between submissions.
                unsafe { ((self.base + 4 * index) as *mut u32).write_volatile(value) };
            }
        }

        /// Writes `values` from dword 0 (as many as fit).
        pub(crate) fn write_all(&self, values: &[u32]) {
            let n = values.len().min(self.len / 4);
            // SAFETY: `n` dwords inside our committed memory, which nothing
            // else borrows.
            unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), self.base as *mut u32, n) };
        }

        /// The GPU address of dword 0.
        pub(crate) fn gpu(&self) -> u64 {
            self.gpu
        }

        /// Its dwords, for reading what the GPU wrote once its work is done.
        pub(crate) fn words(&self) -> &[u32] {
            // SAFETY: our committed memory of `len` bytes, 4-aligned, alive
            // with `self`.
            unsafe { std::slice::from_raw_parts(self.base as *const u32, self.len / 4) }
        }

        /// Sets every byte to 0.
        pub(crate) fn clear(&self) {
            // SAFETY: our committed memory of `len` bytes; nothing reads it now.
            unsafe { std::ptr::write_bytes(self.base as *mut u8, 0, self.len) };
        }
    }

    impl Drop for Table {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            super::private_released(self.base);
            // SAFETY: our allocation, no longer named by the bridge.
            unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// A root signature's static sampler table, which the Mac side fills
    /// with sampler states (`Cmd::MakeSamplers`): Metal Shader Converter's
    /// entry i for static sampler i, in the root signature's order
    /// (BINDING_SYNC.md §8). Tables with the same samplers are one.
    pub(crate) struct Samplers {
        gpu: u64,
        /// 1 once the Mac side wrote the entries, 2 if it could not.
        answer: Box<u64>,
    }

    impl Samplers {
        /// The table's GPU address once its entries are written.
        pub(crate) fn gpu(&self) -> Option<u64> {
            // SAFETY: the Mac side writes the answer once.
            (unsafe { std::ptr::read_volatile(&*self.answer) } == 1).then_some(self.gpu)
        }
    }

    /// Room for every table, so they share one buffer of the bridge.
    const SAMPLER_POOL: usize = 1 << 20;

    /// The static sampler table of a root signature with `samplers`, made
    /// once per distinct list; `None` without argument buffers, without
    /// samplers, or when it cannot be made (the ring full, the pool used up).
    pub(crate) fn sampler_table(
        samplers: &[windows::Win32::Graphics::Direct3D12::D3D12_STATIC_SAMPLER_DESC],
    ) -> Option<&'static Samplers> {
        type Tables = std::collections::HashMap<Vec<[u32; 13]>, &'static Samplers>;
        static TABLES: Mutex<Option<(Table, usize, Tables)>> = Mutex::new(None);
        if !enabled() || samplers.is_empty() {
            return None;
        }
        let (_, descs) = super::root_signature(&[], samplers);
        let mut tables = TABLES.lock().unwrap_or_else(|e| e.into_inner());
        if tables.is_none() {
            *tables = Some((Table::new(SAMPLER_POOL, 0)?, 0, Tables::new()));
        }
        let (pool, used, made) = tables.as_mut()?;
        if let Some(t) = made.get(&descs) {
            return Some(t);
        }
        let len = 24 * descs.len();
        if *used + len > pool.len {
            return None;
        }
        let answer = Box::new(0u64);
        let record = victory_metal_proto::Record::make_samplers(
            &descs,
            (pool.base + *used) as u64,
            &*answer as *const u64 as u64,
        );
        if !super::state()?.client.try_push(&record) {
            return None;
        }
        let t: &'static Samplers = Box::leak(Box::new(Samplers {
            gpu: pool.gpu + *used as u64,
            answer,
        }));
        *used += len;
        made.insert(descs, t);
        Some(t)
    }

    /// The entry `{sampler gpuResourceID, 0, LOD bias bits}` Metal Shader
    /// Converter reads for a sampler of the sampler heaps (the same entry a
    /// static sampler's table holds), for sampler `desc` as a
    /// `D3D12_STATIC_SAMPLER_DESC`'s 13 words. The Mac side makes the
    /// sampler state and writes the entry the first time a description comes
    /// (one round trip, waited for: a title has few distinct samplers); after
    /// that it is a lookup. `None` without argument buffers, when Metal
    /// refuses the sampler, or when the pool is used up.
    pub(crate) fn sampler_entry(desc: [u32; 13]) -> Option<[u64; 3]> {
        type Made = std::collections::HashMap<[u32; 13], Option<[u64; 3]>>;
        static ENTRIES: Mutex<Option<(Table, usize, Made)>> = Mutex::new(None);
        // One wait that timed out is the bridge not answering: no sampler
        // waits for it again (each would stall the title thread for `WAIT`).
        static SILENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if SILENT.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        let mut entries = ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
        if entries.is_none() {
            *entries = Some((Table::new(SAMPLER_ENTRY_POOL, 0)?, 0, Made::new()));
        }
        let (pool, used, made) = entries.as_mut()?;
        if let Some(&entry) = made.get(&desc) {
            return entry;
        }
        if *used + 24 > pool.len {
            return None;
        }
        // Kept for good: the Mac side may still write the answer if the
        // wait times out.
        let answer: &'static mut u64 = Box::leak(Box::new(0));
        let at = pool.base + *used;
        let record = victory_metal_proto::Record::make_samplers(&[desc], at as u64, std::ptr::from_mut(answer) as u64);
        let waited = super::push_and_wait(&record);
        if !waited {
            SILENT.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        // SAFETY: the Mac side wrote the answer before the wait ended.
        let entry = if waited && unsafe { std::ptr::read_volatile(answer) } == 1 {
            // SAFETY: the Mac side wrote the 24 bytes of the entry at `at`, in
            // our committed memory, before it answered.
            Some(unsafe { (at as *const [u64; 3]).read_volatile() })
        } else {
            None
        };
        *used += 24;
        made.insert(desc, entry);
        entry
    }

    /// Room for the sampler entries (24 bytes each).
    const SAMPLER_ENTRY_POOL: usize = 1 << 16;

    /// Shared memory the argument buffers are written into, in turn, with
    /// its GPU address: a canonical buffer of the bridge over private
    /// memory, as the mirror heap's.
    struct Ring {
        base: usize,
        gpu: u64,
        /// The registry buffer holding the ring, and the ring's offset in it.
        buffer: u32,
        offset: u64,
        next: AtomicUsize,
    }

    /// Room for `bytes` of clamped indirect records in the ring (zeroed),
    /// as the native encoder's scratch.
    pub(crate) fn scratch(bytes: u64) -> Option<victory_metal_proto::native::Scratch> {
        let r = Ring::get()?;
        let len = (bytes as usize).next_multiple_of(16).max(16);
        let at = r.put(&vec![0; len + 16]).next_multiple_of(16);
        Some(victory_metal_proto::native::Scratch {
            buffer: r.buffer,
            offset: r.offset + at as u64,
            len: len as u64,
        })
    }

    /// The buffer id and offset of an argument buffer at GPU address `gpu`
    /// ([`Args::finish`]'s result), for a dispatch record to bind.
    pub(crate) fn locate(gpu: u64) -> Option<(u32, u64)> {
        let r = Ring::get()?;
        (r.gpu..r.gpu + RING_BYTES as u64)
            .contains(&gpu)
            .then(|| (r.buffer, r.offset + (gpu - r.gpu)))
    }

    const RING_BYTES: usize = 16 << 20;

    impl Ring {
        fn get() -> Option<&'static Ring> {
            static RING: OnceLock<Option<Ring>> = OnceLock::new();
            RING.get_or_init(|| {
                use windows_sys::Win32::System::Memory::{
                    MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
                };
                // SAFETY: a plain allocation, checked.
                let base = unsafe {
                    VirtualAlloc(
                        std::ptr::null(),
                        RING_BYTES,
                        MEM_COMMIT | MEM_RESERVE,
                        PAGE_READWRITE,
                    )
                } as usize;
                if base == 0 {
                    tracing::warn!("native Metal: argument ring memory refused");
                    return None;
                }
                super::private_committed(base, RING_BYTES);
                let Some((at, gpu)) = super::resolve(base, RING_BYTES) else {
                    tracing::warn!("native Metal: argument ring has no buffer");
                    super::private_released(base);
                    return None;
                };
                tracing::info!(bytes = RING_BYTES, gpu, "native Metal: argument ring");
                Some(Ring {
                    base,
                    gpu,
                    buffer: at.buffer,
                    offset: at.offset,
                    next: AtomicUsize::new(0),
                })
            })
            .as_ref()
        }

        /// Copies `bytes` to the next 8-byte aligned place, from the start
        /// again when the end is reached; returns its offset.
        fn put(&self, bytes: &[u8]) -> usize {
            let len = bytes.len().next_multiple_of(8).min(RING_BYTES);
            let mut at = self.next.fetch_add(len, Relaxed) % RING_BYTES;
            if at + len > RING_BYTES {
                at = 0;
            }
            // SAFETY: `at..at + len` lies in the ring's committed memory.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    (self.base + at) as *mut u8,
                    bytes.len().min(len),
                );
            }
            at
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_ROOT_CONSTANTS, D3D12_ROOT_PARAMETER_TYPE_CBV, D3D12_ROOT_PARAMETER_TYPE_SRV,
            D3D12_ROOT_PARAMETER1_0,
        };

        fn constants(n: u32) -> D3D12_ROOT_PARAMETER1 {
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: n,
                    },
                },
                ..Default::default()
            }
        }

        fn view(
            kind: windows::Win32::Graphics::Direct3D12::D3D12_ROOT_PARAMETER_TYPE,
        ) -> D3D12_ROOT_PARAMETER1 {
            D3D12_ROOT_PARAMETER1 {
                ParameterType: kind,
                ..Default::default()
            }
        }

        /// The smoke test's measured layout (BINDING_SYNC §5): 4 dwords of
        /// constants, then two root views at 16 and 24, 32 bytes in all;
        /// static samplers add the table pointer after them (the converter's
        /// own offsets, `victory-metal-host`'s `layout_check`).
        #[test]
        fn layout_follows_the_converters_rule() {
            let params = [
                constants(4),
                view(D3D12_ROOT_PARAMETER_TYPE_SRV),
                view(D3D12_ROOT_PARAMETER_TYPE_SRV),
            ];
            let l = layout(&params, false);
            assert_eq!((l.offsets, l.samplers, l.size), (vec![0, 16, 24], None, 32));
            let l = layout(&params, true);
            assert_eq!(
                (l.offsets, l.samplers, l.size),
                (vec![0, 16, 24], Some(32), 40)
            );
            // An odd number of dwords: the next view is 8-byte aligned.
            let params = [
                constants(3),
                view(D3D12_ROOT_PARAMETER_TYPE_CBV),
                constants(1),
            ];
            let l = layout(&params, true);
            assert_eq!(
                (l.offsets, l.samplers, l.size),
                (vec![0, 16, 24], Some(32), 40)
            );
            assert_eq!(layout(&[], false).size, 0);
        }

        #[test]
        fn constants_land_at_their_offsets_and_the_first_miss_stays() {
            let l = layout(&[constants(2), view(D3D12_ROOT_PARAMETER_TYPE_SRV)], false);
            let mut a = Args::new(&l, None);
            a.constants(0, &[7, 9], false);
            assert_eq!(&a.bytes[..8], &[7, 0, 0, 0, 9, 0, 0, 0]);
            assert_eq!(a.missing, None);
            a.missing(Missing::Marks);
            a.constants(0, &[1, 2], true);
            assert_eq!(a.missing, Some(Missing::Marks));
            assert_eq!(
                a.all,
                1 << Missing::Marks as u32 | 1 << Missing::HostConstants as u32
            );
            // A parameter past the layout is ignored, not a panic.
            a.constants(5, &[1], false);
        }

        /// A native value replaces one dword of a parameter, the others stay.
        #[test]
        fn a_native_dword_replaces_the_hosts() {
            let l = layout(&[view(D3D12_ROOT_PARAMETER_TYPE_SRV), constants(3)], false);
            let mut a = Args::new(&l, None);
            a.constants(1, &[1, 2, 3], false);
            a.dword(1, 2, 0x40);
            assert_eq!(&a.bytes[8..20], &[1, 0, 0, 0, 2, 0, 0, 0, 0x40, 0, 0, 0]);
            // Past the parameter's buffer: ignored.
            a.dword(1, 9, 1);
            a.dword(7, 0, 1);
        }

        #[test]
        fn the_sampler_table_lands_once_written() {
            let l = layout(&[constants(1)], true);
            let t = |answer| Samplers {
                gpu: 0x1234_5678_9a00,
                answer: Box::new(answer),
            };
            // Not answered yet, or refused: missing.
            for answer in [0, 2] {
                let a = Args::new(&l, Some(&t(answer)));
                assert_eq!(a.missing, Some(Missing::Samplers));
            }
            assert_eq!(Args::new(&l, None).missing, Some(Missing::Samplers));
            let a = Args::new(&l, Some(&t(1)));
            assert_eq!(a.missing, None);
            let at = l.samplers.unwrap() as usize;
            assert_eq!(&a.bytes[at..at + 8], &0x1234_5678_9a00u64.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod changes_tests {
    use super::{CHANGES_KEPT, changed, changes_since};

    /// A page table that saw change `n` gets the ranges changed after it;
    /// one older than what is kept gets none (it walks every copy again).
    #[test]
    fn changes_since_gives_the_ranges_after_one_and_none_when_too_old() {
        let (start, _) = changes_since(u64::MAX);
        changed(0x1000, 0x10);
        changed(0x2000, 0x20);
        let (now, ranges) = changes_since(start);
        assert_eq!(now, start + 2);
        assert_eq!(ranges, Some(vec![(0x1000, 0x10), (0x2000, 0x20)]));
        assert_eq!(changes_since(start + 1).1, Some(vec![(0x2000, 0x20)]));
        assert_eq!(changes_since(now).1, Some(vec![]));
        for k in 0..CHANGES_KEPT {
            changed(k, 1);
        }
        assert_eq!(changes_since(start).1, None);
    }
}

#[cfg(test)]
mod depth_tests {
    use super::depth_stencil_words;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn desc() -> D3D12_DEPTH_STENCIL_DESC {
        let face = |op, func| D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: op,
            StencilFunc: func,
        };
        D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: true.into(),
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
            DepthFunc: D3D12_COMPARISON_FUNC_GREATER_EQUAL,
            StencilEnable: true.into(),
            StencilReadMask: 0xf0,
            StencilWriteMask: 0x0f,
            FrontFace: face(D3D12_STENCIL_OP_REPLACE, D3D12_COMPARISON_FUNC_ALWAYS),
            BackFace: face(D3D12_STENCIL_OP_INCR, D3D12_COMPARISON_FUNC_EQUAL),
        }
    }

    /// The words as the Mac side reads them; what the target can't hold is
    /// off and zero, so pipelines testing the same way share a state.
    #[test]
    fn words_follow_the_target() {
        assert_eq!(
            depth_stencil_words(&desc(), DXGI_FORMAT_D24_UNORM_S8_UINT),
            [1, 1, 7, 1, 0xf0, 0x0f, 1, 1, 3, 8, 1, 1, 7, 3]
        );
        assert_eq!(
            depth_stencil_words(&desc(), DXGI_FORMAT_D32_FLOAT),
            [1, 1, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(depth_stencil_words(&desc(), DXGI_FORMAT_UNKNOWN), [0; 14]);
        let mut off = desc();
        off.DepthEnable = false.into();
        off.StencilEnable = false.into();
        assert_eq!(depth_stencil_words(&off, DXGI_FORMAT_D32_FLOAT_S8X24_UINT), [0; 14]);
    }
}

#[cfg(test)]
mod raster_tests {
    use super::{RasterRefused, raster};
    use windows::Win32::Graphics::Direct3D12::*;

    #[test]
    fn rasterizer_as_encoder_settings() {
        let mut r = D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_BACK,
            FrontCounterClockwise: true.into(),
            DepthBias: -2,
            SlopeScaledDepthBias: 1.5,
            DepthBiasClamp: 0.25,
            DepthClipEnable: false.into(),
            ..Default::default()
        };
        let m = raster(&r).unwrap();
        assert_eq!((m.fill, m.cull, m.winding, m.clip), (0, 2, 1, 1));
        assert_eq!((m.bias, m.slope, m.clamp), (-2.0, 1.5, 0.25));
        r.FillMode = D3D12_FILL_MODE_WIREFRAME;
        r.CullMode = D3D12_CULL_MODE_NONE;
        r.DepthClipEnable = true.into();
        let m = raster(&r).unwrap();
        assert_eq!((m.fill, m.cull, m.clip), (1, 0, 0));
        r.ForcedSampleCount = 4;
        assert_eq!(raster(&r), Err(RasterRefused::ForcedSamples));
        r.ForcedSampleCount = 0;
        r.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON;
        assert_eq!(raster(&r), Err(RasterRefused::Conservative));
    }
}

#[cfg(test)]
mod pass_plan_tests {
    use super::census::PassPlan;

    /// [passes, draws, folded, standalone, by dispatch, by clear, unused,
    /// standalone before a dispatch, at close].
    fn plan(steps: &[(&str, usize)]) -> [u64; 12] {
        let mut p = PassPlan::default();
        for &(s, r) in steps {
            match s {
                "rt" => p.targets(&[r], 0),
                "rtd" => p.targets(&[r], 99),
                "clear" => p.clear(r),
                "draw" => p.work(false, false),
                "refused" => p.work(false, true),
                "dispatch" => p.work(true, false),
                _ => unreachable!(),
            }
        }
        p.counts()
    }

    #[test]
    fn passes_and_clears() {
        assert_eq!(
            plan(&[("rt", 1), ("draw", 0), ("refused", 0), ("refused", 0)]),
            [1, 3, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1]
        );
        // Clear the target and depth, then draw: one pass, both as load actions.
        assert_eq!(
            plan(&[("clear", 1), ("clear", 99), ("rtd", 1), ("draw", 0), ("draw", 0)]),
            [1, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 1]
        );
        // A clear of something else, a dispatch in the middle, then the same targets again.
        assert_eq!(
            plan(&[("rt", 1), ("clear", 5), ("draw", 0), ("dispatch", 0), ("draw", 0)]),
            [2, 2, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1]
        );
        // Clearing a target mid-pass splits it; a change with no draw makes none.
        assert_eq!(
            plan(&[("rt", 1), ("draw", 0), ("clear", 1), ("draw", 0), ("rt", 2), ("rt", 3), ("draw", 0)]),
            [3, 3, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1]
        );
        // A clear, then a dispatch: it runs before the dispatch, as a pass of its own.
        assert_eq!(plan(&[("rt", 1), ("clear", 1), ("dispatch", 0), ("draw", 0)]), [1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]);
        // Setting the same targets again changes nothing; a clear left at close is a pass.
        assert_eq!(plan(&[("rt", 1), ("draw", 0), ("rt", 1), ("draw", 0), ("clear", 4)]), [1, 2, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1]);
    }
}

/// The shadow compare (#35 step 2, `VICTORY_METAL_SHADOW=1` with
/// `VICTORY_METAL_NATIVE_EXEC=1`): for one sampled submission in
/// `VICTORY_METAL_SHADOW_EVERY` (200) that the title waits for, the
/// native copy runs from the same memory as D3D12 did and its result is
/// compared with D3D12's, word for word. The title is left with D3D12's
/// result.
///
/// The ranges the submission may write (shader writes, title copies'
/// destinations, value writes) are saved before it is prepared. Once its
/// copy-back and value writes are done, D3D12's result `r` is read; the
/// saved bytes go back, the native records run,
/// the result is compared with `r`, and `r` goes back. A title thread
/// writing one of the ranges in those few milliseconds would lose its write
/// (and show as a difference): hence rare, waited-only and off by default.
pub(crate) mod compare {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use victory_metal_proto::Record;

    /// Bytes a sample may save at most.
    const MOST: usize = 16 << 20;

    pub(crate) fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| super::recorder::exec_on() && crate::switch::on("VICTORY_METAL_SHADOW"))
    }

    fn every() -> u64 {
        static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *N.get_or_init(|| {
            std::env::var("VICTORY_METAL_SHADOW_EVERY")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&n| n > 0)
                .unwrap_or(200)
        })
    }

    /// Submissions seen whole; samples taken; skipped: not every list
    /// whole or encoded, a list reading title memory with no copy, a range
    /// outside the registry, too many bytes, left unwaited; samples that
    /// matched, that differed; bytes compared, bytes that differed; native
    /// runs that failed.
    static C: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
    static SEEN: AtomicU64 = AtomicU64::new(0);

    /// Copies `len` bytes of title memory at `at` out. Raw copies, not
    /// slices: the title and the GPU may write the range, so no reference
    /// to it is held.
    fn read(at: usize, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        // SAFETY: the range lies in one registry buffer (`take` checked
        // it): committed title memory, not unmapped while a submission runs;
        // `out` is our own allocation of `len` bytes.
        unsafe { std::ptr::copy_nonoverlapping(at as *const u8, out.as_mut_ptr(), len) };
        out
    }

    /// Copies `bytes` into title memory at `at` (see [`read`]).
    fn put(at: usize, bytes: &[u8]) {
        // SAFETY: as for `read`; the range is the one `bytes` was read from.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
    }

    /// One list's part of a sample: its native records and the ranges it
    /// may write (title address, bytes).
    pub(crate) struct Part {
        pub(crate) records: Vec<Record>,
        /// Address, bytes, kind (0 shader write, 1 title copy, 2 value write).
        pub(crate) ranges: Vec<(usize, usize, u8)>,
        /// Its programs read title memory with no copy (`crate::memory`).
        pub(crate) memory: bool,
        /// How its programs write (`recorder::WRITES_*`).
        pub(crate) kinds: u32,
    }

    /// A submission's ranges as they were before it was prepared, and the
    /// records to run.
    pub(crate) struct Sample {
        records: Vec<Record>,
        saved: Vec<(usize, Vec<u8>)>,
        /// The ranges by kind, to name what differs.
        kinds: Vec<(usize, usize, u8)>,
        /// Records: dispatches, indirect dispatches, copy records, value
        /// write records, barriers, clamp runs.
        made: [u32; 6],
        compared: bool,
        /// How the programs write (`recorder::WRITES_*`), of every list.
        writes: u32,
        /// Mirror entries written so far when the sample was taken: those
        /// written before the compare runs may change what native reads.
        mirror_at: u64,
    }

    impl Drop for Sample {
        /// Not compared: the submission was left to the GPU unwaited, or
        /// ended early.
        fn drop(&mut self) {
            if !self.compared {
                C[6].fetch_add(1, Relaxed);
            }
        }
    }

    /// Whether this submission (of whole lists) is sampled: the counter is
    /// moved only for whole submissions.
    pub(crate) fn due() -> bool {
        on() && SEEN.fetch_add(1, Relaxed) % every() == 0
    }

    /// Takes the sample from the lists' parts (`None` from one: not whole,
    /// or it did not encode).
    pub(crate) fn take(parts: Vec<Option<Part>>) -> Option<Sample> {
        C[0].fetch_add(1, Relaxed);
        let Some(parts) = parts.into_iter().collect::<Option<Vec<Part>>>() else {
            C[2].fetch_add(1, Relaxed);
            return None;
        };
        if parts.iter().any(|p| p.memory) {
            C[3].fetch_add(1, Relaxed);
            return None;
        }
        let kinds: Vec<(usize, usize, u8)> = parts.iter().flat_map(|p| p.ranges.iter().copied()).collect();
        let merged = merge(kinds.iter().map(|r| (r.0, r.1)).collect());
        if merged.iter().map(|r| r.1).sum::<usize>() > MOST {
            C[5].fetch_add(1, Relaxed);
            return None;
        }
        // `resolve` has no address for a buffer Metal refused (a read-only
        // page in its section, say): the native run cannot write it.
        if merged.iter().any(|&(at, len)| super::resolve(at, len).is_none()) {
            C[4].fetch_add(1, Relaxed);
            return None;
        }
        let saved = merged.into_iter().map(|(at, len)| (at, read(at, len))).collect();
        C[1].fetch_add(1, Relaxed);
        let writes = parts.iter().fold(0, |w, p| w | p.kinds);
        let records: Vec<Record> = parts.into_iter().flat_map(|p| p.records).collect();
        let mut made = [0u32; 6];
        for r in &records {
            if let Some(i) = r.kind_index() {
                made[i] += 1;
            }
        }
        let mirror_at = {
            let (w, z, ..) = super::mirror::counts();
            w + z
        };
        Some(Sample { records, saved, kinds, made, compared: false, writes, mirror_at })
    }

    impl Sample {
        /// After the submission's copy-back and value writes (the title
        /// still waits for it).
        pub(crate) fn compare(mut self) {
            self.compared = true;
            let d3d12: Vec<Vec<u8>> = self.saved.iter().map(|(at, b)| read(*at, b.len())).collect();
            for (at, b) in &self.saved {
                put(*at, b);
            }
            let ran = {
                let Some(mut s) = super::state() else {
                    // Put D3D12's result back and give up.
                    for ((at, _), r) in self.saved.iter().zip(&d3d12) {
                        put(*at, r);
                    }
                    C[11].fetch_add(1, Relaxed);
                    return;
                };
                // The Mac side keeps its first error: only a new one is this
                // run's.
                let before = s.client.shared().errors();
                // No `AfterD3D`: D3D12 has run this submission (its finish is
                // done), and D3DMetal's latest signal may be work of another
                // queue that waits for what this submission writes, after
                // the compare (run 162: both waited 10 s).
                for r in &self.records {
                    s.client.push(r);
                }
                let fence = s.client.commit();
                let waited = s.client.wait(fence, super::WAIT);
                let after = s.client.shared().errors();
                match waited {
                    Err(e) => Err(e),
                    Ok(()) if after != before => Err(format!(
                        "{} new Mac-side errors (the first ever: {})",
                        after - before,
                        s.client.shared().error().unwrap_or_default()
                    )),
                    Ok(()) => Ok(()),
                }
            };
            let mirror_meanwhile = {
                let (w, z, ..) = super::mirror::counts();
                (w + z).saturating_sub(self.mirror_at)
            };
            let (mut compared, mut differed) = (0u64, 0u64);
            // Bytes D3D12 changed, native changed, and D3D12 changed but
            // native left as before.
            let (mut by_d3d12, mut by_native, mut untouched) = (0u64, 0u64, 0u64);
            let mut first = None;
            // Differing bytes by kind of range.
            let mut by = [0u64; 3];
            for ((at, before), r) in self.saved.iter().zip(&d3d12) {
                let now = read(*at, r.len());
                compared += r.len() as u64;
                for i in 0..r.len() {
                    let native = now[i];
                    by_d3d12 += u64::from(r[i] != before[i]);
                    by_native += u64::from(native != before[i]);
                    untouched += u64::from(r[i] != before[i] && native == before[i]);
                    if ran.is_ok() && native != r[i] {
                        differed += 1;
                        let a = at + i;
                        for &(k_at, k_len, k) in &self.kinds {
                            if (k_at..k_at + k_len).contains(&a) {
                                by[k as usize] += 1;
                            }
                        }
                        first.get_or_insert((at + i, before[i], r[i], native));
                    }
                }
                put(*at, r);
            }
            C[9].fetch_add(compared, Relaxed);
            match ran {
                Err(e) => {
                    C[11].fetch_add(1, Relaxed);
                    tracing::warn!("native Metal shadow compare: the native run failed: {e}");
                }
                Ok(()) if differed == 0 => {
                    C[7].fetch_add(1, Relaxed);
                }
                Ok(()) => {
                    C[8].fetch_add(1, Relaxed);
                    C[10].fetch_add(differed, Relaxed);
                    if let Some((at, _, _, _)) = first
                        && C[8].load(Relaxed) <= 3
                    {
                        probe(at & !7);
                    }
                    if let Some((at, before, d3d12, native)) = first
                        && C[8].load(Relaxed) <= 16
                    {
                        let in_kind: Vec<_> = self.kinds.iter().filter(|k| (k.0..k.0 + k.1).contains(&at)).map(|k| (k.2, k.0, k.1)).collect();
                        let zeroed = super::mirror::zero_uavs_at(at);
                        let (over, below, above) = super::mirror::uavs_near(at);
                        tracing::warn!(
                            "native Metal shadow compare: {differed} of {compared} bytes differ (in shader writes {}, title copies {}, value writes {}); programs write through: {}; bytes changed by D3D12 {by_d3d12}, by native {by_native}, by D3D12 but left by native {untouched}; mirror entries written since the sample {mirror_meanwhile}; first at {at:#x}: before {before:#04x}, D3D12 {d3d12:#04x}, native {native:#04x}, in ranges (kind, at, bytes) {in_kind:x?}, under UAVs written as zero {zeroed:x?}; mirror UAVs with an address over it (at, bytes) {over:x?}, else nearest below {below:x?} and above {above:x?}; records: {} dispatches, {} indirect, {} copies, {} value writes, {} barriers, {} clamp runs",
                            by[0], by[1], by[2], super::recorder::writes_text(self.writes), self.made[0], self.made[1], self.made[2], self.made[3], self.made[4], self.made[5]
                        );
                    }
                }
            }
            report();
        }
    }

    /// Where a native write to title address `at` lands: an 8-byte value
    /// write through the registry's buffer, then through a buffer made now
    /// over the 16 KiB around it; each read back (the word is put back
    /// after). Tells a buffer still over pages the title gave up from one
    /// that writes nothing.
    fn probe(at: usize) {
        let Some((r, _)) = super::resolve(at, 8) else {
            tracing::warn!("native Metal shadow probe at {at:#x}: no registry buffer");
            return;
        };
        let Some(mut s) = super::state() else { return };
        // SAFETY: inside a registry buffer: committed title memory, 8-aligned.
        let word = unsafe { &*(at as *const std::sync::atomic::AtomicU64) };
        let old = word.load(Relaxed);
        let push = |s: &mut std::sync::MutexGuard<'_, super::State>, buffer: u32, offset: u64, value: u64| {
            s.client.push(&Record::write_values(&[victory_metal_proto::ValueWrite { buffer, bytes: 8, offset, value }]));
            let f = s.client.commit();
            let _ = s.client.wait(f, super::WAIT);
            word.load(Relaxed)
        };
        let via_registry = push(&mut s, r.buffer, r.offset, 0x5eed_0001);
        word.store(old, Relaxed);
        // A buffer of our own over the page now.
        let base = at & !0x3fff;
        let id = 0xfff0_0000u32;
        let reply = Box::new(0u64);
        s.client.push(&Record::make_buffer_reply(id, base as u64, 0x4000, &*reply as *const u64 as u64));
        let f = s.client.commit();
        let _ = s.client.wait(f, super::WAIT);
        // SAFETY: written by the Mac side before the commit completed.
        let made = unsafe { std::ptr::read_volatile(&*reply) } != 0;
        let via_new = if made { push(&mut s, id, (at - base) as u64, 0x5eed_0002) } else { 0 };
        word.store(old, Relaxed);
        s.client.push(&Record::free_buffer(id));
        let f = s.client.commit();
        let _ = s.client.wait(f, super::WAIT);
        tracing::warn!(
            "native Metal shadow probe at {at:#x} (buffer {} offset {:#x}): through the registry's buffer reads {via_registry:#x}, through a new one {} (want 0x5eed0001, 0x5eed0002)",
            r.buffer,
            r.offset,
            if made { format!("{via_new:#x}") } else { "not made".into() }
        );
    }

    /// Ranges (address, bytes) sorted, empty ones dropped, overlapping or
    /// touching ones joined.
    fn merge(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        ranges.retain(|r| r.1 > 0);
        ranges.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
        for (at, len) in ranges {
            match merged.last_mut() {
                Some((a, l)) if at <= *a + *l => *l = (*l).max(at + len - *a),
                _ => merged.push((at, len)),
            }
        }
        merged
    }

    #[cfg(test)]
    #[test]
    fn ranges_are_joined_once() {
        assert_eq!(
            merge(vec![(100, 10), (0, 0), (50, 60), (200, 8), (208, 4), (300, 1), (300, 4)]),
            [(50, 60), (200, 12), (300, 4)]
        );
    }

    pub(crate) fn report() {
        let c = C.each_ref().map(|c| c.load(Relaxed));
        tracing::info!(
            "native Metal shadow compare: {} samples of {} whole submissions tried; skipped {} not whole or not encoded, {} reading title memory with no copy, {} a range outside the registry or in a buffer Metal refused, {} too big, {} unwaited; {} matched, {} differed ({} of {} bytes); {} native runs failed",
            c[1], c[0], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[10], c[9], c[11]
        );
    }
}
