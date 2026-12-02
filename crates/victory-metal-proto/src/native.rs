//! A whole list's native copy as ring records (#35, steps 3 and 4): what the
//! PE side pushes in place of the D3D12 list. Compute lists (dispatches,
//! indirect dispatches, barriers) and draw lists (render targets, clears,
//! draws with their render state) are encoded by [`records`]; render passes
//! are cut here, from the targets, clears and draws, the way the pass plan
//! of docs/metal/RENDER_PATH.md counts them. The game encodes and counts
//! (`VICTORY_METAL_NATIVE_EXEC`, `VICTORY_METAL_NATIVE_DRAWS`);
//! `examples/native_list.rs` runs compute records under Wine and
//! `examples/native_draws.rs` draw lists.

use crate::{
    Binding, BufferCopy, IndirectCall, PassColor, PassDepth, Record, RenderState, TextureUse, ValueWrite,
};
use std::collections::HashMap;

/// `kIRDescriptorHeapBindPoint`, `kIRSamplerHeapBindPoint`,
/// `kIRArgumentBufferBindPoint` (metal_irconverter_runtime.h).
pub const HEAP_INDEX: u32 = 0;
pub const SAMPLER_INDEX: u32 = 1;
pub const TOP_LEVEL_INDEX: u32 = 2;
/// Bindings below this index are the heaps' and the top-level buffer: a draw
/// binds them to its fragment stage too (draw arguments at 4 and 5 and the
/// stage-in buffers are the vertex stage's alone).
pub const SHARED_BIND_POINTS: u32 = 3;
/// `kIRVertexBufferBindPoint`: vertex buffer slot `s` of the input layout is
/// bound at this index plus `s`.
pub const VERTEX_BUFFER_INDEX: u32 = 6;

/// What a draw is, apart from its state.
#[derive(Clone, Debug, PartialEq)]
pub enum Geometry {
    /// `DrawInstanced`.
    Direct { vertices: u32, instances: u32, first_vertex: u32, first_instance: u32 },
    /// `DrawIndexedInstanced` with `MTLIndexType` `index_type` indices at
    /// title address `indices`; `counts` are the indices, instances and
    /// first index.
    Indexed { index_type: u32, indices: u64, counts: [u32; 3], base_vertex: i32, first_instance: u32 },
    /// A mesh dispatch.
    Mesh { groups: [u32; 3], object: [u32; 3], mesh: [u32; 3] },
    /// `ExecuteIndirect` of one draw record at title address `record`,
    /// clamped at the run's start like an indirect dispatch.
    DirectIndirect { record: u64 },
    /// The same of an indexed draw.
    IndexedIndirect { index_type: u32, indices: u64, record: u64 },
    /// The same of a mesh dispatch.
    MeshIndirect { record: u64, object: [u32; 3], mesh: [u32; 3] },
}

/// A draw: the render state it needs (the encoder sets what changed since
/// the last draw of its pass), its argument buffer and vertex buffers.
#[derive(Clone, Debug, PartialEq)]
pub struct Draw {
    pub state: RenderState,
    /// `MTLPrimitiveType`.
    pub primitive: u32,
    pub geometry: Geometry,
    /// The top-level argument buffer's GPU address.
    pub args: u64,
    /// Vertex buffers: slot, title address.
    pub vertex: Vec<(u32, u64)>,
    /// The textures its shaders reach through the heap's entries: made
    /// resident in the pass before the draw (`Cmd::UseTextures`), once a
    /// pass.
    pub textures: Vec<TextureUse>,
}

/// One recorded command of a list, as the encoder takes it.
#[derive(Clone, Debug, PartialEq)]
pub enum ListOp {
    /// A dispatch of native pipeline `pipeline` (converted by Metal Shader
    /// Converter; its threadgroup size is the reflection's), with its
    /// top-level argument buffer at GPU address `args`. `textures` are
    /// declared in use right before it (`Cmd::UseTextures`).
    Dispatch { pipeline: u32, groups: [u32; 3], args: u64, textures: Vec<TextureUse> },
    /// An indirect dispatch of one record at title address `record`: the
    /// run of them up to the next barrier is clamped by one kernel
    /// (`Cmd::ClampIndirectRun`, #32) at the run's start, into `Env::scratch`.
    DispatchIndirect { pipeline: u32, record: u64, args: u64, textures: Vec<TextureUse> },
    /// A UAV barrier.
    Barrier,
    /// A title buffer copy or move, in the list's order (`Cmd::CopyBuffers`,
    /// #28; consecutive ones go in one record).
    Copy(BufferCopy),
    /// The list set render targets (bridge texture ids) and depth.
    Targets { colors: Vec<u32>, depth: Option<u32> },
    /// A clear of a whole render target.
    ClearColor { texture: u32, color: [f32; 4] },
    /// A clear of a whole depth target (`None`: that aspect is kept).
    ClearDepth { texture: u32, depth: Option<f32>, stencil: Option<u32> },
    /// A draw into the targets set.
    Draw(Draw),
    /// The list bound these descriptor heaps (their mirrors' buffers): what
    /// the draws and dispatches after it bind at the converter's heap and
    /// sampler heap bind points, until the next one. Shaders index the heaps
    /// directly, so a list that reads a view needs it.
    Heaps(Heaps),
}

/// Why a list was not encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// An indirect record in no buffer `title` knows.
    Record = 0,
    /// An argument buffer in no buffer `locate` knows.
    Unlocated = 1,
    /// A list with no dispatch, draw, clear, copy or value write.
    Empty = 2,
    /// More indirect calls than the scratch room holds (or none).
    Scratch = 3,
    /// A vertex or index buffer in no buffer `title` knows.
    Buffer = 4,
    /// A draw with no target set, or a clear of a texture that is not one.
    Targets = 5,
}

/// Where clamped indirect records go: buffer, offset, bytes (12 to 20 a
/// call, 16-byte aligned).
#[derive(Clone, Copy, Debug)]
pub struct Scratch {
    pub buffer: u32,
    pub offset: u64,
    pub len: u64,
}

/// What the encoder binds around a list.
#[derive(Clone, Copy, Debug, Default)]
pub struct Env {
    pub heaps: Heaps,
    pub scratch: Option<Scratch>,
    /// Dispatches are held to this many groups in x (VIctory's clamp).
    pub widest: u32,
}

/// `kind` of an indirect record for the clamp (PC numbering is not used:
/// the clamp's own: 0 draw, 1 indexed draw, 2 dispatch, 3 mesh dispatch).
const DRAW: u32 = 0;
const INDEXED: u32 = 1;
const DISPATCH: u32 = 2;
const MESH: u32 = 3;

/// The scratch room one clamped record takes: its size, 16-byte aligned.
pub fn scratch_bytes(kind: u32) -> u64 {
    if kind == INDEXED { 32 } else { 16 }
}

/// The scratch room a list's indirect calls need.
pub fn scratch_needed(ops: &[ListOp]) -> u64 {
    ops.iter().filter_map(indirect_kind).map(scratch_bytes).sum()
}

fn indirect_kind(op: &ListOp) -> Option<u32> {
    Some(match op {
        ListOp::DispatchIndirect { .. } => DISPATCH,
        ListOp::Draw(Draw { geometry, .. }) => match geometry {
            Geometry::DirectIndirect { .. } => DRAW,
            Geometry::IndexedIndirect { .. } => INDEXED,
            Geometry::MeshIndirect { .. } => MESH,
            _ => return None,
        },
        _ => return None,
    })
}

fn indirect_record(op: &ListOp) -> Option<u64> {
    match op {
        ListOp::DispatchIndirect { record, .. } => Some(*record),
        ListOp::Draw(Draw {
            geometry:
                Geometry::DirectIndirect { record }
                | Geometry::IndexedIndirect { record, .. }
                | Geometry::MeshIndirect { record, .. },
            ..
        }) => Some(*record),
        _ => None,
    }
}

/// The descriptor heaps' native buffers, bound for shaders that index them
/// directly (top-level tables reach them through GPU addresses anyway).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Heaps {
    pub resources: Option<(u32, u64)>,
    pub samplers: Option<(u32, u64)>,
}

/// The records of `ops`, in order, then the list's bottom-of-pipe value
/// `writes` (`Cmd::WriteValues`, #26) after a barrier. `args` maps an argument buffer's GPU
/// address, `title` a title address (an indirect record, a vertex or index
/// buffer), to a buffer id and offset. Barriers at the start, at the end and
/// doubled are dropped (a commit orders the work around the list); each run
/// of indirect calls between barriers is clamped at the run's start.
pub fn records(
    ops: &[ListOp],
    writes: &[ValueWrite],
    env: Env,
    args: impl Fn(u64) -> Option<(u32, u64)>,
    title: impl Fn(u64) -> Option<(u32, u64)>,
) -> Result<Vec<Record>, Refused> {
    let mut e = Encoder { out: Vec::with_capacity(ops.len() + 8), plan: Plan::default(), env, worked: false };
    let mut used = 0u64;
    for segment in ops.split(|op| *op == ListOp::Barrier) {
        if segment.is_empty() {
            continue;
        }
        let mut calls = Vec::new();
        let mut dests = Vec::new();
        for op in segment {
            if let (Some(kind), Some(record)) = (indirect_kind(op), indirect_record(op)) {
                let (buffer, offset) = title(record).ok_or(Refused::Record)?;
                let s = env.scratch.ok_or(Refused::Scratch)?;
                let size = scratch_bytes(kind);
                if used + size > s.len {
                    return Err(Refused::Scratch);
                }
                let dest = Binding { buffer: s.buffer, index: 0, offset: s.offset + used };
                used += size;
                calls.push(IndirectCall { kind, args: Binding { buffer, index: 0, offset }, dest });
                dests.push(dest);
            }
        }
        if e.worked {
            e.break_pass();
            e.out.push(Record::barrier());
        }
        if !calls.is_empty() {
            e.break_pass();
            e.out.push(Record::clamp_indirect_run(env.widest, &calls));
        }
        let mut dests = dests.into_iter();
        let mut copies = Vec::new();
        for op in segment {
            if let ListOp::Copy(c) = op {
                copies.push(*c);
                continue;
            }
            e.copies(&mut copies);
            e.op(op, &mut dests, &args, &title)?;
        }
        e.copies(&mut copies);
    }
    if !writes.is_empty() {
        e.break_pass();
        if e.worked {
            e.out.push(Record::barrier());
        }
        e.out.push(Record::write_values(writes));
        e.worked = true;
    }
    e.break_pass();
    if !e.worked {
        return Err(Refused::Empty);
    }
    Ok(e.out)
}

/// The pass being built: what the list's targets, clears and draws say.
#[derive(Default)]
struct Plan {
    colors: Vec<u32>,
    depth: Option<u32>,
    /// A pass with draws is open.
    open: bool,
    /// The state the open pass last set.
    state: Option<RenderState>,
    /// Clears since the pass last began, held for its load action while it
    /// is not open: (texture, colour).
    color_clears: Vec<(u32, [f32; 4])>,
    depth_clear: Option<(u32, Option<f32>, Option<u32>)>,
    /// Textures the open pass has declared in use, and whether for writing.
    resident: HashMap<u32, bool>,
}

struct Encoder {
    out: Vec<Record>,
    plan: Plan,
    env: Env,
    worked: bool,
}

impl Encoder {
    /// Consecutive title copies as one record, between passes.
    fn copies(&mut self, copies: &mut Vec<BufferCopy>) {
        if !copies.is_empty() {
            self.break_pass();
            self.out.push(Record::copy_buffers(copies));
            copies.clear();
            self.worked = true;
        }
    }

    fn op(
        &mut self,
        op: &ListOp,
        dests: &mut impl Iterator<Item = Binding>,
        args: &impl Fn(u64) -> Option<(u32, u64)>,
        title: &impl Fn(u64) -> Option<(u32, u64)>,
    ) -> Result<(), Refused> {
        match op {
            ListOp::Barrier | ListOp::Copy(_) => {}
            ListOp::Dispatch { pipeline, groups, args: a, textures } => {
                self.break_pass();
                let binds = self.binds(*a, args)?;
                self.declare(textures);
                self.out.push(Record::dispatch(*pipeline, *groups, [0; 3], &binds, 0, &[]));
                self.worked = true;
            }
            ListOp::DispatchIndirect { pipeline, args: a, textures, .. } => {
                self.break_pass();
                let binds = self.binds(*a, args)?;
                let d = dests.next().expect("one clamped copy per indirect call");
                self.declare(textures);
                self.out.push(Record::dispatch_indirect(*pipeline, [0; 3], d, &binds, 0, &[]));
                self.worked = true;
            }
            ListOp::Targets { colors, depth } => {
                if (colors, depth) != (&self.plan.colors, &self.plan.depth) {
                    self.end_pass();
                    let keep: Vec<u32> = colors.iter().copied().chain(*depth).collect();
                    self.flush_clears(&keep);
                    self.plan.colors.clone_from(colors);
                    self.plan.depth = *depth;
                }
            }
            ListOp::ClearColor { texture, color } => {
                self.clear_in_place(*texture, |p| p.color_clears.push((*texture, *color)));
            }
            ListOp::ClearDepth { texture, depth, stencil } => {
                self.clear_in_place(*texture, |p| p.depth_clear = Some((*texture, *depth, *stencil)));
            }
            ListOp::Draw(d) => self.draw(d, dests, args, title)?,
            ListOp::Heaps(h) => self.env.heaps = *h,
        }
        Ok(())
    }

    /// Declares `textures` in use by the dispatch that follows (a compute
    /// encoder has no pass to say it once for: each dispatch names its own).
    fn declare(&mut self, textures: &[TextureUse]) {
        let mut once: Vec<TextureUse> = Vec::with_capacity(textures.len());
        for t in textures {
            match once.iter_mut().find(|o| o.texture == t.texture) {
                Some(o) => o.write |= t.write,
                None => once.push(*t),
            }
        }
        if !once.is_empty() {
            self.out.push(Record::use_textures(&once));
        }
    }

    /// Declares the `textures` of a draw in use by the open pass, those not
    /// declared since it began (or declared for reading, when a draw writes
    /// them): the pass's usage lasts until it ends.
    fn resident(&mut self, textures: &[TextureUse]) {
        let mut fresh: Vec<TextureUse> = Vec::new();
        for t in textures {
            let have = self.plan.resident.get(&t.texture).copied();
            if have == Some(true) || (have == Some(false) && !t.write) {
                continue;
            }
            self.plan.resident.insert(t.texture, t.write);
            match fresh.iter_mut().find(|f| f.texture == t.texture) {
                Some(f) => f.write |= t.write,
                None => fresh.push(*t),
            }
        }
        if !fresh.is_empty() {
            self.out.push(Record::use_textures(&fresh));
        }
    }

    /// The bindings every draw and dispatch has: heaps, then the top-level buffer.
    fn binds(&self, at: u64, args: &impl Fn(u64) -> Option<(u32, u64)>) -> Result<Vec<Binding>, Refused> {
        let (buffer, offset) = args(at).ok_or(Refused::Unlocated)?;
        let mut binds = Vec::with_capacity(8);
        for (index, h) in [(HEAP_INDEX, self.env.heaps.resources), (SAMPLER_INDEX, self.env.heaps.samplers)] {
            if let Some((buffer, offset)) = h {
                binds.push(Binding { buffer, index, offset });
            }
        }
        binds.push(Binding { buffer, index: TOP_LEVEL_INDEX, offset });
        Ok(binds)
    }

    /// A clear of `texture`: held as the load action of the pass about to
    /// begin when it clears one of the pass's targets, else a pass of its
    /// own now, after the draws before it.
    fn clear_in_place(&mut self, texture: u32, hold: impl FnOnce(&mut Plan)) {
        self.end_pass();
        hold(&mut self.plan);
        if !(self.plan.colors.contains(&texture) || self.plan.depth == Some(texture)) {
            let keep: Vec<u32> = self.plan.colors.iter().copied().chain(self.plan.depth).collect();
            self.flush_clears(&keep);
        }
    }

    fn end_pass(&mut self) {
        if self.plan.open {
            self.out.push(Record::end_pass());
            self.plan.open = false;
            self.plan.state = None;
        }
    }

    /// The pass ends and the clears held become passes of their own.
    fn break_pass(&mut self) {
        self.end_pass();
        self.flush_clears(&[]);
    }

    /// Clears held of textures not in `keep` are passes of their own.
    fn flush_clears(&mut self, keep: &[u32]) {
        let colors = std::mem::take(&mut self.plan.color_clears);
        let (kept, flushed): (Vec<_>, Vec<_>) = colors.into_iter().partition(|(t, _)| keep.contains(t));
        self.plan.color_clears = kept;
        for (texture, clear) in flushed {
            self.out.push(Record::begin_pass(&[PassColor { texture, load: 1, store: 0, clear }], None));
            self.out.push(Record::end_pass());
            self.worked = true;
        }
        if let Some((texture, depth, stencil)) = self.plan.depth_clear.filter(|(t, ..)| !keep.contains(t)) {
            self.plan.depth_clear = None;
            self.out.push(Record::begin_pass(&[], Some(depth_pass(texture, depth, stencil))));
            self.out.push(Record::end_pass());
            self.worked = true;
        }
    }

    fn begin_pass(&mut self) -> Result<(), Refused> {
        if self.plan.colors.is_empty() && self.plan.depth.is_none() {
            return Err(Refused::Targets);
        }
        // Clears of other textures come first, as passes of their own.
        let (colors, depth) = (self.plan.colors.clone(), self.plan.depth);
        let keep: Vec<u32> = colors.iter().copied().chain(depth).collect();
        self.flush_clears(&keep);
        let cleared = std::mem::take(&mut self.plan.color_clears);
        let attachments: Vec<PassColor> = colors
            .iter()
            .map(|&texture| {
                // The last clear of a target wins.
                match cleared.iter().rev().find(|(t, _)| *t == texture) {
                    Some(&(_, clear)) => PassColor { texture, load: 1, store: 0, clear },
                    None => PassColor { texture, load: 0, store: 0, clear: [0.0; 4] },
                }
            })
            .collect();
        let depth_pass = depth.map(|texture| match self.plan.depth_clear.take() {
            Some((t, d, s)) if t == texture => depth_pass(texture, d, s),
            _ => PassDepth { texture, load: 0, store: 0, clear: 0.0, stencil_load: 0, stencil_clear: 0 },
        });
        self.out.push(Record::begin_pass(&attachments, depth_pass));
        self.plan.open = true;
        self.plan.state = None;
        self.plan.resident.clear();
        Ok(())
    }

    fn draw(
        &mut self,
        d: &Draw,
        dests: &mut impl Iterator<Item = Binding>,
        args: &impl Fn(u64) -> Option<(u32, u64)>,
        title: &impl Fn(u64) -> Option<(u32, u64)>,
    ) -> Result<(), Refused> {
        let mut binds = self.binds(d.args, args)?;
        for &(slot, at) in &d.vertex {
            let (buffer, offset) = title(at).ok_or(Refused::Buffer)?;
            binds.push(Binding { buffer, index: VERTEX_BUFFER_INDEX + slot, offset });
        }
        let at = |a: u64| title(a).map(|(buffer, offset)| Binding { buffer, index: 0, offset }).ok_or(Refused::Buffer);
        if !self.plan.open {
            self.begin_pass()?;
        }
        if self.plan.state.as_ref() != Some(&d.state) {
            self.out.push(Record::render_state(&d.state));
            self.plan.state = Some(d.state);
        }
        self.resident(&d.textures);
        let p = d.primitive;
        self.out.push(match d.geometry {
            Geometry::Direct { vertices, instances, first_vertex, first_instance } => {
                Record::draw(p, [vertices, instances, first_vertex, first_instance], &binds)
            }
            Geometry::Indexed { index_type, indices, counts, base_vertex, first_instance } => {
                Record::draw_indexed(p, index_type, at(indices)?, counts, base_vertex, first_instance, &binds)
            }
            Geometry::Mesh { groups, object, mesh } => Record::draw_mesh(groups, object, mesh, &binds),
            Geometry::DirectIndirect { .. } => {
                Record::draw_indirect(p, dests.next().expect("one clamped copy per indirect call"), &binds)
            }
            Geometry::IndexedIndirect { index_type, indices, .. } => Record::draw_indexed_indirect(
                p,
                index_type,
                at(indices)?,
                dests.next().expect("one clamped copy per indirect call"),
                &binds,
            ),
            Geometry::MeshIndirect { object, mesh, .. } => {
                Record::draw_mesh_indirect(dests.next().expect("one clamped copy per indirect call"), object, mesh, &binds)
            }
        });
        self.worked = true;
        Ok(())
    }
}

fn depth_pass(texture: u32, depth: Option<f32>, stencil: Option<u32>) -> PassDepth {
    PassDepth {
        texture,
        load: u32::from(depth.is_some()),
        store: 0,
        clear: depth.unwrap_or(0.0),
        stencil_load: if stencil.is_some() { 1 } else { 0 },
        stencil_clear: stencil.unwrap_or(0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cmd, decode};

    const BASE: u64 = 0x1_0000_0000;

    fn locate(gpu: u64) -> Option<(u32, u64)> {
        (BASE..BASE + 0x1000).contains(&gpu).then(|| (7, gpu - BASE))
    }

    fn dispatch(args: u64) -> ListOp {
        ListOp::Dispatch { pipeline: 3, groups: [2, 1, 1], args, textures: Vec::new() }
    }

    fn env() -> Env {
        Env {
            heaps: Heaps { resources: Some((9, 0)), samplers: None },
            scratch: Some(Scratch { buffer: 5, offset: 256, len: 32 }),
            widest: 1 << 20,
        }
    }

    fn title(addr: u64) -> Option<(u32, u64)> {
        (0x5000..0x6000).contains(&addr).then(|| (8, addr - 0x5000))
    }

    fn decoded(r: &[Record]) -> Vec<Vec<u8>> {
        r.iter().map(Record::encoded).collect()
    }

    #[test]
    fn dispatches_bind_the_top_level_buffer_and_keep_inner_barriers() {
        let ops = [ListOp::Barrier, dispatch(BASE + 64), ListOp::Barrier, ListOp::Barrier, dispatch(BASE + 128), ListOp::Barrier];
        let r = records(&ops, &[], env(), locate, title).unwrap();
        let bytes = decoded(&r);
        let cmds: Vec<_> = bytes.iter().map(|b| decode(b).unwrap().0.unwrap()).collect();
        assert_eq!(cmds.len(), 3);
        match &cmds[0] {
            Cmd::Dispatch { pipeline: 3, groups: [2, 1, 1], threads: [0, 0, 0], buffers, .. } => {
                let b: Vec<_> = buffers.iter().collect();
                assert_eq!(
                    b,
                    [
                        Binding { buffer: 9, index: HEAP_INDEX, offset: 0 },
                        Binding { buffer: 7, index: TOP_LEVEL_INDEX, offset: 64 },
                    ]
                );
            }
            c => panic!("{c:?}"),
        }
        assert_eq!(cmds[1], Cmd::Barrier);
        assert!(matches!(&cmds[2], Cmd::Dispatch { .. }));
    }

    #[test]
    fn indirect_runs_are_clamped_at_their_start() {
        let ind = |record| ListOp::DispatchIndirect { pipeline: 4, record, args: BASE + 32, textures: Vec::new() };
        let ops = [dispatch(BASE), ind(0x5010), ind(0x5020), ListOp::Barrier, ind(0x5100)];
        let mut e = env();
        e.scratch = Some(Scratch { buffer: 5, offset: 256, len: 48 });
        let r = records(&ops, &[], e, locate, title).unwrap();
        let bytes = decoded(&r);
        let cmds: Vec<_> = bytes.iter().map(|b| decode(b).unwrap().0.unwrap()).collect();
        let kinds: Vec<_> = cmds
            .iter()
            .map(|c| match c {
                Cmd::ClampIndirectRun { calls, .. } => format!("clamp{}", calls.len()),
                Cmd::Dispatch { .. } => "d".into(),
                Cmd::DispatchIndirect { .. } => "i".into(),
                Cmd::Barrier => "b".into(),
                c => format!("{c:?}"),
            })
            .collect();
        assert_eq!(kinds, ["clamp2", "d", "i", "i", "b", "clamp1", "i"]);
        let Cmd::ClampIndirectRun { widest, calls } = &cmds[0] else { unreachable!() };
        assert_eq!(*widest, 1 << 20);
        let c: Vec<_> = calls.iter().collect();
        assert_eq!((c[0].kind, c[0].args.buffer, c[0].args.offset, c[0].dest.offset), (2, 8, 0x10, 256));
        assert_eq!((c[1].args.offset, c[1].dest.offset), (0x20, 272));
        let Cmd::DispatchIndirect { indirect, threads: [0, 0, 0], .. } = &cmds[3] else { panic!() };
        assert_eq!((indirect.buffer, indirect.offset), (5, 272));
        let Cmd::DispatchIndirect { indirect, .. } = &cmds[6] else { panic!() };
        assert_eq!(indirect.offset, 288);
    }

    #[test]
    fn copies_keep_their_place_and_writes_come_last() {
        let copy = |len| ListOp::Copy(BufferCopy { src: 1, dst: 2, src_offset: 0, dst_offset: 64, len, overlapping: false });
        let w = ValueWrite { buffer: 2, bytes: 4, offset: 8, value: 9 };
        let ops = [copy(4), copy(8), dispatch(BASE), copy(12), ListOp::Barrier, copy(16)];
        let r = records(&ops, &[w], env(), locate, title).unwrap();
        let bytes = decoded(&r);
        let kinds: Vec<_> = bytes
            .iter()
            .map(|b| match decode(b).unwrap().0.unwrap() {
                Cmd::CopyBuffers { copies } => format!("c{}", copies.len()),
                Cmd::Dispatch { .. } => "d".into(),
                Cmd::Barrier => "b".into(),
                Cmd::WriteValues { writes } => format!("w{}", writes.len()),
                c => format!("{c:?}"),
            })
            .collect();
        assert_eq!(kinds, ["c2", "d", "c1", "b", "c1", "b", "w1"]);
        // Copies or writes alone make a list.
        assert_eq!(records(&[copy(4)], &[], env(), locate, title).unwrap().len(), 1);
        assert_eq!(records(&[ListOp::Barrier], &[w], env(), locate, title).unwrap().len(), 1);
    }

    #[test]
    fn unlocated_overfull_and_empty_lists_are_refused() {
        let ind = |record| ListOp::DispatchIndirect { pipeline: 4, record, args: BASE, textures: Vec::new() };
        assert_eq!(records(&[ind(0x10)], &[], env(), locate, title).err(), Some(Refused::Record));
        assert_eq!(records(&[ind(0x5000), ind(0x5000), ind(0x5000)], &[], env(), locate, title).err(), Some(Refused::Scratch));
        assert_eq!(records(&[dispatch(0x10)], &[], env(), locate, title).err(), Some(Refused::Unlocated));
        assert_eq!(records(&[ListOp::Barrier], &[], env(), locate, title).err(), Some(Refused::Empty));
    }

    fn st(pipeline: u32) -> RenderState {
        RenderState { pipeline, viewport: [0.0, 0.0, 64.0, 64.0, 0.0, 1.0], scissor: [0, 0, 64, 64], ..Default::default() }
    }

    fn draw(pipeline: u32, geometry: Geometry) -> ListOp {
        ListOp::Draw(Draw { state: st(pipeline), primitive: 3, geometry, args: BASE + 64, vertex: vec![(1, 0x5100)], textures: Vec::new() })
    }

    fn direct() -> Geometry {
        Geometry::Direct { vertices: 3, instances: 1, first_vertex: 0, first_instance: 0 }
    }

    fn targets(colors: &[u32], depth: Option<u32>) -> ListOp {
        ListOp::Targets { colors: colors.to_vec(), depth }
    }

    fn cmds(r: &[Record]) -> Vec<Cmd<'static>> {
        // The bytes are leaked: the commands borrow them for the test's length.
        r.iter()
            .map(|r| {
                let bytes: &'static [u8] = Box::leak(r.encoded().into_boxed_slice());
                decode(bytes).unwrap().0.unwrap()
            })
            .collect()
    }

    fn names(c: &[Cmd]) -> Vec<&'static str> {
        c.iter()
            .map(|c| match c {
                Cmd::BeginPass { .. } => "begin",
                Cmd::EndPass => "end",
                Cmd::RenderState(_) => "state",
                Cmd::Draw { .. } => "draw",
                Cmd::DrawIndexed { .. } => "indexed",
                Cmd::DrawMesh { .. } => "mesh",
                Cmd::DrawIndirect { .. } => "draw-indirect",
                Cmd::DrawIndexedIndirect { .. } => "indexed-indirect",
                Cmd::DrawMeshIndirect { .. } => "mesh-indirect",
                Cmd::Dispatch { .. } => "dispatch",
                Cmd::Barrier => "barrier",
                Cmd::ClampIndirectRun { .. } => "clamp",
                Cmd::UseTextures { .. } => "textures",
                _ => "other",
            })
            .collect()
    }

    #[test]
    fn a_clear_before_the_first_draw_is_the_load_action_and_state_is_set_once() {
        let ops = [
            targets(&[11], Some(12)),
            ListOp::ClearColor { texture: 11, color: [0.25, 0.5, 0.75, 1.0] },
            ListOp::ClearDepth { texture: 12, depth: Some(1.0), stencil: Some(0) },
            draw(1, direct()),
            draw(1, direct()),
            draw(2, direct()),
        ];
        let c = cmds(&records(&ops, &[], env(), locate, title).unwrap());
        assert_eq!(names(&c), ["begin", "state", "draw", "draw", "state", "draw", "end"]);
        let Cmd::BeginPass { colors, depth: Some(d) } = &c[0] else { panic!() };
        let col: Vec<_> = colors.iter().collect();
        assert_eq!((col[0].texture, col[0].load, col[0].store, col[0].clear), (11, 1, 0, [0.25, 0.5, 0.75, 1.0]));
        assert_eq!((d.texture, d.load, d.clear, d.stencil_load), (12, 1, 1.0, 1));
        // Heaps, top-level buffer and the vertex slot's buffer.
        let Cmd::Draw { buffers, .. } = &c[2] else { panic!() };
        let b: Vec<_> = buffers.iter().collect();
        assert_eq!(
            b,
            [
                Binding { buffer: 9, index: HEAP_INDEX, offset: 0 },
                Binding { buffer: 7, index: TOP_LEVEL_INDEX, offset: 64 },
                Binding { buffer: 8, index: VERTEX_BUFFER_INDEX + 1, offset: 0x100 },
            ]
        );
    }

    #[test]
    fn a_pass_without_a_clear_loads_and_a_dispatch_ends_it() {
        let ops = [targets(&[11], None), draw(1, direct()), dispatch(BASE), draw(1, direct())];
        let c = cmds(&records(&ops, &[], env(), locate, title).unwrap());
        assert_eq!(names(&c), ["begin", "state", "draw", "end", "dispatch", "begin", "state", "draw", "end"]);
        for i in [0, 5] {
            let Cmd::BeginPass { colors, depth: None } = &c[i] else { panic!() };
            assert_eq!(colors.iter().next().unwrap().load, 0);
        }
    }

    #[test]
    fn a_clear_of_a_target_after_a_draw_ends_the_pass_and_is_the_next_ones_load_action() {
        let ops = [
            targets(&[11], None),
            draw(1, direct()),
            ListOp::ClearColor { texture: 11, color: [1.0; 4] },
            draw(1, direct()),
        ];
        let c = cmds(&records(&ops, &[], env(), locate, title).unwrap());
        assert_eq!(names(&c), ["begin", "state", "draw", "end", "begin", "state", "draw", "end"]);
        let Cmd::BeginPass { colors, .. } = &c[4] else { panic!() };
        assert_eq!(colors.iter().next().unwrap().load, 1);
    }

    #[test]
    fn a_clear_of_another_texture_is_a_pass_of_its_own_in_order() {
        let ops = [
            targets(&[11], None),
            draw(1, direct()),
            ListOp::ClearColor { texture: 30, color: [0.0; 4] },
            ListOp::ClearDepth { texture: 31, depth: None, stencil: Some(7) },
            draw(1, direct()),
        ];
        let c = cmds(&records(&ops, &[], env(), locate, title).unwrap());
        assert_eq!(
            names(&c),
            ["begin", "state", "draw", "end", "begin", "end", "begin", "end", "begin", "state", "draw", "end"]
        );
        let Cmd::BeginPass { colors, depth: None } = &c[4] else { panic!() };
        assert_eq!(colors.iter().next().unwrap().texture, 30);
        let Cmd::BeginPass { colors, depth: Some(d) } = &c[6] else { panic!() };
        assert!(colors.is_empty());
        assert_eq!((d.texture, d.load, d.stencil_load, d.stencil_clear), (31, 0, 1, 7));
        // The pass after them loads what the first drew.
        let Cmd::BeginPass { colors, .. } = &c[8] else { panic!() };
        assert_eq!(colors.iter().next().unwrap().load, 0);
    }

    #[test]
    fn clears_at_the_close_and_before_a_target_change_are_passes_of_their_own() {
        let ops = [
            targets(&[11], None),
            ListOp::ClearColor { texture: 11, color: [0.5; 4] },
            targets(&[12], None),
            draw(1, direct()),
            targets(&[13], None),
            ListOp::ClearColor { texture: 13, color: [0.1; 4] },
        ];
        let c = cmds(&records(&ops, &[], env(), locate, title).unwrap());
        // 11's clear is flushed when targets move on; 13's at the close.
        assert_eq!(names(&c), ["begin", "end", "begin", "state", "draw", "end", "begin", "end"]);
        let tex = |i: usize| match &c[i] {
            Cmd::BeginPass { colors, .. } => colors.iter().next().unwrap(),
            _ => panic!(),
        };
        assert_eq!((tex(0).texture, tex(0).load), (11, 1));
        assert_eq!((tex(2).texture, tex(2).load), (12, 0));
        assert_eq!((tex(6).texture, tex(6).load), (13, 1));
    }

    #[test]
    fn indexed_and_mesh_draws_and_indirect_ones_clamped_at_the_segments_start() {
        let indexed = Geometry::Indexed { index_type: 1, indices: 0x5200, counts: [3, 1, 2], base_vertex: 1, first_instance: 0 };
        let mesh = Geometry::Mesh { groups: [2, 1, 1], object: [1, 1, 1], mesh: [32, 1, 1] };
        let ops = [
            targets(&[11], None),
            draw(1, indexed),
            draw(1, mesh),
            draw(1, Geometry::DirectIndirect { record: 0x5010 }),
            draw(1, Geometry::IndexedIndirect { index_type: 0, indices: 0x5200, record: 0x5020 }),
            draw(1, Geometry::MeshIndirect { record: 0x5040, object: [1, 1, 1], mesh: [32, 1, 1] }),
        ];
        let mut e = env();
        assert_eq!(scratch_needed(&ops), 16 + 32 + 16);
        e.scratch = Some(Scratch { buffer: 5, offset: 256, len: scratch_needed(&ops) });
        let c = cmds(&records(&ops, &[], e, locate, title).unwrap());
        assert_eq!(
            names(&c),
            ["clamp", "begin", "state", "indexed", "mesh", "draw-indirect", "indexed-indirect", "mesh-indirect", "end"]
        );
        let Cmd::ClampIndirectRun { calls, .. } = &c[0] else { panic!() };
        let k: Vec<_> = calls.iter().map(|c| (c.kind, c.dest.offset)).collect();
        assert_eq!(k, [(0, 256), (1, 272), (3, 304)]);
        let Cmd::DrawIndexed { indices, counts: [3, 1, 2], base_vertex: 1, .. } = &c[3] else { panic!() };
        assert_eq!((indices.buffer, indices.offset), (8, 0x200));
        let Cmd::DrawIndexedIndirect { indirect, indices, .. } = &c[6] else { panic!() };
        assert_eq!((indirect.offset, indices.offset), (272, 0x200));
        let Cmd::DrawMeshIndirect { indirect, .. } = &c[7] else { panic!() };
        assert_eq!(indirect.offset, 304);
        // Too little scratch for the indexed record's 32 bytes.
        e.scratch = Some(Scratch { buffer: 5, offset: 256, len: 16 + 16 + 16 });
        assert_eq!(records(&ops, &[], e, locate, title).err(), Some(Refused::Scratch));
    }

    #[test]
    fn draws_without_targets_or_buffers_are_refused() {
        assert_eq!(records(&[draw(1, direct())], &[], env(), locate, title).err(), Some(Refused::Targets));
        let mut far = draw(1, direct());
        if let ListOp::Draw(d) = &mut far {
            d.vertex = vec![(0, 0x9000)];
        }
        assert_eq!(records(&[targets(&[11], None), far], &[], env(), locate, title).err(), Some(Refused::Buffer));
        let indexed = Geometry::Indexed { index_type: 0, indices: 0x9000, counts: [3, 1, 0], base_vertex: 0, first_instance: 0 };
        assert_eq!(records(&[targets(&[11], None), draw(1, indexed)], &[], env(), locate, title).err(), Some(Refused::Buffer));
        assert_eq!(records(&[targets(&[11], None)], &[], env(), locate, title).err(), Some(Refused::Empty));
    }

    #[test]
    fn a_barrier_between_draws_ends_the_pass() {
        let ops = [targets(&[11], None), draw(1, direct()), ListOp::Barrier, draw(1, direct())];
        let c = cmds(&records(&ops, &[], env(), locate, title).unwrap());
        assert_eq!(names(&c), ["begin", "state", "draw", "end", "barrier", "begin", "state", "draw", "end"]);
    }

    fn read(texture: u32) -> TextureUse {
        TextureUse { texture, write: false }
    }

    fn written(texture: u32) -> TextureUse {
        TextureUse { texture, write: true }
    }

    fn sampling(pipeline: u32, textures: &[TextureUse]) -> ListOp {
        let ListOp::Draw(mut d) = draw(pipeline, direct()) else { unreachable!() };
        d.textures = textures.to_vec();
        ListOp::Draw(d)
    }

    fn declared(c: &Cmd) -> Vec<TextureUse> {
        let Cmd::UseTextures { textures } = c else { panic!("{c:?}") };
        textures.iter().collect()
    }

    #[test]
    fn sampled_textures_are_declared_once_a_pass_before_the_draw_that_reads_them() {
        let ops = [
            targets(&[11], None),
            sampling(1, &[read(40), read(41)]),
            // 40 again: declared already. 42 is new; 41 is read twice.
            sampling(1, &[read(40), read(42), read(41)]),
            sampling(1, &[read(40)]),
            ListOp::Barrier,
            // A pass of its own: its usage starts over.
            sampling(1, &[read(40)]),
        ];
        let c = cmds(&records(&ops, &[], env(), locate, title).unwrap());
        assert_eq!(
            names(&c),
            [
                "begin", "state", "textures", "draw", "textures", "draw", "draw", "end", "barrier", "begin", "state", "textures",
                "draw", "end"
            ]
        );
        assert_eq!(declared(&c[2]), [read(40), read(41)]);
        assert_eq!(declared(&c[4]), [read(42)]);
        assert_eq!(declared(&c[11]), [read(40)]);
    }

    #[test]
    fn a_draw_that_writes_a_texture_read_before_declares_it_again_and_a_read_after_a_write_is_covered() {
        let ops = [
            targets(&[11], None),
            sampling(1, &[read(40)]),
            sampling(1, &[written(40), read(41)]),
            sampling(1, &[read(40)]),
            sampling(1, &[written(40)]),
        ];
        let c = cmds(&records(&ops, &[], env(), locate, title).unwrap());
        assert_eq!(names(&c), ["begin", "state", "textures", "draw", "textures", "draw", "draw", "draw", "end"]);
        assert_eq!(declared(&c[2]), [read(40)]);
        assert_eq!(declared(&c[4]), [written(40), read(41)]);
    }

    #[test]
    fn draws_without_textures_declare_nothing() {
        let ops = [targets(&[11], None), draw(1, direct()), draw(2, direct())];
        let c = cmds(&records(&ops, &[], env(), locate, title).unwrap());
        assert_eq!(names(&c), ["begin", "state", "draw", "state", "draw", "end"]);
    }

    #[test]
    fn dispatches_declare_their_own_textures_right_before_them() {
        let with = |textures: Vec<TextureUse>| ListOp::Dispatch { pipeline: 3, groups: [1, 1, 1], args: BASE, textures };
        let ind = ListOp::DispatchIndirect { pipeline: 4, record: 0x5010, args: BASE, textures: vec![read(7), written(7), read(8)] };
        let ops = [with(vec![read(5), read(5), written(6)]), with(vec![read(5)]), with(Vec::new()), ind];
        let mut e = env();
        e.scratch = Some(Scratch { buffer: 5, offset: 256, len: 16 });
        let c = cmds(&records(&ops, &[], e, locate, title).unwrap());
        assert_eq!(names(&c), ["clamp", "textures", "dispatch", "textures", "dispatch", "dispatch", "textures", "other"]);
        // Named once, written if any use writes; no memory across dispatches
        // (a compute encoder may end between them).
        assert_eq!(declared(&c[1]), [read(5), written(6)]);
        assert_eq!(declared(&c[3]), [read(5)]);
        assert_eq!(declared(&c[6]), [written(7), read(8)]);
    }

    #[test]
    fn heaps_bound_by_the_list_are_bound_by_the_draws_and_dispatches_after_them() {
        let first = Heaps { resources: Some((20, 0x100)), samplers: Some((21, 0)) };
        let second = Heaps { resources: Some((22, 0x40)), samplers: None };
        let ops = [
            ListOp::Heaps(first),
            targets(&[11], None),
            draw(1, direct()),
            ListOp::Heaps(second),
            draw(1, direct()),
            ListOp::Barrier,
            dispatch(BASE),
        ];
        let c = cmds(&records(&ops, &[], env(), locate, title).unwrap());
        assert_eq!(names(&c), ["begin", "state", "draw", "draw", "end", "barrier", "dispatch"]);
        let bound = |c: &Cmd| match c {
            Cmd::Draw { buffers, .. } | Cmd::Dispatch { buffers, .. } => {
                buffers.iter().filter(|b| b.index < SHARED_BIND_POINTS - 1).map(|b| (b.index, b.buffer, b.offset)).collect::<Vec<_>>()
            }
            c => panic!("{c:?}"),
        };
        assert_eq!(bound(&c[2]), [(HEAP_INDEX, 20, 0x100), (SAMPLER_INDEX, 21, 0)]);
        // The second set replaces both (no sampler heap now), across the
        // barrier too.
        assert_eq!(bound(&c[3]), [(HEAP_INDEX, 22, 0x40)]);
        assert_eq!(bound(&c[6]), [(HEAP_INDEX, 22, 0x40)]);
        // Binding heaps is no work: alone it makes no list.
        assert_eq!(records(&[ListOp::Heaps(first)], &[], env(), locate, title).err(), Some(Refused::Empty));
    }
}
