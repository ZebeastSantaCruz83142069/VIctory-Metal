//! Mac (`VICTORY_METAL_MESH_CV`): mesh programs as compute programs plus a
//! vertex program that pulls what they wrote.
//!
//! On an M1-class GPU (Apple 7) every indirect mesh draw costs the driver
//! about 4 us, empty or not (`notes`: tools/meshbench6/7 on the M1 Max), and
//! the title issues thousands a frame with one record each. The same work
//! as an indirect compute dispatch plus an indirect vertex draw costs about
//! 0.3 us. So a mesh program is translated a second way:
//!
//! - as a COMPUTE program ([`translate_cv`]) of the same thread-group size,
//!   whose vertex and primitive outputs and index triples are stores into a
//!   raw buffer (root UAV [`CV_SLOT`]) instead of mesh outputs: group `g`'s
//!   block at `HEADER + g * block_bytes`, vertex `v` of it at
//!   `v * vertex_bytes`, primitive `p`'s three indices at
//!   `index_at + 12 p`, its per-primitive outputs at
//!   `prim_at + p * prim_bytes`, then 16 bytes that lanes past the
//!   program's vertices or primitives store to (never read); an element at
//!   `row * 16 + column * 4` of its vertex or primitive. `g` is the group's id flattened by the dimensions
//!   in the buffer's 16-byte header (`gx gy gz 0`, written by the host
//!   before the dispatch). Every primitive slot is written (the mesh
//!   prologue culls each lane's first, all indices 0), so a slot the program
//!   does not export is a triangle of no area.
//! - and a VERTEX program ([`cv_vertex_shader`]) for non-indexed triangle
//!   lists of `groups * max_primitives * 3` vertices: vertex `i` is corner
//!   `i % 3` of primitive slot `i / 3`; it reads the slot's index and that
//!   vertex's rows (and the primitive's rows, as flat outputs) from root SRV
//!   [`CV_SLOT`] and writes the mesh program's output signature.
//!
//! The pixel program is the mesh pipeline's own: the outputs keep their
//! semantics. Per-primitive outputs follow the vertex rows.

use super::bitcode::{Attr, Bin, Cast, Term, V};
use super::container::SigElement;
use super::shader::Shader;
use super::{HostShader, Options};
use crate::ShaderError;
use std::cell::RefCell;

/// The root parameter index of the compute program's output buffer (a root
/// UAV in `ROOT_CBV_SPACE`) and of the vertex program's input (a root SRV
/// there): no title root signature reaches it.
pub const CV_SLOT: u8 = 0xFE;

/// What a mesh program lowered as compute writes, and how its vertex
/// program reads it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CvShape {
    /// The program's thread-group size (one dimension).
    pub threads: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// Bytes of one vertex's rows and of one primitive's rows (16 a row).
    pub vertex_bytes: u32,
    pub prim_bytes: u32,
    pub(crate) outputs: Vec<SigElement>,
    pub(crate) prims: Vec<SigElement>,
    /// The program draws lines (refused: the vertex program draws triangles).
    pub(crate) lines: bool,
}

impl CvShape {
    /// The buffer's header: the dispatch's group counts (plus, in indexed mode,
    /// the byte offset from the region start to the index array in word 3).
    pub const HEADER: u32 = 16;

    /// In indexed mode (`is_indexed()`), 16 bytes right after the header where
    /// out-of-range lanes (`flat >= max_vertices` or `max_primitives`) store.
    pub const TRASH_OFFSET: u32 = 16;

    /// In indexed mode (`is_indexed()`), where vertex 0 of group 0 starts.
    pub const INDEXED_VERTS_OFFSET: u32 = 32;

    /// Whether this shape has no per-primitive outputs and can draw via
    /// `drawIndexedPrimitives` (1 VS run per unique vertex instead of 3 per
    /// triangle, zero divisions, zero index loads in the vertex shader).
    pub fn is_indexed(&self) -> bool {
        self.prim_bytes == 0
    }

    /// Bytes of one group's vertices (used in indexed mode).
    pub fn vgroup_bytes(&self) -> u32 {
        self.max_vertices * self.vertex_bytes
    }

    /// Bytes of one group's index triples (3 `u32`s per primitive, used in
    /// indexed mode).
    pub fn igroup_bytes(&self) -> u32 {
        12 * self.max_primitives
    }

    /// Where a group's index triples start in its block (non-indexed mode).
    pub fn index_at(&self) -> u32 {
        self.max_vertices * self.vertex_bytes
    }

    /// Where a group's per-primitive rows start in its block (non-indexed mode).
    pub fn prim_at(&self) -> u32 {
        self.index_at() + 12 * self.max_primitives
    }

    /// Where a group's 16 bytes for stores of lanes past the program's
    /// vertices or primitives are (never read, non-indexed mode).
    pub fn trash_at(&self) -> u32 {
        self.prim_at() + self.max_primitives * self.prim_bytes
    }

    /// One group's bytes (non-indexed mode).
    pub fn block_bytes(&self) -> u32 {
        self.trash_at() + 16
    }

    /// Vertices (or indices in indexed mode) a draw of `groups` groups takes.
    pub fn vertices(&self, groups: u32) -> u64 {
        u64::from(groups) * u64::from(self.max_primitives) * 3
    }

    /// Binary encoding of this shape for standalone disk caching (`cv_cache`).
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.threads.to_le_bytes());
        out.extend_from_slice(&self.max_vertices.to_le_bytes());
        out.extend_from_slice(&self.max_primitives.to_le_bytes());
        out.extend_from_slice(&self.vertex_bytes.to_le_bytes());
        out.extend_from_slice(&self.prim_bytes.to_le_bytes());
        out.push(u8::from(self.lines));
        let write_els = |out: &mut Vec<u8>, els: &[SigElement]| {
            out.extend_from_slice(&(els.len() as u32).to_le_bytes());
            for e in els {
                let nb = e.name.as_bytes();
                out.extend_from_slice(&(nb.len() as u32).to_le_bytes());
                out.extend_from_slice(nb);
                out.extend_from_slice(&e.index.to_le_bytes());
                out.push(e.kind);
                out.push(e.comp);
                out.push(e.interp);
                out.extend_from_slice(&e.row.unwrap_or(u32::MAX).to_le_bytes());
                out.push(e.col);
                out.push(e.cols);
                out.push(e.usage);
                out.push(u8::from(e.half));
            }
        };
        write_els(&mut out, &self.outputs);
        write_els(&mut out, &self.prims);
        out
    }

    /// Decodes a shape produced by [`CvShape::encode`].
    pub fn decode(mut bytes: &[u8]) -> Option<CvShape> {
        fn take<'a>(b: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
            if b.len() < n {
                return None;
            }
            let (head, tail) = b.split_at(n);
            *b = tail;
            Some(head)
        }
        let u32_of = |b: &mut &[u8]| -> Option<u32> { Some(u32::from_le_bytes(take(b, 4)?.try_into().ok()?)) };
        let u8_of = |b: &mut &[u8]| -> Option<u8> { Some(take(b, 1)?[0]) };
        let threads = u32_of(&mut bytes)?;
        let max_vertices = u32_of(&mut bytes)?;
        let max_primitives = u32_of(&mut bytes)?;
        let vertex_bytes = u32_of(&mut bytes)?;
        let prim_bytes = u32_of(&mut bytes)?;
        let lines = u8_of(&mut bytes)? != 0;
        let read_els = |b: &mut &[u8]| -> Option<Vec<SigElement>> {
            let n = u32_of(b)? as usize;
            let mut v = Vec::with_capacity(n.min(64));
            for _ in 0..n {
                let nlen = u32_of(b)? as usize;
                let name = String::from_utf8(take(b, nlen)?.to_vec()).ok()?;
                let index = u32_of(b)?;
                let kind = u8_of(b)?;
                let comp = u8_of(b)?;
                let interp = u8_of(b)?;
                let row_raw = u32_of(b)?;
                let row = (row_raw != u32::MAX).then_some(row_raw);
                let col = u8_of(b)?;
                let cols = u8_of(b)?;
                let usage = u8_of(b)?;
                let half = u8_of(b)? != 0;
                v.push(SigElement { name, index, kind, comp, interp, row, col, cols, usage, half });
            }
            Some(v)
        };
        let outputs = read_els(&mut bytes)?;
        let prims = read_els(&mut bytes)?;
        if !bytes.is_empty() {
            return None;
        }
        Some(CvShape { threads, max_vertices, max_primitives, vertex_bytes, prim_bytes, outputs, prims, lines })
    }

    /// The shape of a mesh program with these outputs (distinct rows compacted
    /// into 16-byte slots in the CV buffer while keeping original DXIL row numbers).
    pub(crate) fn of(
        threads: u32,
        max_vertices: u32,
        max_primitives: u32,
        outputs: &[SigElement],
        prims: &[SigElement],
        lines: bool,
    ) -> CvShape {
        let distinct_rows = |els: &[SigElement]| -> u32 {
            let mut rs: Vec<u32> = els.iter().filter_map(|e| e.row).collect();
            rs.sort_unstable();
            rs.dedup();
            rs.len() as u32
        };
        CvShape {
            threads,
            max_vertices,
            max_primitives,
            vertex_bytes: 16 * distinct_rows(outputs),
            prim_bytes: 16 * distinct_rows(prims),
            outputs: outputs.to_vec(),
            prims: prims.to_vec(),
            lines,
        }
    }

    /// Byte of `element`'s column `col` (relative to the element) in a
    /// vertex (or a primitive: `primitive`), if it has a row.
    pub(crate) fn byte(&self, primitive: bool, element: usize, col: u8) -> Option<u32> {
        let els = if primitive { &self.prims } else { &self.outputs };
        let e = els.get(element)?;
        let row = e.row?;
        let mut rs: Vec<u32> = els.iter().filter_map(|o| o.row).collect();
        rs.sort_unstable();
        rs.dedup();
        let slot = rs.iter().position(|&r| r == row)? as u32;
        Some(slot * 16 + u32::from(e.col + col) * 4)
    }
}

thread_local! {
    /// The shape of the last mesh program this thread lowered as compute.
    static LAST: RefCell<Option<CvShape>> = const { RefCell::new(None) };
    /// Whether this thread is translating through [`translate_cv`]. Not an
    /// `Options` field: the ordinary shader cache keys on those. The
    /// mesh-as-compute path stores its translations separately.
    static ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct ActiveTranslation(bool);

impl Drop for ActiveTranslation {
    fn drop(&mut self) {
        ACTIVE.set(self.0);
    }
}

/// Whether the translation running on this thread lowers mesh programs as
/// compute (`lower::Mac::mesh_cv`).
pub(crate) fn active() -> bool {
    ACTIVE.with(|a| a.get())
}

/// Lowering hands over the shape of a mesh program it lowered as compute.
pub(crate) fn stash(shape: CvShape) {
    LAST.with(|l| *l.borrow_mut() = Some(shape));
}

/// The mesh program of `container` as a compute program writing its outputs
/// to memory, and their shape (module notes). Refused where the program
/// draws no triangles or has fewer lanes than primitive slots (slots no lane
/// writes would hold what the buffer held before).
pub fn translate_cv(container: &[u8], options: Options) -> Result<(HostShader, CvShape), ShaderError> {
    translate_cv_inner(container, options, false)
}

/// Depth-only form of [`translate_cv`]: prunes all arbitrary (`kind == 0`)
/// vertex and primitive outputs so only system values (`SV_Position`,
/// clip/cull distances) remain. Cuts CV vertex storage down to 16-32 B/v,
/// makes 100% of depth-only mesh passes indexed, and lets dead-code elimination
/// drop unused attribute/UV/normal work from the compute shader.
pub fn translate_cv_depth_only(container: &[u8], options: Options) -> Result<(HostShader, CvShape), ShaderError> {
    translate_cv_inner(container, options, true)
}

fn translate_cv_inner(container: &[u8], options: Options, depth_only: bool) -> Result<(HostShader, CvShape), ShaderError> {
    LAST.with(|l| l.borrow_mut().take());
    let host = {
        // Pipeline workers catch translator panics and can translate other
        // stages afterward. Restore the thread's normal lowering on exit.
        let _active = ActiveTranslation(ACTIVE.replace(true));
        if depth_only {
            let prep = super::prepare_for(container, options.thread_counts)?;
            super::emit_pruned(
                &super::EmitInput {
                    c: &prep.c,
                    native: &prep.native,
                    p: &prep.p,
                    st: &prep.st,
                    io: &prep.io,
                    res: &prep.res,
                },
                options,
                Some(&super::lower::KeptOutputs::new()),
            )?
        } else {
            super::translate_with(container, options)?
        }
    };
    let shape = LAST
        .with(|l| l.borrow_mut().take())
        .ok_or(ShaderError::Unsupported { offset: 0, what: "a program that is no mesh program (mesh as compute)" })?;
    if shape.lines {
        return Err(ShaderError::Unsupported { offset: 0, what: "a mesh program drawing lines (mesh as compute)" });
    }
    if shape.threads < shape.max_primitives {
        return Err(ShaderError::Unsupported { offset: 0, what: "fewer lanes than primitives (mesh as compute)" });
    }
    // A vertex program may write positions, clip and cull distances and
    // arbitrary values; per-primitive system values (primitive id, layer,
    // viewport, culling) have no vertex-program form here.
    if shape.outputs.iter().any(|e| e.row.is_some() && !matches!(e.kind, 0 | 3 | 6 | 7))
        || shape.prims.iter().any(|e| e.row.is_some() && e.kind != 0)
    {
        return Err(ShaderError::Unsupported { offset: 0, what: "system values a vertex program cannot write (mesh as compute)" });
    }
    if shape.vertex_bytes == 0 {
        return Err(ShaderError::Unsupported { offset: 0, what: "a mesh program without vertex outputs (mesh as compute)" });
    }
    Ok((host, shape))
}

/// The vertex program that draws what the compute program of `shape`
/// wrote (module notes): its output signature is the mesh program's vertex
/// outputs, then its per-primitive outputs in the rows after them. It binds
/// one root SRV, [`CV_SLOT`].
pub fn cv_vertex_shader(shape: &CvShape) -> Result<HostShader, ShaderError> {
    Ok(HostShader {
        stage: crate::native::HwStage::Vs,
        dxil: cv_vertex_program(shape)?.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: vec![CV_SLOT],
        root_uavs: Vec::new(),
        root_srv_bytes: Vec::new(),
        memory: false,
        memory_writes: false,
        view_addresses: false,
        heap: false,
        heap_writes: false,
        view_marks: false,
        host_reads: Default::default(),
    })
}

fn cv_vertex_program(shape: &CvShape) -> Result<Shader, ShaderError> {
    if shape.max_primitives == 0 || shape.max_vertices == 0 {
        return Err(ShaderError::Unsupported { offset: 0, what: "a mesh program of no vertices (mesh as compute)" });
    }
    let mut s = Shader::new(false);
    let b = s.entry;
    let (i32t, void) = (s.t.i32, s.t.void);
    s.inputs = vec![SigElement {
        name: "SV_VertexID".into(),
        index: 0,
        kind: 1,
        comp: 5,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    }];
    let undef = s.m.undef(i32t);
    let args = [s.m.i32(0), s.m.i32(0), s.m.i8(0), undef];
    let vid = s.op(b, "loadInput.i32", Attr::ReadNone, i32t, 4, &args);
    let k = |s: &mut Shader, v: u32| s.m.i32(v);
    let h = s.root_srv_handle(CV_SLOT);
    // Coalesced load of `n` (1..=4) contiguous dwords starting at byte `at`.
    let load_vec = |s: &mut Shader, at: V, n: u8| -> V {
        let undef = s.m.undef(i32t);
        let mask = (1u8 << n) - 1;
        let args = [h, at, undef, s.m.i8(mask), s.m.i32(4)];
        s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &args)
    };
    let (vbase, pbase) = if shape.is_indexed() {
        // Indexed draw (`drawIndexedPrimitives`): `vid` is `g * max_vertices + v`
        // directly; no divisions, no index loads, and post-transform vertex cache
        // reuses every transformed vertex across shared triangles.
        let vstride = k(&mut s, shape.vertex_bytes);
        let off = s.m.bin(b, Bin::Mul, vid, vstride);
        let start = k(&mut s, CvShape::INDEXED_VERTS_OFFSET);
        let vbase = s.m.bin(b, Bin::Add, off, start);
        (vbase, vbase)
    } else {
        let three = k(&mut s, 3);
        let slot = s.m.bin(b, Bin::UDiv, vid, three);
        let corner = s.m.bin(b, Bin::URem, vid, three);
        let maxp = k(&mut s, shape.max_primitives);
        let group = s.m.bin(b, Bin::UDiv, slot, maxp);
        let prim = s.m.bin(b, Bin::URem, slot, maxp);
        let block = k(&mut s, shape.block_bytes());
        let header = k(&mut s, CvShape::HEADER);
        let gbase = s.m.bin(b, Bin::Mul, group, block);
        let gbase = s.m.bin(b, Bin::Add, gbase, header);
        // Load the primitive's 3 indices in one 12-byte load and pick the corner.
        let index_at = k(&mut s, shape.index_at());
        let twelve = k(&mut s, 12);
        let at = s.m.bin(b, Bin::Mul, prim, twelve);
        let at = s.m.bin(b, Bin::Add, at, index_at);
        let at = s.m.bin(b, Bin::Add, at, gbase);
        let tri = load_vec(&mut s, at, 3);
        let f0 = s.m.extract(b, tri, 0);
        let f1 = s.m.extract(b, tri, 1);
        let f2 = s.m.extract(b, tri, 2);
        let i0 = s.m.cast(b, Cast::Bitcast, f0, i32t);
        let i1 = s.m.cast(b, Cast::Bitcast, f1, i32t);
        let i2 = s.m.cast(b, Cast::Bitcast, f2, i32t);
        let one = k(&mut s, 1);
        let two = k(&mut s, 2);
        let is1 = s.m.cmp(b, super::bitcode::pred::EQ, corner, one);
        let is2 = s.m.cmp(b, super::bitcode::pred::EQ, corner, two);
        let idx = s.m.select(b, is1, i1, i0);
        let idx = s.m.select(b, is2, i2, idx);
        let last = k(&mut s, shape.max_vertices - 1);
        let over = s.m.cmp(b, super::bitcode::pred::IUGT, idx, last);
        let index = s.m.select(b, over, last, idx);
        let vstride = k(&mut s, shape.vertex_bytes);
        let vbase = s.m.bin(b, Bin::Mul, index, vstride);
        let vbase = s.m.bin(b, Bin::Add, vbase, gbase);
        let pstride = k(&mut s, shape.prim_bytes);
        let prim_at = k(&mut s, shape.prim_at());
        let pbase = s.m.bin(b, Bin::Mul, prim, pstride);
        let pbase = s.m.bin(b, Bin::Add, pbase, prim_at);
        let pbase = s.m.bin(b, Bin::Add, pbase, gbase);
        (vbase, pbase)
    };
    // The output signature: the vertex rows, then the primitives' after them.
    // Use the highest declared vertex row + 1 so primitive output rows never
    // collide with vertex output rows even when vertex rows are sparse.
    let vrows = shape.outputs.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
    let mut outputs: Vec<SigElement> = shape.outputs.iter().filter(|e| e.row.is_some()).cloned().collect();
    let prim_elements: Vec<SigElement> = shape
        .prims
        .iter()
        .filter(|e| e.row.is_some())
        .map(|e| SigElement { row: e.row.map(|r| r + vrows), interp: 1, ..e.clone() })
        .collect();
    let from: Vec<(bool, usize)> = shape
        .outputs
        .iter()
        .enumerate()
        .filter(|(_, e)| e.row.is_some())
        .map(|(i, _)| (false, i))
        .chain(shape.prims.iter().enumerate().filter(|(_, e)| e.row.is_some()).map(|(i, _)| (true, i)))
        .collect();
    outputs.extend(prim_elements);
    for e in &mut outputs {
        e.usage = (1 << e.cols) - 1;
        e.half = false;
    }
    for (id, (&(primitive, src), e)) in from.iter().zip(&outputs).enumerate() {
        let base = if primitive { pbase } else { vbase };
        let byte0 = shape.byte(primitive, src, 0).expect("a row");
        let off = k(&mut s, byte0);
        let at = s.m.bin(b, Bin::Add, base, off);
        let r = load_vec(&mut s, at, e.cols);
        // Metal's converter merges an element's stores at its first channel.
        // All channels must be available there, as in Lower::export.
        let store = if e.comp == 9 { "storeOutput.f32" } else { "storeOutput.i32" };
        let mut channels = [undef; 4];
        let channels = &mut channels[..usize::from(e.cols)];
        for (col, channel) in channels.iter_mut().enumerate() {
            let f = s.m.extract(b, r, col as u32);
            *channel = if e.comp == 9 { f } else { s.m.cast(b, Cast::Bitcast, f, i32t) };
        }
        for (col, &channel) in channels.iter().enumerate() {
            let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col as u8), channel];
            s.op(b, store, Attr::NoUnwind, void, 5, &args);
        }
    }
    s.outputs = outputs;
    s.m.terminate(b, Term::Ret);
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_compute_mode_is_restored_after_a_translation_panics() {
        assert!(!active());
        let result = std::panic::catch_unwind(|| {
            let _active = ActiveTranslation(ACTIVE.replace(true));
            assert!(active());
            panic!("simulated translator failure");
        });
        assert!(result.is_err());
        assert!(!active());
    }

    fn sig(name: &str, kind: u8, comp: u8, row: u32, col: u8, cols: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: if kind == 3 { 0 } else { 2 },
            row: Some(row),
            col,
            cols,
            usage: (1 << cols) - 1,
            half: false,
        }
    }

    #[test]
    fn cv_shape_roundtrip_and_vertex_shaders() {
        let indexed = CvShape::of(
            128,
            64,
            126,
            &[sig("SV_Position", 3, 9, 0, 0, 4), sig("TEXCOORD", 0, 9, 1, 0, 2)],
            &[],
            false,
        );
        assert!(indexed.is_indexed());
        assert_eq!(CvShape::decode(&indexed.encode()), Some(indexed.clone()));
        let vs_idx = cv_vertex_shader(&indexed).expect("indexed cv vs");
        assert_eq!(vs_idx.root_srvs, vec![CV_SLOT]);
        assert!(!vs_idx.dxil.is_empty());

        let non_idx = CvShape::of(
            128,
            64,
            126,
            &[sig("SV_Position", 3, 9, 0, 0, 4)],
            &[sig("PRIM_DATA", 0, 5, 0, 0, 1)],
            false,
        );
        assert!(!non_idx.is_indexed());
        assert_eq!(CvShape::decode(&non_idx.encode()), Some(non_idx.clone()));
        let vs_non = cv_vertex_shader(&non_idx).expect("non-indexed cv vs");
        assert_eq!(vs_non.root_srvs, vec![CV_SLOT]);
        assert!(!vs_non.dxil.is_empty());
    }

    #[test]
    fn cv_vertex_channels_are_stored_together_and_primitive_values_are_flat() {
        let shape = CvShape::of(
            32, 3, 1,
            &[sig("SV_Position", 3, 9, 0, 0, 4)],
            &[sig("PRIM_DATA", 0, 5, 0, 0, 3)],
            false,
        );
        let vs = cv_vertex_program(&shape).unwrap();
        assert_eq!((vs.outputs[1].row, vs.outputs[1].interp), (Some(1), 1));
        for (name, cols) in [("dx.op.storeOutput.f32", 4), ("dx.op.storeOutput.i32", 3)] {
            let stores = vs.m.written_call_positions(name);
            assert_eq!(stores.len(), cols);
            assert!(stores.windows(2).all(|p| p[1] == p[0] + 1), "{name}: {stores:?}");
        }
    }

    #[test]
    fn sparse_depth_only_cv_shape_compacts_rows_and_stays_indexed() {
        let shape = CvShape::of(
            128,
            64,
            126,
            &[sig("SV_Position", 3, 9, 0, 0, 4), sig("SV_ClipDistance", 6, 9, 7, 0, 2)],
            &[],
            false,
        );
        assert!(shape.is_indexed());
        assert_eq!(shape.vertex_bytes, 32, "rows 0 and 7 compact to 2 x 16 bytes");
        assert_eq!(shape.byte(false, 0, 0), Some(0));
        assert_eq!(shape.byte(false, 1, 0), Some(16));
        assert_eq!(shape.byte(false, 1, 1), Some(20));
        assert_eq!(CvShape::decode(&shape.encode()), Some(shape.clone()));
        let vs = cv_vertex_program(&shape).unwrap();
        assert_eq!(vs.outputs[0].row, Some(0));
        assert_eq!(vs.outputs[1].row, Some(7));
    }
}
