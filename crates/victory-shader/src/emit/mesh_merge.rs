//! Mac (`VICTORY_METAL_MESH_MERGE=1`): mesh programs that one draw runs for
//! several of the title's one-record mesh `ExecuteIndirect`s.
//!
//! On an M1-class GPU (Apple 7) every mesh draw costs the command processor
//! about 4 us (indirect) or 3.8 us (direct, non-empty), empty or not, while
//! the same groups in one draw cost about 0.2 us a record (harness
//! agents/claude/tools/meshbench4). The title issues ~3,900 one-record mesh
//! `ExecuteIndirect`s a frame outdoors at 1280x720, and most neighbours in a
//! pass differ only in their user data (harness `VICTORY_METAL_MESH_MERGE=
//! report`). So a mesh program is translated a second way ([`translate_merged`]):
//! its user data and its group id come from a table, root SRV [`MERGE_SLOT`],
//! that the host fills for a run of records:
//!
//! - bytes 0..16: `n` (records, at most [`MAX_RECORDS`]), `row_bytes`,
//!   `rows_at`, `pixel_at` (where in a row the pixel program's user data
//!   starts);
//! - from byte 16: `n` words, record `r`'s first group in the merged draw
//!   (exclusive prefix sums of the records' group counts; the host's GPU
//!   pass writes them after clamping the records);
//! - from `rows_at`: record `r`'s user data, `row_bytes` a record: the bytes
//!   the mesh program's user-data constants would hold for that record's
//!   draw, then from `pixel_at` the pixel program's.
//!
//! The pixel program of the pair is translated the same way
//! ([`translate_merged_pair`]): where it reads user data, it reads its
//! record's row, the record coming from the mesh program as a flat `uint`
//! vertex output, semantic [`RECORD_NAME`] (every vertex of a group belongs
//! to the group's record). Its user-data constants stay declared in both
//! programs' root signatures, unread, so that a twin's root arguments are the
//! original's with the table's address put in where [`MERGE_SLOT`] falls.
//!
//! The merged draw launches the sum of the records' groups (one dimension:
//! the host clamps mesh dispatches to one). A group finds its record by a
//! binary search of the first-group words, and its own group id is its id
//! minus its record's first group. Everything else (root views, the page
//! table, samplers) is the pipeline's own and must be the same for every
//! record of a run: the host ends a run where they change.

use std::cell::Cell;

use super::bitcode::{Attr, Bin, Cast, V, pred};
use super::shader::Shader;
use super::{HostShader, Options};
use crate::ShaderError;

/// The root parameter index of the merge table (a root SRV in
/// `ROOT_CBV_SPACE`); no title root signature reaches it.
pub const MERGE_SLOT: u8 = 0xFD;
/// Records one merged draw may hold: the binary search takes log2 of it steps.
pub const MAX_RECORDS: u32 = 256;
/// Bytes before the first-group words.
pub const HEADER: u32 = 16;

/// Bumped with every change to how twins are translated: the host's disk
/// cache of twins keys on it (the translator's own source hash is pinned in
/// some builds).
pub const MERGE_VERSION: u32 = 2;

/// The semantic of the record a merged mesh twin passes its pixel twin.
pub const RECORD_NAME: &str = "VMREC";

thread_local! {
    /// Whether this thread is translating through [`translate_merged`]. Not an
    /// `Options` field: the ordinary shader cache keys on those; merged twins
    /// are cached apart.
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    /// The pair's pixel twin reads its record (it reads user data); then the
    /// mesh twin exports it. Set by the pixel translation, which runs first.
    static PIXEL_RECORD: Cell<bool> = const { Cell::new(false) };
    /// The mesh twin stored its record with a vertex position.
    static MESH_RECORD: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn pixel_record() -> bool {
    PIXEL_RECORD.with(|a| a.get())
}

pub(crate) fn note_pixel_record() {
    PIXEL_RECORD.set(true);
}

pub(crate) fn note_mesh_record() {
    MESH_RECORD.set(true);
}

struct Active(bool);

impl Drop for Active {
    fn drop(&mut self) {
        ACTIVE.set(self.0);
    }
}

/// Whether the translation running on this thread reads user data and the
/// group id through the merge table.
pub(crate) fn active() -> bool {
    ACTIVE.with(|a| a.get())
}

/// The mesh program in `container` as a merged-draw twin (module notes), for
/// a pipeline without a pixel program. Its root SRVs include [`MERGE_SLOT`].
pub fn translate_merged(container: &[u8], options: Options) -> Result<HostShader, ShaderError> {
    translate_merged_pair(container, None, options, None).map(|(m, _)| m)
}

/// A mesh program and its pixel program as merged-draw twins (module notes):
/// translated apart, or together as `emit::translate_linked` does with
/// `link` (its `merge` level) when the pipeline's own pair was linked. The
/// pixel twin is the pixel program itself where it reads no user data.
pub fn translate_merged_pair(
    mesh: &[u8],
    pixel: Option<&[u8]>,
    options: Options,
    link: Option<u8>,
) -> Result<(HostShader, Option<HostShader>), ShaderError> {
    let _active = Active(ACTIVE.replace(true));
    PIXEL_RECORD.set(false);
    MESH_RECORD.set(false);
    let (ms, ps) = match link {
        // The pixel program is translated first there too.
        Some(level) => super::translate_linked(mesh, pixel, options, level)?,
        None => {
            let ps = pixel.map(|p| super::translate_with(p, options)).transpose()?;
            (super::translate_with(mesh, options)?, ps)
        }
    };
    if !ms.root_srvs.contains(&MERGE_SLOT) {
        // A program that reads neither user data nor its group id has no
        // twin: the host draws its records one by one.
        return Err(ShaderError::Unsupported { offset: 0, what: "a mesh program that reads no user data or group id (merge)" });
    }
    if PIXEL_RECORD.with(|a| a.get()) && !MESH_RECORD.with(|a| a.get()) {
        return Err(ShaderError::Unsupported { offset: 0, what: "a merged mesh twin that exports no record for its pixel twin" });
    }
    Ok((ms, ps))
}

/// The merge state of one program, made in the entry block on first use:
/// the table's handle, the byte offset of this group's record row, and the
/// group id within its record.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Merge {
    pub handle: V,
    pub row: V,
    pub local: V,
    /// The record (mesh: found by the search; pixel: the mesh's output).
    pub record: V,
}

fn load_u32(s: &mut Shader, h: V, at: V) -> V {
    let b = s.entry;
    let i32t = s.t.i32;
    let undef = s.m.undef(i32t);
    let args = [h, at, undef, s.m.i8(1), s.m.i32(4)];
    let r = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &args);
    let f = s.m.extract(b, r, 0);
    s.m.cast(b, Cast::Bitcast, f, i32t)
}

/// Emits the record search (module notes) in the entry block.
pub(crate) fn begin(s: &mut Shader) -> Merge {
    let b = s.entry;
    let i32t = s.t.i32;
    let h = s.root_srv_handle(MERGE_SLOT);
    let undef = s.m.undef(i32t);
    let args = [h, s.m.i32(0), undef, s.m.i8(7), s.m.i32(4)];
    let hdr = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &args);
    let word = |s: &mut Shader, k: u32| {
        let f = s.m.extract(b, hdr, k);
        s.m.cast(b, Cast::Bitcast, f, i32t)
    };
    let n = word(s, 0);
    let row_bytes = word(s, 1);
    let rows_at = word(s, 2);
    let zero = s.m.i32(0);
    let g = s.op(b, "groupId.i32", Attr::ReadNone, i32t, 94, &[zero]);
    let four = s.m.i32(4);
    let header = s.m.i32(HEADER);
    let first_at = |s: &mut Shader, r: V| {
        let o = s.m.bin(b, Bin::Mul, r, four);
        s.m.bin(b, Bin::Add, o, header)
    };
    let mut lo = s.m.i32(0);
    let mut step = MAX_RECORDS / 2;
    while step > 0 {
        let k = s.m.i32(step);
        let cand = s.m.bin(b, Bin::Add, lo, k);
        let inside = s.m.cmp(b, pred::IULT, cand, n);
        let safe = s.m.select(b, inside, cand, zero);
        let at = first_at(s, safe);
        let first = load_u32(s, h, at);
        let below = s.m.cmp(b, pred::IULE, first, g);
        let take = s.m.bin(b, Bin::And, inside, below);
        lo = s.m.select(b, take, cand, lo);
        step /= 2;
    }
    let at = first_at(s, lo);
    let first = load_u32(s, h, at);
    let local = s.m.bin(b, Bin::Sub, g, first);
    let row = s.m.bin(b, Bin::Mul, lo, row_bytes);
    let row = s.m.bin(b, Bin::Add, row, rows_at);
    Merge { handle: h, row, local, record: lo }
}

/// A pixel twin's merge state, in the entry block, for `record` (its input).
pub(crate) fn begin_pixel(s: &mut Shader, record: V) -> Merge {
    let b = s.entry;
    let i32t = s.t.i32;
    let h = s.root_srv_handle(MERGE_SLOT);
    let undef = s.m.undef(i32t);
    let args = [h, s.m.i32(0), undef, s.m.i8(15), s.m.i32(4)];
    let hdr = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &args);
    let word = |s: &mut Shader, k: u32| {
        let f = s.m.extract(b, hdr, k);
        s.m.cast(b, Cast::Bitcast, f, i32t)
    };
    let row_bytes = word(s, 1);
    let rows_at = word(s, 2);
    let pixel_at = word(s, 3);
    // A record past the table (it cannot be: the mesh twin found it there)
    // reads the first row rather than past the table.
    let n = word(s, 0);
    let inside = s.m.cmp(b, pred::IULT, record, n);
    let zero = s.m.i32(0);
    let record = s.m.select(b, inside, record, zero);
    let row = s.m.bin(b, Bin::Mul, record, row_bytes);
    let row = s.m.bin(b, Bin::Add, row, rows_at);
    let row = s.m.bin(b, Bin::Add, row, pixel_at);
    Merge { handle: h, row, local: zero, record }
}

/// User-data dword `index` of this group's record.
pub(crate) fn user_dword(s: &mut Shader, m: Merge, index: u32) -> V {
    let b = s.entry;
    let off = s.m.i32(index * 4);
    let at = s.m.bin(b, Bin::Add, m.row, off);
    load_u32(s, m.handle, at)
}

#[cfg(test)]
mod tests {
    #[test]
    fn max_records_is_a_power_of_two() {
        assert!(super::MAX_RECORDS.is_power_of_two());
    }
}
