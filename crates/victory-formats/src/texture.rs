//! Texture layouts of the console GPU (RDNA2, GFX10.3): a texture's size and
//! alignment, where each mip and array slice starts, the address of each
//! element, and copies between tiled memory and linear rows.
//!
//! Units: an element is a texel, or a 4x4 block of a block-compressed
//! format. Mips of one array slice (or one depth slab of a thick 3D texture)
//! are stored together, smallest first: the mip tail (the small mips sharing
//! one block) at offset 0, mip 0 last.
//!
//! The algorithm follows AMD's address library (addrlib), as shipped in Mesa
//! under `src/amd/addrlib`: block dimensions, mip placement and mip tails
//! from `gfx10addrlib.cpp` and `addrlib2.cpp`
//! (`ComputeSurfaceInfoMacroTiled`, `ComputeThinBlockDimension`,
//! `GetMipTailDim`, `GetMaxNumMipsInTail`, `HwlComputeSurfaceInfoLinear`,
//! `ComputeSurfaceAddrFromCoordMacroTiled`), and the 256-byte micro tile
//! patterns in `MICRO` from `gfx10SwizzlePattern.h` (the RB+ tables, as on
//! RDNA2). addrlib carries this notice:
//!
//! Copyright (C) 2007-2026 Advanced Micro Devices, Inc. All rights reserved.
//! SPDX-License-Identifier: MIT
//!
//! Permission is hereby granted, free of charge, to any person obtaining a
//! copy of this software and associated documentation files (the
//! "Software"), to deal in the Software without restriction, including
//! without limitation the rights to use, copy, modify, merge, publish,
//! distribute, sublicense, and/or sell copies of the Software, and to permit
//! persons to whom the Software is furnished to do so, subject to the
//! following conditions: the above copyright notice and this permission
//! notice shall be included in all copies or substantial portions of the
//! Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
//! EXPRESS OR IMPLIED.

use std::sync::{LazyLock, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// mac (the GPU layer's
/// `VICTORY_NMT_TEX=micro`): whole 256-byte micro tiles of a subresource
/// are detiled one at a time ([`Layout::detile_microtiles`]). Off unless
/// turned on.
static MICROTILES: AtomicBool = AtomicBool::new(false);
/// Subresources detiled that way since [`take_microtile_count`] last asked.
static MICROTILE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Detile whole micro tiles where a subresource is made of them (`on`), or
/// walk rows as before.
pub fn set_microtiles(on: bool) {
    MICROTILES.store(on, Relaxed);
}

/// Subresources detiled by whole micro tiles since the last call.
pub fn take_microtile_count() -> u64 {
    MICROTILE_COUNT.swap(0, Relaxed)
}

#[cfg(test)]
thread_local! {
    /// Tests: this thread's copies by the row walk alone, as before the
    /// macro-tile copies.
    static TEST_OLD_WALK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Tests: this thread's detiles with whole micro tiles or without.
    static TEST_MICROTILES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn microtiles() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_MICROTILES.get() {
        return on;
    }
    MICROTILES.load(Relaxed)
}

/// A swizzle mode, by its hardware number (addrlib's `ADDR_SW_*` order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Swizzle(pub u32);

impl Swizzle {
    pub const LINEAR: Swizzle = Swizzle(0);
    pub const SW_256B_S: Swizzle = Swizzle(1);
    pub const SW_256B_D: Swizzle = Swizzle(2);
    pub const SW_4KB_S: Swizzle = Swizzle(5);
    pub const SW_4KB_D: Swizzle = Swizzle(6);
    pub const SW_64KB_S: Swizzle = Swizzle(9);
    pub const SW_64KB_D: Swizzle = Swizzle(10);
    pub const SW_64KB_S_T: Swizzle = Swizzle(17);
    pub const SW_64KB_Z_X: Swizzle = Swizzle(24);
    pub const SW_64KB_S_X: Swizzle = Swizzle(25);
    pub const SW_64KB_D_X: Swizzle = Swizzle(26);
    pub const SW_64KB_R_X: Swizzle = Swizzle(27);

    /// log2 of the block size in bytes (0 for linear); `None` for modes
    /// GFX10 does not have.
    pub fn block_log2(self) -> Option<u32> {
        Some(match self.0 {
            0 => 0,
            1 | 2 => 8,
            5 | 6 | 21..=23 => 12,
            9 | 10 | 17 | 18 | 24..=27 => 16,
            _ => return None,
        })
    }

    fn standard(self) -> bool {
        matches!(self.0, 1 | 5 | 9 | 17 | 21 | 25)
    }

    fn display(self) -> bool {
        matches!(self.0, 2 | 6 | 10 | 18 | 22 | 26)
    }

    fn z_order(self) -> bool {
        self.0 == 24
    }

    /// Pipe and bank XOR modes (`_T`, `_X`): their addresses depend on the
    /// GPU's pipe configuration.
    pub fn xor(self) -> bool {
        self.0 >= 16
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimension {
    Tex1d,
    Tex2d,
    Tex3d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The description makes no texture (zero size, bad element size, a
    /// mode this dimension cannot use, too many mips).
    Invalid,
    /// A valid layout whose addressing is not implemented here.
    Unsupported,
    /// A buffer is smaller than the layout or the rows need.
    TooSmall,
}

/// One plane of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Desc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth: u32,
    pub mips: u32,
    /// 1, 2, 4, 8 or 16.
    pub element_bytes: u32,
    /// Texels per element side: 1, or 4 for block compression.
    pub block: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

/// Elements along one side of mip `mip`, as data and copies see it: texels
/// halve rounding down (to at least 1), then round up to whole elements.
fn dim(texels: u32, mip: u32, block: u32) -> u32 {
    (texels >> mip).max(1).div_ceil(block)
}

/// Elements along one side of mip `mip` for placement (padding, tail,
/// offsets): addrlib halves mip 0's elements rounding up, which can be one
/// more than [`dim`] for odd sizes.
fn padded_dim(texels: u32, mip: u32, block: u32) -> u32 {
    texels.max(1).div_ceil(block).div_ceil(1 << mip)
}

/// Where one mip lives inside a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mip {
    /// Size in elements (depth 1 unless the texture is 3D).
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Padded size in elements: whole blocks, or the tail's share of one.
    pub pitch: u32,
    pub rows: u32,
    pub depth_pitch: u32,
    /// Byte offset of its first block in the slice (0 in the tail).
    pub offset: u64,
    /// In the mip tail: byte offset inside the tail block and the element
    /// position the mip starts at.
    pub tail: Option<Tail>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tail {
    pub offset: u32,
    pub x: u32,
    pub y: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub desc: Desc,
    /// Block dimensions in elements (linear: the pitch alignment, 1, 1).
    pub block: [u32; 3],
    /// 3D blocks span `block[2]` depth slices (GFX10 3D `S` and `D` modes).
    pub thick: bool,
    /// Array slices, depth slabs of `block[2]` slices (thick), or depth
    /// slices (thin and linear 3D).
    pub slices: u32,
    /// Bytes of one slice: its whole mip chain.
    pub slice_size: u64,
    pub size: u64,
    pub alignment: u64,
    /// The first mip in the tail; `mips.len()` without one.
    pub first_tail_mip: u32,
    pub mips: Vec<Mip>,
    /// Precomputed block-local byte offsets and strip
    /// plan; `None` for linear and unsupported modes.
    table: Option<TableRef>,
}

/// Coalesced multi-row strip geometry inside a macro-tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StripKind {
    /// 4 consecutive rows × 16 bytes form one contiguous 64-byte cache line
    /// (all 5 thin Standard `_S` element sizes, plus 2B and 4B Display `_D`).
    Rows4x16,
    /// 2 consecutive rows × 32 bytes form one contiguous 64-byte cache line
    /// (16B Display `_D`).
    Rows2x32,
    /// 2 consecutive rows × 16 bytes form one contiguous 32-byte chunk
    /// (8B Display `_D`).
    Rows2x16,
    /// One row at a time in `run_bytes` chunks.
    SingleRow,
}

/// Precomputed per-axis byte offsets and macro-tile copy plan for one
/// `(kind, element_log2, block_log2)` combination.
struct SwizzleTable {
    /// Byte offsets inside a block for coordinates along X, Y, and Z.
    axes: [Box<[u32]>; 3],
    /// Contiguous X run length in bytes (`4`, `8`, `16`, or `32`).
    run_bytes: usize,
    /// Elements per contiguous X run.
    run_elems: usize,
    /// Aligned X run byte offsets inside a macro-tile divided by `run_bytes`.
    col_runs: Box<[u16]>,
    /// Aligned X run byte offsets inside a macro-tile divided by 64 (`Rows4x16`,
    /// `Rows2x32`) or 32 (`Rows2x16`); empty for `SingleRow`.
    col_strips: Box<[u16]>,
    strip: StripKind,
    /// Whether the x offsets rise with x (`VICTORY_METAL_ROW_BOUNDS`).
    ordered_columns: bool,
}

#[derive(Clone, Copy)]
struct TableRef(&'static SwizzleTable);

impl PartialEq for TableRef {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for TableRef {}

impl std::fmt::Debug for TableRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwizzleTable")
            .field("run_bytes", &self.0.run_bytes)
            .field("strip", &self.0.strip)
            .finish()
    }
}

impl SwizzleTable {
    fn build(kind: usize, element_log2: u32, block_log2: u32) -> Self {
        let axes =
            pattern(kind, element_log2, block_log2).map(|bits| spread(&bits).into_boxed_slice());
        let elem_bytes = 1usize << element_log2;
        let bw = axes[0].len();
        let bh = axes[1].len();
        let mut run_elems = 1usize;
        while run_elems * 2 <= bw && axes[0][run_elems] as usize == run_elems * elem_bytes {
            run_elems *= 2;
        }
        let mut run_bytes = run_elems * elem_bytes;
        let runs_valid = run_bytes.is_power_of_two()
            && matches!(run_bytes, 4 | 8 | 16 | 32)
            && bw.is_multiple_of(run_elems)
            && (0..bw / run_elems).all(|c| {
                let base = axes[0][c * run_elems];
                (base as usize).is_multiple_of(run_bytes)
                    && (0..run_elems)
                        .all(|k| axes[0][c * run_elems + k] == base + (k * elem_bytes) as u32)
            })
            && axes[1]
                .iter()
                .all(|&o| (o as usize).is_multiple_of(run_bytes))
            && axes[2]
                .iter()
                .all(|&o| (o as usize).is_multiple_of(run_bytes));
        if !runs_valid {
            run_elems = 1;
            run_bytes = elem_bytes;
        }
        let col_runs: Box<[u16]> = (0..bw / run_elems)
            .map(|c| (axes[0][c * run_elems] as usize / run_bytes) as u16)
            .collect();

        let matches_strip = |rows: usize, strip_bytes: usize| {
            runs_valid
                && run_bytes * rows == strip_bytes
                && bh >= rows
                && bh.is_multiple_of(rows)
                && axes[0]
                    .iter()
                    .step_by(run_elems)
                    .all(|&o| (o as usize).is_multiple_of(strip_bytes))
                && (0..bh).step_by(rows).all(|y| {
                    let base = axes[1][y];
                    (base as usize).is_multiple_of(strip_bytes)
                        && (1..rows).all(|k| axes[1][y + k] == base + (k * run_bytes) as u32)
                })
        };
        let (strip, strip_div) = if run_bytes == 16 && matches_strip(4, 64) {
            (StripKind::Rows4x16, 64)
        } else if run_bytes == 32 && matches_strip(2, 64) {
            (StripKind::Rows2x32, 64)
        } else if run_bytes == 16 && matches_strip(2, 32) {
            (StripKind::Rows2x16, 32)
        } else {
            (StripKind::SingleRow, 0)
        };
        let col_strips: Box<[u16]> = if strip_div != 0 {
            (0..bw / run_elems)
                .map(|c| (axes[0][c * run_elems] as usize / strip_div) as u16)
                .collect()
        } else {
            Box::from([])
        };
        let ordered_columns = axes[0].windows(2).all(|pair| pair[0] <= pair[1]);
        Self {
            axes,
            ordered_columns,
            run_bytes,
            run_elems,
            col_runs,
            col_strips,
            strip,
        }
    }
}

/// All 3 kinds × 5 element sizes × 3 block sizes (256 B, 4 KiB, 64 KiB).
static SWIZZLE_TABLES: LazyLock<[[[SwizzleTable; 3]; 5]; 3]> = LazyLock::new(|| {
    std::array::from_fn(|kind| {
        std::array::from_fn(|elem_log2| {
            std::array::from_fn(|block_idx| {
                SwizzleTable::build(kind, elem_log2 as u32, 8 + 4 * block_idx as u32)
            })
        })
    })
});

fn swizzle_table(kind: usize, element_log2: u32, block_log2: u32) -> TableRef {
    let block_idx = ((block_log2 - 8) / 4) as usize;
    TableRef(&SWIZZLE_TABLES[kind][element_log2 as usize][block_idx])
}


/// Micro tile (256 bytes) patterns by log2 of the element size: for each
/// address bit, the element coordinate bit it takes (`x0`, `y1`, `z0`...),
/// `--` for the bits inside an element. Thin `S`, thin `D`, thick `S`
/// (also the `D` 3D modes). From addrlib's `GFX10_SW_256_S_RBPLUS`,
/// `GFX10_SW_256_D_RBPLUS` and `GFX10_SW_4K_S3_RBPLUS` patterns; the larger
/// blocks add bits Y, X (thin) or Y, X, Z (thick) in turn.
const MICRO: [[&[u8; 16]; 5]; 3] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
    [
        b"x0x1z0y0z1y1x2z2",
        b"--x0z0y0z1y1x1z2",
        b"----x0y0z0y1x1z1",
        b"------x0z0y0x1z1",
        b"--------z0y0x0z1",
    ],
];

/// For each axis, the address bit each coordinate bit lands on.
fn pattern(kind: usize, element_log2: u32, block_log2: u32) -> [Vec<u32>; 3] {
    let mut axes: [Vec<u32>; 3] = Default::default();
    let micro = MICRO[kind][element_log2 as usize];
    for bit in 0..8u32 {
        let (axis, index) = (micro[2 * bit as usize], micro[2 * bit as usize + 1]);
        let axis = match axis {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => continue,
        };
        let index = usize::from(index - b'0');
        let to = &mut axes[axis];
        if to.len() <= index {
            to.resize(index + 1, 0);
        }
        to[index] = bit;
    }
    let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (bit, axis) in (8..block_log2).zip(order.iter().cycle()) {
        axes[*axis].push(bit);
    }
    axes
}

/// Byte offsets inside a block for coordinates 0..2^bits of one axis.
fn spread(bits: &[u32]) -> Vec<u32> {
    (0..1u32 << bits.len())
        .map(|c| {
            bits.iter()
                .enumerate()
                .map(|(i, &to)| ((c >> i) & 1) << to)
                .sum()
        })
        .collect()
}

fn row_bounds_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("VICTORY_METAL_ROW_BOUNDS").as_deref() == Some(std::ffi::OsStr::new("1")))
}

const MAX_MIPS: u32 = 16;

/// The largest width, height and depth (or array size) accepted, in texels.
/// GFX10's image descriptors hold at most 16384 texels per side, so no
/// texture the GPU can use is refused. The bound also keeps every size
/// computed below within `u64` (and its `u32` steps), which unchecked
/// values from a title would otherwise overflow.
const MAX_EXTENT: u32 = 1 << 14;

/// 256-byte micro tile dimensions by log2 element size, 2D and 3D.
const BLOCK_256_2D: [[u32; 2]; 5] = [[16, 16], [16, 8], [8, 8], [8, 4], [4, 4]];
const BLOCK_256_3D: [[u32; 3]; 5] = [[8, 4, 8], [4, 4, 8], [4, 4, 4], [4, 2, 4], [2, 2, 4]];
const BLOCK_1K_3D: [[u32; 3]; 5] = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]];

impl Layout {
    pub fn new(desc: &Desc) -> Result<Layout, Error> {
        let d = *desc;
        let block_log2 = d.swizzle.block_log2().ok_or(Error::Invalid)?;
        let valid = (1..=MAX_EXTENT).contains(&d.width)
            && (1..=MAX_EXTENT).contains(&d.height)
            && (1..=MAX_EXTENT).contains(&d.depth)
            && (1..=MAX_MIPS).contains(&d.mips)
            && d.element_bytes.is_power_of_two()
            && d.element_bytes <= 16
            && matches!(d.block, 1 | 4)
            && d.samples.is_power_of_two()
            && d.samples <= 8
            && (d.samples == 1
                || (d.dimension == Dimension::Tex2d && d.mips == 1 && d.swizzle != Swizzle::LINEAR))
            && (d.dimension != Dimension::Tex1d || d.height == 1)
            && (d.dimension != Dimension::Tex3d
                || matches!(d.swizzle.0, 0 | 5 | 9 | 17 | 21 | 24..=27));
        if !valid {
            return Err(Error::Invalid);
        }
        if block_log2 == 0 {
            Ok(Layout::linear(d))
        } else {
            Ok(Layout::tiled(d, block_log2))
        }
    }

    /// `HwlComputeSurfaceInfoLinear`: rows aligned to 256 bytes, mips packed
    /// smallest first, a 3D texture's depth slices each hold the chain.
    fn linear(d: Desc) -> Layout {
        let bpe = u64::from(d.element_bytes);
        let align = 256 / d.element_bytes;
        let three_d = d.dimension == Dimension::Tex3d;
        let mut mips = vec![];
        let mut offset = 0;
        for i in (0..d.mips).rev() {
            let h = padded_dim(d.height, i, d.block);
            let pitch = padded_dim(d.width, i, d.block).next_multiple_of(align);
            mips.push(Mip {
                width: dim(d.width, i, d.block),
                height: dim(d.height, i, d.block),
                depth: if three_d { dim(d.depth, i, 1) } else { 1 },
                pitch,
                rows: h,
                depth_pitch: if three_d { d.depth } else { 1 },
                offset,
                tail: None,
            });
            offset += u64::from(pitch) * u64::from(h) * bpe;
        }
        mips.reverse();
        Layout {
            desc: d,
            block: [align, 1, 1],
            thick: false,
            slices: d.depth,
            slice_size: offset,
            size: offset * u64::from(d.depth),
            alignment: 256,
            first_tail_mip: d.mips,
            mips,
            table: None,
        }
    }

    fn tiled(d: Desc, block_log2: u32) -> Layout {
        let element_log2 = d.element_bytes.trailing_zeros();
        let bpe = u64::from(d.element_bytes);
        let block_bytes = 1u64 << block_log2;
        let thick =
            d.dimension == Dimension::Tex3d && (d.swizzle.standard() || d.swizzle.display());
        let block = if thick {
            // ComputeThickBlockDimension
            let amp = (block_log2 - 10) / 3;
            let rest = (block_log2 - 10) % 3;
            let b = BLOCK_1K_3D[element_log2 as usize];
            [
                b[0] << amp,
                b[1] << (amp + rest / 2),
                b[2] << (amp + u32::from(rest != 0)),
            ]
        } else {
            // ComputeThinBlockDimension
            let samples_log2 = d.samples.trailing_zeros();
            let elements_log2 = block_log2 - element_log2 - samples_log2;
            let wide = samples_log2 & 1 == 0 || block_log2 & 1 != 0;
            let w = (elements_log2 + u32::from(wide)) / 2;
            [1 << w, 1 << (elements_log2 - w), 1]
        };
        let slices = d.depth.next_multiple_of(block[2]);
        let three_d = d.dimension == Dimension::Tex3d;
        // Mip depths placed by a thick layout (thin ones store depth as
        // slices).
        let mip_depth = |i: u32| if thick { padded_dim(d.depth, i, 1) } else { 1 };
        let depth_of = |i: u32| if three_d { dim(d.depth, i, 1) } else { 1 };
        let (width, height) = (|i| dim(d.width, i, d.block), |i| dim(d.height, i, d.block));
        let padded = |i| {
            (
                padded_dim(d.width, i, d.block),
                padded_dim(d.height, i, d.block),
            )
        };
        let mut mips = Vec::with_capacity(d.mips as usize);
        let mut first_tail_mip = d.mips;
        let mut slice_size = 0u64;
        if d.mips == 1 {
            mips.push(Mip {
                width: width(0),
                height: height(0),
                depth: depth_of(0),
                pitch: width(0).next_multiple_of(block[0]),
                rows: height(0).next_multiple_of(block[1]),
                depth_pitch: if three_d { slices } else { 1 },
                offset: 0,
                tail: None,
            });
            slice_size =
                u64::from(mips[0].pitch) * u64::from(mips[0].rows) * bpe * u64::from(d.samples);
        } else {
            // GetMipTailDim: the largest mip the tail takes.
            let mut tail_max = block;
            if thick {
                match block_log2 % 3 {
                    0 => tail_max[1] >>= 1,
                    1 => tail_max[0] >>= 1,
                    _ => tail_max[2] >>= 1,
                }
            } else {
                tail_max[0] >>= 1;
            }
            // GetMaxNumMipsInTail; 256-byte blocks have no tail
            // (`ComputeSurfaceInfoMicroTiled`).
            let effective = if thick {
                block_log2 - (block_log2 - 8) / 3
            } else {
                block_log2
            };
            let max_in_tail = match effective {
                8 => 0,
                9..=11 => 1 + (1 << (effective - 9)),
                _ => effective - 4,
            };
            // dsMipmapHtileFix: 8- and 16-bit depth enter the tail as 32-bit.
            let mut fixed = tail_max;
            if d.swizzle.z_order() && element_log2 <= 1 {
                let b = BLOCK_256_2D[element_log2 as usize];
                fixed[0] /= b[0] / BLOCK_256_2D[2][0];
                fixed[1] /= b[1] / BLOCK_256_2D[2][1];
            }
            let mut sizes = vec![];
            for i in 0..d.mips {
                let (w, h) = padded(i);
                if w <= fixed[0] && h <= fixed[1] && d.mips - i <= max_in_tail {
                    first_tail_mip = i;
                    slice_size += block_bytes / u64::from(block[2]);
                    break;
                }
                let pitch = w.next_multiple_of(block[0]);
                let rows = h.next_multiple_of(block[1]);
                let depth = mip_depth(i).next_multiple_of(block[2]);
                let one = u64::from(pitch) * u64::from(rows) * bpe;
                slice_size += one;
                sizes.push(one * u64::from(block[2]));
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if three_d { depth } else { 1 },
                    offset: 0,
                    tail: None,
                });
            }
            // Standard mips from the smallest up, after the tail block.
            let mut offset = if first_tail_mip < d.mips {
                block_bytes
            } else {
                0
            };
            for i in (0..first_tail_mip as usize).rev() {
                mips[i].offset = offset;
                offset += sizes[i];
            }
            let micro = if thick {
                let b = BLOCK_256_3D[element_log2 as usize];
                [b[0], b[1]]
            } else {
                BLOCK_256_2D[element_log2 as usize]
            };
            let (mut pitch, mut rows) = (tail_max[0], tail_max[1]);
            for i in first_tail_mip..d.mips {
                let m = max_in_tail - 1 - (i - first_tail_mip);
                let offset = if m > 6 { 16 << m } else { m << 8 };
                // Address bits 8.. of the offset, odd ones x, even ones y.
                let bits = |from: u32| (0..6).map(|b| ((offset >> (from + 2 * b)) & 1) << b).sum();
                let (mut x, mut y): (u32, u32) = (bits(9), bits(8));
                if block_log2 & 1 != 0 {
                    std::mem::swap(&mut x, &mut y);
                    if element_log2 & 1 != 0 {
                        y = (y << 1) | (x & 1);
                        x >>= 1;
                    }
                }
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if thick {
                        mip_depth(i).next_multiple_of(BLOCK_256_3D[element_log2 as usize][2])
                    } else {
                        1
                    },
                    offset: 0,
                    tail: Some(Tail {
                        offset,
                        x: x * micro[0],
                        y: y * micro[1],
                    }),
                });
                pitch = (pitch >> 1).max(micro[0]);
                rows = (rows >> 1).max(micro[1]);
            }
        }
        // Thick layouts store each depth slab's chain together.
        let slab = if thick { u64::from(block[2]) } else { 1 };
        let slice_size = slice_size * slab;
        let slices = slices / block[2];
        let addressable = !d.swizzle.xor() && d.samples == 1;
        let table = addressable.then(|| {
            let kind = if thick {
                2
            } else {
                usize::from(d.swizzle.display())
            };
            swizzle_table(kind, element_log2, block_log2)
        });
        Layout {
            desc: d,
            block,
            thick,
            slices,
            slice_size,
            size: slice_size * u64::from(slices),
            alignment: block_bytes,
            first_tail_mip,
            mips,
            table,
        }
    }

    /// Whether [`Layout::offset`] and the copies work for this layout:
    /// linear and the modes without pipe or bank XOR, single-sampled.
    ///
    /// shortcut: no addressing for the XOR modes (`_X`, `_T`) and MSAA;
    /// they need the GPU's pipe and bank configuration (Series X and S
    /// differ). Titles use them for render targets and depth, which the
    /// host renders; add them when a title copies into or out of one.
    pub fn addressable(&self) -> bool {
        self.desc.swizzle == Swizzle::LINEAR || self.table.is_some()
    }

    /// The slice and the depth inside it for `z` (an array slice or a 3D
    /// depth slice).
    fn split(&self, z: u32) -> (u32, u32) {
        if self.thick {
            (z / self.block[2], z % self.block[2])
        } else {
            (z, 0)
        }
    }

    /// Byte offset of element (`x`, `y`) of mip `mip` in array slice or
    /// depth slice `z`. Coordinates must lie inside the mip.
    pub fn offset(&self, mip: u32, x: u32, y: u32, z: u32) -> Result<u64, Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = if self.desc.dimension == Dimension::Tex3d {
            m.depth
        } else {
            self.slices
        };
        let inside = x < m.width && y < m.height && z < depth;
        if !inside || !self.addressable() {
            return Err(if inside {
                Error::Unsupported
            } else {
                Error::Invalid
            });
        }
        let (slice, z) = self.split(z);
        let base = u64::from(slice) * self.slice_size + m.offset;
        if self.desc.swizzle == Swizzle::LINEAR {
            let row = u64::from(y) * u64::from(m.pitch) + u64::from(x);
            return Ok(base + row * u64::from(self.desc.element_bytes));
        }
        Ok(base + self.row(m, y, z) + self.column(m, x))
    }

    /// The part of an address that depends on the row (and depth in a
    /// thick block).
    fn row(&self, m: &Mip, y: u32, z: u32) -> u64 {
        let axes = self.axes();
        let [bw, bh, _] = self.block;
        let log2 = self.alignment.trailing_zeros();
        // In the tail the pattern of the shifted position gives the mip's
        // offset inside the tail block.
        let y = y + m.tail.map_or(0, |t| t.y);
        let blocks = u64::from(y / bh) * u64::from(m.pitch / bw);
        (blocks << log2)
            + u64::from(axes[1][(y % bh) as usize] | axes[2][z as usize])
    }

    /// The part of an address that depends on the column.
    fn column(&self, m: &Mip, x: u32) -> u64 {
        let bw = self.block[0];
        let x = x + m.tail.map_or(0, |t| t.x);
        (u64::from(x / bw) << self.alignment.trailing_zeros())
            + u64::from(self.axes()[0][(x % bw) as usize])
    }

    /// The byte offsets inside a block of each coordinate, per axis, of an
    /// addressable tiled layout.
    fn axes(&self) -> &'static [Box<[u32]>; 3] {
        &self.table.expect("addressable tiled layout").0.axes
    }

    fn tiled_row_bounds(&self, mip: &Mip, n: usize, fast: bool) -> Option<(usize, usize)> {
        // The shared table certifies order within a block. Its last offset
        // must also precede the next block. Tail mips use a shifted interval.
        if fast && mip.width != 0
            && let Some(TableRef(table)) = self.table
            && table.ordered_columns
            && self.block[0] as usize == table.axes[0].len()
            && table.axes[0].last().is_some_and(|&last| u64::from(last) < (1u64 << self.alignment.trailing_zeros()))
            && let Ok(last) = usize::try_from(self.column(mip, mip.width - 1))
            && let Some(end) = last.checked_add(n)
        {
            return Some((self.column(mip, 0) as usize, end));
        }
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for x in 0..mip.width {
            let c = self.column(mip, x) as usize;
            lo = lo.min(c);
            hi = hi.max(c + n);
        }
        (lo < hi).then_some((lo, hi))
    }

    /// Depth slices a subresource of mip `mip` covers: the mip's depth for
    /// 3D textures, else 1 (one array slice).
    pub fn subresource_depth(&self, mip: u32) -> u32 {
        self.mips.get(mip as usize).map_or(0, |m| m.depth)
    }

    /// The bytes from the texture's start that mip `first` and the smaller
    /// ones take: the smaller a mip, the nearer the start it lies, so a
    /// title that streams textures has memory for the smaller mips only and
    /// another texture right behind them. All of the layout where slices
    /// follow each other (each holds its whole chain).
    pub fn bytes_from(&self, first: u32) -> u64 {
        let whole = first == 0
            || self.slices != 1
            || self.thick
            || self.desc.dimension == Dimension::Tex3d
            || self.desc.samples != 1
            || first >= self.desc.mips;
        if whole {
            return self.size;
        }
        self.mips[first as usize..]
            .iter()
            .map(|m| match m.tail {
                Some(_) => self.alignment,
                None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(self.desc.element_bytes),
            })
            .max()
            .unwrap_or(self.size)
            .min(self.size)
    }

    /// Copies one subresource out of tiled memory (the whole texture,
    /// [`Layout::size`] bytes, or the [`Layout::bytes_from`] of the mip)
    /// into linear rows: mip `mip` of array slice
    /// `slice` (3D: every depth slice of the mip, `slice` 0). Rows are
    /// `row_pitch` bytes apart, depth slices `depth_pitch`.
    pub fn detile(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk(
            Buffers::Detile { tiled, linear },
            mip,
            slice,
            row_pitch,
            depth_pitch,
            None,
            false,
        )
    }

    /// As [`Layout::detile`], but only rows `rows` (in elements, of every
    /// depth slice) are written; the other rows of `linear` keep what they
    /// held. The tiled bytes read lie in the span [`Layout::touched_rows`]
    /// gives for those rows.
    #[allow(clippy::too_many_arguments)]
    pub fn detile_rows(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
        rows: std::ops::Range<u32>,
    ) -> Result<(), Error> {
        self.walk(
            Buffers::Detile { tiled, linear },
            mip,
            slice,
            row_pitch,
            depth_pitch,
            Some(rows),
            false,
        )
    }

    /// Detiles `rows` of a single-depth 2D/array subresource into `linear`
    /// starting at offset 0 (`rows.len() * row_pitch` bytes) for zero-copy
    /// partial uploads and parallel band detiling.
    pub fn detile_rows_band(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        rows: std::ops::Range<u32>,
    ) -> Result<(), Error> {
        self.walk(
            Buffers::Detile { tiled, linear },
            mip,
            slice,
            row_pitch,
            0,
            Some(rows),
            true,
        )
    }

    /// The rows (in elements, the same for every depth slice) of mip `mip`
    /// of array slice `slice` (3D: 0) whose tiled bytes overlap `ranges`
    /// (byte offsets into the texture's memory, sorted and disjoint), and
    /// the bytes of the memory those rows read. An empty row range if none
    /// do; `None` if the layout cannot say.
    pub fn touched_rows(
        &self,
        mip: u32,
        slice: u32,
        ranges: &[(usize, usize)],
    ) -> Option<(std::ops::Range<u32>, std::ops::Range<usize>)> {
        let m = self.mips.get(mip as usize)?;
        let first = if self.desc.dimension == Dimension::Tex3d {
            (slice == 0).then_some(0)?
        } else {
            slice
        };
        if first >= self.slices || !self.addressable() {
            return None;
        }
        let n = self.desc.element_bytes as usize;
        let linear = self.desc.swizzle == Swizzle::LINEAR;
        // A row's bytes lie in [row start + lo, row start + hi).
        let (lo, hi) = if linear {
            (0, m.width as usize * n)
        } else {
            self.tiled_row_bounds(m, n, row_bounds_enabled())?
        };
        let start = |z: u32, y: u32| {
            let (s, inner) = self.split(first + z);
            let base = u64::from(s) * self.slice_size + m.offset;
            (if linear {
                base + u64::from(y) * u64::from(m.pitch) * n as u64
            } else {
                base + self.row(m, y, inner)
            }) as usize
        };
        let hit = |a: usize, b: usize| {
            ranges
                .get(ranges.partition_point(|r| r.1 <= a))
                .is_some_and(|r| r.0 < b)
        };
        let (mut y0, mut y1) = (u32::MAX, 0);
        for z in 0..m.depth {
            for y in 0..m.height {
                let at = start(z, y);
                if hit(at + lo, at + hi) {
                    (y0, y1) = (y0.min(y), y1.max(y + 1));
                }
            }
        }
        if y0 >= y1 {
            return Some((0..0, 0..0));
        }
        let (mut a, mut b) = (usize::MAX, 0);
        for z in 0..m.depth {
            for y in y0..y1 {
                let at = start(z, y);
                (a, b) = (a.min(at + lo), b.max(at + hi));
            }
        }
        Some((y0..y1, a..b))
    }

    /// Disjoint row bands `(rows, tiled_range)` of `mip`/`slice` whose tiled
    /// bytes overlap `ranges` (sorted disjoint byte offsets), coalescing gaps
    /// of at most `merge_gap` rows.
    pub fn touched_row_bands(
        &self,
        mip: u32,
        slice: u32,
        ranges: &[(usize, usize)],
        merge_gap: u32,
    ) -> Option<Vec<(std::ops::Range<u32>, std::ops::Range<usize>)>> {
        let m = self.mips.get(mip as usize)?;
        if m.depth != 1 {
            let (rows, tr) = self.touched_rows(mip, slice, ranges)?;
            return Some(if rows.is_empty() { Vec::new() } else { vec![(rows, tr)] });
        }
        if slice >= self.slices || !self.addressable() {
            return None;
        }
        let n = self.desc.element_bytes as usize;
        let linear = self.desc.swizzle == Swizzle::LINEAR;
        let (lo, hi) = if linear {
            (0, m.width as usize * n)
        } else {
            self.tiled_row_bounds(m, n, row_bounds_enabled())?
        };
        let (s, inner) = self.split(slice);
        let base = u64::from(s) * self.slice_size + m.offset;
        let row_start = |y: u32| -> usize {
            (if linear {
                base + u64::from(y) * u64::from(m.pitch) * n as u64
            } else {
                base + self.row(m, y, inner)
            }) as usize
        };
        let hit = |a: usize, b: usize| {
            ranges
                .get(ranges.partition_point(|r| r.1 <= a))
                .is_some_and(|r| r.0 < b)
        };
        // The rows of a non-tail tiled mip are stored in contiguous rows of
        // macro tiles. Reject a whole tile row before inspecting its individual
        // swizzled rows. Tails can start inside a tile, so use the row walk there.
        let tile_rows = !linear && m.tail.is_none();
        let rows_per_group = if tile_rows { self.block[1] } else { m.height.max(1) };
        let group_bytes = (m.pitch / self.block[0]) as usize * self.alignment as usize;
        let mut bands: Vec<std::ops::Range<u32>> = Vec::new();
        for y0 in (0..m.height).step_by(rows_per_group as usize) {
            if tile_rows {
                let group_start = base as usize + (y0 / rows_per_group) as usize * group_bytes;
                if !hit(group_start, group_start + group_bytes) {
                    continue;
                }
            }
            for y in y0..y0.saturating_add(rows_per_group).min(m.height) {
                let at = row_start(y);
                if hit(at + lo, at + hi) {
                    match bands.last_mut() {
                        Some(prev) if y <= prev.end.saturating_add(merge_gap) => prev.end = y + 1,
                        _ => bands.push(y..y + 1),
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(bands.len());
        for rows in bands {
            let (mut a, mut b) = (usize::MAX, 0);
            for y in rows.clone() {
                let at = row_start(y);
                (a, b) = (a.min(at + lo), b.max(at + hi));
            }
            out.push((rows, a..b));
        }
        Some(out)
    }

    /// The reverse of [`Layout::detile`]: linear rows into tiled memory.
    pub fn tile(
        &self,
        tiled: &mut [u8],
        mip: u32,
        slice: u32,
        linear: &[u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk(
            Buffers::Tile { tiled, linear },
            mip,
            slice,
            row_pitch,
            depth_pitch,
            None,
            false,
        )
    }

    /// Validates the full subresource before writing any bytes.
    #[allow(clippy::too_many_arguments)]
    fn walk(
        &self,
        mut copy: Buffers<'_>,
        mip: u32,
        slice: u32,
        row_pitch: usize,
        depth_pitch: usize,
        rows: Option<std::ops::Range<u32>>,
        band_relative: bool,
    ) -> Result<(), Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = m.depth;
        if band_relative && depth != 1 {
            return Err(Error::Invalid);
        }
        let first = if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return Err(Error::Invalid);
            }
            0
        } else {
            slice
        };
        if first >= self.slices {
            return Err(Error::Invalid);
        }
        if !self.addressable() {
            return Err(Error::Unsupported);
        }
        let n = self.desc.element_bytes as usize;
        let bytes = m.width as usize * n;
        let row_range = match rows {
            Some(r) => r.start.min(m.height)..r.end.min(m.height),
            None => 0..m.height,
        };
        let (tiled_len, linear_len) = match &copy {
            Buffers::Tile { tiled, linear } => (tiled.len(), linear.len()),
            Buffers::Detile { tiled, linear } => (tiled.len(), linear.len()),
        };
        let tiled_need = if matches!(copy, Buffers::Detile { .. }) { self.bytes_from(mip) } else { self.size };
        if row_range.is_empty() {
            if tiled_len < tiled_need as usize || row_pitch < bytes {
                return Err(Error::TooSmall);
            }
            return Ok(());
        }
        let y_base = if band_relative { row_range.start } else { 0 };
        let need = if band_relative {
            let count = (row_range.end - row_range.start) as usize;
            (count - 1)
                .checked_mul(row_pitch)
                .and_then(|offset| offset.checked_add(bytes))
                .ok_or(Error::TooSmall)?
        } else {
            let slice_bytes = (m.height as usize - 1)
                .checked_mul(row_pitch)
                .and_then(|offset| offset.checked_add(bytes))
                .ok_or(Error::TooSmall)?;
            // Multiple depth slices must not overwrite each other.
            if depth > 1 && depth_pitch < slice_bytes {
                return Err(Error::TooSmall);
            }
            (depth as usize - 1)
                .checked_mul(depth_pitch)
                .and_then(|offset| offset.checked_add(slice_bytes))
                .ok_or(Error::TooSmall)?
        };
        if tiled_len < tiled_need as usize || linear_len < need || row_pitch < bytes {
            return Err(Error::TooSmall);
        }
        if self.desc.swizzle == Swizzle::LINEAR {
            for z in 0..depth {
                let base = (u64::from(first + z) * self.slice_size + m.offset) as usize;
                for y in row_range.start as usize..row_range.end as usize {
                    copy.span(
                        base + y * m.pitch as usize * n,
                        z as usize * depth_pitch + (y - y_base as usize) * row_pitch,
                        bytes,
                    );
                }
            }
            return Ok(());
        }
        // mac (`set_microtiles`): a whole subresource of whole micro tiles.
        if microtiles()
            && row_range == (0..m.height)
            && let Buffers::Detile { tiled, linear } = &mut copy
            && self.detile_microtiles(tiled, linear, m, first, row_pitch)
        {
            MICROTILE_COUNT.fetch_add(1, Relaxed);
            return Ok(());
        }

        // mac: a mip in the tail keeps the row walk (`walk_runs`): measured
        // on this Mac it is 1.2 to 1.5 times as fast there as the column
        // runs. In tests the row walk also copies whole mips, as the oracle.
        #[cfg(test)]
        let rows_walk = m.tail.is_some() || TEST_OLD_WALK.get();
        #[cfg(not(test))]
        let rows_walk = m.tail.is_some();
        if rows_walk {
            self.walk_rows(m, first, row_pitch, depth_pitch, row_range, y_base, &mut copy);
            return Ok(());
        }
        match copy {
            Buffers::Detile { tiled, linear } => {
                self.walk_blocks::<true>(tiled, linear, m, first, row_pitch, depth_pitch, row_range, y_base)
            }
            Buffers::Tile { tiled, linear } => {
                self.walk_blocks::<false>(linear, tiled, m, first, row_pitch, depth_pitch, row_range, y_base)
            }
        }
        Ok(())
    }

    /// Rows `row_range` of mip `m` (not in
    /// the tail), one macro tile at a time, `src` to `dst` (tiled to linear
    /// with `DETILE`, else linear to tiled). Bounds are the caller's
    /// ([`Layout::walk`]'s checks). mac: not only whole subresources but
    /// also a row range (linear row `y_base` at offset 0), and the addresses
    /// are this layout's (a slab's chain at `slice_size` steps).
    #[allow(clippy::too_many_arguments)]
    fn walk_blocks<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        first: u32,
        row_pitch: usize,
        depth_pitch: usize,
        row_range: std::ops::Range<u32>,
        y_base: u32,
    ) {
        let table = self.table.expect("addressable tiled layout").0;
        let n = self.desc.element_bytes as usize;
        let block_log2 = self.alignment.trailing_zeros();
        let block_bytes = self.alignment as usize;
        let bw = self.block[0] as usize;
        let bh = self.block[1] as usize;
        let bh_l2 = bh.trailing_zeros();
        let blocks_per_row = m.pitch as usize >> bw.trailing_zeros();
        let (r0, r1, y_base) = (row_range.start as usize, row_range.end as usize, y_base as usize);
        let depth = m.depth;

        debug_assert!(m.tail.is_none());

        // Process one macro-tile at a time so each block stays hot in L1/L2
        // cache, bounds are checked once per block, and adjacent rows sharing
        // a 64-byte cache line are copied together in a single pass.
        let tile_cols = (m.width as usize).div_ceil(bw);
        for z in 0..depth {
            let (s, inner) = self.split(first + z);
            let base = (u64::from(s) * self.slice_size + m.offset) as usize;
            let z_off = table.axes[2][inner as usize] as usize;
            let linear_z = z as usize * depth_pitch;

            for by in (r0 >> bh_l2)..r1.div_ceil(bh) {
                let y0 = by * bh;
                // mac: the rows of this block inside the range.
                let rows = r0.max(y0) - y0..r1.min(y0 + bh) - y0;
                let tile_row_base = base + ((by * blocks_per_row) << block_log2);
                let lin_row = linear_z + (y0 + rows.start - y_base) * row_pitch;

                for bx in 0..tile_cols {
                    let x0 = bx * bw;
                    let tile_w = (m.width as usize - x0).min(bw);
                    let block = BlockCopy {
                        block_start: tile_row_base + (bx << block_log2),
                        block_bytes,
                        lin_base: lin_row + x0 * n,
                        row_pitch,
                        elem_bytes: n,
                        z_off,
                        table,
                    };
                    copy_block::<DETILE>(src, dst, &block, tile_w, rows.clone(), block_log2);
                }
            }
        }
    }

    /// The walk before the macro-tile copies, a row (or two) at a time: for the mips
    /// in the tail, and for the tests, which pin the macro-tile copies to
    /// it byte for byte.
    #[allow(clippy::too_many_arguments)]
    fn walk_rows(
        &self,
        m: &Mip,
        first: u32,
        row_pitch: usize,
        depth_pitch: usize,
        row_range: std::ops::Range<u32>,
        y_base: u32,
        copy: &mut Buffers<'_>,
    ) {
        let n = self.desc.element_bytes as usize;
        // The low contiguous x bits repeat in every block. Tail origins are
        // micro-tile aligned, so only the last run of a row can be short.
        let xs = &self.axes()[0];
        let run = xs
            .iter()
            .enumerate()
            .take_while(|&(x, &offset)| offset as usize == x * n)
            .count();
        match run * n {
            4 => self.walk_runs::<4>(m, first, row_pitch, depth_pitch, row_range, y_base, copy),
            8 => self.walk_runs::<8>(m, first, row_pitch, depth_pitch, row_range, y_base, copy),
            16 => self.walk_runs::<16>(m, first, row_pitch, depth_pitch, row_range, y_base, copy),
            32 => self.walk_runs::<32>(m, first, row_pitch, depth_pitch, row_range, y_base, copy),
            _ => unreachable!("GFX10 contiguous run width"),
        }
    }

    /// Copies each
    /// complete 256-byte micro tile of mip `m` of array slice `slice` from
    /// `src` (tiled) into `dst` (rows `pitch` bytes apart) while its cache
    /// lines are hot. False, nothing written, for what is not whole micro
    /// tiles: thick or deep layouts, mips in the tail, mips whose size is not
    /// a multiple of the micro tile's. Bounds are the caller's
    /// ([`Layout::walk`]'s checks).
    fn detile_microtiles(&self, src: &[u8], dst: &mut [u8], m: &Mip, slice: u32, pitch: usize) -> bool {
        if self.thick || m.depth != 1 || m.tail.is_some() {
            return false;
        }
        match (self.desc.swizzle.display(), self.desc.element_bytes) {
            (false, 1) => self.micro_rows::<0, 0, 16, 16>(src, dst, m, slice, pitch),
            (true, 1) => self.micro_rows::<1, 0, 16, 8>(src, dst, m, slice, pitch),
            (false, 2) => self.micro_rows::<0, 1, 8, 16>(src, dst, m, slice, pitch),
            (true, 2) => self.micro_rows::<1, 1, 8, 16>(src, dst, m, slice, pitch),
            (false, 4) => self.micro_rows::<0, 2, 8, 16>(src, dst, m, slice, pitch),
            (true, 4) => self.micro_rows::<1, 2, 8, 16>(src, dst, m, slice, pitch),
            (false, 8) => self.micro_rows::<0, 3, 4, 16>(src, dst, m, slice, pitch),
            (true, 8) => self.micro_rows::<1, 3, 4, 16>(src, dst, m, slice, pitch),
            (false, 16) => self.micro_rows::<0, 4, 4, 16>(src, dst, m, slice, pitch),
            (true, 16) => self.micro_rows::<1, 4, 4, 32>(src, dst, m, slice, pitch),
            _ => false,
        }
    }

    /// [`Layout::detile_microtiles`] for micro tiles of `ROWS` rows whose
    /// rows are made of `CHUNK`-byte runs (`KIND` and `ELEMENT_LOG2` as in
    /// [`MICRO`]).
    fn micro_rows<const KIND: usize, const ELEMENT_LOG2: usize, const ROWS: usize, const CHUNK: usize>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        slice: u32,
        pitch: usize,
    ) -> bool {
        let row_bytes = 256 / ROWS;
        let width = row_bytes >> ELEMENT_LOG2;
        if !(m.width as usize).is_multiple_of(width) || !(m.height as usize).is_multiple_of(ROWS) {
            return false;
        }
        let order = const { micro_order(KIND, ELEMENT_LOG2, ROWS, CHUNK) };
        // Ours: the slice through `split`, as the row walk takes it (thin:
        // the slice itself).
        let base = (u64::from(self.split(slice).0) * self.slice_size + m.offset) as usize;
        let block_width = self.block[0] as usize;
        let shift = self.alignment.trailing_zeros();
        for y in (0..m.height as usize).step_by(ROWS) {
            let row = base + self.row(m, y as u32, 0) as usize;
            for x in (0..m.width as usize).step_by(width) {
                let at = row + ((x >> block_width.trailing_zeros()) << shift) + self.axes()[0][x & (block_width - 1)] as usize;
                let tile = src[at..at + 256].as_chunks::<CHUNK>().0;
                let left = (x << ELEMENT_LOG2) + y * pitch;
                for dy in 0..ROWS {
                    let first = left + dy * pitch;
                    let dst_chunks = dst[first..first + row_bytes].as_chunks_mut::<CHUNK>().0;
                    for (dx, chunk) in dst_chunks.iter_mut().enumerate() {
                        *chunk = tile[order[dy * (row_bytes / CHUNK) + dx] as usize];
                    }
                }
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_runs<const N: usize>(
        &self,
        m: &Mip,
        first: u32,
        row_pitch: usize,
        depth_pitch: usize,
        row_range: std::ops::Range<u32>,
        y_base: u32,
        copy: &mut Buffers<'_>,
    ) {
        let n = self.desc.element_bytes as usize;
        let run = N / n;
        let bytes = m.width as usize * n;
        // Column indices are in N-byte units, shared by all rows and slices.
        let columns: Vec<_> = (0..bytes / N)
            .map(|i| self.column(m, (i * run) as u32) as usize / N)
            .collect();
        let end = columns.len() * N;
        let last = (end < bytes).then(|| self.column(m, (end / n) as u32) as usize);
        // Pair short runs to keep writes to nearby tiled addresses together.
        // Wide runs already transfer 32 bytes per visit.
        let rows = if N < 32 { 2 } else { 1 };
        let bd = self.block[2];
        for slab in (0..m.depth).step_by(bd as usize) {
            let (slice, _) = self.split(first + slab);
            let base = u64::from(slice) * self.slice_size + m.offset;
            let mut y = row_range.start;
            while y < row_range.end {
                // Tail origins and row pairs both start on even y. The low y
                // bit gives the distance to the second row in this block.
                let pair = rows == 2 && (y & 1) == 0 && y + 1 < row_range.end;
                let second = pair.then(|| self.axes()[1][1] as usize);
                let row = base + self.row(m, y, 0);
                // Depth slices in this slab share the same physical blocks.
                for inner in 0..bd.min(m.depth - slab) {
                    let t = row as usize + self.axes()[2][inner as usize] as usize;
                    let l = (slab + inner) as usize * depth_pitch + (y - y_base) as usize * row_pitch;
                    copy.runs::<N>(&columns, t, l, row_pitch, second);
                    if let Some(col) = last {
                        copy.span(t + col, l + end, bytes - end);
                        if let Some(dy) = second {
                            copy.span(t + dy + col, l + row_pitch + end, bytes - end);
                        }
                    }
                }
                y += if pair { 2 } else { 1 };
            }
        }
    }
}

/// For each `chunk`-byte
/// piece of a complete 2D micro tile's linear rows (`rows` rows), the piece
/// of the tile it comes from. The low eight address bits are the same for
/// every block size.
const fn micro_order(kind: usize, element_log2: usize, rows: usize, chunk: usize) -> [u8; 32] {
    let pattern = MICRO[kind][element_log2];
    let row_bytes = 256 / rows;
    let mut order = [0; 32];
    let mut i = 0;
    while i < 256 / chunk {
        let x = (i * chunk % row_bytes) >> element_log2;
        let y = i * chunk / row_bytes;
        let mut address = 0;
        let mut bit = 0;
        while bit < 8 {
            let axis = pattern[2 * bit];
            if axis == b'x' || axis == b'y' {
                let coordinate = if axis == b'x' { x } else { y };
                address |= ((coordinate >> (pattern[2 * bit + 1] - b'0')) & 1) << bit;
            }
            bit += 1;
        }
        order[i] = (address / chunk) as u8;
        i += 1;
    }
    order
}

/// The runs of bytes that differ between `kept`, the bytes a texture's
/// memory last compared equal, and `fresh`, a chunk of it just read (`at`
/// the chunk's offset in the memory), walked byte by byte: added to
/// `runs` and copied into `kept`, which ends the memory's. This is the
/// compare with the fast path off — every chunk walked, as the compare
/// was before the slice guard ([`changed_runs`]) — kept public for the
/// bench that times both.
pub fn walk_changed(at: usize, kept: &mut [u8], fresh: &[u8], runs: &mut Vec<(usize, usize)>) {
    let n = fresh.len();
    let mut i = 0;
    while i < n {
        if kept[i] != fresh[i] {
            let first = i;
            while i < n && kept[i] != fresh[i] {
                i += 1;
            }
            runs.push((at + first, i - first));
            kept[first..i].copy_from_slice(&fresh[first..i]);
        } else {
            i += 1;
        }
    }
}

/// Scans one differing block of `kept` and `fresh` 8 bytes at a time,
/// updating `kept` in place and appending `(at + offset, len)` runs.
/// Runs that touch the previous run pushed during the same `changed_runs`
/// call (`runs.len() > base_runs`) are merged across internal block boundaries.
fn scan_changed_block(
    at: usize,
    kept: &mut [u8],
    fresh: &[u8],
    runs: &mut Vec<(usize, usize)>,
    base_runs: usize,
) {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let n = fresh.len();
    let mut i = 0;
    while i < n {
        // Skip equal bytes, 8 at a time.
        while i + 8 <= n {
            let a = u64::from_le_bytes(kept[i..i + 8].try_into().unwrap());
            let b = u64::from_le_bytes(fresh[i..i + 8].try_into().unwrap());
            let diff = a ^ b;
            if diff == 0 {
                i += 8;
            } else {
                i += (diff.trailing_zeros() / 8) as usize;
                break;
            }
        }
        while i < n && kept[i] == fresh[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        i += 1;
        // Advance through differing bytes, 8 at a time while no byte matches.
        while i + 8 <= n {
            let a = u64::from_le_bytes(kept[i..i + 8].try_into().unwrap());
            let b = u64::from_le_bytes(fresh[i..i + 8].try_into().unwrap());
            let diff = a ^ b;
            let equal = diff.wrapping_sub(LO) & !diff & HI;
            if equal == 0 {
                i += 8;
            } else {
                i += (equal.trailing_zeros() / 8) as usize;
                break;
            }
        }
        while i < n && kept[i] != fresh[i] {
            i += 1;
        }
        kept[first..i].copy_from_slice(&fresh[first..i]);
        let run_start = at + first;
        let run_len = i - first;
        if runs.len() > base_runs
            && let Some(last) = runs.last_mut()
            && last.0 + last.1 == run_start
        {
            last.1 += run_len;
        } else {
            runs.push((run_start, run_len));
        }
    }
}

/// The compare core of an untracked texture refresh: the runs of bytes
/// that differ between `kept`, the bytes the memory last compared equal,
/// and `fresh`, a chunk of it just read (`at` the chunk's offset in the
/// memory), added to `runs` and copied into `kept`, which is kept the
/// memory's. A chunk that compares slice-equal holds no differing byte
/// and is not walked: nothing tracks the memory's writes under Rosetta,
/// so a refresh reads it whole and compares,
/// and almost every chunk of almost every refresh is equal. Returns the
/// exact same runs and updated `kept` bytes as [`walk_changed`].
pub fn changed_runs(at: usize, kept: &mut [u8], fresh: &[u8], runs: &mut Vec<(usize, usize)>) {
    // Compare in 64 KiB outer chunks (matching console page size) so unchanged
    // MiB reads take a handful of slice compares with zero double-scanning when
    // a chunk differs, then narrow differing pages to 4 KiB blocks and scan
    // word by word, coalescing runs across block boundaries.
    const OUTER: usize = 65536;
    const INNER: usize = 4096;
    let base_runs = runs.len();
    let n = fresh.len();
    let mut outer = 0;
    while outer < n {
        let outer_end = (outer + OUTER).min(n);
        if kept[outer..outer_end] != fresh[outer..outer_end] {
            let mut offset = outer;
            while offset < outer_end {
                let end = (offset + INNER).min(outer_end);
                if kept[offset..end] != fresh[offset..end] {
                    scan_changed_block(
                        at + offset,
                        &mut kept[offset..end],
                        &fresh[offset..end],
                        runs,
                        base_runs,
                    );
                }
                offset = end;
            }
        }
        outer = outer_end;
    }
}

enum Buffers<'a> {
    Detile {
        tiled: &'a [u8],
        linear: &'a mut [u8],
    },
    Tile {
        tiled: &'a mut [u8],
        linear: &'a [u8],
    },
}

impl Buffers<'_> {
    fn span(&mut self, t: usize, l: usize, len: usize) {
        match self {
            Self::Detile { tiled, linear } => {
                linear[l..][..len].copy_from_slice(&tiled[t..][..len])
            }
            Self::Tile { tiled, linear } => tiled[t..][..len].copy_from_slice(&linear[l..][..len]),
        }
    }

    fn runs<const N: usize>(
        &mut self,
        columns: &[usize],
        t: usize,
        l: usize,
        pitch: usize,
        second: Option<usize>,
    ) {
        let len = columns.len() * N;
        match self {
            Self::Detile { tiled, linear } => {
                let (src, _) = tiled[t..].as_chunks::<N>();
                let (top, rest) = linear[l..].split_at_mut(len);
                let (top, _) = top.as_chunks_mut::<N>();
                if let Some(dy) = second {
                    let (bottom, _) = rest[pitch - len..][..len].as_chunks_mut::<N>();
                    for ((a, b), &x) in top.iter_mut().zip(bottom).zip(columns) {
                        *a = src[x];
                        *b = src[x + dy / N];
                    }
                } else {
                    for (out, &x) in top.iter_mut().zip(columns) {
                        *out = src[x];
                    }
                }
            }
            Self::Tile { tiled, linear } => {
                let (dst, _) = tiled[t..].as_chunks_mut::<N>();
                let (top, rest) = linear[l..].split_at(len);
                let (top, _) = top.as_chunks::<N>();
                if let Some(dy) = second {
                    let (bottom, _) = rest[pitch - len..][..len].as_chunks::<N>();
                    for ((a, b), &x) in top.iter().zip(bottom).zip(columns) {
                        dst[x] = *a;
                        dst[x + dy / N] = *b;
                    }
                } else {
                    for (value, &x) in top.iter().zip(columns) {
                        dst[x] = *value;
                    }
                }
            }
        }
    }
}

/// One macro tile's copy. `lin_base` is the linear offset
/// of the first row copied.
struct BlockCopy<'a> {
    block_start: usize,
    block_bytes: usize,
    lin_base: usize,
    row_pitch: usize,
    elem_bytes: usize,
    z_off: usize,
    table: &'a SwizzleTable,
}

fn copy_run<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    tiled: usize,
    linear: usize,
    len: usize,
) {
    let (from, to) = if DETILE {
        (tiled, linear)
    } else {
        (linear, tiled)
    };
    dst[to..][..len].copy_from_slice(&src[from..][..len]);
}

/// Copies rows `rows` (of the block's own) of one macro tile's first
/// `tile_w` columns; `block.lin_base` is the linear offset of row
/// `rows.start`. mac: not only whole blocks (rows from 0); a
/// row range can start and end inside a block (`detile_rows`,
/// `detile_rows_band`), so the rows before the first whole strip and after
/// the last are copied a row at a time.
fn copy_block<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    block: &BlockCopy<'_>,
    tile_w: usize,
    rows: std::ops::Range<usize>,
    block_log2: u32,
) {
    let table = block.table;
    let full_cols = tile_w / table.run_elems;
    let rem_start = full_cols * table.run_elems;

    if full_cols > 0 {
        let col_strips = &table.col_strips[..full_cols.min(table.col_strips.len())];
        let strip_rows = if col_strips.is_empty() {
            0
        } else {
            match table.strip {
                StripKind::Rows4x16 if block.z_off.is_multiple_of(64) => 4,
                StripKind::Rows2x32 if block.z_off.is_multiple_of(64) => 2,
                StripKind::Rows2x16 if block.z_off.is_multiple_of(32) => 2,
                _ => 0,
            }
        };
        // The whole strips inside `rows`.
        let mut strips = rows.end..rows.end;
        if strip_rows != 0 {
            let (from, to) = (rows.start.next_multiple_of(strip_rows), rows.end / strip_rows * strip_rows);
            if from < to {
                strips = from..to;
            }
        }
        if !strips.is_empty() {
            let lin_base = block.lin_base + (strips.start - rows.start) * block.row_pitch;
            match block_log2 {
                16 => copy_strips::<1024, 2048, DETILE>(src, dst, block, strips.clone(), lin_base, col_strips),
                12 => copy_strips::<64, 128, DETILE>(src, dst, block, strips.clone(), lin_base, col_strips),
                8 => copy_strips::<4, 8, DETILE>(src, dst, block, strips.clone(), lin_base, col_strips),
                // Blocks are 256 B, 4 KiB or 64 KiB (`Swizzle::block_log2`).
                other => unreachable!("block_log2 {other} is not 8, 12 or 16"),
            }
        }

        // Remaining rows (edges of the range or SingleRow patterns) in `run_bytes` chunks.
        let col_runs = &table.col_runs[..full_cols];
        let row_bytes = full_cols * table.run_bytes;
        for ly in (rows.start..strips.start).chain(strips.end..rows.end) {
            let yz = (table.axes[1][ly] as usize) | block.z_off;
            let lin_row = block.lin_base + (ly - rows.start) * block.row_pitch;
            match table.run_bytes {
                32 => copy_row_runs::<32, DETILE>(src, dst, block, col_runs, yz >> 5, lin_row, row_bytes),
                16 => copy_row_runs::<16, DETILE>(src, dst, block, col_runs, yz >> 4, lin_row, row_bytes),
                8 => copy_row_runs::<8, DETILE>(src, dst, block, col_runs, yz >> 3, lin_row, row_bytes),
                4 => copy_row_runs::<4, DETILE>(src, dst, block, col_runs, yz >> 2, lin_row, row_bytes),
                // `swizzle_tables_select_coalesced_strips_for_all_thin_patterns`
                // checks every table a layout can select.
                other => unreachable!("run_bytes {other} is not 4, 8, 16 or 32"),
            }
        }
    }

    // Trailing partial-run elements on the rightmost column of an unaligned width.
    if rem_start < tile_w {
        for y in rows.clone() {
            let yz = (table.axes[1][y] as usize) | block.z_off;
            let lin_row = block.lin_base + (y - rows.start) * block.row_pitch;
            for x in rem_start..tile_w {
                let off = block.block_start + ((table.axes[0][x] as usize) | yz);
                copy_run::<DETILE>(src, dst, off, lin_row + x * block.elem_bytes, block.elem_bytes);
            }
        }
    }
}

/// Copies the whole strips `rows` of a block (`rows.start` and `rows.end`
/// multiples of the strip's rows); `lin_base` is the linear offset of row
/// `rows.start`.
fn copy_strips<const LINES64: usize, const CHUNKS32: usize, const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    block: &BlockCopy<'_>,
    rows: std::ops::Range<usize>,
    lin_base: usize,
    col_strips: &[u16],
) {
    let table = block.table;
    let block_end = block.block_start + block.block_bytes;
    let mut ly = rows.start;
    match table.strip {
        StripKind::Rows4x16 => {
            let end = rows.end;
            if DETILE {
                let tile64 = src[block.block_start..block_end].as_chunks::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    detile_strip_4x16::<LINES64>(
                        tile64,
                        col_strips,
                        y_line,
                        &mut dst[lin_base + (ly - rows.start) * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 4;
                }
            } else {
                let tile64 = dst[block.block_start..block_end].as_chunks_mut::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    tile_strip_4x16::<LINES64>(
                        tile64,
                        col_strips,
                        y_line,
                        &src[lin_base + (ly - rows.start) * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 4;
                }
            }
        }
        StripKind::Rows2x32 => {
            let end = rows.end;
            if DETILE {
                let tile64 = src[block.block_start..block_end].as_chunks::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    detile_strip_2::<64, 32, LINES64>(
                        tile64,
                        col_strips,
                        y_line,
                        &mut dst[lin_base + (ly - rows.start) * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 2;
                }
            } else {
                let tile64 = dst[block.block_start..block_end].as_chunks_mut::<64>().0;
                while ly < end {
                    let y_line = ((table.axes[1][ly] as usize) | block.z_off) >> 6;
                    tile_strip_2::<64, 32, LINES64>(
                        tile64,
                        col_strips,
                        y_line,
                        &src[lin_base + (ly - rows.start) * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 2;
                }
            }
        }
        StripKind::Rows2x16 => {
            let end = rows.end;
            if DETILE {
                let tile32 = src[block.block_start..block_end].as_chunks::<32>().0;
                while ly < end {
                    let y_chunk = ((table.axes[1][ly] as usize) | block.z_off) >> 5;
                    detile_strip_2::<32, 16, CHUNKS32>(
                        tile32,
                        col_strips,
                        y_chunk,
                        &mut dst[lin_base + (ly - rows.start) * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 2;
                }
            } else {
                let tile32 = dst[block.block_start..block_end].as_chunks_mut::<32>().0;
                while ly < end {
                    let y_chunk = ((table.axes[1][ly] as usize) | block.z_off) >> 5;
                    tile_strip_2::<32, 16, CHUNKS32>(
                        tile32,
                        col_strips,
                        y_chunk,
                        &src[lin_base + (ly - rows.start) * block.row_pitch..],
                        block.row_pitch,
                    );
                    ly += 2;
                }
            }
        }
        StripKind::SingleRow => {}
    }
}

#[inline(always)]
fn detile_strip_4x16<const BLOCK_LINES: usize>(
    tile64: &[[u8; 64]],
    col_strips: &[u16],
    y_line: usize,
    dst: &mut [u8],
    row_pitch: usize,
) {
    let mask = BLOCK_LINES - 1;
    let n = col_strips.len();
    let strip_bytes = n * 16;
    let (row0, rest) = dst.split_at_mut(row_pitch);
    let (row1, rest) = rest.split_at_mut(row_pitch);
    let (row2, row3) = rest.split_at_mut(row_pitch);
    let d0 = row0[..strip_bytes].as_chunks_mut::<16>().0;
    let d1 = row1[..strip_bytes].as_chunks_mut::<16>().0;
    let d2 = row2[..strip_bytes].as_chunks_mut::<16>().0;
    let d3 = row3[..strip_bytes].as_chunks_mut::<16>().0;
    assert!(tile64.len() == BLOCK_LINES);
    assert!(d0.len() == n && d1.len() == n && d2.len() == n && d3.len() == n);
    for i in 0..n {
        let idx = y_line | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_LINES);
        let chunks = tile64[idx & mask].as_chunks::<16>().0;
        d0[i] = chunks[0];
        d1[i] = chunks[1];
        d2[i] = chunks[2];
        d3[i] = chunks[3];
    }
}

#[inline(always)]
fn tile_strip_4x16<const BLOCK_LINES: usize>(
    tile64: &mut [[u8; 64]],
    col_strips: &[u16],
    y_line: usize,
    src: &[u8],
    row_pitch: usize,
) {
    let mask = BLOCK_LINES - 1;
    let n = col_strips.len();
    let strip_bytes = n * 16;
    let s0 = src[..strip_bytes].as_chunks::<16>().0;
    let s1 = src[row_pitch..][..strip_bytes].as_chunks::<16>().0;
    let s2 = src[2 * row_pitch..][..strip_bytes].as_chunks::<16>().0;
    let s3 = src[3 * row_pitch..][..strip_bytes].as_chunks::<16>().0;
    assert!(tile64.len() == BLOCK_LINES);
    assert!(s0.len() == n && s1.len() == n && s2.len() == n && s3.len() == n);
    for i in 0..n {
        let idx = y_line | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_LINES);
        let chunks = tile64[idx & mask].as_chunks_mut::<16>().0;
        chunks[0] = s0[i];
        chunks[1] = s1[i];
        chunks[2] = s2[i];
        chunks[3] = s3[i];
    }
}

#[inline(always)]
fn detile_strip_2<const STRIP: usize, const RUN: usize, const BLOCK_CHUNKS: usize>(
    tile: &[[u8; STRIP]],
    col_strips: &[u16],
    y_chunk: usize,
    dst: &mut [u8],
    row_pitch: usize,
) {
    let mask = BLOCK_CHUNKS - 1;
    let n = col_strips.len();
    let strip_bytes = n * RUN;
    let (row0, row1) = dst.split_at_mut(row_pitch);
    let d0 = row0[..strip_bytes].as_chunks_mut::<RUN>().0;
    let d1 = row1[..strip_bytes].as_chunks_mut::<RUN>().0;
    assert!(tile.len() == BLOCK_CHUNKS && d0.len() == n && d1.len() == n);
    for i in 0..n {
        let idx = y_chunk | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_CHUNKS);
        let chunks = tile[idx & mask].as_chunks::<RUN>().0;
        d0[i] = chunks[0];
        d1[i] = chunks[1];
    }
}

#[inline(always)]
fn tile_strip_2<const STRIP: usize, const RUN: usize, const BLOCK_CHUNKS: usize>(
    tile: &mut [[u8; STRIP]],
    col_strips: &[u16],
    y_chunk: usize,
    src: &[u8],
    row_pitch: usize,
) {
    let mask = BLOCK_CHUNKS - 1;
    let n = col_strips.len();
    let strip_bytes = n * RUN;
    let s0 = src[..strip_bytes].as_chunks::<RUN>().0;
    let s1 = src[row_pitch..][..strip_bytes].as_chunks::<RUN>().0;
    assert!(tile.len() == BLOCK_CHUNKS && s0.len() == n && s1.len() == n);
    for i in 0..n {
        let idx = y_chunk | usize::from(col_strips[i]);
        debug_assert!(idx < BLOCK_CHUNKS);
        let chunks = tile[idx & mask].as_chunks_mut::<RUN>().0;
        chunks[0] = s0[i];
        chunks[1] = s1[i];
    }
}

#[inline]
fn copy_row_runs<const N: usize, const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    block: &BlockCopy<'_>,
    col_runs: &[u16],
    yz_run: usize,
    lin_row: usize,
    row_bytes: usize,
) {
    let block_end = block.block_start + block.block_bytes;
    if DETILE {
        let tiled = src[block.block_start..block_end].as_chunks::<N>().0;
        let mask = tiled.len() - 1;
        let linear = dst[lin_row..][..row_bytes].as_chunks_mut::<N>().0;
        for (out, &col) in linear.iter_mut().zip(col_runs) {
            let idx = yz_run | usize::from(col);
            debug_assert!(idx < tiled.len());
            *out = tiled[idx & mask];
        }
    } else {
        let tiled = dst[block.block_start..block_end].as_chunks_mut::<N>().0;
        let mask = tiled.len() - 1;
        let linear = src[lin_row..][..row_bytes].as_chunks::<N>().0;
        for (input, &col) in linear.iter().zip(col_runs) {
            let idx = yz_run | usize::from(col);
            debug_assert!(idx < tiled.len());
            tiled[idx & mask] = *input;
        }
    }
}

/// What a DXGI format stores per element: bytes, texels per element side
/// (4 for block compression), and whether its stencil is a second plane
/// (the GPU keeps depth and stencil apart).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub bytes: u32,
    pub block: u32,
    pub stencil: bool,
}

/// By DXGI format number. `None` for 96-bit, 1-bit, packed 4:2:2 and video
/// formats.
///
/// shortcut: those formats have no layout here; add them when a title uses
/// one.
pub fn format(dxgi: u32) -> Option<Format> {
    let (bytes, block, stencil) = match dxgi {
        1..=4 => (16, 1, false),
        9..=18 => (8, 1, false),
        19..=22 | 44..=47 => (4, 1, true),
        23..=43 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1, false),
        48..=59 | 85 | 86 | 115 => (2, 1, false),
        118..=120 => (2, 1, true),
        60..=65 | 190 => (1, 1, false),
        70..=72 | 79..=81 => (8, 4, false),
        73..=78 | 82..=84 | 94..=99 => (16, 4, false),
        _ => return None,
    };
    Some(Format {
        bytes,
        block,
        stencil,
    })
}

/// A texture as the console allocates it: a D3D12-style description with
/// a swizzle mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDesc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth_or_array: u32,
    /// 0: the full chain.
    pub mips: u32,
    /// DXGI format number.
    pub format: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    /// From the start of the texture.
    pub offset: u64,
    pub stencil: bool,
    pub layout: Layout,
}

/// Every data plane of a texture (depth, then stencil), placed one after
/// the other.
///
/// shortcut: no compression metadata planes (HTILE, CMASK, FMASK, DCC);
/// the console adds them to render targets and depth buffers unless the
/// description denies them, so those are smaller here than on the console.
/// The host GPU renders them, so nothing reads that memory; add the planes
/// if a title sizes a pool from console sizes and runs out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Texture {
    pub planes: Vec<Plane>,
    pub size: u64,
    pub alignment: u64,
}

impl Texture {
    pub fn new(desc: &TextureDesc) -> Result<Texture, Error> {
        let f = format(desc.format).ok_or(Error::Invalid)?;
        let depth3d = if desc.dimension == Dimension::Tex3d {
            desc.depth_or_array
        } else {
            1
        };
        let mips = match desc.mips {
            0 => {
                32 - desc
                    .width
                    .max(desc.height)
                    .max(depth3d)
                    .max(1)
                    .leading_zeros()
            }
            n => n,
        };
        let plane = |bytes| Desc {
            dimension: desc.dimension,
            width: desc.width,
            height: desc.height,
            depth: desc.depth_or_array,
            mips,
            element_bytes: bytes,
            block: f.block,
            samples: desc.samples.max(1),
            swizzle: desc.swizzle,
        };
        let mut planes = vec![Plane {
            offset: 0,
            stencil: false,
            layout: Layout::new(&plane(f.bytes))?,
        }];
        if f.stencil {
            let layout = Layout::new(&plane(1))?;
            let offset = planes[0].layout.size.next_multiple_of(layout.alignment);
            planes.push(Plane {
                offset,
                stencil: true,
                layout,
            });
        }
        let last = &planes[planes.len() - 1];
        let size = last.offset + last.layout.size;
        let alignment = planes.iter().map(|p| p.layout.alignment).max().unwrap_or(1);
        Ok(Texture {
            planes,
            size,
            alignment,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(w: u32, h: u32, mips: u32, bpe: u32, swizzle: Swizzle) -> Desc {
        Desc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth: 1,
            mips,
            element_bytes: bpe,
            block: 1,
            samples: 1,
            swizzle,
        }
    }

    /// The compare core of an untracked refresh: a chunk that compares
    /// equal reports nothing, a differing one the runs of its differing
    /// bytes at their offsets in the memory, and `kept` ends the
    /// memory's; the walk behind the fast path answers the same.
    #[test]
    fn changed_runs_report_and_keep_the_differing_bytes() {
        let memory = [7u8; 100];
        let mut kept = memory;
        let mut runs = Vec::new();
        changed_runs(0, &mut kept, &memory, &mut runs);
        assert!(runs.is_empty());
        assert_eq!(kept, memory);
        // A chunk read at offset 40 with two differing bytes: their
        // runs, at the memory's offsets, and kept becomes the memory's.
        let mut fresh = memory;
        fresh[43] = 9;
        fresh[70] = 5;
        changed_runs(40, &mut kept[40..], &fresh[40..], &mut runs);
        assert_eq!(runs, vec![(43, 1), (70, 1)]);
        assert_eq!(kept, fresh);
        // The walk with the fast path off answers the same.
        let mut walked = memory;
        let mut walk_runs = Vec::new();
        walk_changed(40, &mut walked[40..], &fresh[40..], &mut walk_runs);
        assert_eq!(walk_runs, runs);
        assert_eq!(walked, fresh);
    }

    #[test]
    fn sparse_changes_match_the_byte_walk_in_an_unaligned_chunk() {
        let original = vec![0; 32_773];
        let cases: &[&[(usize, usize)]] = &[
            &[],
            &[(0, 1), (32_772, 32_773)],
            &[(4_095, 4_097), (16_380, 20_481)],
            &[(12_288, 16_384), (16_385, 16_386)],
            &[(0, 32_773)],
        ];
        for &changes in cases {
            let mut fresh = original.clone();
            for &(from, to) in changes {
                fresh[from..to].fill(1);
            }
            let mut kept = original.clone();
            let mut expected = original.clone();
            let mut runs = vec![(0, 5)];
            let mut reference = runs.clone();
            changed_runs(37, &mut kept, &fresh, &mut runs);
            walk_changed(37, &mut expected, &fresh, &mut reference);
            assert_eq!(runs, reference);
            assert_eq!(kept, fresh);
        }
    }

    #[test]
    fn changed_runs_matches_byte_walk_across_word_lanes_blocks_and_prior_runs() {
        // Pre-existing run ending right at `at` must not coalesce with a new run at offset 0.
        let mut kept = vec![0u8; 8192];
        let mut expected = kept.clone();
        let mut fresh = kept.clone();
        fresh[0..4096 + 13].fill(1);
        fresh[4096 + 14..8192].fill(2);
        let mut runs = vec![(0, 37)];
        let mut reference = runs.clone();
        changed_runs(37, &mut kept, &fresh, &mut runs);
        walk_changed(37, &mut expected, &fresh, &mut reference);
        assert_eq!(runs, reference);
        assert_eq!(kept, fresh);

        // Single differing bytes and single matching holes at every lane of an 8-byte word,
        // plus unaligned tails and interior equal 4 KiB blocks.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..500 {
            let len = match case {
                0..=32 => case,
                33..=64 => 4096 - 16 + (case - 33),
                _ => (next() as usize % 20_000) + 1,
            };
            let base = vec![0x5au8; len];
            let mut fresh = base.clone();
            match case % 5 {
                0 => fresh.fill(0xa5),
                1 => {
                    // Single matching holes inside an all-differing buffer.
                    fresh.fill(0xa5);
                    for _ in 0..(next() % 12) {
                        let pos = next() as usize % len;
                        fresh[pos] = 0x5a;
                    }
                }
                2 => {
                    // Sparse edits across multiple 4 KiB blocks.
                    for _ in 0..(next() % 10 + 1) {
                        let pos = next() as usize % len;
                        let span = (next() as usize % 64 + 1).min(len - pos);
                        fresh[pos..pos + span].fill(0x11);
                    }
                }
                3 => {
                    // Alternating byte runs exercising every word lane.
                    for (idx, b) in fresh.iter_mut().enumerate() {
                        if (idx / ((case % 9) + 1)) % 2 == 0 {
                            *b ^= 0xff;
                        }
                    }
                }
                _ => {
                    // Equal buffer.
                }
            }
            let at = (next() as usize) & 0xfff;
            let mut kept = base.clone();
            let mut expected = base;
            let mut runs = vec![(0, at)];
            let mut reference = runs.clone();
            changed_runs(at, &mut kept, &fresh, &mut runs);
            walk_changed(at, &mut expected, &fresh, &mut reference);
            assert_eq!(runs, reference, "case {case} len {len}");
            assert_eq!(kept, fresh, "case {case} len {len}");
        }
    }

    /// Compare throughput of `changed_runs` vs `walk_changed` on 1 MiB chunks:
    /// `cargo test --release -p victory-formats changed_runs_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn changed_runs_throughput() {
        use std::hint::black_box;
        use std::time::Instant;

        const CHUNK: usize = 1 << 20;
        let base = vec![0x5au8; CHUNK];
        let cases: &[(&str, &[(usize, usize)])] = &[
            ("equal 1 MiB", &[]),
            ("one 64 KiB page at middle", &[(512 << 10, 576 << 10)]),
            (
                "two 64 KiB pages at ends",
                &[(0, 64 << 10), (CHUNK - (64 << 10), CHUNK)],
            ),
            (
                "two 1-byte edits at ends",
                &[(16, 17), (CHUNK - 17, CHUNK - 16)],
            ),
        ];
        for &(name, edits) in cases {
            let mut fresh = base.clone();
            for &(from, to) in edits {
                fresh[from..to].fill(0xa5);
            }
            let mut kept = base.clone();
            let mut runs = Vec::new();
            let iters = 200u32;
            let mut time = |fast: bool| {
                let mut total = std::time::Duration::ZERO;
                for _ in 0..iters {
                    for &(from, to) in edits {
                        kept[from..to].fill(0x5a);
                    }
                    runs.clear();
                    let t0 = Instant::now();
                    if fast {
                        changed_runs(0, black_box(&mut kept), black_box(&fresh), &mut runs);
                    } else {
                        walk_changed(0, black_box(&mut kept), black_box(&fresh), &mut runs);
                    }
                    total += t0.elapsed();
                }
                total.as_secs_f64() * 1e6 / f64::from(iters)
            };
            let slow_us = time(false);
            let fast_us = time(true);
            println!(
                "{name:<28}: walk_changed {slow_us:7.1} us, changed_runs {fast_us:6.1} us ({:.1}x)",
                slow_us / fast_us
            );
        }
    }

    /// Active bytes copied per second on synthetic surfaces:
    /// `cargo test --release -p victory-formats detile_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn detile_throughput() {
        use std::hint::black_box;
        use std::time::Instant;

        let bc = |n, swizzle| Desc {
            block: 4,
            ..desc(4096, 4096, 13, n, swizzle)
        };
        let cases = [
            ("BC7 64KB_D", bc(16, Swizzle::SW_64KB_D), 0),
            ("BC7 64KB_S", bc(16, Swizzle::SW_64KB_S), 0),
            ("BC1 64KB_D", bc(8, Swizzle::SW_64KB_D), 0),
            (
                "RGBA8 64KB_D",
                desc(1920, 1080, 1, 4, Swizzle::SW_64KB_D),
                0,
            ),
            ("RGBA8 4KB_S", desc(1920, 1080, 1, 4, Swizzle::SW_4KB_S), 0),
            ("BC7 64KB_D tail", bc(16, Swizzle::SW_64KB_D), 5),
            (
                "RGBA8 3D 4KB_S",
                Desc {
                    dimension: Dimension::Tex3d,
                    depth: 64,
                    ..desc(128, 128, 1, 4, Swizzle::SW_4KB_S)
                },
                0,
            ),
        ];
        for (name, d, mip) in cases {
            let layout = Layout::new(&d).unwrap();
            let m = layout.mips[mip as usize];
            let row = m.width as usize * d.element_bytes as usize;
            let plane = row * m.height as usize;
            let bytes = plane * m.depth as usize;
            let mut tiled = vec![0x5a; layout.size as usize];
            let mut linear = vec![0; bytes];
            let runs = (256usize << 20).div_ceil(bytes);
            for detile in [true, false] {
                let mut copy = || {
                    if detile {
                        layout.detile(
                            black_box(&tiled),
                            mip,
                            0,
                            black_box(&mut linear),
                            row,
                            plane,
                        )
                    } else {
                        layout.tile(
                            black_box(&mut tiled),
                            mip,
                            0,
                            black_box(&linear),
                            row,
                            plane,
                        )
                    }
                    .unwrap();
                };
                copy();
                let start = Instant::now();
                for _ in 0..runs {
                    copy();
                }
                let rate = (bytes * runs) as f64 / start.elapsed().as_secs_f64() / 1e6;
                let op = if detile { "detile" } else { "tile" };
                println!("{name} {op}: {rate:.1} MB/s");
            }
        }
    }

    #[test]
    fn linear_layouts_require_one_sample() {
        let linear = desc(256, 256, 1, 4, Swizzle::LINEAR);
        let single = Layout::new(&linear).unwrap();
        assert!(single.addressable());
        assert_eq!(single.size, 256 * 256 * 4);

        for samples in [2, 4, 8] {
            let multisampled = Desc { samples, ..linear };
            assert_eq!(Layout::new(&multisampled), Err(Error::Invalid));

            let tiled = Layout::new(&Desc {
                swizzle: Swizzle::SW_64KB_R_X,
                ..multisampled
            })
            .unwrap();
            assert_eq!(tiled.size, single.size * u64::from(samples));
        }
    }

    #[test]
    fn console_formats_have_layouts() {
        for (dxgi, bytes) in [(189, 4), (190, 1), (191, 4)] {
            assert_eq!(
                format(dxgi),
                Some(Format {
                    bytes,
                    block: 1,
                    stencil: false
                })
            );
        }
    }

    /// Sizes past the hardware's 16384 texels per side are refused instead
    /// of overflowing the size arithmetic (found by random-input testing).
    #[test]
    fn extents_past_the_hardware_limit_are_invalid() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_64KB_D_X] {
            let largest = Layout::new(&desc(MAX_EXTENT, MAX_EXTENT, 15, 16, swizzle)).unwrap();
            assert!(largest.size >= u64::from(MAX_EXTENT) * u64::from(MAX_EXTENT) * 16);
            for (w, h) in [
                (MAX_EXTENT + 1, 1),
                (1, MAX_EXTENT + 1),
                (u32::MAX, u32::MAX),
            ] {
                let result = Layout::new(&desc(w, h, 1, 16, swizzle));
                assert_eq!(result, Err(Error::Invalid), "{w}x{h}");
            }
            let mut deep = desc(1, 1, 1, 16, swizzle);
            deep.depth = u32::MAX;
            assert_eq!(Layout::new(&deep), Err(Error::Invalid));
        }
    }

    #[test]
    fn blocks_hold_their_size_in_elements() {
        for log2 in [8u32, 12, 16] {
            let swizzle = match log2 {
                8 => Swizzle::SW_256B_S,
                12 => Swizzle::SW_4KB_S,
                _ => Swizzle::SW_64KB_D,
            };
            for e in 0..5 {
                let l = Layout::new(&desc(1, 1, 1, 1 << e, swizzle)).unwrap();
                let [w, h, d] = l.block;
                assert_eq!(u64::from(w * h * d) << e, 1 << log2, "{log2} {e}");
                // The pattern covers exactly the block's coordinates.
                assert_eq!(l.axes()[0].len() as u32, w);
                assert_eq!(l.axes()[1].len() as u32, h);
            }
        }
        // 64 KiB, 16-byte elements: 64x64 (a 256x256 BC7 texture).
        let l = Layout::new(&desc(64, 64, 1, 16, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.block, [64, 64, 1]);
        assert_eq!((l.size, l.alignment), (65536, 65536));
    }

    #[test]
    fn row_bounds_certifies_or_scans() {
        let mut l = Layout::new(&desc(259, 91, 8, 4, Swizzle::SW_4KB_S)).unwrap();
        assert!(l.table.is_some_and(|t| t.0.ordered_columns));
        for mip in &l.mips {
            assert_eq!(l.tiled_row_bounds(mip, 4, true), l.tiled_row_bounds(mip, 4, false));
        }
        let mut empty = l.mips[0];
        empty.width = 0;
        assert_eq!(l.tiled_row_bounds(&empty, 4, true), None);

        // A later swizzle may genuinely permute x. Its interior column can be
        // the maximum even though neither endpoint reaches it.
        let unordered: &'static SwizzleTable = Box::leak(Box::new(SwizzleTable {
            axes: [Box::from([0, 12, 4, 8]), Box::from([]), Box::from([])],
            run_bytes: 4,
            run_elems: 1,
            col_runs: Box::from([]),
            col_strips: Box::from([]),
            strip: StripKind::SingleRow,
            ordered_columns: false,
        }));
        l.table = Some(TableRef(unordered));
        l.block[0] = 4;
        let mut mip = l.mips[0];
        mip.width = 3;
        assert_eq!(l.tiled_row_bounds(&mip, 4, true), Some((0, 16)));
    }

    #[test]
    fn touched_row_bands_match_an_element_address_scan() {
        let cases = [
            desc(131, 133, 6, 4, Swizzle::LINEAR),
            Desc { depth: 2, ..desc(189, 275, 8, 1, Swizzle::SW_4KB_S) },
            Desc { block: 4, ..desc(1099, 1065, 8, 16, Swizzle::SW_64KB_D) },
            Desc {
                dimension: Dimension::Tex3d,
                depth: 4,
                ..desc(131, 271, 7, 4, Swizzle::SW_64KB_S)
            },
        ];
        for d in cases {
            let l = Layout::new(&d).unwrap();
            let slices = if d.dimension == Dimension::Tex3d { 1 } else { l.slices };
            for slice in 0..slices {
                for (mip, m) in l.mips.iter().enumerate().filter(|(_, m)| m.depth == 1) {
                    let mip = mip as u32;
                    let mut spans = Vec::new();
                    for y in 0..m.height {
                        let mut start = usize::MAX;
                        let mut end = 0;
                        for x in 0..m.width {
                            let at = l.offset(mip, x, y, slice).unwrap() as usize;
                            start = start.min(at);
                            end = end.max(at + d.element_bytes as usize);
                        }
                        spans.push(start..end);
                    }
                    let left = spans.iter().map(|s| s.start).min().unwrap();
                    let right = spans.iter().map(|s| s.end).max().unwrap();
                    let first = left + (right - left) / 4;
                    let last = right - (right - left) / 4;
                    let small = [(first, (first + 3).min(last)), (last, (last + 4096).min(right))];
                    let full = [(left, right)];
                    for dirty in [&[][..], &small, &full] {
                        for gap in [0u32, 16, 128] {
                            let mut expected: Vec<(std::ops::Range<u32>, std::ops::Range<usize>)> = Vec::new();
                            for (y, span) in spans.iter().enumerate() {
                                let y = y as u32;
                                if !dirty.iter().any(|&(a, b)| a < span.end && span.start < b) {
                                    continue;
                                }
                                if let Some((rows, bytes)) = expected.last_mut()
                                    && y <= rows.end.saturating_add(gap)
                                {
                                    for part in &spans[rows.end as usize..=y as usize] {
                                        bytes.start = bytes.start.min(part.start);
                                        bytes.end = bytes.end.max(part.end);
                                    }
                                    rows.end = y + 1;
                                } else {
                                    expected.push((y..y + 1, span.clone()));
                                }
                            }
                            assert_eq!(l.touched_row_bands(mip, slice, dirty, gap), Some(expected),
                                "{d:?}, slice {slice}, mip {mip}, gap {gap}, dirty {dirty:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn detiling_the_touched_rows_matches_detiling_all() {
        let cases = [
            desc(30, 20, 5, 4, Swizzle::LINEAR),
            desc(83, 31, 6, 1, Swizzle::SW_256B_S),
            Desc {
                block: 4,
                ..desc(109, 71, 6, 16, Swizzle::SW_256B_D)
            },
            Desc {
                depth: 3,
                ..desc(70, 70, 4, 16, Swizzle::SW_4KB_S)
            },
            desc(512, 300, 4, 4, Swizzle::SW_64KB_S),
            Desc {
                block: 4,
                ..desc(256, 256, 7, 16, Swizzle::SW_64KB_D)
            },
            Desc {
                dimension: Dimension::Tex3d,
                depth: 16,
                ..desc(64, 32, 7, 4, Swizzle::SW_4KB_S)
            },
        ];
        let mut seed = 0x9e37_79b9_u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut partial = 0;
        let mut odd_start = 0;
        for d in cases {
            let l = Layout::new(&d).unwrap();
            let size = l.size as usize;
            let a: Vec<u8> = (0..size).map(|_| next() as u8).collect();
            let n = d.element_bytes as usize;
            let slices = if d.dimension == Dimension::Tex3d {
                1
            } else {
                d.depth
            };
            for page in [256usize, 4096, 65536] {
                for _ in 0..6 {
                    let from = (next() as usize % size) / page * page;
                    let ranges = [(from, (from + page).min(size))];
                    let mut b = a.clone();
                    for x in &mut b[ranges[0].0..ranges[0].1] {
                        *x = x.wrapping_add(1);
                    }
                    for slice in 0..slices {
                        for mip in 0..l.mips.len() as u32 {
                            let m = l.mips[mip as usize];
                            let row = m.width as usize * n + 5;
                            let plane = row * m.height as usize + 3;
                            let len = plane * m.depth as usize;
                            let (mut la, mut lb) = (vec![0u8; len], vec![0u8; len]);
                            l.detile(&a, mip, slice, &mut la, row, plane).unwrap();
                            l.detile(&b, mip, slice, &mut lb, row, plane).unwrap();
                            let (rows, span) = l.touched_rows(mip, slice, &ranges).unwrap();
                            assert!(span.end <= size, "{d:?} mip {mip}");
                            partial += usize::from(!rows.is_empty() && rows.len() < m.height as usize);
                            // Only the bytes of the span are read: the rest garbage.
                            let mut tiled = vec![0xcc; size];
                            tiled[span.clone()].copy_from_slice(&b[span.clone()]);
                            let mut part = vec![0xcc; len];
                            l.detile_rows(&tiled, mip, slice, &mut part, row, plane, rows.clone())
                                .unwrap();
                            for z in 0..m.depth as usize {
                                for y in 0..m.height {
                                    let at = z * plane + y as usize * row;
                                    let r = at..at + m.width as usize * n;
                                    if rows.contains(&y) {
                                        assert_eq!(
                                            part[r.clone()],
                                            lb[r],
                                            "{d:?} mip {mip} slice {slice} row {y}"
                                        );
                                    } else {
                                        assert_eq!(
                                            la[r.clone()],
                                            lb[r.clone()],
                                            "{d:?} mip {mip} row {y} changed outside {rows:?}"
                                        );
                                        assert!(part[r].iter().all(|&x| x == 0xcc));
                                    }
                                }
                            }
                            // Also exercise an explicit odd-starting row slice on
                            // paired-row tiled layouts.
                            if m.height >= 4 && slice == 0 && mip == 0 {
                                let odd = 1..m.height - 1;
                                let mut odd_out = vec![0xcc; len];
                                l.detile_rows(&b, mip, slice, &mut odd_out, row, plane, odd.clone())
                                    .unwrap();
                                for z in 0..m.depth as usize {
                                    for y in 0..m.height {
                                        let at = z * plane + y as usize * row;
                                        let r = at..at + m.width as usize * n;
                                        if odd.contains(&y) {
                                            assert_eq!(
                                                odd_out[r.clone()],
                                                lb[r],
                                                "odd slice {d:?} row {y}"
                                            );
                                        } else {
                                            assert!(odd_out[r].iter().all(|&x| x == 0xcc));
                                        }
                                    }
                                }
                                odd_start += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(partial > 50, "only {partial} partial row ranges");
        assert!(odd_start > 0);
    }

    /// Timing (run with --release --ignored --nocapture): one 64 KiB page
    /// written into mip 0 of a 4096x4096 BC7 texture, detiled whole (as a
    /// changed subresource is without the rows) and as its touched rows.
    #[test]
    #[ignore]
    fn detile_the_rows_of_one_written_page_of_a_4k_bc7_texture() {
        let d = Desc {
            block: 4,
            ..desc(4096, 4096, 13, 16, Swizzle::SW_64KB_S)
        };
        let l = Layout::new(&d).unwrap();
        let m = l.mips[0];
        let tiled: Vec<u8> = (0..l.size as usize).map(|i| (i * 31) as u8).collect();
        let row = m.width as usize * 16;
        let mut linear = vec![0u8; row * m.height as usize];
        let from = (l.mips[0].offset as usize
            + (m.width as usize * 16 * m.height as usize) / 2)
            / 65536
            * 65536;
        let ranges = [(from, from + 65536)];
        let runs = 20;
        let t = std::time::Instant::now();
        for _ in 0..runs {
            l.detile(&tiled, 0, 0, &mut linear, row, 0).unwrap();
        }
        let whole = t.elapsed() / runs;
        let t = std::time::Instant::now();
        let mut band = (0..0, 0..0);
        for _ in 0..runs {
            band = l.touched_rows(0, 0, &ranges).unwrap();
            l.detile_rows(&tiled, 0, 0, &mut linear, row, 0, band.0.clone())
                .unwrap();
        }
        let rows = t.elapsed() / runs;
        println!(
            "BC7 4096x4096 mip 0 ({} rows, {} KiB): whole {whole:?}; rows {:?} ({} rows, {} KiB of tiled memory read) {rows:?}",
            m.height,
            row * m.height as usize / 1024,
            band.0,
            band.0.len(),
            band.1.len() / 1024
        );
    }

    /// Every element of every mip and slice lands on its own address, inside
    /// the texture, and tiling then detiling gives the rows back.
    #[test]
    fn addresses_are_a_bijection_and_copies_round_trip() {
        let cases = [
            desc(64, 64, 7, 16, Swizzle::SW_64KB_D),
            desc(100, 60, 7, 4, Swizzle::SW_64KB_D),
            desc(250, 175, 8, 8, Swizzle::SW_4KB_S),
            desc(33, 17, 6, 1, Swizzle::SW_4KB_D),
            desc(40, 9, 3, 2, Swizzle::SW_64KB_S),
            desc(30, 20, 5, 4, Swizzle::LINEAR),
            desc(83, 31, 6, 1, Swizzle::SW_256B_S),
            Desc {
                block: 4,
                ..desc(109, 71, 6, 16, Swizzle::SW_256B_D)
            },
            Desc {
                depth: 3,
                ..desc(70, 70, 4, 16, Swizzle::SW_4KB_S)
            },
            Desc {
                dimension: Dimension::Tex3d,
                depth: 16,
                ..desc(64, 32, 7, 4, Swizzle::SW_4KB_S)
            },
        ];
        // Odd dimensions exercise a short final run and an unpaired row.
        // Cross a block boundary for every addressable pattern and run width.
        let arrays = [
            Swizzle::LINEAR,
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ]
        .into_iter()
        .flat_map(|swizzle| {
            [1, 2, 4, 8, 16].map(|n| Desc {
                depth: 2,
                ..desc(259, 19, 8, n, swizzle)
            })
        });
        let volumes = [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S]
            .into_iter()
            .flat_map(|swizzle| {
                [1, 2, 4, 8, 16].map(|n| Desc {
                    dimension: Dimension::Tex3d,
                    depth: 35,
                    ..desc(37, 19, 6, n, swizzle)
                })
            });
        for d in cases.into_iter().chain(arrays).chain(volumes) {
            let l = Layout::new(&d).unwrap();
            let mut seen = vec![false; l.size as usize];
            let mut tiled = vec![0xcc; l.size as usize];
            let mut expected = tiled.clone();
            let n = d.element_bytes as usize;
            let slices = if d.dimension == Dimension::Tex3d {
                1
            } else {
                d.depth
            };
            for slice in 0..slices {
                for mip in 0..d.mips {
                    let m = l.mips[mip as usize];
                    let active = m.width as usize * n;
                    let row = active + 13;
                    let plane = row * m.height as usize + 11;
                    let linear: Vec<u8> = (0..plane * m.depth as usize)
                        .map(|i| {
                            ((i ^ (i >> 8) ^ (i >> 16)) + mip as usize * 13 + slice as usize) as u8
                        })
                        .collect();
                    l.tile(&mut tiled, mip, slice, &linear, row, plane).unwrap();
                    let mut back = vec![0xcc; linear.len()];
                    l.detile(&tiled, mip, slice, &mut back, row, plane).unwrap();
                    for z in 0..m.depth {
                        let base = z as usize * plane;
                        for y in 0..m.height {
                            let start = base + y as usize * row;
                            assert_eq!(back[start..start + active], linear[start..start + active]);
                            assert!(back[start + active..start + row].iter().all(|&b| b == 0xcc));
                            for x in 0..m.width {
                                let at = l.offset(mip, x, y, slice + z).unwrap() as usize;
                                let source = start + x as usize * n;
                                expected[at..at + n].copy_from_slice(&linear[source..source + n]);
                                assert!(at + n <= seen.len(), "{d:?} mip {mip} outside");
                                assert!(at.is_multiple_of(n));
                                assert!(!seen[at], "{d:?} mip {mip} ({x},{y},{z}) twice");
                                seen[at] = true;
                            }
                        }
                        assert!(
                            back[base + plane - 11..base + plane]
                                .iter()
                                .all(|&b| b == 0xcc)
                        );
                    }
                    assert!(tiled == expected, "{d:?} mip {mip} slice {slice}");
                }
            }
        }
    }

    /// Hand-checked: in a 64 KiB `D` block of 4-byte elements, x bits go to
    /// address bits 2, 3, 6, 9, 11, 13, 15 and y bits to 4, 5, 7, 8, 10, 12,
    /// 14; a 4 KiB `S` block of 16-byte elements is 16x16 with y first.
    #[test]
    fn hand_checked_addresses() {
        let l = Layout::new(&desc(128, 128, 1, 4, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 2));
        assert_eq!(l.offset(0, 4, 0, 0), Ok(1 << 6));
        assert_eq!(l.offset(0, 0, 4, 0), Ok(1 << 7));
        assert_eq!(l.offset(0, 0, 8, 0), Ok(1 << 8));
        assert_eq!(l.offset(0, 64, 64, 0), Ok((1 << 15) | (1 << 14)));
        let l = Layout::new(&desc(32, 32, 1, 16, Swizzle::SW_4KB_S)).unwrap();
        assert_eq!(l.block, [16, 16, 1]);
        assert_eq!(l.offset(0, 0, 1, 0), Ok(1 << 4));
        assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 6));
        // Blocks row by row: (16, 0) is the second block, (0, 16) the third.
        assert_eq!(l.offset(0, 16, 0, 0), Ok(4096));
        assert_eq!(l.offset(0, 0, 16, 0), Ok(8192));
    }

    #[test]
    fn layouts_share_identical_swizzle_tables() {
        for (swizzle, kind, dimension, block_log2) in [
            (Swizzle::SW_256B_S, 0, Dimension::Tex2d, 8),
            (Swizzle::SW_256B_D, 1, Dimension::Tex2d, 8),
            (Swizzle::SW_4KB_S, 0, Dimension::Tex2d, 12),
            (Swizzle::SW_4KB_D, 1, Dimension::Tex2d, 12),
            (Swizzle::SW_64KB_S, 0, Dimension::Tex2d, 16),
            (Swizzle::SW_64KB_D, 1, Dimension::Tex2d, 16),
            (Swizzle::SW_4KB_S, 2, Dimension::Tex3d, 12),
            (Swizzle::SW_64KB_S, 2, Dimension::Tex3d, 16),
        ] {
            for element_log2 in 0..5 {
                let d = Desc {
                    dimension,
                    depth: 8,
                    ..desc(128, 96, 7, 1 << element_log2, swizzle)
                };
                let first = Layout::new(&d).unwrap();
                let second = Layout::new(&Desc {
                    width: 32,
                    height: 24,
                    mips: 3,
                    depth: 1,
                    ..d
                })
                .unwrap();
                let expected = pattern(kind, element_log2, block_log2).map(|bits| spread(&bits).into_boxed_slice());
                assert_eq!(first.axes(), &expected);
                assert!(std::ptr::eq(first.axes(), second.axes()));
                assert!(std::ptr::eq(first.axes(), first.clone().axes()));
            }
        }
    }

    /// A 256x256 BC7 chain in 64 KiB `D`: one tail block holding mips 1-8,
    /// then mip 0; mip 1 sits at x = 32 elements, 32 KiB into the tail.
    #[test]
    fn mip_tail_comes_first() {
        let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.first_tail_mip, 1);
        assert_eq!(l.size, 2 * 65536);
        assert_eq!(l.mips[0].offset, 65536);
        assert_eq!(
            l.mips[1].tail,
            Some(Tail {
                offset: 32768,
                x: 32,
                y: 0
            })
        );
        assert_eq!(l.offset(1, 0, 0, 0), Ok(32768));
        // 4 KiB blocks hold fewer tail mips: 16x16 BC7 mips stay outside.
        let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_4KB_S)).unwrap();
        assert_eq!(l.first_tail_mip, 3);
        assert_eq!(l.mips[2].offset, 4096);
        assert_eq!(l.mips[1].offset, 8192);
        assert_eq!(l.mips[0].offset, 8192 + 16384);
    }

    /// A volume deeper than its block keeps its whole chain in the tail when
    /// every mip's width and height fit it (addrlib's `mipChainInTail`): each
    /// depth slab has its own tail block, holding that slab's slices of
    /// every mip. 16x16x64 in 64 KiB `S` blocks of 32x32x16 is four slabs
    /// of one block; mip 1's 32 slices span the first two. Addresses from
    /// addrlib, as in [`layouts_match_addrlib`].
    #[test]
    fn deep_volumes_keep_their_chain_in_each_slabs_tail() {
        let l = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 64,
            ..desc(16, 16, 4, 4, Swizzle::SW_64KB_S)
        })
        .unwrap();
        assert_eq!(l.block, [32, 32, 16]);
        assert_eq!((l.first_tail_mip, l.size), (0, 4 * 65536));
        for (mip, x, y, z, address) in [
            (0, 0, 0, 0, 32768),
            (0, 0, 0, 15, 42128),
            (0, 0, 0, 16, 65536 + 32768),
            (0, 15, 15, 63, 3 * 65536 + 49148),
            (1, 0, 0, 0, 16384),
            (1, 0, 0, 16, 65536 + 16384),
            (1, 0, 0, 31, 65536 + 25744),
            (2, 0, 0, 0, 4096),
            (3, 1, 1, 7, 3740),
        ] {
            let at = l.offset(mip, x, y, z);
            assert_eq!(at, Ok(address), "mip {mip} ({x},{y},{z})");
        }
    }

    /// Layouts as AMD's addrlib computes them (Mesa `src/amd/addrlib` at ed09d38,
    /// `Addr2ComputeSurfaceInfo` and `Addr2ComputeSurfaceAddrFromCoord`,
    /// Navi 21 settings, no pipe-bank XOR): its surface size, its first mip
    /// in the tail (`mipChainInTail` is 0; linear has no tail) and an
    /// FNV-1a hash of the address of every element (mips in order, then
    /// slices, rows and columns; 8 little-endian bytes each). Element sizes
    /// 1-16 bytes, block compression, arrays, mip tails and deep volumes, in
    /// every mode [`Layout::offset`] addresses.
    #[test]
    fn layouts_match_addrlib() {
        use Dimension::{Tex1d, Tex2d, Tex3d};
        #[rustfmt::skip]
        let cases = [
            // mode, dimension, element bytes, texels per element side,
            // [width, height, depth or array], mips,
            //     (size, first tail mip, hash)
            (Swizzle::SW_256B_S, Tex2d, 1, 1, [83, 31, 1], 6,
                (5120, 6, 0x435e_9cad_96ff_dd81)),
            (Swizzle::SW_256B_D, Tex2d, 16, 4, [109, 71, 1], 6,
                (13824, 6, 0xbc2b_b84f_c528_7cb3)),
            (Swizzle::SW_4KB_S, Tex2d, 8, 1, [250, 175, 1], 8,
                (495616, 4, 0x1e87_7240_4dcd_c56e)),
            (Swizzle::SW_4KB_S, Tex2d, 16, 1, [70, 70, 3], 4,
                (479232, 4, 0xf948_6d1d_511c_d75c)),
            (Swizzle::SW_4KB_D, Tex2d, 1, 1, [33, 17, 1], 6,
                (8192, 1, 0xaae1_0e3f_15a1_892e)),
            (Swizzle::SW_64KB_S, Tex2d, 2, 1, [40, 9, 1], 3,
                (65536, 0, 0xf7a3_7fe6_41c2_d565)),
            (Swizzle::SW_64KB_S, Tex2d, 4, 1, [100, 60, 6], 7,
                (786432, 1, 0xe6b7_50a0_b65e_09a3)),
            (Swizzle::SW_64KB_S, Tex2d, 8, 1, [65, 33, 1], 7,
                (131072, 1, 0xdf0a_7ddb_9b93_41ee)),
            (Swizzle::SW_64KB_D, Tex2d, 16, 4, [256, 256, 1], 9,
                (131072, 1, 0xe569_7630_03d8_3e28)),
            (Swizzle::SW_64KB_D, Tex2d, 4, 1, [100, 60, 1], 7,
                (131072, 1, 0xb1db_1641_adaf_77a6)),
            (Swizzle::SW_64KB_D, Tex2d, 1, 1, [255, 129, 2], 8,
                (262144, 1, 0xd706_42f5_9a01_5115)),
            (Swizzle::LINEAR, Tex2d, 4, 1, [30, 20, 1], 5,
                (10240, 5, 0x819a_9c12_81e6_40f2)),
            (Swizzle::LINEAR, Tex2d, 2, 1, [17, 9, 3], 5,
                (15360, 5, 0xbf1a_74f1_7803_df62)),
            (Swizzle::LINEAR, Tex1d, 4, 1, [1000, 1, 1], 10,
                (9216, 10, 0xd37e_f9ac_a5de_cab4)),
            (Swizzle::SW_4KB_S, Tex3d, 4, 1, [64, 32, 16], 7,
                (188416, 3, 0xf06b_d42a_7183_90e6)),
            (Swizzle::SW_4KB_S, Tex3d, 4, 1, [4, 4, 16], 5,
                (8192, 0, 0xbf87_001b_ad72_d375)),
            (Swizzle::SW_4KB_S, Tex3d, 1, 1, [1, 1, 17], 2,
                (8192, 0, 0xcdf4_4ee3_33e5_e03d)),
            (Swizzle::SW_64KB_S, Tex3d, 4, 1, [16, 16, 64], 4,
                (262144, 0, 0x5d1a_a7af_c371_e8e5)),
            (Swizzle::SW_64KB_S, Tex3d, 1, 1, [8, 8, 128], 4,
                (262144, 0, 0x8fec_f010_6542_6225)),
            (Swizzle::SW_64KB_S, Tex3d, 16, 1, [33, 17, 40], 6,
                (1966080, 3, 0xec9c_fd44_b89c_2fd5)),
            (Swizzle::LINEAR, Tex3d, 4, 1, [9, 7, 5], 3,
                (16640, 3, 0x6d5b_351d_4a3d_7b5a)),
        ];
        for (swizzle, dimension, element_bytes, block, extent, mips, expected) in cases {
            let [width, height, depth] = extent;
            let d = Desc {
                dimension,
                width,
                height,
                depth,
                mips,
                element_bytes,
                block,
                samples: 1,
                swizzle,
            };
            let l = Layout::new(&d).unwrap();
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for (mip, m) in (0..).zip(&l.mips) {
                let slices = if dimension == Tex3d { m.depth } else { depth };
                for z in 0..slices {
                    for y in 0..m.height {
                        for x in 0..m.width {
                            for byte in l.offset(mip, x, y, z).unwrap().to_le_bytes() {
                                h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
                            }
                        }
                    }
                }
            }
            assert_eq!((l.size, l.first_tail_mip, h), expected, "{d:?}");
        }
    }

    /// The smaller mips lie first: they are read from the memory that holds
    /// them alone, as from the whole texture's.
    #[test]
    fn smaller_mips_need_only_the_start_of_the_texture() {
        for swizzle in [Swizzle::SW_4KB_S, Swizzle(9)] {
            let l = Layout::new(&Desc { block: 4, ..desc(1024, 1024, 9, 8, swizzle) }).unwrap();
            assert_eq!(l.bytes_from(0), l.size);
            let needs: Vec<u64> = (0..9).map(|mip| l.bytes_from(mip)).collect();
            assert!(needs.windows(2).all(|w| w[0] >= w[1]), "{needs:?}");
            assert!(needs[3] * 4 < l.size, "{needs:?}");
            let tiled: Vec<u8> = (0..l.size).map(|i| ((i * 7) >> 3) as u8).collect();
            for mip in 1..9 {
                let m = l.mips[mip as usize];
                let pitch = m.width as usize * 8;
                let read = |tiled: &[u8]| {
                    let mut linear = vec![0; pitch * m.height as usize];
                    l.detile(tiled, mip, 0, &mut linear, pitch, pitch * m.height as usize).map(|()| linear)
                };
                let len = l.bytes_from(mip) as usize;
                assert_eq!(read(&tiled[..len]), read(&tiled));
                assert_eq!(read(&tiled[..len - 1]), Err(Error::TooSmall));
            }
        }
        // Slices each hold their chain: the whole texture.
        let l = Layout::new(&Desc { depth: 2, block: 4, ..desc(1024, 1024, 9, 8, Swizzle::SW_4KB_S) }).unwrap();
        assert_eq!(l.bytes_from(4), l.size);
    }

    #[test]
    fn depth_stencil_is_two_planes() {
        let t = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 1920,
            height: 1080,
            depth_or_array: 1,
            mips: 1,
            format: 20,
            samples: 1,
            swizzle: Swizzle::SW_64KB_Z_X,
        })
        .unwrap();
        assert_eq!(t.planes.len(), 2);
        // 4-byte depth in 128x128 blocks, 1-byte stencil in 256x256 blocks.
        assert_eq!(t.planes[0].layout.size, 1920 * 1152 * 4);
        assert_eq!(t.planes[1].offset, t.planes[0].layout.size);
        assert_eq!(t.planes[1].layout.size, 2048 * 1280);
        assert!(!t.planes[0].layout.addressable());
    }

    #[test]
    fn texture_copies_reject_overflowing_pitches() {
        let layout = Layout::new(&desc(4, 2, 1, 4, Swizzle::LINEAR)).unwrap();
        let mut tiled = vec![0; layout.size as usize];
        let mut linear = [0; 32];
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, usize::MAX, 0),
            Err(Error::TooSmall)
        );
        assert_eq!(
            layout.tile(&mut tiled, 0, 0, &linear, usize::MAX, 0),
            Err(Error::TooSmall)
        );
    }

    #[test]
    fn copy_errors_precede_writes_in_both_directions() {
        for (swizzle, samples, mip, slice, error) in [
            (Swizzle::SW_64KB_D_X, 1, 0, 0, Error::Unsupported),
            (Swizzle::SW_64KB_S_X, 1, 0, 0, Error::Unsupported),
            (Swizzle::SW_64KB_S_T, 1, 0, 0, Error::Unsupported),
            (Swizzle::SW_64KB_D, 2, 0, 0, Error::Unsupported),
            (Swizzle::SW_64KB_D_X, 1, 1, 0, Error::Invalid),
            (Swizzle::SW_64KB_S_X, 1, 0, 1, Error::Invalid),
            (Swizzle::SW_64KB_D, 1, 0, 0, Error::TooSmall),
        ] {
            let l = Layout::new(&Desc {
                samples,
                ..desc(17, 9, 1, 16, swizzle)
            })
            .unwrap();
            let mut tiled = [0xac];
            let mut linear = [0xdc];
            assert_eq!(l.tile(&mut tiled, mip, slice, &linear, 0, 0), Err(error));
            assert_eq!(l.detile(&tiled, mip, slice, &mut linear, 0, 0), Err(error));
            assert_eq!((tiled, linear), ([0xac], [0xdc]));
        }
        let l = volume_pitch_layout(Swizzle::SW_4KB_S);
        assert_eq!(l.tile(&mut [], 0, 1, &[], 0, 0), Err(Error::Invalid));
        assert_eq!(l.detile(&[], 0, 1, &mut [], 0, 0), Err(Error::Invalid));
    }

    fn volume_pitch_layout(swizzle: Swizzle) -> Layout {
        Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 2,
            ..desc(4, 2, 1, 4, swizzle)
        })
        .unwrap()
    }

    #[test]
    fn depth_pitch_rejects_overlapping_detile() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);
            let tiled = vec![0x42; l.size as usize];
            let mut linear = [0xcc; 72];

            for pitch in [0, 16, 35] {
                assert_eq!(
                    l.detile(&tiled, 0, 0, &mut linear, 20, pitch),
                    Err(Error::TooSmall),
                    "{swizzle:?}, pitch {pitch}"
                );

                assert_eq!(linear, [0xcc; 72]);
            }
        }
    }

    #[test]
    fn depth_pitch_rejects_overlapping_tile() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);
            let mut tiled = vec![0xcc; l.size as usize];
            let linear = [0x42; 72];

            for pitch in [0, 16, 35] {
                assert_eq!(
                    l.tile(&mut tiled, 0, 0, &linear, 20, pitch),
                    Err(Error::TooSmall),
                    "{swizzle:?}, pitch {pitch}"
                );

                assert!(tiled.iter().all(|&b| b == 0xcc));
            }
        }
    }

    #[test]
    fn depth_pitch_accepts_exact_and_padded_slices() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);

            for pitch in [36usize, 40, 64] {
                let len = pitch + 36;
                let mut tiled = vec![0; l.size as usize];

                let linear: Vec<u8> = (0..len).map(|i| i as u8).collect();

                let mut back = vec![0xcc; len];

                l.tile(&mut tiled, 0, 0, &linear, 20, pitch).unwrap();

                l.detile(&tiled, 0, 0, &mut back, 20, pitch).unwrap();

                for z in 0..2 {
                    for y in 0..2 {
                        let start = z * pitch + y * 20;

                        assert_eq!(back[start..start + 16], linear[start..start + 16]);
                    }
                }
            }
        }
    }

    #[test]
    fn volume_copy_rejects_overflowing_depth_pitch() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 3,
            ..desc(4, 2, 1, 4, Swizzle::LINEAR)
        })
        .unwrap();
        let tiled = vec![0; layout.size as usize];
        let mut linear = [0; 96];
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, 16, usize::MAX),
            Err(Error::TooSmall)
        );
    }

    #[test]
    fn bad_descriptions_and_buffers_are_refused() {
        assert_eq!(
            Layout::new(&desc(0, 4, 1, 4, Swizzle::SW_4KB_S)),
            Err(Error::Invalid)
        );
        assert_eq!(
            Layout::new(&desc(4, 4, 1, 12, Swizzle::SW_4KB_S)),
            Err(Error::Invalid)
        );
        assert_eq!(
            Layout::new(&desc(4, 4, 1, 4, Swizzle(3))),
            Err(Error::Invalid)
        );
        let l = Layout::new(&desc(64, 64, 1, 4, Swizzle::SW_4KB_S)).unwrap();
        let mut out = vec![0; 64 * 64 * 4];
        assert_eq!(
            l.detile(&[0; 100], 0, 0, &mut out, 256, 0),
            Err(Error::TooSmall)
        );
        assert_eq!(l.offset(0, 64, 0, 0), Err(Error::Invalid));
    }

    /// mac (`set_microtiles`):
    /// whole micro tiles detile every subresource as the row walk does, byte
    /// for byte, in every thin mode, element size, mip (tail ones walked)
    /// and array slice; and they take the mips made of whole micro tiles.
    #[test]
    fn whole_micro_tiles_detile_as_the_row_walk_does() {
        let swizzles = [
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ];
        for (width, height) in [(128, 96), (64, 64), (73, 39), (512, 32)] {
            for swizzle in swizzles {
                for n in [1, 2, 4, 8, 16] {
                    let l = Layout::new(&Desc { depth: 2, ..desc(width, height, 7, n, swizzle) }).unwrap();
                    let tiled: Vec<u8> =
                        (0..l.size as usize).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
                    let n = n as usize;
                    let mut whole = 0;
                    for slice in 0..2 {
                        for mip in 0..l.mips.len() as u32 {
                            let m = &l.mips[mip as usize];
                            let pitch = m.width as usize * n + 3;
                            let len = pitch * m.height as usize;
                            let detiled = |micro: bool| {
                                TEST_MICROTILES.set(Some(micro));
                                let mut linear = vec![0xa5u8; len];
                                l.detile(&tiled, mip, slice, &mut linear, pitch, len).unwrap();
                                TEST_MICROTILES.set(None);
                                linear
                            };
                            let (walked, tiles) = (detiled(false), detiled(true));
                            assert!(walked == tiles, "{width}x{height} {swizzle:?} {n} B mip {mip} slice {slice}");
                            let mut scratch = vec![0u8; len];
                            whole += usize::from(l.detile_microtiles(&tiled, &mut scratch, m, slice, pitch));
                        }
                    }
                    if width % 16 == 0 && height % 16 == 0 && l.mips[0].tail.is_none() {
                        assert!(whole >= 2, "{width}x{height} {swizzle:?} {n} B: mip 0 of each slice by whole tiles");
                    }
                }
            }
        }
    }

    // Tests of the macro-tile copies.

    fn desc3(
        dimension: Dimension,
        [width, height, depth]: [u32; 3],
        mips: u32,
        element_bytes: u32,
        block: u32,
        swizzle: Swizzle,
    ) -> Desc {
        Desc {
            dimension,
            width,
            height,
            depth,
            mips,
            element_bytes,
            block,
            samples: 1,
            swizzle,
        }
    }

    fn fill_pattern(buf: &mut [u8], seed: u64) {
        let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
        for chunk in buf.chunks_mut(8) {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let bytes = x.wrapping_mul(0x2545_f491_4f6c_dd1d).to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }

    fn verify_layout(d: Desc, extra_row_pad: usize) {
        let layout = Layout::new(&d).expect("valid layout");
        assert!(layout.addressable());
        let mut tiled = vec![0u8; layout.size as usize];
        fill_pattern(&mut tiled, 0x1234_5678);
        let bpe = d.element_bytes as usize;
        let slices = if d.dimension == Dimension::Tex3d {
            1
        } else {
            layout.slices
        };

        for mip in 0..d.mips {
            let m = &layout.mips[mip as usize];
            let row_bytes = m.width as usize * bpe;
            let row_pitch = (row_bytes + extra_row_pad).next_multiple_of(256);
            let depth_pitch = row_pitch * m.height as usize;
            let linear_len = depth_pitch * m.depth as usize;
            let mut linear = vec![0xAAu8; linear_len];

            for slice in 0..slices {
                linear.fill(0xAA);
                layout
                    .detile(&tiled, mip, slice, &mut linear, row_pitch, depth_pitch)
                    .unwrap();
                let mut retiled = vec![0x5Au8; layout.size as usize];
                layout
                    .tile(&mut retiled, mip, slice, &linear, row_pitch, depth_pitch)
                    .unwrap();

                for z in 0..m.depth {
                    let z_arg = if d.dimension == Dimension::Tex3d {
                        z
                    } else {
                        slice
                    };
                    for y in 0..m.height {
                        for x in 0..m.width {
                            let off = layout.offset(mip, x, y, z_arg).unwrap() as usize;
                            let lin = z as usize * depth_pitch
                                + y as usize * row_pitch
                                + x as usize * bpe;
                            assert_eq!(
                                &linear[lin..lin + bpe],
                                &tiled[off..off + bpe],
                                "detile {d:?} m={mip} ({x},{y},{z})"
                            );
                            assert_eq!(
                                &retiled[off..off + bpe],
                                &tiled[off..off + bpe],
                                "tile {d:?} m={mip} ({x},{y},{z})"
                            );
                        }
                    }
                }

                // Also verify detile on a truncated buffer of exact `bytes_from(mip)` length.
                let min_bytes = layout.bytes_from(mip) as usize;
                if min_bytes < tiled.len() {
                    let mut linear_min = vec![0x55u8; linear_len];
                    layout
                        .detile(
                            &tiled[..min_bytes],
                            mip,
                            slice,
                            &mut linear_min,
                            row_pitch,
                            depth_pitch,
                        )
                        .unwrap();
                    for z in 0..m.depth {
                        for y in 0..m.height {
                            let row = z as usize * depth_pitch + y as usize * row_pitch;
                            assert_eq!(
                                &linear_min[row..row + row_bytes],
                                &linear[row..row + row_bytes]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn detile_and_tile_match_offset_across_2d_swizzles_sizes_and_mips() {
        let swizzles = [
            Swizzle::LINEAR,
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ];
        // Power-of-two, odd, non-block-aligned, partial/multi macro-tiles, and mip tails.
        let shapes: &[(u32, u32, u32, u32)] = &[
            (1, 1, 1, 1),
            (3, 5, 1, 1),
            (13, 7, 1, 4),
            (65, 67, 1, 7),
            (128, 128, 2, 8),
            (260, 132, 1, 5),
        ];
        for swizzle in swizzles {
            for &bpe in &[1u32, 2, 4, 8, 16] {
                let blk = if bpe >= 8 { 4 } else { 1 };
                for &(w, h, depth, mips) in shapes {
                    verify_layout(
                        desc3(
                            Dimension::Tex2d,
                            [w * blk, h * blk, depth],
                            mips,
                            bpe,
                            blk,
                            swizzle,
                        ),
                        0,
                    );
                }
            }
        }
    }

    #[test]
    fn detile_and_tile_match_offset_for_non_minimal_pitch_and_odd_blocks() {
        for swizzle in [
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
        ] {
            for &bpe in &[1u32, 2, 4, 8, 16] {
                verify_layout(
                    desc3(Dimension::Tex2d, [197, 131, 1], 4, bpe, 1, swizzle),
                    512,
                );
            }
        }
    }

    #[test]
    fn detile_and_tile_match_offset_for_3d_thick_and_1d() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S] {
            for &bpe in &[1u32, 2, 4, 8, 16] {
                verify_layout(desc3(Dimension::Tex3d, [35, 19, 19], 4, bpe, 1, swizzle), 0);
            }
        }
        for swizzle in [
            Swizzle::LINEAR,
            Swizzle::SW_256B_S,
            Swizzle::SW_4KB_S,
            Swizzle::SW_64KB_S,
        ] {
            for &bpe in &[1u32, 4, 16] {
                verify_layout(desc3(Dimension::Tex1d, [137, 1, 3], 3, bpe, 1, swizzle), 0);
            }
        }
    }

    #[test]
    fn detile_and_tile_handle_unaligned_slices_and_tight_pitches() {
        let layout = Layout::new(&desc3(
            Dimension::Tex2d,
            [133, 71, 1],
            1,
            4,
            1,
            Swizzle::SW_64KB_S,
        ))
        .unwrap();
        let m = &layout.mips[0];
        let row_pitch = m.width as usize * 4 + 3;
        let depth_pitch = row_pitch * m.height as usize;
        let mut tiled_buf = vec![0u8; layout.size as usize + 3];
        fill_pattern(&mut tiled_buf, 0xABCD_EF01);
        let tiled = &tiled_buf[1..1 + layout.size as usize];
        let mut linear_buf = vec![0xEEu8; depth_pitch + 3];
        let linear = &mut linear_buf[1..1 + depth_pitch];
        let mut retiled_buf = vec![0x33u8; layout.size as usize + 3];
        let retiled = &mut retiled_buf[1..1 + layout.size as usize];

        layout
            .detile(tiled, 0, 0, linear, row_pitch, depth_pitch)
            .unwrap();
        layout
            .tile(retiled, 0, 0, linear, row_pitch, depth_pitch)
            .unwrap();
        for y in 0..m.height {
            for x in 0..m.width {
                let off = layout.offset(0, x, y, 0).unwrap() as usize;
                let lin = y as usize * row_pitch + x as usize * 4;
                assert_eq!(&linear[lin..lin + 4], &tiled[off..off + 4]);
                assert_eq!(&retiled[off..off + 4], &tiled[off..off + 4]);
            }
        }
    }

    #[test]
    fn swizzle_tables_select_coalesced_strips_for_all_thin_patterns() {
        for block_idx in 0..3 {
            for elem_log2 in 0..5 {
                assert_eq!(
                    SWIZZLE_TABLES[0][elem_log2][block_idx].strip,
                    StripKind::Rows4x16
                );
            }
            assert_eq!(SWIZZLE_TABLES[1][0][block_idx].strip, StripKind::SingleRow);
            assert_eq!(SWIZZLE_TABLES[1][1][block_idx].strip, StripKind::Rows4x16);
            assert_eq!(SWIZZLE_TABLES[1][2][block_idx].strip, StripKind::Rows4x16);
            assert_eq!(SWIZZLE_TABLES[1][3][block_idx].strip, StripKind::Rows2x16);
            assert_eq!(SWIZZLE_TABLES[1][4][block_idx].strip, StripKind::Rows2x32);
        }
        // Every table a layout can select copies whole runs (`copy_block`
        // has no per-element row path); thick ones copy a row at a time.
        // Thick tables exist for 4 KiB and 64 KiB blocks only.
        for (kind, by_element) in SWIZZLE_TABLES.iter().enumerate() {
            for by_block in by_element {
                for (block_idx, table) in by_block.iter().enumerate() {
                    if kind == 2 && block_idx == 0 {
                        continue;
                    }
                    assert!(
                        matches!(table.run_bytes, 4 | 8 | 16 | 32),
                        "kind {kind} block {block_idx}: run_bytes {}",
                        table.run_bytes
                    );
                    if kind == 2 {
                        assert_eq!(table.strip, StripKind::SingleRow, "thick block {block_idx}");
                    }
                }
            }
        }
    }

    /// A copy by the walk before the macro-tile copies (`Layout::walk_rows`),
    /// the oracle for the macro-tile copies: the old walk itself stays (it
    /// copies the tail mips).
    /// Its addresses come from `Layout::row` and `Layout::column`, whose
    /// tables `layouts_share_identical_swizzle_tables` checks against
    /// `pattern` and `spread`.
    fn old<T>(copy: impl FnOnce() -> T) -> T {
        TEST_OLD_WALK.set(true);
        let result = copy();
        TEST_OLD_WALK.set(false);
        result
    }

    /// Detiles and tiles every mip (and one past the last) of `l` with the
    /// port's walk and the old one, over random pitches, buffer lengths
    /// (exact, one short, whole texture) and slices (one past the last
    /// included), and compares the results and the whole buffers: bytes
    /// outside the subresource and in row padding must stay untouched.
    /// mac: also a random row range of each, into the whole image
    /// (`detile_rows`) and into a band of its own (`detile_rows_band`).
    fn check_against_reference(l: &Layout, rng: &mut Rng) {
        let n = l.desc.element_bytes as usize;
        let slices = if l.desc.dimension == Dimension::Tex3d {
            1
        } else {
            l.slices
        };
        let mut tiled_full = vec![0u8; l.size as usize];
        fill_pattern(&mut tiled_full, rng.next());
        for mip in 0..=l.desc.mips {
            let (width, height, depth) = l
                .mips
                .get(mip as usize)
                .map_or((1, 1, 1), |m| (m.width, m.height, m.depth));
            let bytes = width as usize * n;
            let from = l.bytes_from(mip) as usize;
            for trial in 0..2 {
                let row_pitch = bytes + rng.pick(&[0, 3, 256]);
                let depth_pitch = row_pitch * height as usize + rng.pick(&[0, 5]);
                let need =
                    (depth as usize - 1) * depth_pitch + (height as usize - 1) * row_pitch + bytes;
                // Trial 0 fits; trial 1 may be short or name a missing slice.
                let (linear_len, tiled_len, slice) = if trial == 0 {
                    let slice = rng.below(u64::from(slices)) as u32;
                    (need, rng.pick(&[from, l.size as usize]), slice)
                } else {
                    let slice = rng.below(u64::from(slices) + 1) as u32;
                    let tiled_len = rng.pick(&[from.saturating_sub(1), from, l.size as usize]);
                    (need - rng.pick(&[0, 1]), tiled_len, slice)
                };
                let ctx = format!(
                    "{:?} mip={mip} slice={slice} row_pitch={row_pitch} \
                     depth_pitch={depth_pitch} linear_len={linear_len} tiled_len={tiled_len}",
                    l.desc
                );
                let tiled = &tiled_full[..tiled_len];

                let mut want = vec![0xAAu8; linear_len];
                let mut got = want.clone();
                let want_result = old(|| l.detile(tiled, mip, slice, &mut want, row_pitch, depth_pitch));
                let got_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    l.detile(tiled, mip, slice, &mut got, row_pitch, depth_pitch)
                }))
                .unwrap_or_else(|_| panic!("detile panicked: {ctx}"));
                assert_eq!(got_result, want_result, "detile result: {ctx}");
                assert_same_bytes(&got, &want, &format!("detile bytes: {ctx}"));

                // mac: a row range (now and then one that runs past the mip).
                let r0 = rng.below(u64::from(height) + 1) as u32;
                let r1 = r0 + rng.below(u64::from(height - r0) + 2) as u32;
                let ctx = format!("{ctx} rows={r0}..{r1}");
                let mut want = vec![0xAAu8; linear_len];
                let mut got = want.clone();
                let want_result =
                    old(|| l.detile_rows(tiled, mip, slice, &mut want, row_pitch, depth_pitch, r0..r1));
                let got_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    l.detile_rows(tiled, mip, slice, &mut got, row_pitch, depth_pitch, r0..r1)
                }))
                .unwrap_or_else(|_| panic!("detile_rows panicked: {ctx}"));
                assert_eq!(got_result, want_result, "detile_rows result: {ctx}");
                assert_same_bytes(&got, &want, &format!("detile_rows bytes: {ctx}"));

                let count = (r1.min(height) - r0.min(height)) as usize;
                let band_len = (count.max(1) - 1) * row_pitch + bytes - (linear_len < need) as usize;
                let mut want = vec![0xAAu8; band_len];
                let mut got = want.clone();
                let want_result = old(|| l.detile_rows_band(tiled, mip, slice, &mut want, row_pitch, r0..r1));
                let got_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    l.detile_rows_band(tiled, mip, slice, &mut got, row_pitch, r0..r1)
                }))
                .unwrap_or_else(|_| panic!("detile_rows_band panicked: {ctx}"));
                assert_eq!(got_result, want_result, "detile_rows_band result: {ctx}");
                assert_same_bytes(&got, &want, &format!("detile_rows_band bytes: {ctx}"));

                // mac: `tile` asks for the whole texture's memory, so the
                // fitting trial tiles into all of it.
                let tiled = if trial == 0 { &tiled_full[..] } else { tiled };
                let mut linear = vec![0u8; linear_len];
                fill_pattern(&mut linear, rng.next());
                let mut want = tiled.to_vec();
                let mut got = want.clone();
                let want_result = old(|| l.tile(&mut want, mip, slice, &linear, row_pitch, depth_pitch));
                let got_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    l.tile(&mut got, mip, slice, &linear, row_pitch, depth_pitch)
                }))
                .unwrap_or_else(|_| panic!("tile panicked: {ctx}"));
                assert_eq!(got_result, want_result, "tile result: {ctx}");
                assert_same_bytes(&got, &want, &format!("tile bytes: {ctx}"));
            }
        }
    }

    /// Xorshift64: a seeded, reproducible source of test layouts.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        fn pick<T: Copy>(&mut self, items: &[T]) -> T {
            items[self.below(items.len() as u64) as usize]
        }
    }

    /// Mips in a full chain for the largest side.
    fn full_chain(sides: &[u32]) -> u32 {
        32 - sides.iter().copied().max().unwrap_or(1).leading_zeros()
    }

    /// Any description, valid or not: `Layout::new` sorts them out.
    fn random_desc(rng: &mut Rng) -> Desc {
        let dimension = rng.pick(&[Dimension::Tex1d, Dimension::Tex2d, Dimension::Tex3d]);
        let width = 1 + rng.below(300) as u32;
        let height = match dimension {
            Dimension::Tex1d => 1,
            _ => 1 + rng.below(300) as u32,
        };
        let depth = match dimension {
            Dimension::Tex3d => 1 + rng.below(40) as u32,
            _ => 1 + rng.below(4) as u32,
        };
        let sides: &[u32] = match dimension {
            Dimension::Tex3d => &[width, height, depth],
            _ => &[width, height],
        };
        let mips = 1 + rng.below(u64::from(full_chain(sides))) as u32;
        let samples = if rng.below(16) == 0 {
            rng.pick(&[2, 4])
        } else {
            1
        };
        Desc {
            samples,
            ..desc3(
                dimension,
                [width, height, depth],
                mips,
                rng.pick(&[1, 2, 4, 8, 16]),
                rng.pick(&[1, 4]),
                Swizzle(rng.below(30) as u32),
            )
        }
    }

    /// The first byte where two buffers differ, for a readable failure.
    fn assert_same_bytes(got: &[u8], want: &[u8], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        if got == want {
            return;
        }
        if let Some(at) = got.iter().zip(want).position(|(a, b)| a != b) {
            panic!(
                "{what}: first difference at byte {at}: got {:#04x}, want {:#04x}",
                got[at], want[at]
            );
        }
    }

    #[test]
    fn detile_and_tile_match_reference_walk() {
        const SHAPES_2D: [[u32; 2]; 10] = [
            [1, 1],
            [2, 3],
            [15, 17],
            [16, 16],
            [17, 4],
            [255, 257],
            [256, 256],
            [257, 129],
            [1024, 4],
            [4, 1024],
        ];
        const SHAPES_3D: [[u32; 3]; 4] = [[1, 1, 1], [8, 8, 8], [33, 17, 9], [64, 32, 33]];
        let mut rng = Rng(0x1716_5eed_d00d_f00d);
        let check = |d: Desc, rng: &mut Rng| match Layout::new(&d) {
            Ok(l) => {
                check_against_reference(&l, rng);
                1
            }
            Err(_) => 0,
        };
        let mut checked = 0;
        for swizzle in [0, 1, 2, 5, 6, 9, 10].map(Swizzle) {
            for element_bytes in [1, 2, 4, 8, 16] {
                for block in [1, 4] {
                    for [w, h] in SHAPES_2D {
                        for mips in [1, full_chain(&[w, h])] {
                            let d = desc3(
                                Dimension::Tex2d,
                                [w, h, 1],
                                mips,
                                element_bytes,
                                block,
                                swizzle,
                            );
                            checked += check(d, &mut rng);
                        }
                    }
                    for shape in SHAPES_3D {
                        for mips in [1, full_chain(&shape)] {
                            let d =
                                desc3(Dimension::Tex3d, shape, mips, element_bytes, block, swizzle);
                            checked += check(d, &mut rng);
                        }
                    }
                }
            }
        }
        // 7 swizzles x 5 sizes x 2 blocks x 10 shapes x 2 chains, plus the
        // 3D shapes of the 3 swizzles 3D textures can use.
        assert_eq!(checked, 7 * 5 * 2 * 10 * 2 + 3 * 5 * 2 * 4 * 2);
        checked = 0;
        for _ in 0..500 {
            let d = random_desc(&mut rng);
            checked += check(d, &mut rng);
        }
        assert!(
            checked > 100,
            "only {checked} random descriptions were valid"
        );
    }
}
