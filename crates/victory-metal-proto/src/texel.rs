//! Typed buffers as Metal texture buffers (`VICTORY_METAL_TYPED=1`,
//! ottco-dev#29): the pure part, shared by both sides.
//!
//! Metal Shader Converter reads a typed buffer view (`Buffer<T>`,
//! `RWBuffer<T>`) through an `MTLTextureTypeTextureBuffer` view of the
//! buffer. Metal wants that view's offset aligned to
//! `minimumTextureBufferAlignmentForPixelFormat` (16 bytes on Apple GPUs),
//! and the converter ignores the misalignment field of the entry's
//! metadata (docs/metal/BINDING_SYNC.md section 8). So a view whose start
//! is not aligned is folded: the Metal view starts at the aligned offset
//! below, and its width is the misalignment plus the elements, in elements;
//! a shader has to add the misalignment to every index and take it off
//! `GetDimensions` (the emitter's typed accesses do, `Options::typed_gap`,
//! from the view-stride table's gap bits). Without
//! `VICTORY_METAL_TYPED_FOLD=1` only views that need no fold are served.

/// A D3D12 typed buffer format as Metal has it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    /// `MTLPixelFormat`.
    pub metal: u32,
    /// Bytes per element.
    pub bytes: u32,
}

/// The `MTLPixelFormat` and element size of a `DXGI_FORMAT` a typed buffer
/// view can have, `None` for the rest: typeless formats (a view names its
/// own), block formats and sRGB (Metal's texture buffers take neither),
/// three-channel 32-bit formats (macOS 27 adds them for SRVs only, and our
/// emitter reads those raw), and formats with no Metal pixel format.
pub fn format(dxgi: u32) -> Option<Format> {
    let (metal, bytes) = match dxgi {
        // R32G32B32A32 float, uint, sint.
        2 => (125, 16),
        3 => (123, 16),
        4 => (124, 16),
        // R16G16B16A16 float, unorm, uint, snorm, sint.
        10 => (115, 8),
        11 => (110, 8),
        12 => (113, 8),
        13 => (112, 8),
        14 => (114, 8),
        // R32G32 float, uint, sint.
        16 => (105, 8),
        17 => (103, 8),
        18 => (104, 8),
        // R10G10B10A2 unorm, uint; R11G11B10 float.
        24 => (90, 4),
        25 => (91, 4),
        26 => (92, 4),
        // R8G8B8A8 unorm, uint, snorm, sint.
        28 => (70, 4),
        30 => (73, 4),
        31 => (72, 4),
        32 => (74, 4),
        // R16G16 float, unorm, uint, snorm, sint.
        34 => (65, 4),
        35 => (60, 4),
        36 => (63, 4),
        37 => (62, 4),
        38 => (64, 4),
        // R32 float, uint, sint.
        41 => (55, 4),
        42 => (53, 4),
        43 => (54, 4),
        // R8G8 unorm, uint, snorm, sint.
        49 => (30, 2),
        50 => (33, 2),
        51 => (32, 2),
        52 => (34, 2),
        // R16 float, unorm, uint, snorm, sint.
        54 => (25, 2),
        56 => (20, 2),
        57 => (23, 2),
        58 => (22, 2),
        59 => (24, 2),
        // R8 unorm, uint, snorm, sint.
        61 => (10, 1),
        62 => (13, 1),
        63 => (12, 1),
        64 => (14, 1),
        // R9G9B9E5 shared exponent.
        67 => (93, 4),
        // B8G8R8A8 unorm.
        87 => (80, 4),
        _ => return None,
    };
    Some(Format { metal, bytes })
}

/// A typed view placed on a texture buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fold {
    /// Where the Metal view starts: the view's offset rounded down to the
    /// device's alignment.
    pub offset: u64,
    /// Elements between that start and the view's first element (0: no fold).
    pub misalign: u32,
    /// The Metal view's width in elements: the misalignment and the view's
    /// elements.
    pub width: u32,
}

/// Why a view cannot be placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// No elements, an element of no size or an alignment of none.
    Empty,
    /// The start falls between elements of the aligned grid (an offset that
    /// is not a multiple of the element size).
    Unaligned,
    /// The misalignment does not fit the converter's 8-bit field.
    Misalign,
    /// Wider than the device's texture buffers, or past the buffer's end.
    Range,
}

/// Places a view of `elements` elements of `element` bytes starting at byte
/// `offset` of a buffer of `buffer` bytes, on a device whose texture buffers
/// have `align` bytes of offset alignment and at most `max_width` elements.
pub fn fold(
    offset: u64,
    element: u32,
    elements: u32,
    align: u32,
    max_width: u64,
    buffer: u64,
) -> Result<Fold, Refused> {
    if elements == 0 || element == 0 || align == 0 {
        return Err(Refused::Empty);
    }
    let start = offset - offset % u64::from(align);
    let gap = offset - start;
    if gap % u64::from(element) != 0 {
        return Err(Refused::Unaligned);
    }
    let misalign = gap / u64::from(element);
    if misalign > 0xff {
        return Err(Refused::Misalign);
    }
    let width = misalign + u64::from(elements);
    let end = start
        .checked_add(width * u64::from(element))
        .ok_or(Refused::Range)?;
    if width > max_width || end > buffer {
        return Err(Refused::Range);
    }
    Ok(Fold {
        offset: start,
        misalign: misalign as u32,
        width: width as u32,
    })
}

/// The gap of a view starting at byte `offset` on a grid of `align` bytes,
/// in elements of `element` bytes: what [`fold`] puts in `misalign`, known
/// before the Mac side answers. `None` for a start between elements or a gap
/// past the converter's 8-bit field.
pub fn gap(offset: u64, element: u32, align: u32) -> Option<u32> {
    if element == 0 || align == 0 {
        return None;
    }
    let gap = offset % u64::from(align);
    if gap % u64::from(element) != 0 || gap / u64::from(element) > 0xff {
        return None;
    }
    Some((gap / u64::from(element)) as u32)
}

/// The metadata word of a typed buffer entry: the view's bytes in the low
/// 32 bits, the misalignment in bits 32-39 and the typed bit (the
/// converter's `kIRTypedBufferOffset`).
pub fn metadata(bytes: u64, misalign: u32) -> u64 {
    (bytes & 0xffff_ffff) | u64::from(misalign & 0xff) << 32 | 1 << 63
}

/// The descriptor table entry of a typed buffer view: `gpu` is the address
/// of its first element (raw reads), `resource` the texture buffer view's
/// `gpuResourceID` and `misalign` its gap. With a gap, the converter reads
/// the folded view from its start, so the entry is only the unfinished one
/// (the typed bit, no `textureViewID`: not a written slot) unless
/// `allow_fold` says shaders add the gap themselves.
pub fn entry(gpu: u64, resource: u64, misalign: u32, bytes: u64, allow_fold: bool) -> [u64; 3] {
    if resource == 0 || (misalign != 0 && !allow_fold) {
        return [gpu, 0, metadata(bytes, 0)];
    }
    [gpu, resource, metadata(bytes, misalign)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_have_the_size_of_their_element() {
        assert_eq!(format(2), Some(Format { metal: 125, bytes: 16 }));
        assert_eq!(format(41), Some(Format { metal: 55, bytes: 4 }));
        assert_eq!(format(26), Some(Format { metal: 92, bytes: 4 }));
        // Typeless, sRGB, three-channel, block and unknown formats.
        for f in [0, 1, 5, 6, 39, 29, 91, 71, 98, 999] {
            assert_eq!(format(f), None, "{f}");
        }
    }

    #[test]
    fn aligned_views_need_no_fold() {
        let f = fold(256, 4, 100, 16, 1 << 28, 4096).unwrap();
        assert_eq!(f, Fold { offset: 256, misalign: 0, width: 100 });
    }

    #[test]
    fn the_offset_folds_into_the_width() {
        // 5 floats in: 20 bytes, so the view starts at 16 and one element
        // of the grid comes first.
        let f = fold(20, 4, 10, 16, 1 << 28, 4096).unwrap();
        assert_eq!(f, Fold { offset: 16, misalign: 1, width: 11 });
        // Sixteen-byte elements are always on the grid.
        assert_eq!(fold(48, 16, 3, 16, 1 << 28, 4096).unwrap().misalign, 0);
        // Bytes: up to 15 elements in.
        let f = fold(31, 1, 1, 16, 1 << 28, 4096).unwrap();
        assert_eq!((f.offset, f.misalign, f.width), (16, 15, 16));
    }

    #[test]
    fn views_that_cannot_be_placed_are_refused() {
        assert_eq!(fold(0, 4, 0, 16, 1 << 28, 64), Err(Refused::Empty));
        assert_eq!(fold(0, 0, 4, 16, 1 << 28, 64), Err(Refused::Empty));
        // 2 bytes into a 4-byte-element grid.
        assert_eq!(fold(18, 4, 1, 16, 1 << 28, 64), Err(Refused::Unaligned));
        // Past the buffer, and wider than the device.
        assert_eq!(fold(0, 4, 17, 16, 1 << 28, 64), Err(Refused::Range));
        assert_eq!(fold(0, 4, 8, 16, 4, 64), Err(Refused::Range));
        assert_eq!(fold(u64::MAX - 3, 1, 4, 1, 1 << 28, u64::MAX), Err(Refused::Range));
        // More than 255 elements of gap: 1-byte elements with a 1 KiB grid.
        assert_eq!(fold(300, 1, 1, 1024, 1 << 28, 4096), Err(Refused::Misalign));
    }

    #[test]
    fn the_gap_is_what_the_fold_makes() {
        for (offset, element, align) in [(0, 4, 16), (20, 4, 16), (31, 1, 16), (48, 16, 16), (5, 1, 16), (18, 4, 16)] {
            let by_fold = fold(offset, element, 1, align, 1 << 28, 1 << 20).ok().map(|f| f.misalign);
            assert_eq!(gap(offset, element, align), by_fold, "{offset} {element}");
        }
        assert_eq!(gap(300, 1, 1024), None);
        assert_eq!(gap(0, 0, 16), None);
    }

    #[test]
    fn metadata_carries_the_typed_bit() {
        let m = metadata(0x1_0000_0040, 3);
        assert_eq!(m, 1 << 63 | 3 << 32 | 0x40);
    }

    #[test]
    fn a_folded_view_is_not_a_written_entry_unless_allowed() {
        let t = 1 << 63;
        assert_eq!(entry(0x1000, 7, 0, 64, false), [0x1000, 7, t | 64]);
        assert_eq!(entry(0x1000, 7, 2, 64, false), [0x1000, 0, t | 64]);
        assert_eq!(entry(0x1000, 7, 2, 64, true), [0x1000, 7, t | 2 << 32 | 64]);
        // Metal refused the view.
        assert_eq!(entry(0x1000, 0, 0, 64, true), [0x1000, 0, t | 64]);
    }
}
