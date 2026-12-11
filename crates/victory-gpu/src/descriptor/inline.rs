//! mac: views named whole in their records
//! (`VICTORY_VIEW_INLINE`; `crate::mac_switches::view_inline`,
//! off by default).
//!
//! A record is the tag and two words, `i` and `generation`. Without the
//! switch both name an entry of the view table (`super::VIEWS`). The title
//! writes some 14,000 constant buffer views a frame, each at the address its
//! constants have that frame, and nothing releases a view without a
//! resource object, so the table and its index grow for the run (measured:
//! 2.45 million entries, 1 GB after four minutes; elsewhere ~0.28 GB a
//! minute, and ~40 ms a frame of waits for the table's lock, which every
//! new view takes alone). With the switch the top two bits of `generation`
//! say what the other 62 bits are: [`CONSTANT`], a constant buffer view,
//! whole; [`PLACED`] (`=all` only), a view of placed memory: its address and
//! the number of its shape (the view without its address: as many as the
//! title has kinds of textures and buffers, however often it moves them).
//! Table generations stay below those bits ([`GENERATIONS`]). Records of
//! either kind never go stale: they name no resource object.

// The readers are Windows and test code (`super::view_at`, the heap sync).
#![cfg_attr(not(any(windows, test)), allow(dead_code))]

use super::View;

/// Where the kind sits in a record's `generation` word.
pub(super) const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
pub(super) const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
/// A constant buffer view, whole.
pub(super) const CONSTANT: u32 = 1;
/// A view of placed memory: its address and shape number.
pub(super) const PLACED: u32 = 2;
/// `VICTORY_MIPS_ON_CARD`: a view of a mip handle
/// (`crate::mips`), whose bit 62 a placed record's 40 address bits cannot
/// hold: the handle's generation and index where a placed view has its
/// address (`crate::mips::to_record`), and the shape number. Named whole
/// whatever `VICTORY_VIEW_INLINE` says: nothing would release its table
/// entry, and every handle is another view.
pub(super) const MIP: u32 = 3;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// The shapes of placed views named whole, and where each is. A lock of its
/// own: nearly every placed view has a shape seen before, so it is taken
/// shared, apart from the table's.
struct Shapes {
    list: Vec<Shape>,
    index: std::collections::BTreeMap<Shape, u32>,
}

static SHAPE_TABLE: std::sync::RwLock<Shapes> =
    std::sync::RwLock::new(Shapes { list: Vec::new(), index: std::collections::BTreeMap::new() });

/// The kind a record's `generation` word says (0: a table entry).
pub(super) fn kind(generation: u32) -> u32 {
    generation >> KIND_SHIFT
}

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// `VICTORY_VIEW_SHAPE_PADDING=0` leaves the padding words of a shape as the title had them
/// (as until 10 December 2026: see [`shape_of`]).
fn padding_cleared() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VICTORY_VIEW_SHAPE_PADDING").is_ok_and(|v| v.trim() == "0"))
}

/// A placed view's shape and its address.
///
/// mac (10 December 2026): the words of the two descriptions that are padding between their
/// fields are 0 in the shape. The title fills its descriptions field by field on its stack, so
/// those words hold whatever was there: nearly every view of a buffer was a shape of its own
/// (2.36 million shapes after six minutes of walking, 232 bytes each in the list and the index,
/// and past [`SHAPES`] every such view an entry of the view table, which nothing releases).
/// The padding: word 1 of the resource description (after its dimension, before the 8-byte
/// alignment) and its last word (after the flags); word 3 of a shader view's description
/// (before its union, which holds 8-byte fields); word 9 of a buffer view's (after the flags of
/// the buffer member, the union's other members reach further). Nothing reads them: the view's
/// first ten words are taken as the D3D12 structure wherever they are used.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    let mut resource = *resource;
    if padding_cleared() {
        (resource[1], resource[13]) = (0, 0);
        if !unordered {
            rest[3] = 0;
        }
        // The view dimension: buffer (1) for shader and unordered views alike.
        if rest[1] == 1 {
            rest[9] = 0;
        }
    }
    ((unordered, resource, rest), u64::from(desc[10]) | u64::from(desc[11]) << 32)
}

/// The number of `shape`, a new one if it is not there yet; `None` when the
/// shapes are full (the view is then a table entry).
fn shape_number(shape: Shape) -> Option<u32> {
    if let Some(&at) = SHAPE_TABLE.read().unwrap_or_else(|e| e.into_inner()).index.get(&shape) {
        return Some(at);
    }
    let mut shapes = SHAPE_TABLE.write().unwrap_or_else(|e| e.into_inner());
    if let Some(&at) = shapes.index.get(&shape) {
        return Some(at);
    }
    if shapes.list.len() >= SHAPES {
        return None;
    }
    let at = shapes.list.len() as u32;
    // `VICTORY_HEAP_PROFILE`: what a new shape is, at each doubling of their number.
    if crate::heapprof::on() && at >= 1024 && at.is_power_of_two() {
        tracing::info!("heap profile: placed shape {at}: unordered {}, resource {:x?}, view {:x?}", shape.0, shape.1, shape.2);
    }
    shapes.list.push(shape);
    shapes.index.insert(shape, at);
    Some(at)
}

/// The record words that name `view` whole, if `placed` (`=all`) allows its
/// kind and it fits; `None`: the view is a table entry, as without the
/// switch.
pub(super) fn words(view: &View, placed: bool) -> Option<[u32; 2]> {
    match view {
        View::Constant(address, size) => constant_words(*address, *size),
        View::Placed(unordered, resource, desc) if crate::mips::is_handle(u64::from(desc[11]) << 32) => {
            let (shape, handle) = shape_of(*unordered, resource, desc);
            let shape = shape_number(shape)?;
            Some(kind_words(MIP, u64::from(shape) << PLACED_ADDRESS_BITS | crate::mips::to_record(handle)))
        }
        View::Placed(unordered, resource, desc) if placed => {
            let (shape, address) = shape_of(*unordered, resource, desc);
            if address >> PLACED_ADDRESS_BITS != 0 {
                return None;
            }
            let shape = shape_number(shape)?;
            Some(kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address))
        }
        _ => None,
    }
}

/// The view the record words `i` and `generation` of kind [`CONSTANT`] or
/// [`PLACED`] name; `None` for another kind, or a shape not made here.
pub(super) fn view_of(i: u32, generation: u32) -> Option<View> {
    match kind(generation) {
        CONSTANT => Some(constant_of(i, generation)),
        kind @ (PLACED | MIP) => {
            let payload = payload(i, generation);
            let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
            let address = if kind == MIP { crate::mips::from_record(address) } else { address };
            let shapes = SHAPE_TABLE.read().unwrap_or_else(|e| e.into_inner());
            let &(unordered, resource, rest) = shapes.list.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
            let mut desc = [0u32; 16];
            desc[..10].copy_from_slice(&rest[..10]);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            desc[12..].copy_from_slice(&rest[10..]);
            Some(View::Placed(unordered, resource, desc))
        }
        _ => None,
    }
}

/// Whether the record words of an inline kind name a view (what
/// [`view_of`] would find): constant views always, placed views when their
/// shape is there.
pub(super) fn current(i: u32, generation: u32) -> bool {
    match kind(generation) {
        CONSTANT => true,
        PLACED | MIP => {
            let shape = (payload(i, generation) >> PLACED_ADDRESS_BITS) as usize;
            shape < SHAPE_TABLE.read().unwrap_or_else(|e| e.into_inner()).list.len()
        }
        _ => false,
    }
}

/// The shapes of placed views kept (for the views line).
#[cfg(windows)]
pub(super) fn shapes() -> usize {
    SHAPE_TABLE.read().unwrap_or_else(|e| e.into_inner()).list.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes up
    /// to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(kind(generation), CONSTANT);
                assert!(current(i, generation));
                assert_eq!(view_of(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// Placed views are named whole only with `=all`; one shape stands for
    /// the views alike at any address below 1 TiB, unordered ones are
    /// another; memory past 1 TiB is a table entry.
    #[test]
    fn placed_views_share_a_shape() {
        let mut resource: [u32; 14] = std::array::from_fn(|k| 0x5ee1_0000 + k as u32);
        (resource[1], resource[13]) = (0, 0);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a71_0000 + k as u32);
        desc[3] = 0;
        let view = |unordered, desc: [u32; 16]| View::Placed(unordered, resource, desc);
        // (An address of title memory: the made-up word 11 had bit 62, a mip handle's.)
        (desc[10], desc[11]) = (0x4940_0000, 0xd);
        assert_eq!(words(&view(false, desc), false), None, "not without =all");
        let mut seen = None;
        for n in 0..1000u64 {
            let address = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            let [i, generation] = words(&view(false, desc), true).expect("fits");
            assert_eq!(kind(generation), PLACED);
            assert!(current(i, generation));
            assert_eq!(view_of(i, generation), Some(view(false, desc)));
            let shape = payload(i, generation) >> PLACED_ADDRESS_BITS;
            assert_eq!(*seen.get_or_insert(shape), shape, "one shape");
        }
        let [i, generation] = words(&view(true, desc), true).expect("fits");
        assert_ne!(payload(i, generation) >> PLACED_ADDRESS_BITS, seen.unwrap(), "unordered: another shape");
        assert_eq!(view_of(i, generation), Some(view(true, desc)));
        (desc[10], desc[11]) = (0, 0x100);
        assert_eq!(words(&view(false, desc), true), None, "past 1 TiB");
    }

    /// A view of a mip handle is named whole with or without `=all`, in a
    /// kind of its own, and reads back with its handle.
    #[test]
    fn mip_handle_views_are_named_whole() {
        let mut resource: [u32; 14] = std::array::from_fn(|k| 0x5ee2_0000 + k as u32);
        (resource[1], resource[13]) = (0, 0);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a72_0000 + k as u32);
        desc[3] = 0;
        // Generation 0x1234, index 0x56_789a.
        let handle = crate::mips::HANDLE | 0x1234 << 24 | 0x56_789a;
        (desc[10], desc[11]) = (handle as u32, (handle >> 32) as u32);
        for all in [false, true] {
            let view = View::Placed(false, resource, desc);
            let [i, generation] = words(&view, all).expect("fits");
            assert_eq!(kind(generation), MIP);
            assert!(current(i, generation));
            assert_eq!(view_of(i, generation), Some(view));
        }
        // Another handle of the same shape: other words, the same shape.
        let other = handle + 1;
        let [i, generation] = words(&View::Placed(false, resource, desc), true).expect("fits");
        (desc[10], desc[11]) = (other as u32, (other >> 32) as u32);
        let [j, generation_j] = words(&View::Placed(false, resource, desc), true).expect("fits");
        assert_ne!((i, generation), (j, generation_j));
        assert_eq!(payload(i, generation) >> PLACED_ADDRESS_BITS, payload(j, generation_j) >> PLACED_ADDRESS_BITS);
    }

    /// Other views are never named whole, and a table record's words read
    /// as no inline kind.
    #[test]
    fn other_views_stay_entries() {
        assert_eq!(words(&View::Shader(0x1000, None), true), None);
        assert_eq!(words(&View::Sampler([1; 13]), true), None);
        assert_eq!(kind(GENERATIONS), 0);
        assert!(!current(5, 1));
        assert_eq!(view_of(5, 1), None);
    }

    /// The padding words of the two descriptions are no part of a shape: views alike but for what
    /// the title's stack left in them are one shape, and read back with those words 0. A texture
    /// view's word 9 is a field of its union and stays.
    #[test]
    fn padding_is_no_part_of_a_shape() {
        let shape = |unordered: bool, resource: [u32; 14], desc: [u32; 16]| {
            let [i, generation] = words(&View::Placed(unordered, resource, desc), true).expect("fits");
            (payload(i, generation) >> PLACED_ADDRESS_BITS, view_of(i, generation))
        };
        // A buffer and a view of it (dimension 1), at an address of title memory.
        let mut resource: [u32; 14] = [1, 0, 0, 0, 0x5ee3_0044, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        let mut desc: [u32; 16] = [0x27, 1, 0x1688, 0, 0, 0, 0x11, 0, 1, 0, 0x4950_0000, 0xd, 0x16, 0, 0, 0];
        let (clean, back) = shape(false, resource, desc);
        assert_eq!(back, Some(View::Placed(false, resource, desc)));
        let (plain_resource, plain_desc) = (resource, desc);
        (resource[1], resource[13], desc[3], desc[9]) = (0x3d77_27ff, 0x0af0_6950, 0x3b80_0000, 0x3d5c_9fff);
        let (dirty, back) = shape(false, resource, desc);
        assert_eq!(dirty, clean, "one shape whatever the padding holds");
        assert_eq!(back, Some(View::Placed(false, plain_resource, plain_desc)));
        // An unordered view's word 3 is the high half of its first element.
        let (first, _) = shape(true, plain_resource, plain_desc);
        let mut other = plain_desc;
        other[3] = 1;
        assert_ne!(shape(true, plain_resource, other).0, first);
        // A texture view (dimension 4): word 9 is kept.
        let mut texture = plain_desc;
        texture[1] = 4;
        let (a, _) = shape(false, plain_resource, texture);
        texture[9] = 7;
        assert_ne!(shape(false, plain_resource, texture).0, a);
    }
}
