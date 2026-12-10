//! Finds, in the title's own mapped image, the AMD-only instructions Rosetta cannot run, so that
//! `crate::insertq` and `crate::clzero` translate them before the title starts:
//!
//! - every SSE4a `insertq` with register operands and immediates, found by decoding each function the
//!   image's exception table (`.pdata`) lists from its start, and the gaps between them (leaf functions
//!   have no entry) from the end of the function before, so only whole instructions count and no bytes
//!   inside another instruction are taken for one;
//! - every CLZERO line-clearing loop, by its 12-byte shape (`clzero`, `add rax, 64`, a compare with a
//!   limit register, and a `jb` back to the `clzero`).
//!
//! Nothing here is particular to one executable. An `insertq` or loop not found still runs: the crash
//! handler emulates it where it traps, one exception each time.

use iced_x86::{Decoder, DecoderOptions, Instruction};
use victory_pe::{ImageInfo, layout::section_flags::MEM_EXECUTE};

/// Size of one `RUNTIME_FUNCTION` entry of the exception table: begin, end and unwind RVAs.
const FUNCTION_ENTRY: usize = 12;

/// Whether `rva` lies in an executable section of `info`.
fn executable(info: &ImageInfo, rva: u32) -> bool {
    info.sections.iter().any(|s| {
        s.characteristics & MEM_EXECUTE != 0 && rva >= s.rva && u64::from(rva) < u64::from(s.rva) + u64::from(s.virtual_size)
    })
}

/// The functions the exception table of `image` (a mapped image, indexed by RVA) lists, as
/// `(begin, end)` RVAs inside executable sections, sorted.
fn functions(image: &[u8], info: &ImageInfo) -> Vec<(u32, u32)> {
    let Some(pdata) = info.sections.iter().find(|s| s.name.trim_end_matches('\0') == ".pdata") else {
        return Vec::new();
    };
    let start = pdata.rva as usize;
    let end = start.saturating_add(pdata.virtual_size as usize).min(image.len());
    let read = |at: usize| image.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let mut out = Vec::new();
    let mut at = start;
    while at + FUNCTION_ENTRY <= end {
        if let (Some(begin), Some(stop)) = (read(at), read(at + 4))
            && begin < stop
            && (stop as usize) <= image.len()
            && executable(info, begin)
        {
            out.push((begin, stop));
        }
        at += FUNCTION_ENTRY;
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// The ranges to decode: each function the exception table lists, and each gap between them in an
/// executable section, from the end of the function before it (an instruction boundary). The gaps hold
/// the padding between functions and leaf functions, which have no entry in the table.
fn ranges(image: &[u8], info: &ImageInfo) -> Vec<(u32, u32)> {
    let listed = functions(image, info);
    let mut out = listed.clone();
    for s in info.sections.iter().filter(|s| s.characteristics & MEM_EXECUTE != 0) {
        let end = (s.rva as usize).saturating_add(s.virtual_size.min(s.file_size) as usize).min(image.len()) as u32;
        let mut covered = s.rva;
        for &(begin, stop) in listed.iter().filter(|(b, _)| *b >= s.rva && *b < end) {
            if begin > covered {
                out.push((covered, begin));
            }
            covered = covered.max(stop);
        }
        if covered < end {
            out.push((covered, end));
        }
    }
    out
}

/// Every `insertq` of `image` that `crate::insertq` translates, as RVAs, sorted.
pub(crate) fn insertq(image: &[u8], info: &ImageInfo) -> Vec<u32> {
    let mut found = Vec::new();
    let mut instruction = Instruction::default();
    for (begin, end) in ranges(image, info) {
        let code = &image[begin as usize..end as usize];
        let mut decoder = Decoder::with_ip(64, code, u64::from(begin), DecoderOptions::NONE);
        while decoder.can_decode() {
            decoder.decode_out(&mut instruction);
            if instruction.is_invalid() {
                continue;
            }
            let at = instruction.ip() as usize;
            if crate::insertq::decode(&image[at..]).is_some_and(|q| q.len == instruction.len()) {
                found.push(at as u32);
            }
        }
    }
    found.sort_unstable();
    found.dedup();
    found
}

/// Every CLZERO line-clearing loop of `image` that `crate::clzero` translates, as RVAs, sorted.
pub(crate) fn clear_loops(image: &[u8], info: &ImageInfo) -> Vec<u32> {
    let mut found = Vec::new();
    for s in info.sections.iter().filter(|s| s.characteristics & MEM_EXECUTE != 0) {
        let start = s.rva as usize;
        let end = start.saturating_add(s.virtual_size.min(s.file_size) as usize).min(image.len());
        for at in start..end.saturating_sub(crate::clzero::LOOP_BYTES - 1) {
            let window: &[u8; crate::clzero::LOOP_BYTES] =
                image[at..at + crate::clzero::LOOP_BYTES].try_into().expect("the window's length");
            if crate::clzero::limit_compare(window).is_some() {
                found.push(at as u32);
            }
        }
    }
    found
}

/// The mapped image at `base` as bytes.
///
/// # Safety
/// `base` must be the loader's mapped image of `info`, before any title thread runs; only its sections
/// are read.
unsafe fn mapped<'a>(base: usize, info: &ImageInfo) -> &'a [u8] {
    // SAFETY: by the caller; the image spans `size_of_image` bytes from `base`.
    unsafe { std::slice::from_raw_parts(base as *const u8, info.size_of_image as usize) }
}

/// Finds and translates every `insertq` in the image at `base`: `(translated, found)`.
pub fn translate_insertq_found(base: usize, info: &ImageInfo) -> (usize, Vec<u32>) {
    // SAFETY: the loader's own mapped image, before the title runs.
    let sites = insertq(unsafe { mapped(base, info) }, info);
    (crate::insertq::translate_insertq(base, info, &sites), sites)
}

/// Finds and translates every CLZERO loop in the image at `base`: `(translated, found)`.
pub fn translate_clear_loops_found(base: usize, info: &ImageInfo) -> (usize, Vec<u32>) {
    // SAFETY: the loader's own mapped image, before the title runs.
    let sites = clear_loops(unsafe { mapped(base, info) }, info);
    (crate::clzero::translate_clear_loops(base, info, &sites), sites)
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_pe::SectionInfo;

    fn section(name: &str, rva: u32, size: u32, characteristics: u32) -> SectionInfo {
        SectionInfo { name: name.to_owned(), rva, virtual_size: size, file_offset: rva, file_size: size, characteristics }
    }

    /// An image with one function at 0x1000: an `insertq`, a `mov` whose immediate holds an
    /// `insertq`'s bytes (which must not count), a CLZERO loop, and its exception table at 0x2000.
    fn image() -> (Vec<u8>, ImageInfo) {
        let mut image = vec![0xccu8; 0x3000];
        let mut code = vec![
            0xf2, 0x0f, 0x78, 0xc1, 0x08, 0x10, // insertq xmm0, xmm1, 8, 16
            0x48, 0xb8, 0xf2, 0x0f, 0x78, 0xc1, 0x08, 0x10, 0x00, 0x00, // mov rax, imm64 (the bytes inside)
        ];
        code.extend([0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc8, 0x72, 0xf4]); // the loop
        code.push(0xc3);
        image[0x1000..0x1000 + code.len()].copy_from_slice(&code);
        // A leaf function after the listed one, with no entry: padding, then an `insertq` and a `ret`.
        image[0x1100..0x1107].copy_from_slice(&[0xf2, 0x41, 0x0f, 0x78, 0xc8, 0x10, 0x00]);
        image[0x1107] = 0xc3;
        let entry = [0x1000u32, 0x1000 + code.len() as u32, 0x2100];
        for (k, v) in entry.iter().enumerate() {
            image[0x2000 + k * 4..0x2000 + k * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let info = ImageInfo {
            machine: 0x8664,
            characteristics: 0,
            timestamp: 0,
            subsystem: 2,
            dll_characteristics: 0,
            image_base: 0x1_4000_0000,
            size_of_image: 0x3000,
            entry_rva: 0x1000,
            stack_reserve: 0,
            stack_commit: 0,
            sections: vec![section(".text", 0x1000, 0x1000, MEM_EXECUTE), section(".pdata", 0x2000, 12, 0)],
            imports: Vec::new(),
            delay_imports: Vec::new(),
            exports: Vec::new(),
            tls: None,
            has_relocations: false,
            has_exception_table: true,
            has_load_config: false,
            codeview: None,
        };
        (image, info)
    }

    #[test]
    fn whole_insertq_instructions_are_found_and_bytes_inside_others_are_not() {
        let (image, info) = image();
        assert_eq!(insertq(&image, &info), [0x1000, 0x1100]);
    }

    #[test]
    fn clear_loops_are_found_by_their_shape() {
        let (image, info) = image();
        assert_eq!(clear_loops(&image, &info), [0x1010]);
    }
}
