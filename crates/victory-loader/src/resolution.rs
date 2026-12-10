//! The title's output size, set by the layer: `VICTORY_OUTPUT=<w>x<h>`, one of
//! the title's display modes. Off unless set. Its places in the title's code
//! come from the title profile's `[resolution]` (`victory_game::profile::Resolution`),
//! else from [`built_in`]; every place is compared before anything is written.
//!
//! The title reads its output size from its saved settings and hands it to its
//! screen size in one block of code (`output`): it compares the saved width
//! with the screen's, and either calls the screen size's setter with the saved
//! size, or, when the size changed, calls the setter and then a function that
//! answers a change of height. On the Series S profile the saved size does not
//! decide the output (a smaller one saved stayed 1920x1080), so that block is
//! rewritten: write the size asked for into the settings, then the title's own
//! path for a changed size (the setter, and the height's function if the
//! height differs). Everything that reads the settings after it sees the same
//! size, and the title renders two thirds of it a side as before.
//!
//! Two more places change with it, all three written together or none:
//! - `pool_check`: after the back buffers are made in their pool the title
//!   stops (`int3`) unless less than 2 MB of the pool is left over; a smaller
//!   output leaves more, so the check's `jbe` becomes a `jmp` over it.
//! - `divide`: an upscaler's divide by a count that a smaller output can make
//!   zero (an integer divide by zero stops the title). It becomes a call to a
//!   guard written into unused `int3` padding (`padding`): the same divide,
//!   by 1 where the count is 0. The caller uses the remainder only; the guard
//!   uses `ecx`, which the caller does not read after the divide.
//!
//! Nothing here is a constant of the title's: the settings' fields and the
//! called functions are read from the block's own bytes, after its
//! instructions are checked to be the ones this is written for ([`fits`]),
//! and every site is compared with the image before anything is written.

/// The switch.
pub const SWITCH: &str = "VICTORY_OUTPUT";

/// The places in the title's code (offsets in its image and the bytes found
/// there) and its display modes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Table {
    pub output: (u32, Vec<u8>),
    pub pool_check: (u32, Vec<u8>),
    pub divide: (u32, Vec<u8>),
    pub padding: (u32, Vec<u8>),
    pub modes: Vec<(u32, u32)>,
}

/// The table of the build this was written for, which the title profile's
/// `[resolution]` takes the place of (`apps/victory` `tables.rs`): the output
/// block, the back buffers' pool check, the divide and the padding for its
/// guard, each with the bytes there, and the title's display modes.
pub fn built_in() -> Table {
    Table {
        output: (
            0x0224_352b,
            vec![
                0x8b, 0x0d, 0x9b, 0x03, 0x70, 0x08, 0x8b, 0x86, 0x04, 0x02, 0x00, 0x00, 0x39, 0xc1, 0x75, 0x0d, 0x8b,
                0x96, 0x08, 0x02, 0x00, 0x00, 0xe8, 0xea, 0x4b, 0x23, 0x00, 0xeb, 0x20, 0x8b, 0xbe, 0x08, 0x02, 0x00,
                0x00, 0x8b, 0x2d, 0x7c, 0x03, 0x70, 0x08, 0x89, 0xc1, 0x89, 0xfa, 0xe8, 0xd3, 0x4b, 0x23, 0x00, 0x39,
                0xfd, 0x74, 0x07, 0xb1, 0x01, 0xe8, 0x38, 0x8e, 0xb4, 0xfe,
            ],
        ),
        pool_check: (0x0247_af25, vec![0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc]),
        divide: (0x028f_03e8, vec![0xf7, 0xb7, 0x0c, 0x01, 0x00, 0x00]),
        padding: (0x05f4_0966, vec![0xcc; 16]),
        modes: vec![(1280, 720), (1664, 936), (1920, 1080), (2560, 1440), (3840, 2160)],
    }
}

/// The length of the output block.
const OUTPUT_LEN: usize = 61;
/// The guard's length.
const GUARD_LEN: usize = 15;

/// What the output block's bytes say: the settings' width and height fields
/// (offsets from `rsi`) and the image offsets of the screen size's setter,
/// the screen's height and the function that answers a change of height.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Block {
    width_field: u32,
    height_field: u32,
    setter: u32,
    screen_height: u32,
    height_changed: u32,
}

fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("four bytes"))
}

/// The image offset a `rel32` ending at `end` of the block at `rva` leads to.
fn target(rva: u32, b: &[u8], end: usize) -> u32 {
    rva.wrapping_add(end as u32).wrapping_add(le32(b, end - 4))
}

/// The `rel32` from the end of an instruction at image offset `next` to `to`.
fn rel(to: u32, next: u32) -> [u8; 4] {
    to.wrapping_sub(next).to_le_bytes()
}

/// Reads the output block, if it holds the instructions this is written for:
/// ```text
///  0 mov ecx, [rip+d]        ; the screen's width
///  6 mov eax, [rsi+width]
/// 12 cmp ecx, eax ; jne 29
/// 16 mov edx, [rsi+height]
/// 22 call setter ; jmp 61
/// 29 mov edi, [rsi+height]
/// 35 mov ebp, [rip+d]        ; the screen's height, right after its width
/// 41 mov ecx, eax ; mov edx, edi
/// 45 call setter
/// 50 cmp ebp, edi ; je 61
/// 54 mov cl, 1 ; call height_changed
/// ```
fn block(rva: u32, b: &[u8]) -> Result<Block, &'static str> {
    let shape = b.len() == OUTPUT_LEN
        && b[0..2] == [0x8b, 0x0d]
        && b[6..8] == [0x8b, 0x86]
        && b[12..14] == [0x39, 0xc1]
        && (b[14], 16 + b[15] as usize) == (0x75, 29)
        && b[16..18] == [0x8b, 0x96]
        && b[22] == 0xe8
        && (b[27], 29 + b[28] as usize) == (0xeb, OUTPUT_LEN)
        && b[29..31] == [0x8b, 0xbe]
        && b[35..37] == [0x8b, 0x2d]
        && b[41..45] == [0x89, 0xc1, 0x89, 0xfa]
        && b[45] == 0xe8
        && b[50..52] == [0x39, 0xfd]
        && (b[52], 54 + b[53] as usize) == (0x74, OUTPUT_LEN)
        && b[54..57] == [0xb1, 0x01, 0xe8];
    if !shape {
        return Err("the output block is not the instructions it is written for");
    }
    let block = Block {
        width_field: le32(b, 8),
        height_field: le32(b, 18),
        setter: target(rva, b, 27),
        screen_height: target(rva, b, 41),
        height_changed: target(rva, b, OUTPUT_LEN),
    };
    if le32(b, 31) != block.height_field || target(rva, b, 50) != block.setter {
        return Err("the output block's two paths read different fields or call different setters");
    }
    if target(rva, b, 6) != block.screen_height.wrapping_sub(4) {
        return Err("the output block's screen width is not right before its height");
    }
    Ok(block)
}

/// Whether `table` is what this is written for (the image itself is compared
/// when the patch is placed).
pub fn fits(table: &Table) -> Result<(), &'static str> {
    block(table.output.0, &table.output.1)?;
    let p = &table.pool_check.1;
    if !(p.len() == 9 && p[0..2] == [0x48, 0x3d] && p[6..9] == [0x76, 0x01, 0xcc]) {
        return Err("the pool check is not `cmp rax, imm32 ; jbe +1 ; int3`");
    }
    let d = &table.divide.1;
    if !(d.len() == 6 && d[0..2] == [0xf7, 0xb7]) {
        return Err("the divide is not `div dword [rdi + disp32]`");
    }
    let pad = &table.padding.1;
    if pad.len() < GUARD_LEN || pad.iter().any(|&b| b != 0xcc) {
        return Err("the padding is not 15 or more int3 bytes");
    }
    if table.modes.is_empty() {
        return Err("no display mode");
    }
    Ok(())
}

/// The size the switch's value asks for: `<w>x<h>`, one of the title's modes,
/// and on the Series S profile at most 1920x1080 (its back buffers hold no
/// more). Says why where it is refused.
pub fn wanted(value: &str, table: &Table, series_s: bool) -> Result<(u32, u32), String> {
    let modes = || table.modes.iter().map(|(w, h)| format!("{w}x{h}")).collect::<Vec<_>>().join(", ");
    let size = value
        .trim()
        .split_once(['x', 'X'])
        .and_then(|(w, h)| Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?)))
        .filter(|size| table.modes.contains(size))
        .ok_or_else(|| format!("{SWITCH}={value}: not one of the title's display modes ({})", modes()))?;
    if series_s && size.0 * size.1 > 1920 * 1080 {
        return Err(format!("{SWITCH}={value}: the Series S profile's back buffers hold 1920x1080 at most"));
    }
    Ok(size)
}

/// What goes at the output block for `width` x `height`: the size written
/// into the settings, then the title's own changed-size path.
fn output_code(rva: u32, b: Block, width: u32, height: u32) -> Vec<u8> {
    let mut c = Vec::with_capacity(OUTPUT_LEN);
    c.push(0xb8); // mov eax, width
    c.extend(width.to_le_bytes());
    c.extend([0x89, 0x86]); // mov [rsi+width], eax
    c.extend(b.width_field.to_le_bytes());
    c.push(0xbf); // mov edi, height
    c.extend(height.to_le_bytes());
    c.extend([0x89, 0xbe]); // mov [rsi+height], edi
    c.extend(b.height_field.to_le_bytes());
    c.extend([0x8b, 0x2d]); // mov ebp, [the screen's height]
    c.extend(rel(b.screen_height, rva + c.len() as u32 + 4));
    c.extend([0x89, 0xc1, 0x89, 0xfa]); // mov ecx, eax ; mov edx, edi
    c.push(0xe8); // call setter
    c.extend(rel(b.setter, rva + c.len() as u32 + 4));
    c.extend([0x39, 0xfd, 0x74, (OUTPUT_LEN - (c.len() + 4)) as u8]); // cmp ebp, edi ; je end
    c.extend([0xb1, 0x01, 0xe8]); // mov cl, 1 ; call height_changed
    c.extend(rel(b.height_changed, rva + c.len() as u32 + 4));
    c.extend([0xeb, (OUTPUT_LEN - (c.len() + 2)) as u8]); // jmp end
    c.resize(OUTPUT_LEN, 0xcc);
    c
}

/// The guard written into the padding: the divide, by 1 where the count is 0.
fn guard_code(divide: &[u8]) -> Vec<u8> {
    let mut c = vec![0x8b, 0x8f]; // mov ecx, [rdi+disp32]
    c.extend(&divide[2..6]);
    c.extend([0x85, 0xc9, 0x75, 0x02, 0xb1, 0x01]); // test ecx, ecx ; jnz +2 ; mov cl, 1
    c.extend([0xf7, 0xf1, 0xc3]); // div ecx ; ret
    c
}

/// A place to write: its offset, the bytes compared there and the bytes
/// written over them (as long).
pub type Site = (u32, Vec<u8>, Vec<u8>);

/// Every site with the bytes to write over it, for `width` x `height`.
pub fn sites(table: &Table, width: u32, height: u32) -> Result<Vec<Site>, &'static str> {
    fits(table)?;
    let (orva, obytes) = &table.output;
    let output = output_code(*orva, block(*orva, obytes)?, width, height);
    let mut pool = table.pool_check.1.clone();
    pool[6] = 0xeb; // jbe +1 -> jmp +1
    let (drva, dbytes) = &table.divide;
    let mut call = vec![0xe8];
    call.extend(rel(table.padding.0, drva + 5));
    call.push(0x90);
    let mut guard = guard_code(dbytes);
    guard.resize(table.padding.1.len(), 0xcc);
    Ok(vec![
        (*orva, obytes.clone(), output),
        (table.pool_check.0, table.pool_check.1.clone(), pool),
        (table.padding.0, table.padding.1.clone(), guard),
        (*drva, dbytes.clone(), call),
    ])
}

/// Sets the output size of the image mapped at `base` to `width` x `height`,
/// every site or none, before any title thread runs. Says why if nothing
/// was written.
#[cfg(windows)]
pub fn patch(base: u64, width: u32, height: u32, table: &Table) -> Result<(), String> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let sites = sites(table, width, height)?;
    let at = |rva: u32| (base + u64::from(rva)) as *mut u8;
    for (rva, old, _) in &sites {
        // SAFETY: the image is mapped and the sites are in its code (the
        // profile's offsets, read before anything is written).
        let now = unsafe { std::slice::from_raw_parts(at(*rva), old.len()) };
        if now != &old[..] {
            return Err(format!("not the build the profile names (the bytes at {rva:#x} differ)"));
        }
    }
    // Every site is made writable before any is written, so a refusal leaves
    // the title as it was.
    let mut prot = vec![0u32; sites.len()];
    for (i, (rva, old, _)) in sites.iter().enumerate() {
        // SAFETY: the title's code; only its protection changes.
        if unsafe { VirtualProtect(at(*rva) as *const _, old.len(), PAGE_EXECUTE_READWRITE, &mut prot[i]) } == 0 {
            for j in (0..i).rev() {
                // SAFETY: as above; put back.
                unsafe { VirtualProtect(at(sites[j].0) as *const _, sites[j].1.len(), prot[j], &mut prot[j]) };
            }
            return Err("the title's code could not be made writable".into());
        }
    }
    // SAFETY: the sites are writable code of the title and no title thread
    // runs yet. Protections go back in reverse order (two sites may share a
    // page).
    unsafe {
        for (rva, _, new) in &sites {
            std::ptr::copy_nonoverlapping(new.as_ptr(), at(*rva), new.len());
        }
        for (i, (rva, old, _)) in sites.iter().enumerate().rev() {
            VirtualProtect(at(*rva) as *const _, old.len(), prot[i], &mut prot[i]);
        }
        FlushInstructionCache(GetCurrentProcess(), std::ptr::null(), 0);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_built_in_table_fits() {
        assert_eq!(fits(&built_in()), Ok(()));
    }

    /// A made-up title: the block at 0x1000 with fields 0x30 and 0x34, the
    /// setter at 0x5000, the screen's width and height at 0x9000 and 0x9004,
    /// the height's function at 0x6000.
    fn table() -> Table {
        let rva = 0x1000u32;
        let mut b = vec![0x8b, 0x0d];
        b.extend(rel(0x9000, rva + 6));
        b.extend([0x8b, 0x86, 0x30, 0, 0, 0, 0x39, 0xc1, 0x75, 0x0d, 0x8b, 0x96, 0x34, 0, 0, 0, 0xe8]);
        b.extend(rel(0x5000, rva + 27));
        b.extend([0xeb, 0x20, 0x8b, 0xbe, 0x34, 0, 0, 0, 0x8b, 0x2d]);
        b.extend(rel(0x9004, rva + 41));
        b.extend([0x89, 0xc1, 0x89, 0xfa, 0xe8]);
        b.extend(rel(0x5000, rva + 50));
        b.extend([0x39, 0xfd, 0x74, 0x07, 0xb1, 0x01, 0xe8]);
        b.extend(rel(0x6000, rva + 61));
        Table {
            output: (rva, b),
            pool_check: (0x2000, vec![0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc]),
            divide: (0x3000, vec![0xf7, 0xb7, 0x0c, 0x01, 0x00, 0x00]),
            padding: (0x4000, vec![0xcc; 16]),
            modes: vec![(1280, 720), (1664, 936), (1920, 1080), (2560, 1440), (3840, 2160)],
        }
    }

    #[test]
    fn the_block_is_read_from_its_bytes() {
        let t = table();
        let b = block(t.output.0, &t.output.1).unwrap();
        let want =
            Block { width_field: 0x30, height_field: 0x34, setter: 0x5000, screen_height: 0x9004, height_changed: 0x6000 };
        assert_eq!(b, want);
        assert_eq!(fits(&t), Ok(()));
    }

    #[test]
    fn other_instructions_are_refused() {
        let mut t = table();
        t.output.1[22] = 0x90;
        assert!(fits(&t).is_err());
        let mut t = table();
        t.output.1[31] = 0x38; // the else path reads another field
        assert!(fits(&t).is_err());
        let mut t = table();
        t.pool_check.1[8] = 0x90;
        assert!(fits(&t).is_err());
        let mut t = table();
        t.divide.1[1] = 0xb6;
        assert!(fits(&t).is_err());
        let mut t = table();
        t.padding.1.truncate(14);
        assert!(fits(&t).is_err());
    }

    #[test]
    fn the_new_block_writes_the_size_and_keeps_the_titles_path() {
        let t = table();
        let rva = t.output.0;
        let s = sites(&t, 1280, 720).unwrap();
        let (_, old, c) = &s[0];
        assert_eq!(c.len(), old.len());
        assert_eq!(c[0], 0xb8);
        assert_eq!(le32(c, 1), 1280);
        assert_eq!(c[5..7], [0x89, 0x86]);
        assert_eq!(le32(c, 7), 0x30);
        assert_eq!(c[11], 0xbf);
        assert_eq!(le32(c, 12), 720);
        assert_eq!(c[16..18], [0x89, 0xbe]);
        assert_eq!(le32(c, 18), 0x34);
        assert_eq!(c[22..24], [0x8b, 0x2d]);
        assert_eq!(target(rva, c, 28), 0x9004);
        assert_eq!(c[32], 0xe8);
        assert_eq!(target(rva, c, 37), 0x5000);
        assert_eq!(c[37..40], [0x39, 0xfd, 0x74]);
        assert_eq!(41 + c[40] as usize, OUTPUT_LEN, "je lands at the end");
        assert_eq!(c[41..44], [0xb1, 0x01, 0xe8]);
        assert_eq!(target(rva, c, 48), 0x6000);
        assert_eq!((c[48], 50 + c[49] as usize), (0xeb, OUTPUT_LEN), "jmp lands at the end");
        assert!(c[50..].iter().all(|&b| b == 0xcc));
    }

    #[test]
    fn the_check_jumps_and_the_divide_calls_its_guard() {
        let t = table();
        let s = sites(&t, 1280, 720).unwrap();
        assert_eq!(s[1].2, [0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0xeb, 0x01, 0xcc]);
        let guard = &s[2].2;
        assert_eq!(guard.len(), 16);
        let want = [0x8b, 0x8f, 0x0c, 0x01, 0, 0, 0x85, 0xc9, 0x75, 0x02, 0xb1, 0x01, 0xf7, 0xf1, 0xc3];
        assert_eq!(guard[..GUARD_LEN], want);
        assert_eq!(guard[GUARD_LEN], 0xcc);
        let call = &s[3].2;
        assert_eq!(call.len(), 6);
        assert_eq!(call[0], 0xe8);
        assert_eq!(target(0x3000, call, 5), 0x4000);
        assert_eq!(call[5], 0x90);
        for (_, old, new) in &s {
            assert_eq!(old.len(), new.len());
        }
    }

    #[test]
    fn the_switch_takes_a_display_mode() {
        let t = table();
        assert_eq!(wanted("1280x720", &t, true), Ok((1280, 720)));
        assert_eq!(wanted(" 1664X936 ", &t, true), Ok((1664, 936)));
        assert!(wanted("1600x900", &t, true).is_err());
        assert!(wanted("720p", &t, true).is_err());
        assert!(wanted("2560x1440", &t, true).is_err(), "more than a Series S holds");
        assert_eq!(wanted("2560x1440", &t, false), Ok((2560, 1440)));
    }
}
