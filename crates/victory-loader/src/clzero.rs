//! Translate the known console cache-line clearing loops before the title starts.
//! A CLZERO clears the 64-byte line containing RAX, even if RAX is unaligned.
use victory_pe::{ImageInfo, layout::section_flags::MEM_EXECUTE};
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{MEM_RELEASE, PAGE_EXECUTE_READ, VirtualFree, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

pub(crate) const LOOP_BYTES: usize = 12;
const CODE_PER_LOOP: usize = 8192;

pub(crate) fn limit_compare(code: &[u8; LOOP_BYTES]) -> Option<[u8; 3]> {
    let &[0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, rex @ (0x48 | 0x4c), 0x39, m, 0x72, 0xf4] = code else {
        return None;
    };
    (m & 0xc7 == 0xc0 && !(m == 0xc0 && rex == 0x48)).then_some([rex, 0x39, m])
}

/// RAX advances by 64 each pass. Choose its byte displacement once. Each
/// path then clears the entire aligned line with ordinary stores, using
/// only RAX for addressing. No temporary register or stack space is needed.
fn emit_alignment(code: &mut Vec<u8>, bit: u8, low: u8, compare: [u8; 3], start: u64, resume: u64) -> Option<()> {
    if bit != 0 {
        code.extend([0xa8, bit, 0x0f, 0x85]); // test al, bit; jnz upper half
        let displacement = code.len();
        code.extend([0; 4]);
        emit_alignment(code, bit / 2, low, compare, start, resume)?;
        let offset = i32::try_from(code.len() - (displacement + 4)).ok()?;
        code[displacement..displacement + 4].copy_from_slice(&offset.to_le_bytes());
        return emit_alignment(code, bit / 2, low | bit, compare, start, resume);
    }
    let top = code.len();
    for offset in (0i8..64).step_by(8) {
        // mov qword ptr [rax + displacement], 0
        code.extend([0x48, 0xc7, 0x40, (offset - low as i8) as u8, 0, 0, 0, 0]);
    }
    code.extend([0x48, 0x83, 0xc0, 0x40]); // add rax, 64
    code.extend(compare);
    let back = i8::try_from(top as isize - (code.len() + 2) as isize).ok()?;
    code.extend([0x72, back as u8]); // jb top
    code.extend(crate::masked::jump(start + code.len() as u64, 5, resume)?);
    Some(())
}

pub fn translate_clear_loops(base: usize, info: &ImageInfo, sites: &[u32]) -> usize {
    let checked: Vec<_> = sites.iter().copied().filter(|&rva| info.sections.iter().any(|s| {
        s.characteristics & MEM_EXECUTE != 0
            && rva.checked_sub(s.rva).is_some_and(|offset| offset as u64 + LOOP_BYTES as u64 <= u64::from(s.virtual_size.min(s.file_size)))
    })).collect();
    // SAFETY: the loader supplies its own mapped image before any title thread runs.
    unsafe { install(base, info.size_of_image as usize, &checked) }
}

unsafe fn install(base: usize, image_size: usize, sites: &[u32]) -> usize {
    if sites.is_empty() { return 0; }
    let Some(bytes) = sites.len().checked_mul(CODE_PER_LOOP) else { return 0 };
    let Ok(pool) = crate::tls::near_image(base, image_size, bytes) else { return 0 };
    let mut pending = Vec::new();
    for (index, &rva) in sites.iter().enumerate() {
        let site = base + rva as usize;
        // SAFETY: the caller verified that the entire loop lies in the mapped image.
        let original = unsafe { (site as *const [u8; LOOP_BYTES]).read() };
        let Some(compare) = limit_compare(&original) else { continue };
        let start = pool as usize + index * CODE_PER_LOOP;
        let mut code = Vec::with_capacity(CODE_PER_LOOP);
        if emit_alignment(&mut code, 32, 0, compare, start as u64, (site + LOOP_BYTES) as u64).is_none()
            || code.len() > CODE_PER_LOOP { continue; }
        let Some(branch) = crate::masked::jump(site as u64, LOOP_BYTES, start as u64) else { continue };
        // SAFETY: this slot is ours, writable, and has room for all the emitted instructions.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), start as *mut u8, code.len()) };
        pending.push((rva, original, branch));
    }
    let mut protection = 0;
    // SAFETY: change and flush all new code before publishing a branch to it.
    let ready = !pending.is_empty() && unsafe {
        VirtualProtect(pool.cast(), bytes, PAGE_EXECUTE_READ, &mut protection) != 0
            && FlushInstructionCache(GetCurrentProcess(), pool.cast(), bytes) != 0
    };
    let patched = if ready { pending.iter().filter(|(rva, original, branch)|
        crate::patch_code(base as u64, *rva, original, branch)).count() } else { 0 };
    if patched == 0 {
        // SAFETY: no title instruction references this allocation.
        unsafe { VirtualFree(pool.cast(), 0, MEM_RELEASE) };
    }
    patched
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

    #[test]
    fn only_complete_console_clear_loops_are_translated() {
        let original = [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd0, 0x72, 0xf4];
        assert_eq!(limit_compare(&original), Some([0x4c, 0x39, 0xd0]));
        for (i, byte) in [(2, 0xfb), (6, 32), (7, 0x40), (9, 0x10), (10, 0x76), (11, 0xf5)] {
            let mut wrong = original;
            wrong[i] = byte;
            assert_eq!(limit_compare(&wrong), None);
        }
        let mut same = original;
        same[7..10].copy_from_slice(&[0x48, 0x39, 0xc0]);
        assert_eq!(limit_compare(&same), None);
    }

    #[test]
    fn translated_loops_preserve_every_byte_alignment_end_pointer_and_compare_flags() {
        #[repr(align(64))]
        struct Lines([u8; 384]);
        let mut lines = Lines([0; 384]);
        for (rex, m, limit_mov) in [(0x4c, 0xd0, [0x49, 0x89, 0xd2]), (0x4c, 0xc8, [0x49, 0x89, 0xd1]),
                                    (0x4c, 0xc0, [0x49, 0x89, 0xd0]), (0x48, 0xd0, [0x48, 0x89, 0xd2])] {
            // Win64 arguments are the address, limit, and where to put the flags.
            // Keep that third argument in R11 before preparing the limit register.
            let mut program: Vec<u8> = vec![0x4d, 0x89, 0xc3, 0x48, 0x89, 0xc8];
            program.extend(limit_mov);
            let rva = program.len() as u32;
            program.extend([0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, rex, 0x39, m, 0x72, 0xf4]);
            program.extend([0x9c, 0x59, 0x49, 0x89, 0x0b, 0xc3]); // pushfq; pop rcx; mov [r11], rcx; ret
            // SAFETY: our complete synthetic function is mapped before its first call.
            unsafe {
                let page = VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
                assert!(!page.is_null());
                std::ptr::copy_nonoverlapping(program.as_ptr(), page.cast(), program.len());
                let mut old = 0;
                assert_ne!(VirtualProtect(page, 4096, PAGE_EXECUTE_READ, &mut old), 0);
                assert_eq!(install(page as usize, 4096, &[rva]), 1);
                let execute: extern "system" fn(usize, usize, &mut usize) -> usize = std::mem::transmute(page);
                for low in 0..64 {
                    for distance in [-1isize, 0, 1, 64, 65, 128, 129] {
                        lines.0.fill(0xa5);
                        let start = lines.0.as_ptr() as usize + 64 + low;
                        let limit = start.wrapping_add_signed(distance);
                        let count = (distance.max(1) as usize).div_ceil(64);
                        let end = start + count * 64;
                        let mut flags = 0;
                        assert_eq!(execute(start, limit, &mut flags), end);
                        let expected_flags: usize;
                        std::arch::asm!("cmp {a}, {b}", "pushfq", "pop {f}", a=in(reg) end, b=in(reg) limit, f=lateout(reg) expected_flags);
                        assert_eq!(flags & 0x8d5, expected_flags & 0x8d5);
                        for (i, &byte) in lines.0.iter().enumerate() {
                            assert_eq!(byte, if (64..64+count*64).contains(&i) { 0 } else { 0xa5 });
                        }
                    }
                }
                let branch = page.cast::<u8>().add(rva as usize);
                let displacement = branch.add(1).cast::<i32>().read_unaligned() as isize;
                let code = branch.add(5).wrapping_offset(displacement);
                assert_ne!(VirtualFree(page, 0, MEM_RELEASE), 0);
                assert_ne!(VirtualFree(code.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }
}
