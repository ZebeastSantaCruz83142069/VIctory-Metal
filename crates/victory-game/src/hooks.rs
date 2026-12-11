//! The hooks we place in the title's own code: where each
//! function is, what its first instructions are (the signature a detour
//! checks before it writes, and what it moves), and what the function
//! means to us.

/// A title function to detour.
#[derive(Debug, Clone, Copy)]
pub struct Function {
    /// Its offset in the image.
    pub rva: usize,
    /// Its first whole instructions, five bytes or more: what the detour's
    /// jump displaces. None is a relative branch or a branch's target.
    pub entry: &'static [u8],
    /// Offsets in `entry` of the 32-bit displacements of RIP-relative
    /// operands.
    pub rip_relative: &'static [usize],
}

/// The hooks in the title's code.
#[derive(Debug, Clone, Copy)]
pub struct Hooks {
    /// `xmem_alloc_wc_256_or_break(size) -> address`: a
    /// block of ray-tracing structure memory from the write-combined heap. Its callers: the
    /// structure arena's block, each top level's block, the cube's and the quad's. Detoured
    /// with `bvh_free`, or neither is.
    pub bvh_alloc: Option<Function>,
    /// `xmem_free_bvh(memory)`: gives the memory of a ray-tracing structure back (to the
    /// structure arena when the arena's owns entry says it holds it, else to the
    /// write-combined heap); every caller delays it past the GPU's last use.
    pub bvh_free: Option<Function>,
    /// Offset in the image of `g_mem_bvh_arena_q`: the ray-tracing structure arena, an
    /// allocator object (null before it is made and after the device's end) whose vtable entry
    /// +0x48 takes (this, address) and returns, under a lock of the title's, the size of the
    /// range it handed out there, 0 for an address it did not hand out, and entry +0xC0 (this,
    /// address) whether the address lies in its block (`victory_gpu::bvh`).
    pub bvh_arena: Option<usize>,
    /// Offset in the image of `g_mem_bvh_alloc_fail_count_q`: two qwords counting the title's
    /// failed allocations of structure memory.
    pub bvh_alloc_fail: Option<usize>,
}

const HOOKS: Hooks = Hooks {
    // sub rsp, 28h; mov dl, 1.
    bvh_alloc: Some(Function { rva: 0x56A_BF90, entry: &[0x48, 0x83, 0xEC, 0x28, 0xB2, 0x01], rip_relative: &[] }),
    // A push and the frame's allocation.
    bvh_free: Some(Function { rva: 0xBF_AFB0, entry: &[0x56, 0x48, 0x83, 0xEC, 0x20], rip_relative: &[] }),
    bvh_arena: Some(0x842_0808),
    bvh_alloc_fail: Some(0x840_DB20),
};

/// The hooks. Each function's first instructions are compared before a detour is written, so they are
/// placed only where the executable matches them.
pub fn hooks() -> &'static Hooks {
    &HOOKS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_structure_memorys_hooks_can_be_detoured() {
        let hooks = hooks();
        let (alloc, free) = (hooks.bvh_alloc.expect("the structure memory's alloc"), hooks.bvh_free.expect("and free"));
        assert!(hooks.bvh_arena.is_some());
        for f in [alloc, free] {
            assert!(f.entry.len() >= 5, "a detour's jump needs five bytes");
            assert!(f.rip_relative.iter().all(|&at| at + 4 <= f.entry.len()));
        }
    }
}
