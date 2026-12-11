//! Mac (`Mac::global_runs`, `emit::clean::GLOBAL_RUNS`,
//! `VICTORY_GLOBAL_RUNS_PROGRAMS`): consecutive global loads off one pointer
//! look the page table up once. Off by default.
//!
//! A run is dword loads from title memory (`global_load_dword{,x2,x3,x4}`) of
//! one IR block of a compute program that name the same address registers
//! holding the same values, with the same coherence and the same lane guard,
//! and with nothing between them but `s_nop`, `s_waitcnt`, `s_clause` and
//! `v_nop`: any other instruction (a store, an atomic, a barrier, a write of
//! EXEC or of an address register) ends it, as does a barrier the lowering
//! adds. Its dwords are all read where its first load is. In a lane whose
//! run lies in one 64 KiB page, one lookup serves it: every load's own would
//! read the same entry, so the same copy at the same offsets, and mark the
//! same miss. Any other lane makes each load's own lookup, as without the
//! switch.

use super::*;

/// What this module keeps of a translation ([`Lower::runs`]).
#[derive(Default)]
pub(super) struct Runs {
    /// The dwords of the run's later loads, read with its first, by
    /// instruction.
    dwords: Map<(usize, usize), Vec<V>>,
}

/// A load a run can hold ([`Lower::run_load`]).
struct RunLoad {
    at: (usize, usize),
    key: RunKey,
    /// The immediate offset, and the dwords loaded from there.
    imm: i32,
    n: u32,
}

/// What the loads of a run share.
#[derive(PartialEq)]
struct RunKey {
    /// An SGPR pair plus a VGPR offset (otherwise a VGPR pair).
    saddr: bool,
    /// The address registers' values.
    values: [Option<Value>; 3],
    coherent: bool,
    /// The lanes that load.
    guard: Option<Bool>,
}

impl Lower<'_> {
    /// The dwords of the global load `inst` at `at` where it is part of a
    /// run: a run's first load reads the whole run, a later one takes its
    /// own. `None`: the load is lowered on its own, as without the switch.
    pub(super) fn global_run(
        &mut self,
        inst: &Inst,
        at: (usize, usize),
        guard: Option<V>,
    ) -> Result<Option<Vec<V>>, Why> {
        if !self.x.mac.global_runs {
            return Ok(None);
        }
        if let Some(dwords) = self.runs.dwords.remove(&at) {
            return Ok(Some(dwords));
        }
        let run = self.run_from(at);
        if run.len() < 2 {
            return Ok(None);
        }
        self.read_run(inst, &run, guard).map(Some)
    }

    fn run_load(&self, (b, i): (usize, usize)) -> Option<RunLoad> {
        let inst = &self.x.p.blocks[b].insts[i];
        let n = match inst.name() {
            "global_load_dword" => 1,
            "global_load_dwordx2" => 2,
            "global_load_dwordx3" => 3,
            "global_load_dwordx4" => 4,
            _ => return None,
        };
        let Fields::Flat {
            dst: Some(Operand::Vector { .. }),
            addr: Some(Operand::Vector { reg, .. }),
            saddr,
            offset,
            cache,
            ..
        } = &inst.fields
        else {
            return None;
        };
        if self.scalar.get(&(b, i))?.param != MEMORY {
            return None;
        }
        let reg = *reg;
        let (saddr, regs) = match *saddr {
            Some(Operand::Scalar { code, .. }) if code != NULL => {
                (true, [Reg::S(code), Reg::S(code + 1), Reg::V(reg)])
            }
            _ => (false, [Reg::V(reg), Reg::V(reg + 1), Reg::V(reg)]),
        };
        let values = regs.map(|r| inst.read(r));
        if values.iter().any(Option::is_none) {
            return None;
        }
        Some(RunLoad {
            at: (b, i),
            key: RunKey {
                saddr,
                values,
                coherent: cache.glc || self.device_sync,
                guard: self.x.st.guards[b][i],
            },
            imm: i32::from(*offset),
            n,
        })
    }

    /// The run that starts at `(b, i)` (the module notes); empty where that
    /// load can be in none.
    fn run_from(&self, (b, i): (usize, usize)) -> Vec<RunLoad> {
        let Some(first) = self.run_load((b, i)) else {
            return Vec::new();
        };
        let mut run = vec![first];
        if self.x.native.stage != HwStage::Cs || self.sections.contains_key(&b) {
            return run;
        }
        let insts = &self.x.p.blocks[b].insts;
        for j in i + 1..insts.len() {
            if self.split_barriers.contains(&(b, j)) || self.x.st.discards.contains_key(&(b, j)) {
                break;
            }
            if matches!(insts[j].name(), "s_nop" | "s_waitcnt" | "s_clause" | "v_nop") {
                continue;
            }
            match self.run_load((b, j)) {
                Some(load) if load.key == run[0].key => run.push(load),
                _ => break,
            }
        }
        run
    }

    /// Reads the dwords of `run`, whose first load is `inst`: the first
    /// load's are returned, the others' kept for their instructions.
    fn read_run(
        &mut self,
        inst: &Inst,
        run: &[RunLoad],
        guard: Option<V>,
    ) -> Result<Vec<V>, Why> {
        // The pointer before the immediates, worked out ahead of the branch
        // so that both sides can use it.
        let (lo, hi) = self.global_pointer(inst)?;
        let (mut first, mut end) = (i32::MAX, i32::MIN);
        for load in run {
            first = first.min(load.imm);
            end = end.max(load.imm + 4 * load.n as i32);
        }
        // The immediates are 13-bit, so the run spans less than a page.
        let span = (end - first) as u32;
        let (low, high) = self.global_offset(lo, hi, first);
        let c = self.cur;
        let (mask, room) = (self.s.m.i32(0xFFFF), self.s.m.i32((1 << 16) - span));
        let in_page = self.s.m.bin(c, Bin::And, low, mask);
        let near = self.s.m.cmp(c, pred::IULE, in_page, room);
        let (one, each, join) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s.m.terminate(c, Term::CondBr(near, one, each));
        let coherent = run[0].key.coherent;

        // One lookup for the run.
        self.cur = one;
        let one_page = std::mem::replace(&mut self.pages.one_page, true);
        let (h, off) = self.memory(low, high, span, false, coherent, guard);
        self.pages.one_page = one_page;
        let mut together = Vec::new();
        for load in run {
            for k in 0..load.n {
                let from = self.s.m.i32((load.imm - first) as u32 + 4 * k);
                let at = self.s.m.bin(self.cur, Bin::Add, off, from);
                together.push(self.raw_dword(h, at));
            }
        }
        let one_end = self.cur;
        self.s.m.terminate(one_end, Term::Br(join));

        // Each load on its own, as without the switch.
        self.cur = each;
        let mut apart = Vec::new();
        for load in run {
            let (low, high) = self.global_offset(lo, hi, load.imm);
            let (h, off) = self.memory(low, high, 4 * load.n, false, coherent, guard);
            if load.n > 1 && self.x.mac.wide_loads {
                apart.extend(self.wide_dwords(h, off, load.n));
                continue;
            }
            for k in 0..load.n {
                let four = self.s.m.i32(4 * k);
                let at = self.s.m.bin(self.cur, Bin::Add, off, four);
                apart.push(self.raw_dword(h, at));
            }
        }
        let each_end = self.cur;
        self.s.m.terminate(each_end, Term::Br(join));

        self.cur = join;
        let ty = self.s.t.i32;
        let dwords: Vec<V> = together
            .into_iter()
            .zip(apart)
            .map(|(a, b)| {
                let phi = self.s.m.phi(join, ty);
                self.s.m.set_phi(phi, vec![(a, one_end), (b, each_end)]);
                phi
            })
            .collect();
        let mut rest = dwords.into_iter();
        let mine = rest.by_ref().take(run[0].n as usize).collect();
        self.runs.dwords.clear();
        for load in &run[1..] {
            let theirs = rest.by_ref().take(load.n as usize).collect();
            self.runs.dwords.insert(load.at, theirs);
        }
        Ok(mine)
    }
}
