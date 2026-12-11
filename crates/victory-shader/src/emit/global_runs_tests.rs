//! Mac (`lower::Mac::global_runs`): consecutive global loads off one pointer
//! with one page lookup (`lower::global_runs`). The translations with the
//! switch off and on, and (Windows) what both read and mark on the host GPU
//! and WARP.

use super::lower::{self, Mac};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_ALL: u32 = 0xBF8C_0000;
const S_NOP: u32 = 0xBF80_0000;
const S_CLAUSE: u32 = 0xBFA1_0000;
/// Inline constants 0 and 64.
const ZERO: u16 = 128;
const SIXTY_FOUR: u16 = 192;
/// `global_load_dword{,x2,x4,x3}`.
const DWORD: u32 = 12;
const DWORDX2: u32 = 13;
const DWORDX3: u32 = 15;

/// The loads of the programs below: opcode, first destination VGPR and
/// immediate. Out of order, together the 28 bytes from the pointer.
const LOADS: [(u32, u8, u32); 4] = [(DWORD, 2, 8), (DWORDX2, 3, 0), (DWORD, 5, 12), (DWORDX3, 6, 16)];
/// The byte each of v2-v8 is loaded from, and the load it belongs to.
#[cfg(windows)]
const FROM: [(u32, usize); 7] = [(8, 0), (0, 1), (4, 1), (12, 2), (16, 3), (20, 3), (24, 3)];

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// SMEM `s_load_dword*` (`op` 0, 1, 2: one, two, four dwords).
const fn s_load(op: u32, sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | op << 18 | (sdata as u32) << 6 | (sbase as u32 >> 1),
        125 << 25 | offset,
    ]
}

/// VOP1 `v_mov_b32 vdst, src0`.
const fn v_mov_b32(vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | 0x01 << 9 | (src0 as u32 & 0x1FF)
}

/// VOPC `v_cmpx_eq_u32 s<src0>, v<vsrc1>`.
const fn v_cmpx_eq_u32(src0: u8, vsrc1: u8) -> u32 {
    0x7C00_0000 | 0xD2 << 17 | (vsrc1 as u32) << 9 | src0 as u32
}

/// `global_load_*` into `vdst` at `s[0:1] + v1 + offset`.
const fn global_load(op: u32, vdst: u8, offset: u32) -> [u32; 2] {
    [
        0x37 << 26 | op << 18 | 2 << 14 | (offset & 0xFFF),
        1 | (vdst as u32) << 24,
    ]
}

/// MUBUF `buffer_store_dword vdata, off, s[8:11], 0 offset:byte_off`.
const fn store(vdata: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | 2 << 16 | (vdata as u32) << 8,
    ]
}

/// Fills v2-v8 with 64, turns off the lanes where `s2` is not 0, makes
/// [`LOADS`] off the pointer in `s[0:1]` with `between` after the second,
/// turns the lanes on again and stores v2-v8 to dwords 0-6 of the UAV.
fn program(loads: &[(u32, u8, u32)], between: &[u32]) -> Vec<u32> {
    let mut w = vec![s_mov_b32(5, 0x80)]; // s[4:5]: the table at s4
    w.extend(s_load(2, 8, 4, 0)); // s[8:11]: the result UAV
    w.push(v_mov_b32(1, ZERO));
    w.extend((2..9).map(|v| v_mov_b32(v, SIXTY_FOUR)));
    w.push(s_mov_b32(12, 126)); // s12 = exec_lo
    w.push(S_WAITCNT_ALL);
    w.push(v_cmpx_eq_u32(2, 1)); // exec = (s2 == v1)
    for (k, &(op, vdst, offset)) in loads.iter().enumerate() {
        w.extend(global_load(op, vdst, offset));
        if k == 1 {
            w.extend_from_slice(between);
        }
    }
    w.push(S_WAITCNT_ALL);
    w.push(s_mov_b32(126, 12));
    for k in 0..7u8 {
        w.extend(store(2 + k, 4 * u16::from(k)));
    }
    w.push(S_ENDPGM);
    w
}

fn lowered(words: &[u32], mac: Mac) -> lower::Lowered {
    let param = |root, sgprs, user_data, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 12,
        layout: vec![
            param(RootType::Constants, 4, 0, 0),
            param(RootType::Table, 1, 4, 1),
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 8 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac,
        view_marks: false,
    })
    .expect("lower")
}

fn on() -> Mac {
    Mac {
        global_runs: true,
        ..Default::default()
    }
}

/// How many raw loads more the switch writes for a program. A run of `n`
/// loads of `d` dwords has its dwords twice (one lookup, or the loads' own)
/// and one lookup of two raw loads more: `2 + d`.
fn more_loads(loads: &[(u32, u8, u32)], between: &[u32]) -> usize {
    let w = program(loads, between);
    let off = lowered(&w, Mac::default());
    let on = lowered(&w, on());
    assert!(off.memory && on.memory, "title memory");
    on.shape.loads - off.shape.loads
}

#[test]
fn global_runs_look_one_page_up_for_a_run() {
    // One run of all four loads: 7 dwords.
    assert_eq!(more_loads(&LOADS, &[]), 2 + 7);
    // No-ops, hints and waits do not end it.
    assert_eq!(more_loads(&LOADS, &[S_NOP, S_CLAUSE, S_WAITCNT_ALL]), 2 + 7);
    // A load alone is lowered as without the switch.
    let w = program(&LOADS[..1], &[]);
    assert_eq!(lowered(&w, on()).dxil, lowered(&w, Mac::default()).dxil);
}

#[test]
fn global_runs_end_at_anything_else() {
    // Anything between the second and third load leaves two runs, of 3 and
    // of 4 dwords.
    let two = (2 + 3) + (2 + 4);
    let write = v_mov_b32(10, ZERO);
    assert_eq!(more_loads(&LOADS, &[write]), two, "a register write");
    assert_eq!(more_loads(&LOADS, &store(2, 28)), two, "a store");
    // A first load into the address register: the rest are one run off the
    // new value (6 dwords), the first on its own.
    let mut loads = LOADS;
    loads[0].1 = 1;
    assert_eq!(more_loads(&loads, &[]), 2 + 6, "the address changes");
}

/// What the loads read and mark on the GPU, the switch off and on.
#[cfg(windows)]
mod gpu {
    use super::*;
    use crate::emit::host::{Dispatch, Host, Root, View};
    use crate::emit::{HostShader, validator};

    const PAGE: u64 = 0x1_0000;
    /// The title address of the first copy: above 4 GiB.
    const TITLE: u64 = 0x12_3450_0000;

    fn host_shader(mac: Mac) -> HostShader {
        let l = lowered(&program(&LOADS, &[]), mac);
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: l.dxil,
            user_data: l.user_data,
            samplers: l.samplers,
            static_samplers: Vec::new(),
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_srv_bytes: l.root_srv_bytes,
            memory: l.memory,
            memory_writes: l.memory_writes,
            view_addresses: l.view_addresses,
            heap: l.heap,
            heap_writes: l.heap_writes,
            view_marks: l.view_marks,
            host_reads: Default::default(),
        };
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            v.validate(&mut shader.dxil.clone())
                .expect("DXIL validation failed");
        }
        shader
    }

    /// The page table: the title's first page in the copy at heap index 1
    /// and, where `second`, the next in the copy at 5; the null view is 3.
    fn page_table(second: bool) -> Vec<u32> {
        let mut t = vec![0u32; 4096];
        let (hi, lo) = ((TITLE >> 32) as u32, TITLE as u32);
        t[(hi << 4 | lo >> 28) as usize] = 1;
        for _ in 0..2 * 4096 {
            t.extend([3, 0]);
        }
        let entry = 4096 + 2 * (4096 + (lo >> 16 & 0xFFF) as usize);
        t[entry..entry + 2].copy_from_slice(&[1, lo]);
        if second {
            t[entry + 2..entry + 4].copy_from_slice(&[5, (TITLE + PAGE) as u32]);
        }
        t
    }

    /// With `s2` 0 (the lane loads) and 1 (it does not), at pointers inside
    /// a page, with the run's last byte the page's last, a dword and more
    /// past it, with one load of the run across the pages, and in a page no
    /// copy holds; the next page in a copy or in none.
    #[test]
    fn global_runs_read_and_mark_what_single_loads_do() {
        let _one = crate::emit::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let first: Vec<u32> = (0..PAGE as u32 / 4).map(|k| 0x1000_0000 + k).collect();
        let second: Vec<u32> = (0..64).map(|k| 0x2000_0000 + k).collect();
        let pointers = [
            TITLE + 0x40,
            TITLE + PAGE - 28,
            TITLE + PAGE - 24,
            TITLE + PAGE - 20,
            TITLE + PAGE - 12,
            TITLE + PAGE - 8,
            TITLE + 7 * PAGE + 0x40,
        ];
        let mut ran = 0;
        for (cross, wide) in [(false, false), (true, false), (false, true), (true, true)] {
            let mac = Mac {
                cross_page_reads: cross,
                wide_loads: wide,
                ..Default::default()
            };
            let shaders = [false, true].map(|global_runs| host_shader(Mac { global_runs, ..mac }));
            for (name, warp) in [("hardware", false), ("warp", true)] {
                let Ok(host) = Host::new(warp) else {
                    eprintln!("no SM 6.6 device ({name}); skipped");
                    continue;
                };
                let made = shaders
                    .each_ref()
                    .map(|s| host.compute_pipeline(s).expect("pipeline"));
                for mapped in [true, false] {
                    let table = page_table(mapped);
                    for (pointer, s2) in pointers.iter().flat_map(|&p| [(p, 0u32), (p, 1)]) {
                        let label = format!(
                            "{name}, cross {cross}, wide {wide}, mapped {mapped}, \
                             pointer {pointer:#x}, s2 {s2}"
                        );
                        let run = |k: usize| {
                            let (root, pso) = &made[k];
                            let shader = &shaders[k];
                            let mut ud = vec![0u32; shader.user_data_dwords() as usize];
                            for u in &shader.user_data {
                                if u.root == RootType::Constants {
                                    ud[u.index as usize] =
                                        [pointer as u32, (pointer >> 32) as u32, s2, 0]
                                            [u.dword as usize];
                                }
                            }
                            host.dispatch(
                                root,
                                pso,
                                &Dispatch {
                                    roots: vec![
                                        (0, Root::Constants(ud)),
                                        (
                                            1,
                                            Root::View {
                                                srv: true,
                                                data: table.clone(),
                                            },
                                        ),
                                        (2, Root::Uav(2 * 4096 / 32)),
                                    ],
                                    views: &[
                                        View::RawUav(8),
                                        View::Memory(&first),
                                        View::Pair,
                                        View::NullPair,
                                        View::Pair,
                                        View::Memory(&second),
                                        View::Pair,
                                    ],
                                    samplers: &[],
                                    groups: [1, 1, 1],
                                },
                            )
                            .unwrap_or_else(|e| panic!("{label}, run {k}: {e}"))
                        };
                        let (off, on) = (run(0), run(1));
                        // A load's dwords past its first page are there only
                        // with `cross_page_reads`.
                        let want: Vec<u32> = FROM
                            .iter()
                            .map(|&(from, load)| {
                                if s2 != 0 {
                                    return 64;
                                }
                                let at = pointer + u64::from(from);
                                let start = pointer + u64::from(LOADS[load].2);
                                if !cross && at / PAGE != start / PAGE {
                                    return 0;
                                }
                                match (at - TITLE) / PAGE {
                                    0 => first[((at - TITLE) / 4) as usize],
                                    1 if mapped => second[((at - TITLE - PAGE) / 4) as usize],
                                    _ => 0,
                                }
                            })
                            .collect();
                        assert_eq!(off[0][..7], want[..], "{label}: switch off");
                        assert_eq!(on[0][..7], want[..], "{label}: switch on");
                        assert_eq!(on[3], off[3], "{label}: pages marked");
                        if s2 == 0 && pointer == TITLE + 7 * PAGE + 0x40 {
                            assert!(on[3].iter().any(|&x| x != 0), "{label}: no miss marked");
                        }
                        ran += 1;
                    }
                }
            }
        }
        assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
    }
}
