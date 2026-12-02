//! The per-bind texture check of native draw lists
//! (`VICTORY_METAL_NATIVE_DRAWS=1`), and the counters that say why a table
//! slot cannot be mapped to a mirror entry.
//!
//! A bind that reads textures or samplers through tables is served natively
//! when every slot the shader's used-resource list names is in a heap the
//! list bound, that heap has a mirror, and the slot's mirror entry names a
//! bridge texture (or, for a sampler, a native sampler). The first slot that
//! fails stops the bind ([`TextureBlock`]). "A slot outside the bound heaps"
//! was one block for what are several causes (a root parameter the title did
//! not set, a table in another heap, a slot past its heap's end, ...), so
//! each failing slot is counted by [`Cause`], with the first one of each bind
//! counted per bind, and by whether the shader also indexes the heap itself
//! (bindless). The census prints them in [`report`].

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_metal_proto::TextureUse;
use victory_shader::{ResourceType, RootType, UsedResource};

use super::{Root, State};
use crate::native_metal::recorder::TextureBlock;

/// Why a table slot of a bind has no native entry. The first six are what
/// the census's "a slot outside the bound heaps" was made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cause {
    /// The title set no root argument for the table's root parameter in
    /// this list, though the shader declares a table there.
    RootUnset = 0,
    /// The entry's root is not a table (the root parameter holds constants
    /// or a root view, or a heap's base). Immediate samplers are no such
    /// case: the check leaves them out.
    RootOther,
    /// A sampler table made afresh in dynamic slots (the host's sampler
    /// heap has no dynamic range).
    FreshSampler,
    /// The title bound no heap at all when the bind was made.
    NoneBound,
    /// The table starts in a shader-visible heap the list did not bind.
    OtherHeap,
    /// The table starts in no registered shader-visible heap (memory of the
    /// title's own, or a heap that is gone).
    NoHeap,
    /// The table starts in a bound heap, but the slot (the table's start
    /// plus the range's offset) lies past that heap's end.
    PastEnd,
    /// The heap has no host heap (not shader visible, or another kind).
    NoHost,
    /// The heap has no mirror (`VICTORY_METAL_MIRROR` off).
    NoMirror,
    /// A sampler slot with no native sampler.
    NoSampler,
    /// A texture slot with no native texture.
    NoTexture,
}

const CAUSES: usize = 11;
const CAUSE_NAMES: [&str; CAUSES] = [
    "root parameter not set",
    "root parameter not a table",
    "sampler table made afresh",
    "no heap bound",
    "table in a heap not bound",
    "table in no registered heap",
    "slot past its heap's end",
    "heap without a host heap",
    "heap without a mirror",
    "sampler without a native sampler",
    "texture without a native texture",
];

impl Cause {
    /// The class the recorder counts it in.
    fn block(self) -> TextureBlock {
        match self {
            Cause::NoMirror => TextureBlock::NoMirror,
            Cause::NoSampler => TextureBlock::NoSampler,
            Cause::NoTexture => TextureBlock::NoTexture,
            _ => TextureBlock::Unmapped,
        }
    }
}

/// Binds stopped, by the cause of the first failing slot and whether the
/// bind's shader indexes the heap itself.
static BINDS: [[AtomicU64; 2]; CAUSES] = [const { [const { AtomicU64::new(0) }; 2] }; CAUSES];
/// Failing slots of stopped binds (every slot of the first stopped stage),
/// by cause and kind (texture or sampler).
static SLOTS: [[AtomicU64; 2]; CAUSES] = [const { [const { AtomicU64::new(0) }; 2] }; CAUSES];
/// Slots past their heap's end, by how far past: 1-8, 9-64, 65-1024, more.
static PAST: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Stages with tables made afresh (in dynamic slots): all, and served.
static FRESH: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Immediate samplers the check leaves to the pipeline's static sampler
/// table (counted per stage that has them, entry by entry).
static IMMEDIATE: AtomicU64 = AtomicU64::new(0);
/// Stages that read tables of textures or samplers, checked, by whether they were served (1) or stopped (0) and
/// whether the shader also indexes the heap itself.
static STAGES: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];

impl State {
    /// The textures and samplers `used` reads through tables, against the
    /// mirrors of the heaps the tables lie in (`VICTORY_METAL_NATIVE_DRAWS=1`):
    /// the bridge texture of each texture slot is added to `found`; the
    /// first slot the native side has nothing for stops the bind. `made`:
    /// the stage's tables made afresh, whose descriptors are in dynamic slots.
    /// `bindless`: the stage's shader also indexes the heap itself.
    pub(super) fn native_texture_slots(
        &self,
        compute: bool,
        used: &[UsedResource],
        made: &[(u8, u32)],
        bindless: bool,
        found: &mut Vec<TextureUse>,
    ) -> Result<(), TextureBlock> {
        if !made.is_empty() {
            FRESH[0].fetch_add(1, Relaxed);
        }
        let mut stopped: Option<Cause> = None;
        let mut any = false;
        for u in used {
            let sampler = u.kind == ResourceType::Sampler;
            // A sampler the root signature fixes holds its words in the
            // shader (`RootType::ImmediateSampler`): it is no slot of any
            // heap. The pipeline's static sampler table, bound with the
            // top-level arguments, serves it (`args::sampler_table`; its
            // absence is the arguments census's `static samplers`).
            if u.root == RootType::ImmediateSampler {
                IMMEDIATE.fetch_add(1, Relaxed);
                continue;
            }
            if !sampler
                && !(matches!(u.kind, ResourceType::Srv | ResourceType::Uav) && u.dwords == 8)
            {
                continue;
            }
            any = true;
            match self.table_slot(compute, u, made, sampler) {
                Ok(Some(t)) if stopped.is_none() => {
                    match found.iter_mut().find(|f| f.texture == t.texture) {
                        Some(f) => f.write |= t.write,
                        None => found.push(t),
                    }
                }
                Ok(_) => {}
                Err(why) => {
                    SLOTS[why as usize][usize::from(sampler)].fetch_add(1, Relaxed);
                    if stopped.is_none() {
                        stopped = Some(why);
                        BINDS[why as usize][usize::from(bindless)].fetch_add(1, Relaxed);
                    }
                }
            }
        }
        if any {
            STAGES[usize::from(stopped.is_none())][usize::from(bindless)].fetch_add(1, Relaxed);
        }
        match stopped {
            Some(why) => Err(why.block()),
            None => {
                if !made.is_empty() {
                    FRESH[1].fetch_add(1, Relaxed);
                }
                Ok(())
            }
        }
    }

    /// What one slot of `used` has natively: the texture its mirror entry
    /// names (`None` for a sampler, whose entry exists), or why not.
    fn table_slot(
        &self,
        compute: bool,
        u: &UsedResource,
        made: &[(u8, u32)],
        sampler: bool,
    ) -> Result<Option<TextureUse>, Cause> {
        if u.root != RootType::Table {
            return Err(Cause::RootOther);
        }
        let table = match self.roots_ref(compute).get(usize::from(u.slot)) {
            Some(&Root::Table(table)) => table,
            None | Some(Root::None) => return Err(Cause::RootUnset),
            Some(_) => return Err(Cause::RootOther),
        };
        let (heap, index) = match made.iter().find(|m| m.0 == u.slot) {
            // Dynamic slots are the view heaps' (32-byte descriptors).
            Some(_) if sampler => return Err(Cause::FreshSampler),
            Some(&(_, at)) => (
                self.heap_of(table),
                Some(at / 32 + u.table_offset_dwords / 8),
            ),
            None => {
                let handle = table + u64::from(u.table_offset_dwords) * 4;
                let heap = self.heap_of(handle);
                (heap, heap.and_then(|h| h.index(handle)))
            }
        };
        let (Some(heap), Some(index)) = (heap, index) else {
            return Err(self.missing(table, u));
        };
        let Some(host) = heap.host() else {
            return Err(Cause::NoHost);
        };
        match host.native_slot_written(index) {
            None => return Err(Cause::NoMirror),
            Some(false) => {
                return Err(if sampler {
                    Cause::NoSampler
                } else {
                    Cause::NoTexture
                });
            }
            Some(true) => {}
        }
        if sampler {
            return Ok(None);
        }
        match host.native_texture(index) {
            Some(Some(t)) => Ok(Some(t)),
            _ => Err(Cause::NoTexture),
        }
    }

    /// Why the slot `u` names, in the table starting at `table`, is in no
    /// bound heap.
    fn missing(&self, table: u64, u: &UsedResource) -> Cause {
        if self.heaps.iter().all(|&h| h == 0) {
            return Cause::NoneBound;
        }
        if let Some(heap) = self.heap_of(table) {
            // The table starts in a bound heap: the slot is past its end.
            let past = heap.overshoot(table + u64::from(u.table_offset_dwords) * 4);
            PAST[match past {
                0..=8 => 0,
                9..=64 => 1,
                65..=1024 => 2,
                _ => 3,
            }]
            .fetch_add(1, Relaxed);
            return Cause::PastEnd;
        }
        if crate::descriptor::in_shader_heap(table) {
            Cause::OtherHeap
        } else {
            Cause::NoHeap
        }
    }
}

/// The census line: stopped binds and failing slots by cause.
pub(crate) fn report() {
    let load = |a: &AtomicU64| a.load(Relaxed);
    let by = |f: &dyn Fn(usize) -> String| {
        (0..CAUSES)
            .map(f)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let binds = by(&|i| {
        let (plain, bindless) = (load(&BINDS[i][0]), load(&BINDS[i][1]));
        if plain + bindless == 0 {
            return String::new();
        }
        format!(
            "{} {} ({} of them bindless)",
            CAUSE_NAMES[i],
            plain + bindless,
            bindless
        )
    });
    let slots = by(&|i| {
        let (views, samplers) = (load(&SLOTS[i][0]), load(&SLOTS[i][1]));
        if views + samplers == 0 {
            return String::new();
        }
        format!(
            "{} {} ({} samplers)",
            CAUSE_NAMES[i],
            views + samplers,
            samplers
        )
    });
    tracing::info!(
        "native Metal texture binds by cause: {} immediate samplers left to the static sampler table; stages checked: {} served ({} of them bindless), {} stopped ({} bindless); stopped binds, by their first failing slot: {binds}; failing slots in stopped binds: {slots}; slots past their heap's end by 1-8 / 9-64 / 65-1024 / more: {} / {} / {} / {}; stages with tables made afresh: {}, of them served {}",
        load(&IMMEDIATE),
        load(&STAGES[1][0]) + load(&STAGES[1][1]),
        load(&STAGES[1][1]),
        load(&STAGES[0][0]) + load(&STAGES[0][1]),
        load(&STAGES[0][1]),
        load(&PAST[0]),
        load(&PAST[1]),
        load(&PAST[2]),
        load(&PAST[3]),
        load(&FRESH[0]),
        load(&FRESH[1])
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texture(slot: u8, offset: u32) -> UsedResource {
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: offset,
            lower_bound: 0,
            stride: 8,
            dwords: 8,
            user_data: 0,
            slot,
        }
    }

    fn check(state: &State, used: &[UsedResource], made: &[(u8, u32)]) -> Result<(), TextureBlock> {
        state.native_texture_slots(false, used, made, false, &mut Vec::new())
    }

    fn binds(cause: Cause) -> u64 {
        BINDS[cause as usize].iter().map(|c| c.load(Relaxed)).sum()
    }

    fn slots(cause: Cause) -> u64 {
        SLOTS[cause as usize].iter().map(|c| c.load(Relaxed)).sum()
    }

    /// The immediate samplers of a program (the root signature fixes them)
    /// are no heap slots: the check passes them, whatever the list bound.
    /// They were most of the census's "a slot outside the bound heaps".
    #[test]
    fn an_immediate_sampler_is_no_table_slot() {
        let sampler = UsedResource {
            kind: ResourceType::Sampler,
            root: RootType::ImmediateSampler,
            dwords: 4,
            ..texture(0, 0)
        };
        let before = IMMEDIATE.load(Relaxed);
        let state = State::default();
        assert_eq!(check(&state, &[sampler, sampler], &[]), Ok(()));
        assert!(IMMEDIATE.load(Relaxed) >= before + 2);
        // A texture table next to it still has to be mapped.
        assert_eq!(
            check(&state, &[sampler, texture(0, 0)], &[]),
            Err(TextureBlock::Unmapped)
        );
        // A sampler of a heap table is still checked.
        let heap_sampler = UsedResource {
            root: RootType::Table,
            ..sampler
        };
        assert_eq!(
            check(&state, &[heap_sampler], &[]),
            Err(TextureBlock::Unmapped)
        );
    }

    #[test]
    fn the_old_classes_are_kept() {
        assert_eq!(CAUSE_NAMES.len(), CAUSES);
        assert_eq!(Cause::NoTexture as usize, CAUSES - 1);
        for cause in [
            Cause::RootUnset,
            Cause::RootOther,
            Cause::FreshSampler,
            Cause::NoneBound,
            Cause::OtherHeap,
            Cause::NoHeap,
            Cause::PastEnd,
            Cause::NoHost,
        ] {
            assert_eq!(cause.block(), TextureBlock::Unmapped, "{cause:?}");
        }
        assert_eq!(Cause::NoMirror.block(), TextureBlock::NoMirror);
        assert_eq!(Cause::NoSampler.block(), TextureBlock::NoSampler);
        assert_eq!(Cause::NoTexture.block(), TextureBlock::NoTexture);
    }

    /// A slot whose root parameter was never set, or holds something else,
    /// or whose list bound no heap, is told apart.
    #[test]
    fn a_slot_with_no_table_says_why() {
        let (unset, other, none) = (
            binds(Cause::RootUnset),
            binds(Cause::RootOther),
            binds(Cause::NoneBound),
        );
        let mut state = State::default();
        assert_eq!(
            check(&state, &[texture(0, 0)], &[]),
            Err(TextureBlock::Unmapped)
        );
        assert!(binds(Cause::RootUnset) > unset);
        state.graphics = vec![
            Root::Constants(vec![1, 2]),
            Root::View(0x1000),
            Root::Table(0x4000),
        ];
        assert_eq!(
            check(&state, &[texture(0, 0)], &[]),
            Err(TextureBlock::Unmapped)
        );
        assert_eq!(
            check(&state, &[texture(1, 0)], &[]),
            Err(TextureBlock::Unmapped)
        );
        assert!(binds(Cause::RootOther) >= other + 2);
        // A table, but the list bound no heap.
        assert_eq!(
            check(&state, &[texture(2, 0)], &[]),
            Err(TextureBlock::Unmapped)
        );
        assert!(binds(Cause::NoneBound) > none);
        // Nothing the shader reads through tables: nothing stops it.
        assert_eq!(check(&state, &[], &[]), Ok(()));
    }

    /// The first failing slot counts for its bind, later ones for their
    /// slots only.
    #[test]
    fn the_first_failing_slot_is_the_binds() {
        let (unset, slots_unset, slots_other) = (
            binds(Cause::RootUnset),
            slots(Cause::RootUnset),
            slots(Cause::RootOther),
        );
        // `State` has a `Drop`: no struct update.
        #[allow(clippy::field_reassign_with_default)]
        let state = {
            let mut state = State::default();
            state.graphics = vec![Root::None, Root::Constants(Vec::new())];
            state
        };
        let sampler = UsedResource {
            kind: ResourceType::Sampler,
            dwords: 4,
            ..texture(1, 0)
        };
        let used = [texture(0, 0), texture(0, 8), sampler];
        assert_eq!(check(&state, &used, &[]), Err(TextureBlock::Unmapped));
        assert!(binds(Cause::RootUnset) > unset);
        assert!(slots(Cause::RootUnset) >= slots_unset + 2);
        assert!(slots(Cause::RootOther) > slots_other);
    }
}
