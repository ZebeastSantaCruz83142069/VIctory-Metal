//! Where title memory is, as Metal buffers (docs/metal/DECISIONS.md D7).
//!
//! The title sees its physical pages through many section views at different
//! offsets. Metal buffers that overlap partially lose each other's updates
//! inside one command buffer, whatever barrier is used (measured by
//! `examples/bridge_smoke.rs`). So the backend makes one *canonical* buffer
//! per section, over its own view of the whole section, and resolves every
//! title address through the title's views to (canonical buffer, section
//! offset). All GPU access to a page then goes through one buffer object.
//!
//! Private title memory (VirtualAlloc) is different: a NoCopy buffer cannot
//! be made over pages only reserved, and one made over committed pages keeps
//! them after Wine decommits and commits the range again (both measured). So
//! a private region gets a buffer per commit, over the committed range, and a
//! commit overlapping earlier regions replaces them: their buffers go (the
//! title decommits through the host itself, which we do not see, and every
//! commit after it does pass through `xmem`).
//!
//! Pure bookkeeping, no I/O: the caller makes and frees the buffers.

use std::collections::{BTreeMap, HashMap};

/// A title range as a buffer and an offset into it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolved {
    /// The canonical buffer's id.
    pub buffer: u32,
    pub offset: u64,
}

#[derive(Clone, Copy, Debug)]
struct Section {
    buffer: u32,
    size: usize,
}

#[derive(Clone, Copy, Debug)]
struct View {
    len: usize,
    section: usize,
    offset: usize,
}

/// Sections (by the caller's key) with their canonical buffers, and the
/// title's views of them.
#[derive(Default)]
pub struct Registry {
    sections: HashMap<usize, Section>,
    views: BTreeMap<usize, View>,
    /// Committed private ranges: start → (length, buffer).
    regions: BTreeMap<usize, (usize, u32)>,
    /// Buffers over title ranges that views of several sections show one
    /// after another ([`Registry::views_over`]): start → (length, buffer).
    /// They alias the sections' canonical buffers, and go when a view under
    /// them changes ([`Registry::take_spans`]).
    spans: BTreeMap<usize, (usize, u32)>,
}

impl Registry {
    /// Section `key` of `size` bytes has canonical buffer `buffer`.
    pub fn add_section(&mut self, key: usize, size: usize, buffer: u32) {
        self.sections.insert(key, Section { buffer, size });
    }

    /// Forgets section `key` and the views of it; returns its buffer, for the
    /// caller to free.
    pub fn remove_section(&mut self, key: usize) -> Option<u32> {
        let s = self.sections.remove(&key)?;
        self.views.retain(|_, v| v.section != key);
        Some(s.buffer)
    }

    /// The title mapped `[at, at + len)` to section `key` from `offset`.
    /// Returns false (and records nothing) for an unknown section or a view
    /// past its end. A view replacing others at the same addresses replaces
    /// them.
    pub fn add_view(&mut self, at: usize, len: usize, key: usize, offset: usize) -> bool {
        let Some(s) = self.sections.get(&key) else {
            return false;
        };
        if len == 0 || offset.checked_add(len).is_none_or(|end| end > s.size) {
            return false;
        }
        self.remove_views(at, len);
        self.views.insert(
            at,
            View {
                len,
                section: key,
                offset,
            },
        );
        true
    }

    /// The title unmapped the view at `at`.
    pub fn remove_view(&mut self, at: usize) {
        self.views.remove(&at);
    }

    /// Forgets the views overlapping `[at, at + len)`, trimming those that
    /// reach outside it.
    pub fn remove_views(&mut self, at: usize, len: usize) {
        let end = at.saturating_add(len);
        let first = self
            .views
            .range(..at)
            .next_back()
            .filter(|(b, v)| **b + v.len > at)
            .map(|(b, _)| *b);
        let hit: Vec<usize> = first
            .into_iter()
            .chain(self.views.range(at..end).map(|(b, _)| *b))
            .collect();
        for b in hit {
            let v = self.views.remove(&b).unwrap();
            if b < at {
                self.views.insert(b, View { len: at - b, ..v });
            }
            if b + v.len > end {
                let cut = end - b;
                self.views.insert(
                    end,
                    View {
                        len: v.len - cut,
                        offset: v.offset + cut,
                        ..v
                    },
                );
            }
        }
    }

    /// `[at, at + len)` was committed as private memory with buffer `buffer`
    /// over it. Returns the buffers of the regions it overlaps, which it
    /// replaces, for the caller to free.
    pub fn add_region(&mut self, at: usize, len: usize, buffer: u32) -> Vec<u32> {
        let end = at.saturating_add(len);
        let first = self
            .regions
            .range(..at)
            .next_back()
            .filter(|(b, r)| **b + r.0 > at)
            .map(|(b, _)| *b);
        let hit: Vec<usize> = first
            .into_iter()
            .chain(self.regions.range(at..end).map(|(b, _)| *b))
            .collect();
        let gone = hit
            .iter()
            .filter_map(|b| self.regions.remove(b))
            .map(|(_, id)| id)
            .collect();
        if len != 0 {
            self.regions.insert(at, (len, buffer));
        }
        gone
    }

    /// The title released the reservation at `at`: the regions starting there.
    pub fn remove_region(&mut self, at: usize) -> Option<u32> {
        self.regions.remove(&at).map(|(_, id)| id)
    }

    /// `[at, at + len)` as one buffer and offset: in title views that show
    /// consecutive bytes of one section (views mapped one after the other
    /// count, as the title's per-page mappings do), or in one committed
    /// private region.
    pub fn resolve(&self, at: usize, len: usize) -> Option<Resolved> {
        let within = |map: &BTreeMap<usize, (usize, u32)>| {
            let (&base, &(rlen, buffer)) = map.range(..=at).next_back()?;
            (at.checked_add(len)? <= base + rlen).then_some(Resolved {
                buffer,
                offset: (at - base) as u64,
            })
        };
        self.resolve_physical(at, len)
            .or_else(|| within(&self.regions))
            .or_else(|| within(&self.spans))
    }

    /// The title range of the views that show all of `[at, at + len)` one
    /// after another with no gap, when they are not consecutive bytes of
    /// one section (views of several sections, or of one section out of
    /// order; else [`Registry::resolve`] takes it already): their first
    /// one's start and their length together. A buffer over that title
    /// range ([`Registry::add_span`]) holds the bytes the title sees there.
    pub fn views_over(&self, at: usize, len: usize) -> Option<(usize, usize)> {
        let end = at.checked_add(len)?;
        let (&first, v) = self
            .views
            .range(..=at)
            .next_back()
            .filter(|(b, v)| **b + v.len > at)?;
        // Whether the bytes stop being consecutive bytes of one section
        // somewhere: another section, or the same one at another offset
        // (pages the title mapped out of order).
        let (mut to, mut section, mut offset) = (first + v.len, v.section, v.offset + v.len);
        let mut broken = false;
        while to < end {
            let next = self.views.get(&to)?;
            broken |= next.section != section || next.offset != offset;
            (section, offset) = (next.section, next.offset + next.len);
            to += next.len;
        }
        broken.then_some((first, to - first))
    }

    /// A buffer `buffer` over title range `[at, at + len)`, which views of
    /// several sections show ([`Registry::views_over`]).
    pub fn add_span(&mut self, at: usize, len: usize, buffer: u32) {
        self.spans.insert(at, (len, buffer));
    }

    /// Forgets the spans overlapping `[at, at + len)` (views under them
    /// change) and returns their buffers, for the caller to free.
    pub fn take_spans(&mut self, at: usize, len: usize) -> Vec<u32> {
        let end = at.saturating_add(len);
        let hit: Vec<usize> = self
            .spans
            .iter()
            .filter(|(b, (l, _))| **b < end && **b + *l > at)
            .map(|(b, _)| *b)
            .collect();
        hit.iter()
            .filter_map(|b| self.spans.remove(b))
            .map(|(_, id)| id)
            .collect()
    }

    /// Whether a committed private region holds `at`.
    pub fn is_region(&self, at: usize) -> bool {
        self.regions
            .range(..=at)
            .next_back()
            .is_some_and(|(b, r)| at < b + r.0)
    }

    /// Spans known, and their bytes.
    pub fn span_counts(&self) -> (usize, usize) {
        (self.spans.len(), self.spans.values().map(|s| s.0).sum())
    }

    /// How many bytes from `at` lie in the one canonical buffer `at` resolves
    /// in: a prefix of a range [`Registry::resolve`] refuses whole.
    pub fn covered(&self, at: usize) -> Option<usize> {
        if let Some((&base, v)) = self
            .views
            .range(..=at)
            .next_back()
            .filter(|(b, v)| **b + v.len > at)
        {
            let (mut covered_to, mut section_to) = (base + v.len, v.offset + v.len);
            while let Some(next) = self.views.get(&covered_to) {
                if next.section != v.section || next.offset != section_to {
                    break;
                }
                covered_to += next.len;
                section_to += next.len;
            }
            return Some(covered_to - at);
        }
        let (&base, &(rlen, _)) = self.regions.range(..=at).next_back()?;
        (at < base + rlen).then(|| base + rlen - at)
    }

    /// The whole run of title memory around `at` that lies in one canonical
    /// buffer: its start and length (consecutive views of one section, or a
    /// private region). Every address in it resolves with every length up to
    /// the run's end.
    pub fn run(&self, at: usize) -> Option<(usize, usize)> {
        if let Some((&base, v)) = self
            .views
            .range(..=at)
            .next_back()
            .filter(|(b, v)| **b + v.len > at)
        {
            let (mut start, mut first) = (base, *v);
            while let Some((&b, p)) = self.views.range(..start).next_back() {
                if b + p.len != start
                    || p.section != first.section
                    || p.offset + p.len != first.offset
                {
                    break;
                }
                (start, first) = (b, *p);
            }
            return Some((start, at - start + self.covered(at)?));
        }
        let (&base, &(rlen, _)) = self.regions.range(..=at).next_back()?;
        (at < base + rlen).then_some((base, rlen))
    }

    /// The lowest address at or past `at` where a title view or a private
    /// region starts: past memory no run holds, where the next one may.
    pub fn next_start(&self, at: usize) -> Option<usize> {
        let view = self.views.range(at..).next().map(|(&b, _)| b);
        let region = self.regions.range(at..).next().map(|(&b, _)| b);
        match (view, region) {
            (Some(v), Some(r)) => Some(v.min(r)),
            (v, r) => v.or(r),
        }
    }

    fn resolve_physical(&self, at: usize, len: usize) -> Option<Resolved> {
        let (&base, v) = self
            .views
            .range(..=at)
            .next_back()
            .filter(|(b, v)| **b + v.len > at)?;
        let start = v.offset + (at - base);
        let (mut covered_to, mut section_to) = (base + v.len, v.offset + v.len);
        let end = at.checked_add(len)?;
        while covered_to < end {
            let next = self.views.get(&covered_to)?;
            if next.section != v.section || next.offset != section_to {
                return None;
            }
            covered_to += next.len;
            section_to += next.len;
        }
        Some(Resolved {
            buffer: self.sections[&v.section].buffer,
            offset: start as u64,
        })
    }

    /// Sections and title views known.
    pub fn counts(&self) -> (usize, usize) {
        (self.sections.len(), self.views.len())
    }

    /// Private regions known, and their bytes.
    pub fn region_counts(&self) -> (usize, usize) {
        (self.regions.len(), self.regions.values().map(|r| r.0).sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const P: usize = 64 << 10;

    fn two_sections() -> Registry {
        let mut r = Registry::default();
        r.add_section(1, 64 * P, 10);
        r.add_section(2, 16 * P, 20);
        r
    }

    #[test]
    fn resolves_through_views_at_any_offset() {
        let mut r = two_sections();
        // The same section pages through two views at different offsets.
        assert!(r.add_view(0x1000_0000, 8 * P, 1, 4 * P));
        assert!(r.add_view(0x2000_0000, 8 * P, 1, 8 * P));
        let a = r.resolve(0x1000_0000 + 5 * P + 12, 64).unwrap();
        let b = r.resolve(0x2000_0000 + P + 12, 64).unwrap();
        // Both name the same canonical bytes.
        assert_eq!(
            a,
            Resolved {
                buffer: 10,
                offset: (9 * P + 12) as u64
            }
        );
        assert_eq!(a, b);
        assert_eq!(r.resolve(0x3000_0000, 4), None);
    }

    #[test]
    fn consecutive_views_join_and_others_do_not() {
        let mut r = two_sections();
        // Per-page mappings, consecutive in the section: one range.
        for k in 0..4 {
            assert!(r.add_view(0x1000_0000 + k * P, P, 1, (10 + k) * P));
        }
        assert_eq!(
            r.resolve(0x1000_0000 + P / 2, 3 * P),
            Some(Resolved {
                buffer: 10,
                offset: (10 * P + P / 2) as u64
            })
        );
        // A page from elsewhere in the section breaks the run.
        assert!(r.add_view(0x1000_0000 + 4 * P, P, 1, 40 * P));
        assert_eq!(r.resolve(0x1000_0000 + 3 * P, 2 * P), None);
        // Another section breaks it too.
        assert!(r.add_view(0x1000_0000 + 5 * P, P, 2, 0));
        assert_eq!(r.resolve(0x1000_0000 + 4 * P + 8, 2 * P - 8), None);
        // A range ending in a gap does not resolve.
        assert_eq!(r.resolve(0x1000_0000 + 5 * P, 2 * P), None);
    }

    /// `covered` gives the prefix `resolve` takes whole: through
    /// consecutive views of one section, and to a private region's end.
    #[test]
    fn covered_is_the_prefix_that_resolves() {
        let mut r = two_sections();
        for k in 0..3 {
            assert!(r.add_view(0x1000_0000 + k * P, P, 1, (10 + k) * P));
        }
        // The next page is from another section: the run ends before it.
        assert!(r.add_view(0x1000_0000 + 3 * P, P, 2, 0));
        let at = 0x1000_0000 + P / 2;
        let n = r.covered(at).unwrap();
        assert_eq!(n, 3 * P - P / 2);
        assert!(r.resolve(at, n).is_some());
        assert!(r.resolve(at, n + 1).is_none());
        assert_eq!(r.covered(0x3000_0000), None);
        // A private region: to its end.
        assert!(r.add_region(0x5000_0000, 4 * P, 7).is_empty());
        assert_eq!(r.covered(0x5000_0000 + P), Some(3 * P));
        assert!(r.resolve(0x5000_0000 + P, 3 * P).is_some());
        assert!(r.resolve(0x5000_0000 + P, 3 * P + 1).is_none());
        assert_eq!(r.covered(0x5000_0000 + 4 * P), None);
    }

    /// `run` reaches back and forth through consecutive views of one
    /// section, stops at a jump or another section, and is a whole region.
    #[test]
    fn run_is_the_whole_stretch_in_one_buffer() {
        let mut r = two_sections();
        // A jump in the section before, three consecutive pages, another section after.
        assert!(r.add_view(0x1000_0000, P, 1, 40 * P));
        for k in 1..4 {
            assert!(r.add_view(0x1000_0000 + k * P, P, 1, (10 + k) * P));
        }
        assert!(r.add_view(0x1000_0000 + 4 * P, P, 2, 0));
        let run = (0x1000_0000 + P, 3 * P);
        for at in [run.0, run.0 + P + 5, run.0 + 3 * P - 1] {
            assert_eq!(r.run(at), Some(run), "{at:#x}");
        }
        assert!(r.resolve(run.0, run.1).is_some());
        assert_eq!(r.run(0x1000_0000 + 8), Some((0x1000_0000, P)));
        assert_eq!(r.run(0x3000_0000), None);
        assert!(r.add_region(0x5000_0000, 4 * P, 7).is_empty());
        assert_eq!(r.run(0x5000_0000 + 3 * P), Some((0x5000_0000, 4 * P)));
    }

    #[test]
    fn remapping_and_unmapping() {
        let mut r = two_sections();
        assert!(r.add_view(0x1000_0000, 8 * P, 1, 0));
        // Remapping the middle replaces it, trimming the view around it.
        assert!(r.add_view(0x1000_0000 + 2 * P, 2 * P, 2, 4 * P));
        assert_eq!(r.counts().1, 3);
        assert_eq!(
            r.resolve(0x1000_0000 + P, 8),
            Some(Resolved {
                buffer: 10,
                offset: P as u64
            })
        );
        assert_eq!(
            r.resolve(0x1000_0000 + 2 * P, 8),
            Some(Resolved {
                buffer: 20,
                offset: (4 * P) as u64
            })
        );
        assert_eq!(
            r.resolve(0x1000_0000 + 5 * P, 8),
            Some(Resolved {
                buffer: 10,
                offset: (5 * P) as u64
            })
        );
        r.remove_view(0x1000_0000 + 2 * P);
        assert_eq!(r.resolve(0x1000_0000 + 2 * P, 8), None);
        // Dropping a section drops its views and hands back its buffer.
        assert_eq!(r.remove_section(1), Some(10));
        assert_eq!(r.resolve(0x1000_0000, 8), None);
        assert_eq!(r.counts(), (1, 0));
    }

    #[test]
    fn private_regions_replace_what_they_overlap() {
        let mut r = Registry::default();
        assert!(r.add_region(0x5000_0000, 4 * P, 1).is_empty());
        assert!(r.add_region(0x5000_0000 + 8 * P, 2 * P, 2).is_empty());
        assert_eq!(
            r.resolve(0x5000_0000 + P, 64),
            Some(Resolved {
                buffer: 1,
                offset: P as u64
            })
        );
        // Not across two regions, nor past one.
        assert_eq!(r.resolve(0x5000_0000 + 3 * P, 2 * P), None);
        assert_eq!(r.resolve(0x5000_0000 + 4 * P, 8), None);
        // Committed again over the first and part of the second: both go.
        let mut gone = r.add_region(0x5000_0000 + 2 * P, 7 * P, 3);
        gone.sort();
        assert_eq!(gone, [1, 2]);
        assert_eq!(
            r.resolve(0x5000_0000 + 2 * P, 7 * P),
            Some(Resolved {
                buffer: 3,
                offset: 0
            })
        );
        assert_eq!(r.resolve(0x5000_0000, 8), None);
        assert_eq!(r.region_counts(), (1, 7 * P));
        assert_eq!(r.remove_region(0x5000_0000 + 2 * P), Some(3));
        assert_eq!(r.region_counts(), (0, 0));
    }

    #[test]
    fn physical_views_win_over_regions() {
        let mut r = two_sections();
        assert!(r.add_view(0x1000_0000, P, 1, 0));
        r.add_region(0x1000_0000, P, 7);
        assert_eq!(r.resolve(0x1000_0000, 8).unwrap().buffer, 10);
    }

    #[test]
    fn rejects_bad_views() {
        let mut r = two_sections();
        assert!(!r.add_view(0x1000_0000, P, 9, 0)); // unknown section
        assert!(!r.add_view(0x1000_0000, 2 * P, 2, 15 * P)); // past its end
        assert!(!r.add_view(0x1000_0000, 0, 2, 0)); // empty
        assert_eq!(r.counts().1, 0);
    }

    /// `next_start` finds the next view or region at or past an address.
    #[test]
    fn next_start_finds_the_next_view_or_region() {
        let mut r = Registry::default();
        r.add_section(1, 0x40000, 10);
        assert!(r.add_view(0x10_0000, 0x10000, 1, 0));
        r.add_region(0x20_0000, 0x10000, 11);
        assert_eq!(r.next_start(0), Some(0x10_0000));
        assert_eq!(r.next_start(0x10_0000), Some(0x10_0000));
        assert_eq!(r.next_start(0x10_0001), Some(0x20_0000));
        assert_eq!(r.next_start(0x20_0001), None);
    }

    /// Views of two sections one after another: no canonical buffer holds
    /// both, `views_over` gives their range, a span over it resolves, and
    /// changing a view under it takes it away.
    #[test]
    fn views_of_several_sections_get_a_span() {
        let mut r = Registry::default();
        r.add_section(1, 0x40000, 10);
        r.add_section(2, 0x40000, 20);
        assert!(r.add_view(0x10_0000, 0x10000, 1, 0));
        assert!(r.add_view(0x11_0000, 0x10000, 2, 0x10000));
        assert!(r.add_view(0x12_0000, 0x10000, 2, 0x20000));
        assert!(r.resolve(0x10_8000, 0x10000).is_none());
        // Inside one section's views it resolves already: no span.
        assert_eq!(r.views_over(0x11_0000, 0x20000), None);
        // The views under the range only.
        assert_eq!(r.views_over(0x10_8000, 0x10000), Some((0x10_0000, 0x20000)));
        assert_eq!(r.views_over(0x10_8000, 0x20000), Some((0x10_0000, 0x30000)));
        // Past the views: none.
        assert_eq!(r.views_over(0x10_8000, 0x30000), None);
        r.add_span(0x10_0000, 0x20000, 30);
        let got = r.resolve(0x10_8000, 0x10000).unwrap();
        assert_eq!((got.buffer, got.offset), (30, 0x8000));
        assert_eq!(r.span_counts(), (1, 0x20000));
        // The one-section ranges keep their own buffer.
        assert_eq!(r.resolve(0x11_0000, 0x20000).unwrap().buffer, 20);
        assert!(r.take_spans(0x12_0000, 0x10000).is_empty());
        assert_eq!(r.take_spans(0x11_0000, 0x10000), [30]);
        assert!(r.resolve(0x10_8000, 0x10000).is_none());
        assert!(r.take_spans(0, usize::MAX).is_empty());
        // One section's pages mapped out of order need a span too.
        assert!(r.add_view(0x20_0000, 0x10000, 1, 0x20000));
        assert!(r.add_view(0x21_0000, 0x10000, 1, 0x10000));
        assert!(r.resolve(0x20_8000, 0x10000).is_none());
        assert_eq!(r.views_over(0x20_8000, 0x10000), Some((0x20_0000, 0x20000)));
    }
}
