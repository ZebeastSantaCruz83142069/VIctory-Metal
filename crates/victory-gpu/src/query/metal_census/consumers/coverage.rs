//! Match resolved occlusion slots to ordered submitted scopes.
//! A match records an observed marker pair before the resolve. The earlier-chunk
//! count is only a candidate: discarded marker-only streams, GPU completion and
//! queue coalescing can change which query result the resolve actually observes.

use crate::metal::stream::Kind;
use std::collections::HashMap;
use std::collections::hash_map::Entry;

#[derive(Clone, Copy)]
pub(super) struct Resolve {
    pub(super) word: usize,
    pub(super) heap: u64,
    pub(super) first: u32,
    pub(super) last: u32,
}

#[derive(Default)]
pub(super) struct Counts {
    pub(super) same_segment: u64,
    pub(super) earlier_segment: u64,
    pub(super) earlier_chunk: u64,
    pub(super) unmatched: u64,
}

impl Counts {
    pub(super) fn add(&mut self, other: Self) {
        self.same_segment += other.same_segment;
        self.earlier_segment += other.earlier_segment;
        self.earlier_chunk += other.earlier_chunk;
        self.unmatched += other.unmatched;
    }
}

enum Scope {
    Open { queue: usize, recording: u64 },
    Closed { queue: usize, segment: u64, chunk: u64 },
    Ambiguous,
}

/// Tracks marker order across submitted chunks. Matches across chunks do not
/// establish that their Metal results remain available across command buffers.
#[derive(Default)]
pub(crate) struct ReadyScopes {
    scopes: HashMap<(u64, u32), Scope>,
    segment: u64,
    chunk: u64,
}

impl ReadyScopes {
    pub(super) fn segment(
        &mut self,
        chunk: u64,
        queue: usize,
        recording: u64,
        words: &[u64],
        resolves: impl Iterator<Item = Resolve>,
    ) -> Counts {
        self.segment += 1;
        self.chunk = chunk;
        // Bound diagnostic storage. After a reset, unmatched slots stay unknown.
        if self.scopes.len() > 100_000 {
            self.scopes.clear();
        }
        let mut counts = Counts::default();
        let mut resolves = resolves.peekable();
        let mut word = 0;
        loop {
            while resolves.peek().is_some_and(|resolve| resolve.word <= word) {
                let resolve = resolves.next().unwrap();
                for index in resolve.first..=resolve.last {
                    match self.scopes.get(&(resolve.heap, index)) {
                        Some(Scope::Closed { queue: owner, segment, chunk: prior }) if *owner == queue => {
                            if *prior != chunk {
                                counts.earlier_chunk += 1;
                            } else if *segment == self.segment {
                                counts.same_segment += 1;
                            } else {
                                counts.earlier_segment += 1;
                            }
                        }
                        _ => counts.unmatched += 1,
                    }
                }
            }
            let Some(&header) = words.get(word) else { break };
            let len = ((header >> 16) & 0xffff) as usize;
            if len == 0 || len > words.len() - word {
                self.scopes.clear();
                break;
            }
            let kind = header as u16;
            if kind == Kind::VisibilityScope as u16 && len == 5 && queue != 0 {
                let marker = &words[word + 1..word + len];
                if marker[0] <= 1 && marker[1] != 0 && marker[1] == recording && marker[2] != 0
                    && let Ok(index) = u32::try_from(marker[3])
                {
                    self.mark((marker[2], index), queue, recording, marker[0] == 1);
                }
            }
            if kind == Kind::Drain as u16 || kind == Kind::TemporalUpscale as u16 {
                for scope in self.scopes.values_mut() {
                    if matches!(scope, Scope::Open { .. }) {
                        *scope = Scope::Ambiguous;
                    }
                }
            }
            word += len;
        }
        for resolve in resolves {
            counts.unmatched += u64::from(resolve.last - resolve.first) + 1;
        }
        counts
    }

    fn mark(&mut self, key: (u64, u32), queue: usize, recording: u64, begin: bool) {
        match self.scopes.entry(key) {
            Entry::Vacant(entry) => {
                entry.insert(if begin { Scope::Open { queue, recording } } else { Scope::Ambiguous });
            }
            Entry::Occupied(mut entry) => {
                let next = match entry.get() {
                    Scope::Closed { queue: owner, .. } if begin && *owner == queue => {
                        Scope::Open { queue, recording }
                    }
                    Scope::Open { queue: owner, recording: start }
                        if !begin && *owner == queue && *start == recording =>
                    {
                        Scope::Closed { queue, segment: self.segment, chunk: self.chunk }
                    }
                    _ => Scope::Ambiguous,
                };
                entry.insert(next);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marker(begin: bool, recording: u64, heap: u64, index: u32) -> [u64; 5] {
        [Kind::VisibilityScope as u64 | 5 << 16, u64::from(begin), recording, heap, u64::from(index)]
    }

    #[test]
    fn counts_only_pairs_ending_before_each_resolve_on_the_right_queue() {
        let mut scopes = ReadyScopes::default();
        let begin = marker(true, 3, 9, 2);
        let end = marker(false, 3, 9, 2);
        let words = [begin, end].concat();
        let early = Resolve { word: 5, heap: 9, first: 2, last: 2 };
        let late = Resolve { word: 10, ..early };
        let counts = scopes.segment(1, 1, 3, &words, [early, late].into_iter());
        assert_eq!((counts.same_segment, counts.earlier_segment, counts.unmatched), (1, 0, 1));

        let range = Resolve { word: 0, first: 1, last: 3, ..late };
        let counts = scopes.segment(1, 2, 3, &[], [range].into_iter());
        assert_eq!((counts.earlier_segment, counts.unmatched), (0, 3));
        let counts = scopes.segment(1, 1, 4, &[], [range].into_iter());
        assert_eq!((counts.same_segment, counts.earlier_segment, counts.unmatched), (0, 1, 2));

        scopes.segment(1, 2, 3, &words, std::iter::empty());
        let counts = scopes.segment(1, 1, 4, &[], [range].into_iter());
        assert_eq!((counts.earlier_segment, counts.unmatched), (0, 3));
    }

    #[test]
    fn rejects_duplicate_and_interrupted_scope_markers() {
        let mut scopes = ReadyScopes::default();
        let begin = marker(true, 3, 9, 2);
        let end = marker(false, 3, 9, 2);
        let duplicate = [begin, begin, end].concat();
        let resolve = Resolve { word: 15, heap: 9, first: 2, last: 2 };
        let counts = scopes.segment(1, 1, 3, &duplicate, [resolve].into_iter());
        assert_eq!(counts.unmatched, 1);

        let mut scopes = ReadyScopes::default();
        let mut interrupted = begin.to_vec();
        interrupted.push(Kind::Drain as u64 | 1 << 16);
        interrupted.extend_from_slice(&end);
        let resolve = Resolve { word: interrupted.len(), ..resolve };
        let counts = scopes.segment(1, 1, 3, &interrupted, [resolve].into_iter());
        assert_eq!(counts.unmatched, 1);
    }
    #[test]
    fn distinguishes_prior_chunk_and_invalidates_cross_queue_reuse() {
        let mut scopes = ReadyScopes::default();
        let words = [marker(true, 3, 9, 2), marker(false, 3, 9, 2)].concat();
        scopes.segment(11, 1, 3, &words, std::iter::empty());
        let resolve = Resolve { word: 0, heap: 9, first: 2, last: 2 };
        let counts = scopes.segment(12, 1, 4, &[], [resolve].into_iter());
        assert_eq!((counts.earlier_chunk, counts.unmatched), (1, 0));
        scopes.segment(13, 2, 3, &words, std::iter::empty());
        let counts = scopes.segment(14, 1, 4, &[], [resolve].into_iter());
        assert_eq!((counts.earlier_chunk, counts.unmatched), (0, 1));
    }

}
