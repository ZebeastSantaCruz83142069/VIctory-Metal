//! `VICTORY_WATCH_STRIPES=1` (off unless set): the
//! write watch with stripe locks. Without the switch every change of a
//! block's protection is made under the guard lock ([`GUARDS`]), so a title
//! thread's write fault waits for every take that is guarding pages, and a
//! take for every fault, each for the length of the others' calls into Wine.
//! With it a block's protection changes under the lock of its stripe (4 MiB
//! of addresses a stripe, [`PAGE_LOCKS`]) and outside the guard lock, which
//! is held only to read and change the tables: decide under it, let go,
//! call Wine, and take it again to publish what was guarded.
//!
//! The rules:
//! - A thread holds one stripe's lock at most, and takes it before the guard
//!   lock, never while it holds that.
//! - A block enters `protected` after it was made read-only and leaves it
//!   before it is made writable, both by a thread holding its stripe, so a
//!   block found in `protected` under the guard lock by a thread that holds
//!   its stripe is read-only (or about to be opened by a fault under a lock:
//!   [`open_under_lock`], which [`OPENED_SEQ`] gives away).
//!
//! The functions here are the twins of those in the parent that change a
//! protection: the parent's run without the switch, as before; these with
//! it. Between the two marks below they are the stripe-lock forms (the
//! twin of `f` is `f_striped`), with two changes for the 4 KiB pages
//! (`VICTORY_WATCH_SUBPAGES`): a block that leaves `protected` leaves
//! `exempt` ([`Guards::unprotect`]), and one that enters it starts with
//! none. What follows the second mark is this line's own.

use super::*;

// ---- the stripe locks ----

/// Per-4 MiB (64 × 64 KiB page) stripe locks serializing `VirtualProtect`
/// syscalls per stripe completely outside the global `GUARDS` lock (512
/// stripes = 2 GiB wrap so concurrent faults and takes rarely collide).
///
/// Lock-order invariant: at most ONE `PAGE_LOCKS[s]` is ever held at a time,
/// and it is ALWAYS acquired before `GUARDS` (never while holding `GUARDS`).
const PAGE_STRIPES: usize = 512;

const PAGE_STRIPE_SHIFT: usize = 6;

static PAGE_LOCKS: [Mutex<()>; PAGE_STRIPES] = [const { Mutex::new(()) }; PAGE_STRIPES];

#[inline]
pub(super) fn page_stripe(page: usize) -> usize {
    (page >> PAGE_STRIPE_SHIFT) & (PAGE_STRIPES - 1)
}

pub(super) struct StripeLock {
    guard: Option<std::sync::MutexGuard<'static, ()>>,
}

impl Drop for StripeLock {
    fn drop(&mut self) {
        drop(self.guard.take());
        HOLDING_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

pub(super) fn page_lock(stripe: usize) -> StripeLock {
    let guard = match PAGE_LOCKS[stripe].try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let g = PAGE_LOCKS[stripe].lock().unwrap_or_else(|e| e.into_inner());
            let us = waited_for_guards(started);
            DIAG[0].fetch_add(us, Ordering::Relaxed);
            g
        }
    };
    HOLDING_DEPTH.with(|d| d.set(d.get() + 1));
    StripeLock { guard: Some(guard) }
}

/// Restores `PAGE_READWRITE` on `[first, last)` outside `GUARDS` while the
/// caller holds `PAGE_LOCKS[page_stripe(p)]` for every page in `[first, last)`.
pub(super) fn protect_rw_raw(first: usize, last: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if first >= last {
        return;
    }
    let mut old = 0;
    if last - first == 1 {
        // SAFETY: a block we made read-only (failing harmlessly if it is gone).
        timed_protect(|| unsafe { VirtualProtect((first * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) } != 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::OpenPages, 1);
        return;
    }
    // SAFETY: blocks we made read-only.
    if !timed_protect(|| unsafe {
        VirtualProtect((first * PAGE) as *const _, (last - first) * PAGE, PAGE_READWRITE, &mut old)
    } != 0)
    {
        for page in first..last {
            // SAFETY: a block we made read-only (failing harmlessly if it is gone).
            timed_protect(|| unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) } != 0);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::OpenPages, (last - first) as u64);
}

/// Restores `PAGE_READWRITE` on sorted, deduped pages (all within one stripe)
/// in coalesced contiguous runs outside `GUARDS`.
fn protect_rw_runs(pages: &[usize]) {
    let mut i = 0;
    while i < pages.len() {
        let mut j = i + 1;
        while j < pages.len() && pages[j] == pages[j - 1] + 1 {
            j += 1;
        }
        DIAG[5].fetch_add(1, Ordering::Relaxed);
        protect_rw_raw(pages[i], pages[j - 1] + 1);
        i = j;
    }
}

/// Groups sorted, deduped page numbers by their [`page_stripe`], preserving
/// ascending page order within each stripe.
fn group_by_stripe(pages: &[usize]) -> Vec<(usize, Vec<usize>)> {
    if pages.is_empty() {
        return Vec::new();
    }
    let mut by: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut i = 0;
    while i < pages.len() {
        let s = page_stripe(pages[i]);
        let mut j = i + 1;
        while j < pages.len() && page_stripe(pages[j]) == s {
            j += 1;
        }
        if let Some(slot) = by.iter_mut().find(|(k, _)| *k == s) {
            slot.1.extend_from_slice(&pages[i..j]);
        } else {
            by.push((s, pages[i..j].to_vec()));
        }
        i = j;
    }
    by
}

/// Opens unheld `free` pages (sorted, deduped) outside `GUARDS` by locking
/// each stripe's `PAGE_LOCKS[s]` before removing from `g.protected` and
/// calling `VirtualProtect(PAGE_READWRITE)`.
fn open_free_pages_by_stripe(free: &[usize]) {
    for (stripe, spages) in group_by_stripe(free) {
        let _pl = page_lock(stripe);
        let to_open: Vec<usize> = {
            let mut g = guards();
            let mut out = Vec::new();
            for &page in &spages {
                if g.holders.contains_key(&page) {
                    continue;
                }
                let watched_elsewhere =
                    g.alias_of.get(&page).is_some_and(|o| o.iter().any(|p| g.holders.contains_key(p)));
                if !watched_elsewhere {
                    g.vetted.remove(&page);
                    forget_opened(page, page + 1);
                    forget_faulted(page, page + 1);
                    if g.unprotect(page) {
                        out.push(page);
                    }
                }
            }
            out
        };
        if !to_open.is_empty() {
            protect_rw_runs(&to_open);
        }
    }
}

/// Opens any protected pages among `pages` (sorted, deduped) outside `GUARDS`,
/// locking one stripe at a time. When `remark` is true, any page still found
/// protected under `PAGE_LOCKS[s]` is re-marked changed (with aliases) so a
/// concurrent `take` that raced in cannot swallow the notification.
pub(super) fn open_pages_by_stripe(pages: &[usize], remark: bool, save: bool) {
    for (stripe, spages) in group_by_stripe(pages) {
        let _pl = page_lock(stripe);
        let to_open: Vec<usize> = {
            let mut g = guards();
            let mut out = Vec::new();
            for &page in &spages {
                if g.unprotect(page) {
                    if remark {
                        mark_changed_with_aliases(&mut g, page, page + 1, save);
                    }
                    out.push(page);
                }
            }
            out
        };
        if !to_open.is_empty() {
            protect_rw_runs(&to_open);
        }
    }
}

/// For every 4 MiB stripe overlapped by `ranges` (each `[first, last)` in
/// pages), synchronizes with any in-flight `VirtualProtect` on that stripe and
/// opens any protected pages in `ranges`.
fn open_ranges_by_stripe(ranges: &[(usize, usize)], save: bool, clear_vetted: bool) {
    let mask = stripe_mask_for_ranges(ranges);
    open_ranges_with_mask(ranges, mask, save, clear_vetted);
}

/// Of the pages `whole` a take is about to guard, those left open are
/// taken out: pages open already (until [`RECHECK`] takes), and the
/// tracker's `hot` ones that may be, which open now. Returns `(opening, to_vp)`:
/// `opening` are the pages to mark changed in every tracker holding them, and
/// `to_vp` are those (plus aliases) currently in `g.protected` that the caller
/// must open via [`open_pages_by_stripe`] outside `GUARDS`.
fn keep_open_striped(g: &mut Guards, whole: &mut Vec<usize>, hot: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut opening = Vec::new();
    let mut closing = Vec::new();
    let mut alias_pages_to_open = Vec::new();
    whole.retain(|&p| {
        if let Some(takes) = g.open.get(&p) {
            let next = takes.fetch_add(1, Ordering::Relaxed).saturating_add(1);
            OPEN_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            if next >= RECHECK {
                closing.push(p);
                return true;
            }
            return false;
        }
        let page_ok = |q: usize| {
            !g.busy.iter().any(|&(a, b)| (a..b).contains(&q))
                && g.holders.get(&q).is_none_or(|hs| {
                    // Descriptor heaps are synced 25-40x per frame: keeping a heap
                    // page open forces re-scanning 2,048 slots on every submission.
                    // Frame-windowed streaks ensure only genuinely per-frame dynamic
                    // pages hot-open; allow moderately shared non-heap pages (<=64)
                    // so multi-texture dynamic pages avoid per-frame fault thrashing.
                    hs.len() <= 64
                        && hs.iter().all(|c| {
                            c.5 != crate::nmt_pages::Kind::Heap
                                && (!c.7.load(Ordering::Acquire)
                                    || !c.1.lock().unwrap_or_else(|e| e.into_inner()).armed(q))
                        })
                })
        };
        let eligible = hot.binary_search(&p).is_ok()
            && g.holders.contains_key(&p)
            && page_ok(p)
            && g.alias_of.get(&p).is_none_or(|others| others.iter().all(|&a| page_ok(a)));
        if eligible {
            opening.push(p);
            if let Some(others) = g.alias_of.get(&p) {
                for &a in others {
                    alias_pages_to_open.push(a);
                }
            }
        }
        !eligible
    });
    for p in closing {
        close(g, p);
    }
    let mut to_vp = Vec::new();
    let mut extra_open = Vec::new();
    for a in alias_pages_to_open {
        if g.protected.contains(&a) {
            to_vp.push(a);
        }
        if g.holders.contains_key(&a) && !g.open.contains_key(&a) {
            extra_open.push(a);
        }
    }
    for &p in &opening {
        if g.protected.contains(&p) {
            to_vp.push(p);
        }
        if g.open.insert(p, AtomicU32::new(0)).is_none() {
            OPEN_PAGES.fetch_add(1, Ordering::Relaxed);
            OPEN_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        }
    }
    for a in extra_open {
        if g.open.insert(a, AtomicU32::new(0)).is_none() {
            OPEN_PAGES.fetch_add(1, Ordering::Relaxed);
            OPEN_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        }
        opening.push(a);
    }
    to_vp.sort_unstable();
    to_vp.dedup();
    (opening, to_vp)
}

/// Applies `VirtualProtect(PAGE_READONLY)` outside `GUARDS` to sorted `(page,
/// region_end)` pairs all belonging to one locked stripe. Returns
/// `(succeeded_with_end, unmapped_pages)`.
fn protect_ro_runs(to_guard: &[(usize, usize)]) -> (Vec<(usize, usize)>, Vec<usize>) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualProtect, VirtualQuery,
    };
    #[cfg(feature = "diagnostics")]
    let counted = |calls: u64, pages: u64| {
        crate::copystat::add(crate::copystat::C::ProtectCalls, calls);
        crate::copystat::add(crate::copystat::C::ProtectPages, pages);
    };
    #[cfg(feature = "diagnostics")]
    let _timed = Timed(std::time::Instant::now(), crate::copystat::C::ProtectUs);
    let set = |from: usize, to: usize| {
        #[cfg(feature = "diagnostics")]
        counted(1, (to - from) as u64);
        #[cfg(test)]
        tests::PROTECTS.with(|n| n.set(n.get() + 1));
        let mut old = 0;
        forget_opened(from, to);
        crate::memory_kinds::guarded(from * PAGE, to - from);
        // SAFETY: title memory; only its protection changes.
        timed_protect(|| unsafe {
            VirtualProtect((from * PAGE) as *const _, (to - from) * PAGE, PAGE_READONLY, &mut old) != 0
        })
    };
    let is_unmapped = |page: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery((page * PAGE) as *const _, &mut info, size_of_val(&info)) };
        n == 0 || info.State != MEM_COMMIT
    };
    let mut succeeded = Vec::with_capacity(to_guard.len());
    let mut unmapped = Vec::new();
    let mut i = 0usize;
    while i < to_guard.len() {
        let first = i;
        let end_bound = to_guard[first].1;
        while i + 1 < to_guard.len()
            && to_guard[i + 1].0 == to_guard[i].0 + 1
            && to_guard[i + 1].0 < end_bound
        {
            i += 1;
        }
        let run = &to_guard[first..=i];
        i += 1;
        DIAG[3].fetch_add(1, Ordering::Relaxed);
        if set(run[0].0, run[run.len() - 1].0 + 1) {
            succeeded.extend_from_slice(run);
            continue;
        }
        for &(page, end) in run {
            DIAG[4].fetch_add(1, Ordering::Relaxed);
            if set(page, page + 1) {
                succeeded.push((page, end));
            } else if is_unmapped(page) {
                unmapped.push(page);
            }
        }
    }
    (succeeded, unmapped)
}

/// Resolves which sorted pages in `spages` need `VirtualProtect(PAGE_READONLY)`
/// under `g` while the caller holds `PAGE_LOCKS[stripe]`. Does NOT publish
/// `to_guard` into `g.protected` until after `protect_ro_runs` succeeds, so a
/// concurrent `take_guarded` can never observe a still-writable page as guarded.
/// Returns `(already_guarded, to_guard)`.
fn plan_stripe_protect(
    g: &Guards,
    spages: &[usize],
    asked: &[(usize, Option<usize>)],
    check_aliases: bool,
    alias_unmapped: &[usize],
) -> (Vec<usize>, Vec<(usize, usize)>) {
    let vetted = vetted_pages();
    let mut allowed = RuntimeRegions::default();
    let mut eligible = Vec::with_capacity(spages.len());
    for &p in spages {
        if !g.is_watched(p) || g.busy.iter().any(|&(a, b)| (a..b).contains(&p)) {
            continue;
        }
        if check_aliases
            && g.alias_of.get(&p).is_some_and(|o| {
                o.iter().any(|a| {
                    (!g.protected.contains(a) && alias_unmapped.binary_search(a).is_err())
                        || g.busy.iter().any(|&(x, y)| (x..y).contains(a))
                })
            })
        {
            continue;
        }
        eligible.push(p);
    }
    let mut run_ends = vec![0; eligible.len()];
    for i in (0..eligible.len()).rev() {
        run_ends[i] = match eligible.get(i + 1) {
            Some(&next) if next == eligible[i] + 1 => run_ends[i + 1],
            _ => eligible[i] + 1,
        };
    }
    let mut already = Vec::new();
    let mut to_guard = Vec::new();
    for (p, run_end) in eligible.into_iter().zip(run_ends) {
        if g.protected.contains(&p) {
            already.push(p);
            continue;
        }
        let region_end = if vetted && let Some(&end) = g.vetted.get(&p) {
            TIMES[4].fetch_add(1, Ordering::Relaxed);
            Some(end)
        } else if let Ok(i) = asked.binary_search_by_key(&p, |&(q, _)| q) {
            asked[i].1
        } else {
            allowed.region(p, run_end)
        };
        if let Some(end) = region_end {
            to_guard.push((p, end));
        }
    }
    (already, to_guard)
}

/// Guards sorted, deduped `pages` outside `GUARDS` (one `PAGE_LOCKS[s]` at a
/// time). Returns sorted guarded/unmapped pages and appends unmapped pages to
/// `unmapped_pages`.
fn protect_pages_by_stripe(
    pages: &[usize],
    asked: &[(usize, Option<usize>)],
    unmapped_pages: &mut Vec<usize>,
) -> Vec<usize> {
    if pages.is_empty() {
        return Vec::new();
    }
    let vetted = vetted_pages();
    let mut taken = Vec::with_capacity(pages.len());
    for (stripe, spages) in group_by_stripe(pages) {
        let _pl = page_lock(stripe);
        let _ps = ProtectingStripe::enter(stripe);
        let (already, to_guard) = {
            let g = if OPENED.load(Ordering::Acquire) { Look::Sole(guards()) } else { guards_read() };
            plan_stripe_protect(&g, &spages, asked, false, &[])
        };
        if to_guard.is_empty() {
            taken.extend(already);
            continue;
        }
        let seq = OPENED_SEQ.load(Ordering::Acquire);
        let (succeeded, unmapped_local) = protect_ro_runs(&to_guard);
        let mut guarded_local = Vec::with_capacity(succeeded.len());
        if !succeeded.is_empty() {
            let mut g = guards();
            let opened_raced = OPENED_SEQ.load(Ordering::Acquire) != seq;
            for &(p, end) in &succeeded {
                if !opened_raced || read_only(p * PAGE) {
                    g.protected.insert(p);
                    g.exempt.remove(&p);
                    if vetted {
                        g.vetted.insert(p, end);
                    }
                    guarded_local.push(p);
                }
            }
        }
        taken.extend(already);
        taken.extend(guarded_local);
        taken.extend(unmapped_local.iter().copied());
        unmapped_pages.extend(unmapped_local);
    }
    taken.sort_unstable();
    taken
}

/// Guards sorted, deduped `pages` per stripe completely outside `GUARDS` while
/// holding only `PAGE_LOCKS[s]`, then publishes newly-guarded pages and
/// re-verifies alias/busy invariants under a microsecond `GUARDS.write()` hold
/// and calls `on_taken` with each stripe's sorted taken pages to clear them
/// from trackers' `changed` sets.
fn protect_and_clear_by_stripe(
    pages: &[usize],
    asked: &[(usize, Option<usize>)],
    alias_unmapped: &[usize],
    unmapped_pages: &mut Vec<usize>,
    mut newly_out: Option<&mut Vec<usize>>,
    mut on_taken: impl FnMut(&[usize]),
) -> Vec<usize> {
    if pages.is_empty() {
        return Vec::new();
    }
    let vetted = vetted_pages();
    let mut all_taken = Vec::with_capacity(pages.len());
    for (stripe, spages) in group_by_stripe(pages) {
        let _pl = page_lock(stripe);
        let _ps = ProtectingStripe::enter(stripe);
        let (already, to_guard) = {
            let g = if OPENED.load(Ordering::Acquire) { Look::Sole(guards()) } else { guards_read() };
            let (already, to_guard) = plan_stripe_protect(&g, &spages, asked, true, alias_unmapped);
            if to_guard.is_empty() {
                if !already.is_empty() {
                    on_taken(&already);
                }
                all_taken.extend(already);
                continue;
            }
            (already, to_guard)
        };
        let seq = OPENED_SEQ.load(Ordering::Acquire);
        let (succeeded, unmapped_local) = protect_ro_runs(&to_guard);
        let mut stripe_taken: Vec<usize> =
            Vec::with_capacity(already.len() + succeeded.len() + unmapped_local.len());
        stripe_taken.extend(already);
        stripe_taken.extend(unmapped_local.iter().copied());
        let filter_and_clear = |g: &Guards, stripe_taken: &mut Vec<usize>, on_taken: &mut dyn FnMut(&[usize])| {
            stripe_taken.sort_unstable();
            // Re-verify protection, aliases, and busy ranges under `g` so an
            // alias opened on another stripe or an `open_under_lock` during
            // `VirtualProtect` leaves the page dirty.
            stripe_taken.retain(|&p| {
                (g.protected.contains(&p) || unmapped_local.binary_search(&p).is_ok())
                    && !g.busy.iter().any(|&(a, b)| (a..b).contains(&p))
                    && g.alias_of.get(&p).is_none_or(|o| {
                        o.iter().all(|a| {
                            (g.protected.contains(a) || alias_unmapped.binary_search(a).is_ok())
                                && !g.busy.iter().any(|&(x, y)| (x..y).contains(a))
                        })
                    })
            });
            if !stripe_taken.is_empty() {
                on_taken(stripe_taken);
            }
        };
        if !succeeded.is_empty() {
            // Publish newly guarded pages and run `on_taken` in one `GUARDS` hold.
            let mut g = guards();
            let opened_raced = OPENED_SEQ.load(Ordering::Acquire) != seq;
            for &(p, end) in &succeeded {
                if !opened_raced || read_only(p * PAGE) {
                    g.protected.insert(p);
                    g.exempt.remove(&p);
                    if vetted {
                        g.vetted.insert(p, end);
                    }
                    stripe_taken.push(p);
                }
            }
            filter_and_clear(&g, &mut stripe_taken, &mut on_taken);
        } else if !stripe_taken.is_empty() {
            let g = if OPENED.load(Ordering::Acquire) { Look::Sole(guards()) } else { guards_read() };
            filter_and_clear(&g, &mut stripe_taken, &mut on_taken);
        }
        if let Some(newly) = newly_out.as_deref_mut() {
            for &(p, _) in &succeeded {
                if stripe_taken.binary_search(&p).is_ok() {
                    newly.push(p);
                }
            }
        }
        all_taken.extend(stripe_taken);
        unmapped_pages.extend(unmapped_local);
    }
    all_taken.sort_unstable();
    all_taken
}

/// Marks `[first, last)` and all its aliased pages changed under `g` without
/// executing `VirtualProtect`.
pub(super) fn mark_changed_with_aliases(g: &mut Guards, first: usize, last: usize, save: bool) {
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    #[cfg(feature = "diagnostics")]
    {
        let held = others.iter().filter(|p| g.holders.contains_key(p)).count();
        crate::copystat::add(crate::copystat::C::AliasMarks, held as u64);
    }
    mark_changed(g, first, last, save);
    for page in others {
        mark_changed(g, page, page + 1, save);
    }
}

/// Marks `[first, last)` and its aliases changed under `g`, and appends any
/// protected pages in `[first, last)` to `guarded_out` (leaving them in
/// `g.protected` until opened via [`open_pages_by_stripe`] outside `GUARDS`).
fn changed_collect_guarded(g: &mut Guards, first: usize, last: usize, save: bool, guarded_out: &mut Vec<usize>) {
    mark_changed_with_aliases(g, first, last, save);
    guarded_out.extend(g.protected.range(first..last).copied());
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler) or another write the
/// guards do not see: opens its guarded blocks, marks them changed and
/// keeps them open while the result lives. The runtime calls it (as
/// `kernel_will_write`) around the title's kernel reads into its own
/// memory and DirectStorage's writes to addresses.
pub(super) fn writing_striped(at: usize, len: usize) -> Writing {
    // The length is the title's (`fread`'s size times count, saturated).
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    {
        let mut g = guards();
        g.busy.push((first, last));
        let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Write);
        mark_changed_with_aliases(&mut g, first, last, true);
    }
    // Barrier on every stripe overlapped by `[first, last)` so any in-flight
    // `on_write` or `take` `VirtualProtect` completes before kernel I/O writes.
    open_ranges_by_stripe(&[(first, last)], true, false);
    Writing { first, last }
}

/// Opens all guarded pages in `runs` (`[first_page, last_page)`), marks them
/// changed (saving pre-write bytes on any armed alias pages, including inside
/// the same copy), and keeps them busy under a single hold of the guard lock.
pub(super) fn writing_runs_striped(runs: &[(usize, usize)]) -> WritingRuns {
    if runs.is_empty() {
        return WritingRuns { runs: Vec::new() };
    }
    {
        let mut g = guards();
        for &(first, last) in runs {
            g.busy.push((first, last));
            mark_changed_with_aliases(&mut g, first, last, true);
        }
    }
    open_ranges_by_stripe(runs, true, false);
    WritingRuns {
        runs: runs.to_vec(),
    }
}

/// Batched notification that external writes (e.g., DirectStorage writing
/// physical pages through its own views) modified the 64 KiB pages at
/// `addresses`: merges into contiguous page runs, fast-skips under `GUARDS.read()`
/// when untouched, and marks all trackers and aliases changed in one
/// `GUARDS.write()` hold without opening `PAGE_READONLY` guards (the write
/// already completed through a separate view and did not touch the title's
/// page protection, so subsequent `take_many` hits its lock-free read path).
pub(super) fn title_memory_written_pages_striped(addresses: &[usize]) {
    if addresses.is_empty() {
        return;
    }
    let mut pages: Vec<usize> = addresses.iter().map(|&at| at / PAGE).collect();
    pages.sort_unstable();
    pages.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
    for p in pages {
        match runs.last_mut() {
            Some((_, last)) if *last == p => *last = p + 1,
            _ => runs.push((p, p + 1)),
        }
    }
    let touches = |g: &Guards| {
        runs.iter().any(|&(first, last)| {
            g.holders.range(first..last).next().is_some()
                || g.alias_of.range(first..last).next().is_some()
        })
    };
    if crate::nmt_copies::locks() && !touches(&guards_read()) {
        return;
    }
    let mut g = guards();
    if !touches(&g) {
        return;
    }
    let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Write);
    for &(first, last) in &runs {
        mark_changed_with_aliases(&mut g, first, last, false);
    }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new, and read-write.
pub(super) fn title_memory_remapped_striped(at: usize, len: usize) {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    forget_opened(first, last);
    forget_faulted(first, last);
    // First (before the guard lock): a texture copy-back landing there now
    // is let finish, and none pending lands after (`crate::texback`).
    crate::texback::remapped(at, len);
    let touches = |g: &Guards| {
        g.protected.range(first..last).next().is_some()
            || g.holders.range(first..last).next().is_some()
            || g.alias_of.range(first..last).next().is_some()
            || g.vetted.range(first..last).next().is_some()
            || (OPEN_PAGES.load(Ordering::Relaxed) > 0 && g.open.range(first..last).next().is_some())
    };
    if crate::nmt_copies::locks() && !touches(&guards_read()) {
        return;
    }
    let (need_open_mask, orphan_free) = {
        let mut g = guards();
        if !touches(&g) {
            return;
        }
        // What it showed is gone already: nothing to keep.
        let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Remap);
        mark_changed_with_aliases(&mut g, first, last, false);
        if OPEN_PAGES.load(Ordering::Relaxed) > 0 {
            let open: Vec<usize> = g.open.range(first..last).map(|(&p, _)| p).collect();
            for page in open {
                close(&mut g, page);
            }
        }
        // Nor what it was: asked about again when next guarded.
        let gone: Vec<usize> = g.vetted.range(first..last).map(|(&p, _)| p).collect();
        for page in gone {
            g.vetted.remove(&page);
        }
        // What it showed is not what it shows now: its links go, both ways.
        // Any former alias outside `[first, last)` that lost its last watched
        // partner is unguarded so no orphan guards remain in `g.protected`.
        let stale: Vec<usize> = g.alias_of.range(first..last).map(|(&p, _)| p).collect();
        // mac: under the guard lock, as [`LINKS_MADE`] (`VICTORY_FLIGHTS_FOOTPRINT`).
        if !stale.is_empty() {
            LINKS_GONE.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        let mut unlinked = Vec::new();
        for page in stale {
            g.remove_alias_page_into(page, &mut unlinked);
        }
        unlinked.retain(|&p| p < first || p >= last);
        let orphan_free = collect_unwatched_pages(&mut g, unlinked);
        // Only lock `PAGE_LOCKS[s]` for stripes that currently hold protected
        // pages in `[first, last)` or have a concurrent `protect_*` in flight.
        let mut mask = [0u64; STRIPE_MASK_WORDS];
        for &p in g.protected.range(first..last) {
            let s = page_stripe(p);
            mask[s >> 6] |= 1u64 << (s & 63);
        }
        let overlapped = stripe_mask_for_ranges(&[(first, last)]);
        for (wi, &w) in overlapped.iter().enumerate() {
            let mut rem = w & !mask[wi];
            while rem != 0 {
                let bit = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let s = wi * 64 + bit;
                if PROTECTING_STRIPES[s].load(Ordering::Acquire) != 0 {
                    mask[wi] |= 1u64 << bit;
                }
            }
        }
        (mask, orphan_free)
    };
    if need_open_mask.iter().any(|&w| w != 0) {
        open_ranges_with_mask(&[(first, last)], need_open_mask, false, true);
    }
    if !orphan_free.is_empty() {
        open_free_pages_by_stripe(&orphan_free);
    }
}

/// Batched [`title_memory_aliased`] for multi-page `XMem` view mappings:
/// links all `(at, others)` pages under one `GUARDS.write()` hold and guards
/// newly-aliased pages per stripe outside `GUARDS`.
pub(super) fn title_memory_aliased_many_striped(items: &[(usize, Vec<usize>)]) {
    if items.is_empty() || items.iter().all(|(_, others)| others.is_empty()) {
        return;
    }
    let mut to_protect: Vec<usize> = Vec::new();
    {
        let mut g = guards();
        let open_any = OPEN_PAGES.load(Ordering::Relaxed) > 0;
        for (at, others) in items {
            if others.is_empty() {
                continue;
            }
            let page = at / PAGE;
            if open_any {
                for p in std::iter::once(page).chain(others.iter().map(|&o| o / PAGE)) {
                    if g.open.contains_key(&p) {
                        close(&mut g, p);
                    }
                }
            }
            for &other in others {
                for (x, y) in [(other / PAGE, page), (page, other / PAGE)] {
                    if g.add_alias_link(x, y) {
                        LINKS_MADE.fetch_add(1, std::sync::atomic::Ordering::Release);
                    }
                }
            }
            if others.iter().any(|&o| g.protected.contains(&(o / PAGE))) && g.is_watched(page) {
                to_protect.push(page);
            }
        }
    }
    if !to_protect.is_empty() {
        to_protect.sort_unstable();
        to_protect.dedup();
        let guarded = protect_pages_by_stripe(&to_protect, &[], &mut Vec::new());
        let failed: Vec<usize> = to_protect
            .into_iter()
            .filter(|p| guarded.binary_search(p).is_err())
            .collect();
        if !failed.is_empty() {
            let mut to_open = Vec::new();
            {
                let mut g = guards();
                let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Alias);
                for page in failed {
                    changed_collect_guarded(&mut g, page, page + 1, false, &mut to_open);
                }
            }
            if !to_open.is_empty() {
                to_open.sort_unstable();
                to_open.dedup();
                open_pages_by_stripe(&to_open, true, false);
            }
        }
    }
}

/// The runtime mapped the page at `at` where `others` show it already: the
/// pages are linked both ways, and if we guard it there, it is guarded here
/// too (a write through the new mapping must not go unseen by the trackers
/// there).
pub(super) fn title_memory_aliased_striped(at: usize, others: &[usize]) {
    if others.is_empty() {
        return;
    }
    let page = at / PAGE;
    let need_protect = {
        let mut g = guards();
        // mac: a page shown twice is guarded again (`VICTORY_HOT_OPEN`).
        for p in std::iter::once(page).chain(others.iter().map(|&o| o / PAGE)) {
            if g.open.contains_key(&p) {
                close(&mut g, p);
            }
        }
        for &other in others {
            for (x, y) in [(other / PAGE, page), (page, other / PAGE)] {
                if g.add_alias_link(x, y) {
                    // mac: under the guard lock, so that a reader of the links
                    // that saw this count saw the links before it.
                    LINKS_MADE.fetch_add(1, std::sync::atomic::Ordering::Release);
                }
            }
        }
        others.iter().any(|&o| g.protected.contains(&(o / PAGE))) && g.is_watched(page)
    };
    // If the new mapping cannot be guarded (a write the guards do not see is
    // under way through it), the page is changed; its bytes now may hold that
    // write already, so nothing is saved of them.
    if need_protect && protect_pages_by_stripe(&[page], &[], &mut Vec::new()).is_empty() {
        let mut to_open = Vec::new();
        {
            let mut g = guards();
            let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Alias);
            changed_collect_guarded(&mut g, page, page + 1, false, &mut to_open);
        }
        if !to_open.is_empty() {
            open_pages_by_stripe(&to_open, true, false);
        }
    }
}

const STRIPE_MASK_WORDS: usize = PAGE_STRIPES / 64;

/// Nonzero while a thread holds `PAGE_LOCKS[s]` and may be mid-way through
/// `VirtualProtect(PAGE_READONLY)` before publishing into `g.protected`, so
/// `title_memory_remapped` / `drop_many` can skip unprotected quiescent stripes
/// without acquiring `PAGE_LOCKS[s]` or a second `GUARDS.write()`.
static PROTECTING_STRIPES: [AtomicU32; PAGE_STRIPES] = [const { AtomicU32::new(0) }; PAGE_STRIPES];

struct ProtectingStripe(usize);

impl ProtectingStripe {
    fn enter(stripe: usize) -> Self {
        PROTECTING_STRIPES[stripe].fetch_add(1, Ordering::AcqRel);
        Self(stripe)
    }
}

impl Drop for ProtectingStripe {
    fn drop(&mut self) {
        PROTECTING_STRIPES[self.0].fetch_sub(1, Ordering::Release);
    }
}

/// For every 4 MiB stripe set in `stripe_mask`, acquires `PAGE_LOCKS[s]` so
/// any in-flight `VirtualProtect` on that stripe (`on_write` opening or `take`
/// guarding) completes, then removes any still-protected pages in `ranges`
/// belonging to stripe `s` under `GUARDS` (re-marking them changed) and
/// restores `PAGE_READWRITE` outside `GUARDS`. When `clear_vetted` is true
/// (remap), also clears stale `g.vetted` entries and `OPENED_BLOCKS` in those
/// ranges while holding `PAGE_LOCKS[s]`.
fn open_ranges_with_mask(
    ranges: &[(usize, usize)],
    mut stripe_mask: [u64; STRIPE_MASK_WORDS],
    save: bool,
    clear_vetted: bool,
) {
    for (word_idx, word) in stripe_mask.iter_mut().enumerate() {
        while *word != 0 {
            let bit = word.trailing_zeros() as usize;
            *word &= *word - 1;
            let s = word_idx * 64 + bit;
            let _pl = page_lock(s);
            let to_open: Vec<usize> = {
                let mut g = guards();
                let mut out = Vec::new();
                for &(first, last) in ranges {
                    for &p in g.protected.range(first..last) {
                        if page_stripe(p) == s {
                            out.push(p);
                        }
                    }
                    if clear_vetted {
                        let stale_vetted: Vec<usize> = g
                            .vetted
                            .range(first..last)
                            .map(|(&p, _)| p)
                            .filter(|&p| page_stripe(p) == s)
                            .collect();
                        for p in stale_vetted {
                            g.vetted.remove(&p);
                            forget_opened(p, p + 1);
                        }
                    }
                }
                out.sort_unstable();
                out.dedup();
                for &p in &out {
                    g.unprotect(p);
                    mark_changed_with_aliases(&mut g, p, p + 1, save);
                }
                out
            };
            if !to_open.is_empty() {
                protect_rw_runs(&to_open);
            }
        }
    }
}

fn stripe_mask_for_ranges(ranges: &[(usize, usize)]) -> [u64; STRIPE_MASK_WORDS] {
    let mut mask = [0u64; STRIPE_MASK_WORDS];
    for &(first, last) in ranges {
        if first >= last {
            continue;
        }
        let s0 = first >> PAGE_STRIPE_SHIFT;
        let s1 = (last - 1) >> PAGE_STRIPE_SHIFT;
        if s1 - s0 >= PAGE_STRIPES {
            return [u64::MAX; STRIPE_MASK_WORDS];
        }
        for s in s0..=s1 {
            let idx = s & (PAGE_STRIPES - 1);
            mask[idx >> 6] |= 1u64 << (idx & 63);
        }
    }
    mask
}

/// Filters sorted, deduped candidate pages down to those that are no longer
/// watched directly or through any alias and still need stripe-locked
/// unguarding (currently in `g.protected` or with a concurrent `protect_*`
/// in flight on their stripe). Clears `g.open` / `g.vetted` / opened+faulted
/// caches immediately for unwatched pages that do not need a stripe lock.
fn collect_unwatched_pages(g: &mut Guards, mut candidates: Vec<usize>) -> Vec<usize> {
    if candidates.is_empty() {
        return Vec::new();
    }
    candidates.sort_unstable();
    candidates.dedup();
    let mut need_stripe = Vec::new();
    for page in candidates {
        if g.is_watched(page) {
            continue;
        }
        if g.open.remove(&page).is_some() {
            OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
        }
        if g.protected.contains(&page) || PROTECTING_STRIPES[page_stripe(page)].load(Ordering::Acquire) != 0 {
            need_stripe.push(page);
        } else {
            g.vetted.remove(&page);
            forget_opened(page, page + 1);
            forget_faulted(page, page + 1);
        }
    }
    need_stripe
}


impl Tracked {
    /// Drops many trackers in one `GUARDS` hold, then coalesces `VirtualProtect`
    /// calls across adjacent freed pages (and any newly orphaned alias pages)
    /// per stripe outside `GUARDS`.
    pub(super) fn drop_many_striped(mut trackers: Vec<Tracked>) {
        if trackers.is_empty() {
            return;
        }
        let free = {
            let mut g = guards();
            let mut freed_held = Vec::new();
            for t in &mut trackers {
                if t.start >= t.end {
                    continue;
                }
                for page in t.start / PAGE..t.end.div_ceil(PAGE) {
                    if let Some(holders) = g.holders.get_mut(&page) {
                        holders.retain(|c| !Arc::ptr_eq(c, &t.changed));
                        if holders.is_empty() {
                            g.holders.remove(&page);
                            freed_held.push(page);
                        }
                    }
                }
                t.start = 0;
                t.end = 0;
            }
            if freed_held.is_empty() {
                Vec::new()
            } else {
                freed_held.sort_unstable();
                freed_held.dedup();
                let mut candidates = Vec::with_capacity(freed_held.len());
                for &page in &freed_held {
                    if g.open.remove(&page).is_some() {
                        OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
                    }
                    candidates.push(page);
                    if let Some(others) = g.alias_of.get(&page) {
                        for &other in others {
                            if !g.holders.contains_key(&other) {
                                candidates.push(other);
                            }
                        }
                    }
                }
                collect_unwatched_pages(&mut g, candidates)
            }
        };
        if !free.is_empty() {
            open_free_pages_by_stripe(&free);
        }
        drop(trackers);
    }

    /// Pages no tracker holds any more get write access back, so that the
    /// guard set never names memory freed and allocated again; unless another
    /// mapping of the page is held: the guard here is that tracker's too (it
    /// was set when that tracker took its page), and with it opened a write
    /// here went unseen there. Any alias page guarded only on behalf of these
    /// dropped pages is unguarded too so no orphan guards accumulate.
    pub(super) fn drop_striped(&mut self) {
        if self.start >= self.end {
            return;
        }
        let free = {
            let mut g = guards();
            let mut freed_held = Vec::new();
            for page in self.start / PAGE..self.end.div_ceil(PAGE) {
                if let Some(holders) = g.holders.get_mut(&page) {
                    holders.retain(|c| !Arc::ptr_eq(c, &self.changed));
                    if holders.is_empty() {
                        g.holders.remove(&page);
                        freed_held.push(page);
                    }
                }
            }
            if freed_held.is_empty() {
                Vec::new()
            } else {
                let mut candidates = Vec::with_capacity(freed_held.len());
                for &page in &freed_held {
                    if g.open.remove(&page).is_some() {
                        OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
                    }
                    candidates.push(page);
                    if let Some(others) = g.alias_of.get(&page) {
                        for &other in others {
                            if !g.holders.contains_key(&other) {
                                candidates.push(other);
                            }
                        }
                    }
                }
                collect_unwatched_pages(&mut g, candidates)
            }
        };
        if !free.is_empty() {
            open_free_pages_by_stripe(&free);
        }
    }

    /// [`Tracked::take`], the runs on pages with nothing mapped apart: they
    /// read as zeros, with no copy to try (each such page cost a dozen
    /// failing kernel reads, 7-30 ms a frame in run perf4).
    pub(super) fn take_split_striped(&self, from: usize, to: usize) -> (Runs, Runs) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return (Vec::new(), Vec::new());
        }
        let pages: Vec<usize> = {
            #[cfg(feature = "diagnostics")]
            let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
            let changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            drop(waited);
            changed.range(from / PAGE..to.div_ceil(PAGE)).copied().collect()
        };
        // mac: `VICTORY_HOT_PAGES` (one load without it).
        crate::hot_pages::taken(from / PAGE, to.div_ceil(PAGE), &pages);
        // mac: `VICTORY_HOT_OPEN`: the pages this tracker found changed at
        // its last `k` takes and this one (never descriptor heaps, which are
        // synced dozens of times per frame).
        let hot = if self.changed.5 == crate::nmt_pages::Kind::Heap {
            Vec::new()
        } else {
            let frame = crate::frame::current();
            hot_open()
                .map(|k| {
                    let mut h = self.streak(from / PAGE, to.div_ceil(PAGE), &pages, k);
                    h.retain(|&p| faulted_recently(p, frame));
                    h
                })
                .unwrap_or_default()
        };
        if pages.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut whole: Vec<usize> = pages
            .iter()
            .copied()
            .filter(|&p| (p * PAGE).max(self.start) >= from && ((p + 1) * PAGE).min(self.end) <= to)
            .collect();
        // `VICTORY_NMT_PAGES=copies`: a host copy's pages
        // in zero-copy memory that shaders may not write stay changed,
        // unguarded, and are copied at every take.
        if self.changed.3 && crate::nmt_pages::copies() {
            self.keep_zero_copy_open(&mut whole);
        }
        // `VICTORY_NMT_COPIES=locks`: taken with the guard
        // lock shared if nothing is to be guarded (all pages already guarded
        // or hot-open), else what Windows says of the pages to guard, asked
        // before the lock is taken for writing.
        let hot_k = hot_open();
        let asked = if crate::nmt_copies::locks() {
            match self.take_guarded(&whole, hot_k.is_some()) {
                Ok(()) => return split_runs(&pages, from, to, &[]),
                Err(asked) => asked,
            }
        } else {
            Vec::new()
        };
        // mac: `VICTORY_HOT_OPEN` + alias discovery in a brief `GUARDS` hold
        // (zero `VirtualProtect` syscalls under `GUARDS`).
        let counting = crate::nmt_copies::counting();
        crate::nmt_copies::add(crate::nmt_copies::C::WriteTakes, 1);
        let asked_at = counting.then(std::time::Instant::now);
        let (opening, to_open_vp, alias_pages) = {
            #[cfg(feature = "diagnostics")]
            let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
            let mut g = guards();
            #[cfg(feature = "diagnostics")]
            drop(waited);
            if crate::nmt_pages::views() {
                let (rest, kept) = self.split_many_views(&g, &whole);
                whole = rest;
                crate::nmt_pages::add(crate::nmt_pages::C::KeptViews, kept);
            }
            let (opening, to_open_vp) =
                if hot_k.is_some() { keep_open_striped(&mut g, &mut whole, &hot) } else { (Vec::new(), Vec::new()) };
            let mut alias_pages: Vec<usize> = whole
                .iter()
                .flat_map(|p| g.alias_of.get(p).into_iter().flatten().copied())
                .filter(|a| !g.protected.contains(a))
                .collect();
            alias_pages.sort_unstable();
            alias_pages.dedup();
            (opening, to_open_vp, alias_pages)
        };
        let held_at = asked_at.map(|at| {
            crate::nmt_copies::add(crate::nmt_copies::C::WaitedUs, at.elapsed().as_micros() as u64);
            std::time::Instant::now()
        });
        if !to_open_vp.is_empty() {
            open_pages_by_stripe(&to_open_vp, false, false);
        }
        if !opening.is_empty() {
            let mut g = guards();
            for p in opening {
                mark_changed(&mut g, p, p + 1, false);
            }
        }
        let mut alias_unmapped = Vec::new();
        if !alias_pages.is_empty() {
            #[cfg(feature = "diagnostics")]
            let aliasing = Timed(std::time::Instant::now(), crate::copystat::C::AliasUs);
            let _ = protect_pages_by_stripe(&alias_pages, &asked, &mut alias_unmapped);
            alias_unmapped.sort_unstable();
            #[cfg(feature = "diagnostics")]
            drop(aliasing);
        }
        let mut unmapped = Vec::new();
        let pages_counting = crate::nmt_pages::counting();
        let mut newly = Vec::new();
        let taken = protect_and_clear_by_stripe(
            &whole,
            &asked,
            &alias_unmapped,
            &mut unmapped,
            if pages_counting { Some(&mut newly) } else { None },
            |taken_chunk| {
                let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                for &page in taken_chunk {
                    changed.remove(&page);
                    self.changed.taken(page);
                }
                set_dirty(self.changed.2, !changed.is_empty());
            },
        );
        if let Some(at) = held_at {
            crate::nmt_copies::add(crate::nmt_copies::C::HeldUs, at.elapsed().as_micros() as u64);
            count_aliased(&taken);
        }
        if pages_counting && !newly.is_empty() {
            crate::nmt_pages::guarded(self.changed.5, newly.len() as u64, aliased_pages(&newly));
        }
        split_runs(&pages, from, to, &unmapped)
    }

    /// mac (`VICTORY_PREP_FLUSH`, `crate::prep_cut`): [`Tracked::take_split`]
    /// of many ranges of many trackers at once (`reqs`: tracker, from, to),
    /// in that order: all unique pages are globally sorted, deduplicated, and
    /// guarded per 4 MiB stripe completely outside `GUARDS` so `VirtualProtect`
    /// syscalls never stall write faults on unrelated stripes.
    ///
    /// `VICTORY_NMT_PAGES=copies|views` leave pages unguarded per request as
    /// in [`Tracked::take_split`]; its `count` line does not count the pages
    /// guarded here.
    pub(super) fn take_many_striped(reqs: &[(&Tracked, usize, usize)]) -> Vec<(Runs, Runs)> {
        let timed = crate::metal::queue::stats_timing_on();
        let t_col = timed.then(std::time::Instant::now);
        let mut out: Vec<(Runs, Runs)> = Vec::with_capacity(reqs.len());
        let hot_k = hot_open();
        let frame = crate::frame::current();
        // `whole` is `None` when identical to `pages` (the common full-tracker case),
        // avoiding a duplicate `Vec<usize>` allocation per request.
        let mut asked: Vec<(usize, usize, Vec<usize>, Option<Vec<usize>>)> = Vec::with_capacity(reqs.len());
        let mut page_reqs: Vec<(usize, usize)> = Vec::new();
        let mut all_hot: Vec<usize> = Vec::new();
        let mut any_whole = false;
        let copies_on = crate::nmt_pages::copies();
        for &(t, from, to) in reqs {
            let (from, to) = (from.max(t.start), to.min(t.end));
            if from >= to {
                asked.push((from, to, Vec::new(), None));
                continue;
            }
            let pages: Vec<usize> = {
                let changed = t.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                changed.range(from / PAGE..to.div_ceil(PAGE)).copied().collect()
            };
            crate::hot_pages::taken(from / PAGE, to.div_ceil(PAGE), &pages);
            if let Some(k) = hot_k
                && t.changed.5 != crate::nmt_pages::Kind::Heap
                && pages.iter().any(|&p| faulted_recently(p, frame))
            {
                let faulted_pages: Vec<usize> =
                    pages.iter().copied().filter(|&p| faulted_recently(p, frame)).collect();
                all_hot.extend(t.streak_recent_at(&faulted_pages, k, frame));
            }
            let all_covered = from <= t.start && to >= t.end;
            let mut whole_opt: Option<Vec<usize>> = if all_covered {
                None
            } else {
                Some(
                    pages
                        .iter()
                        .copied()
                        .filter(|&p| (p * PAGE).max(t.start) >= from && ((p + 1) * PAGE).min(t.end) <= to)
                        .collect(),
                )
            };
            // `VICTORY_NMT_PAGES`, as in `take_split`: pages left unguarded
            // for this tracker stay in its changed set and are copied again.
            if t.changed.3 && copies_on {
                let w = whole_opt.get_or_insert_with(|| pages.clone());
                t.keep_zero_copy_open(w);
            }
            let has_whole = match &whole_opt {
                Some(w) => !w.is_empty(),
                None => !pages.is_empty(),
            };
            if has_whole {
                any_whole = true;
            }
            asked.push((from, to, pages, whole_opt));
        }
        // Check `VICTORY_NMT_PAGES=views` under a single shared `GUARDS` hold
        // only when at least one page actually exceeds `MANY_VIEWS`.
        if crate::nmt_pages::views() && any_whole && MANY_VIEW_PAGES.load(Ordering::Acquire) > 0 {
            let g = guards_read();
            let mut kept_total = 0u64;
            for (req_idx, (_, _, pages, whole_opt)) in asked.iter_mut().enumerate() {
                let slice: &[usize] = whole_opt.as_deref().unwrap_or(pages.as_slice());
                if !slice.is_empty() {
                    let (rest, kept) = reqs[req_idx].0.split_many_views(&g, slice);
                    if kept > 0 {
                        *whole_opt = Some(rest);
                        kept_total += kept;
                    }
                }
            }
            if kept_total > 0 {
                crate::nmt_pages::add(crate::nmt_pages::C::KeptViews, kept_total);
            }
        }
        if let Some(t0) = t_col {
            TM_DIAG[0].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let t_srt = timed.then(std::time::Instant::now);
        for (req_idx, (_, _, pages, whole_opt)) in asked.iter().enumerate() {
            let slice: &[usize] = whole_opt.as_deref().unwrap_or(pages.as_slice());
            for &p in slice {
                page_reqs.push((p, req_idx));
            }
        }
        let mut unmapped: Vec<usize> = Vec::new();
        if !page_reqs.is_empty() {
            crate::prep_cut::add(crate::prep_cut::C::PagesAsked, page_reqs.len() as u64);
            page_reqs.sort_unstable();
            let mut all_pages: Vec<usize> = Vec::with_capacity(page_reqs.len());
            for &(p, _) in &page_reqs {
                if all_pages.last().copied() != Some(p) {
                    all_pages.push(p);
                }
            }
            crate::prep_cut::add(crate::prep_cut::C::PagesJoined, all_pages.len() as u64);
            all_hot.sort_unstable();
            all_hot.dedup();
            if let Some(t0) = t_srt {
                TM_DIAG[1].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }

            // Clears sorted `taken` pages from only the trackers referencing them,
            // locking each affected tracker's `changed` set once and fast-clearing
            // when the slice covers the tracker's entire changed set.
            let mut per_req: Vec<(usize, usize)> = Vec::new();
            let mut clear_taken = |taken: &[usize]| {
                if taken.is_empty() {
                    return;
                }
                per_req.clear();
                let mut idx = page_reqs.partition_point(|&(q, _)| q < taken[0]);
                for &p in taken {
                    if idx < page_reqs.len() && page_reqs[idx].0 < p {
                        if page_reqs.get(idx + 8).is_some_and(|&(q, _)| q < p) {
                            idx += page_reqs[idx..].partition_point(|&(q, _)| q < p);
                        } else {
                            while idx < page_reqs.len() && page_reqs[idx].0 < p {
                                idx += 1;
                            }
                        }
                    }
                    while idx < page_reqs.len() && page_reqs[idx].0 == p {
                        per_req.push((page_reqs[idx].1, p));
                        idx += 1;
                    }
                }
                per_req.sort_unstable();
                let mut a = 0usize;
                while a < per_req.len() {
                    let req_idx = per_req[a].0;
                    let mut b = a + 1;
                    while b < per_req.len() && per_req[b].0 == req_idx {
                        b += 1;
                    }
                    let t = reqs[req_idx].0;
                    let has_saved = t.changed.7.load(Ordering::Acquire);
                    let slice = &per_req[a..b];
                    let mut changed = t.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                    if slice.len() >= 4
                        && changed.len() == slice.len()
                        && changed.iter().copied().eq(slice.iter().map(|&(_, p)| p))
                    {
                        changed.clear();
                        if has_saved {
                            let mut saved = t.changed.1.lock().unwrap_or_else(|e| e.into_inner());
                            for &(_, page) in slice {
                                saved.bytes.remove(&page);
                            }
                        }
                    } else {
                        let mut prev_p = usize::MAX;
                        for &(_, page) in slice {
                            if page != prev_p {
                                changed.remove(&page);
                                if has_saved {
                                    t.changed.taken(page);
                                }
                                prev_p = page;
                            }
                        }
                    }
                    set_dirty(t.changed.2, !changed.is_empty());
                    a = b;
                }
            };

            let use_locks = crate::nmt_copies::locks();
            let vetted = vetted_pages();
            // Chunk the shared `GUARDS.read()` pass so waiting write faults never
            // stall behind a multi-thousand-page scan + `clear_taken`, and walk
            // contiguous runs via `BTreeSet`/`BTreeMap::range` instead of per-page
            // root-to-leaf descents.
            const READ_CHUNK: usize = 256;
            let (mut need_write, pre_asked) = if use_locks {
                let t_rd = timed.then(std::time::Instant::now);
                let mut need_write: Vec<usize> = Vec::new();
                let mut unknown: Vec<usize> = Vec::new();
                let mut read_taken: Vec<usize> = Vec::new();
                let mut hot_idx = 0usize;
                for chunk in all_pages.chunks(READ_CHUNK) {
                    read_taken.clear();
                    let g = guards_read();
                    let busy = |p: &usize| g.busy.iter().any(|&(a, b)| (a..b).contains(p));
                    let check_open = hot_k.is_some() && OPEN_PAGES.load(Ordering::Relaxed) > 0;
                    let stays_open = |p: &usize| {
                        check_open && g.open.get(p).is_some_and(|t| t.load(Ordering::Relaxed) + 1 < RECHECK)
                    };
                    let chunk_need_start = need_write.len();
                    if !OPENED.load(Ordering::Acquire) {
                        let mut i = 0;
                        while i < chunk.len() {
                            let mut j = i + 1;
                            while j < chunk.len() && chunk[j] == chunk[j - 1] + 1 {
                                j += 1;
                            }
                            let r0 = chunk[i];
                            let r1 = chunk[j - 1] + 1;
                            let mut prot_it = g.protected.range(r0..r1).copied().peekable();
                            let mut alias_it = g.alias_of.range(r0..r1).peekable();
                            let mut open_it = check_open.then(|| g.open.range(r0..r1).peekable());
                            for p in r0..r1 {
                                while prot_it.peek().is_some_and(|&q| q < p) {
                                    prot_it.next();
                                }
                                let is_guarded = prot_it.peek() == Some(&p);
                                while alias_it.peek().is_some_and(|&(&q, _)| q < p) {
                                    alias_it.next();
                                }
                                let aliases = alias_it.peek().filter(|&&(&q, _)| q == p).map(|(_, o)| o.as_slice());
                                let open_takes = open_it.as_mut().and_then(|it| {
                                    while it.peek().is_some_and(|&(&q, _)| q < p) {
                                        it.next();
                                    }
                                    it.peek().filter(|&&(&q, _)| q == p).map(|(_, t)| *t)
                                });
                                while hot_idx < all_hot.len() && all_hot[hot_idx] < p {
                                    hot_idx += 1;
                                }
                                let is_hot = hot_idx < all_hot.len() && all_hot[hot_idx] == p;
                                if let Some(takes) = open_takes
                                    && takes.load(Ordering::Relaxed) + 1 < RECHECK
                                {
                                    takes.fetch_add(1, Ordering::Relaxed);
                                    OPEN_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                                } else if !is_hot
                                    && is_guarded
                                    && !busy(&p)
                                    && aliases.is_none_or(|o| o.iter().all(|a| g.protected.contains(a) && !busy(a)))
                                {
                                    read_taken.push(p);
                                } else {
                                    need_write.push(p);
                                }
                            }
                            i = j;
                        }
                    } else {
                        need_write.extend_from_slice(chunk);
                    }
                    if !read_taken.is_empty() {
                        debug_assert!(read_taken.is_sorted());
                        clear_taken(&read_taken);
                    }
                    if need_write.len() > chunk_need_start {
                        let guarded = |p: &usize| g.protected.contains(p);
                        let need_ask =
                            |p: &usize| !guarded(p) && !stays_open(p) && !(vetted && g.vetted.contains_key(p));
                        for &p in &need_write[chunk_need_start..] {
                            if !stays_open(&p) {
                                if need_ask(&p) {
                                    unknown.push(p);
                                }
                                if let Some(others) = g.alias_of.get(&p) {
                                    for &a in others {
                                        if need_ask(&a) {
                                            unknown.push(a);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(t0) = t_rd {
                    TM_DIAG[2].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
                if need_write.is_empty() {
                    crate::nmt_copies::add(crate::nmt_copies::C::ReadTakes, 1);
                    (Vec::new(), Vec::new())
                } else {
                    crate::nmt_copies::add(crate::nmt_copies::C::SentOn, 1);
                    unknown.sort_unstable();
                    unknown.dedup();
                    crate::nmt_copies::add(crate::nmt_copies::C::AskedOutside, unknown.len() as u64);
                    let t_ask = timed.then(std::time::Instant::now);
                    let asked_res = ask_outside(&unknown);
                    if let Some(t0) = t_ask {
                        TM_DIAG[3].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                        TM_DIAG[6].fetch_add(unknown.len() as u64, Ordering::Relaxed);
                    }
                    (need_write, asked_res)
                }
            } else {
                (all_pages, Vec::new())
            };

            if !need_write.is_empty() {
                let t_prt = timed.then(std::time::Instant::now);
                if timed {
                    TM_DIAG[7].fetch_add(need_write.len() as u64, Ordering::Relaxed);
                }
                // Step 1: update `VICTORY_HOT_OPEN` and collect unguarded alias pages
                // in one microsecond `GUARDS` hold (zero `VirtualProtect` inside `GUARDS`).
                let (opening, to_open_vp, alias_pages) = {
                    let mut g = guards();
                    let (opening, to_open_vp) =
                        if hot_k.is_some() { keep_open_striped(&mut g, &mut need_write, &all_hot) } else { (Vec::new(), Vec::new()) };
                    let mut alias_pages: Vec<usize> = need_write
                        .iter()
                        .flat_map(|p| g.alias_of.get(p).into_iter().flatten().copied())
                        .filter(|a| !g.protected.contains(a))
                        .collect();
                    alias_pages.sort_unstable();
                    alias_pages.dedup();
                    (opening, to_open_vp, alias_pages)
                };
                if !to_open_vp.is_empty() {
                    open_pages_by_stripe(&to_open_vp, false, false);
                }
                if !opening.is_empty() {
                    let mut g = guards();
                    for p in opening {
                        mark_changed(&mut g, p, p + 1, false);
                    }
                }
                let mut alias_unmapped = Vec::new();
                if !alias_pages.is_empty() {
                    let _ = protect_pages_by_stripe(&alias_pages, &pre_asked, &mut alias_unmapped);
                    alias_unmapped.sort_unstable();
                    // Pages in `need_write` that were already guarded (only queued
                    // because their alias was unguarded) can now clear under a
                    // single shared `GUARDS.read()` without locking `PAGE_LOCKS`.
                    if use_locks && !need_write.is_empty() && !OPENED.load(Ordering::Acquire) {
                        let mut ready = Vec::new();
                        let mut rest = Vec::new();
                        {
                            let g = guards_read();
                            let busy = |p: &usize| g.busy.iter().any(|&(a, b)| (a..b).contains(p));
                            for &p in &need_write {
                                if g.protected.contains(&p)
                                    && !busy(&p)
                                    && g.alias_of.get(&p).is_none_or(|o| {
                                        o.iter().all(|a| {
                                            (g.protected.contains(a) || alias_unmapped.binary_search(a).is_ok())
                                                && !busy(a)
                                        })
                                    })
                                {
                                    ready.push(p);
                                } else {
                                    rest.push(p);
                                }
                            }
                            if !ready.is_empty() {
                                crate::prep_cut::add(crate::prep_cut::C::Holds, 1);
                                crate::nmt_copies::add(crate::nmt_copies::C::ReadTakes, 1);
                                clear_taken(&ready);
                            }
                        }
                        if crate::nmt_copies::counting() && !ready.is_empty() {
                            count_aliased(&ready);
                        }
                        need_write = rest;
                    }
                }
                // Step 2: guard each 4 MiB stripe outside `GUARDS` under `PAGE_LOCKS[s]`,
                // then commit `clear_taken` in a microsecond `GUARDS` hold.
                let taken = if !need_write.is_empty() {
                    protect_and_clear_by_stripe(
                        &need_write,
                        &pre_asked,
                        &alias_unmapped,
                        &mut unmapped,
                        None,
                        |taken_chunk| {
                            crate::prep_cut::add(crate::prep_cut::C::Holds, 1);
                            crate::nmt_copies::add(crate::nmt_copies::C::WriteTakes, 1);
                            clear_taken(taken_chunk);
                        },
                    )
                } else {
                    Vec::new()
                };
                if crate::nmt_copies::counting() {
                    count_aliased(&taken);
                }
                if let Some(t0) = t_prt {
                    TM_DIAG[4].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
            }
        }
        let t_spl = timed.then(std::time::Instant::now);
        unmapped.sort_unstable();
        unmapped.dedup();
        if unmapped.is_empty() {
            for (from, to, pages, _) in asked {
                out.push(split_runs(&pages, from, to, &[]));
            }
        } else {
            for (from, to, pages, whole_opt) in asked {
                let slice: &[usize] = whole_opt.as_deref().unwrap_or(pages.as_slice());
                let mine: Vec<usize> = slice.iter().copied().filter(|p| unmapped.binary_search(p).is_ok()).collect();
                out.push(split_runs(&pages, from, to, &mine));
            }
        }
        if let Some(t0) = t_spl {
            TM_DIAG[5].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        out
    }

    /// The caller made pages (page numbers) of its copy equal to title
    /// memory itself (what shaders wrote went back): taken and guarded.
    pub(super) fn taken_striped(&self, pages: &[usize]) {
        if pages.is_empty() {
            return;
        }
        let mut sorted: Vec<usize> = pages.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let (target, alias_pages) = {
            let g = guards_read();
            let target: Vec<usize> = sorted.into_iter().filter(|p| !g.open.contains_key(p)).collect();
            let mut alias_pages: Vec<usize> = target
                .iter()
                .flat_map(|p| g.alias_of.get(p).into_iter().flatten().copied())
                .filter(|a| !g.protected.contains(a))
                .collect();
            alias_pages.sort_unstable();
            alias_pages.dedup();
            (target, alias_pages)
        };
        let mut alias_unmapped = Vec::new();
        if !alias_pages.is_empty() {
            let _ = protect_pages_by_stripe(&alias_pages, &[], &mut alias_unmapped);
            alias_unmapped.sort_unstable();
        }
        let _ = protect_and_clear_by_stripe(&target, &[], &alias_unmapped, &mut Vec::new(), None, |taken_chunk| {
            let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            for &page in taken_chunk {
                changed.remove(&page);
                self.changed.taken(page);
            }
            set_dirty(self.changed.2, !changed.is_empty());
        });
    }
}

impl Writing {
    pub(super) fn drop_striped(&mut self) {
        {
            let mut g = guards();
            if let Some(i) = g.busy.iter().position(|&r| r == (self.first, self.last)) {
                g.busy.swap_remove(i);
            }
            let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Write);
            mark_changed_with_aliases(&mut g, self.first, self.last, false);
        }
        open_ranges_by_stripe(&[(self.first, self.last)], false, false);
    }
}

impl WritingRuns {
    /// Ends the busy intervals and re-guards `taken` (page numbers) per stripe
    /// outside `GUARDS`.
    pub(super) fn finish_and_take_striped(mut self, tracked: &Tracked, taken: &[usize]) {
        let runs = std::mem::take(&mut self.runs);
        if runs.is_empty() && taken.is_empty() {
            return;
        }
        let mut alias_pages = Vec::new();
        let mut sorted_taken: Vec<usize> = taken.to_vec();
        sorted_taken.sort_unstable();
        sorted_taken.dedup();
        {
            let mut g = guards();
            for &(first, last) in &runs {
                if let Some(i) = g.busy.iter().position(|&r| r == (first, last)) {
                    g.busy.swap_remove(i);
                }
                mark_changed_with_aliases(&mut g, first, last, false);
            }
            if !sorted_taken.is_empty() {
                alias_pages = sorted_taken
                    .iter()
                    .flat_map(|p| g.alias_of.get(p).into_iter().flatten().copied())
                    .filter(|a| !g.protected.contains(a))
                    .collect();
                alias_pages.sort_unstable();
                alias_pages.dedup();
            }
        }
        if !runs.is_empty() {
            open_ranges_by_stripe(&runs, false, false);
        }
        let mut alias_unmapped = Vec::new();
        if !alias_pages.is_empty() {
            let _ = protect_pages_by_stripe(&alias_pages, &[], &mut alias_unmapped);
            alias_unmapped.sort_unstable();
        }
        if !sorted_taken.is_empty() {
            let _ = protect_and_clear_by_stripe(&sorted_taken, &[], &alias_unmapped, &mut Vec::new(), None, |taken_chunk| {
                let mut changed_set = tracked.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                for &page in taken_chunk {
                    changed_set.remove(&page);
                    tracked.changed.taken(page);
                }
                set_dirty(tracked.changed.2, !changed_set.is_empty());
            });
        }
    }

    pub(super) fn drop_striped(&mut self) {
        if self.runs.is_empty() {
            return;
        }
        let runs = std::mem::take(&mut self.runs);
        {
            let mut g = guards();
            for &(first, last) in &runs {
                if let Some(i) = g.busy.iter().position(|&r| r == (first, last)) {
                    g.busy.swap_remove(i);
                }
                mark_changed_with_aliases(&mut g, first, last, false);
            }
        }
        open_ranges_by_stripe(&runs, false, false);
    }
}

// ---- ours ----

/// A 4 KiB page of a guarded block is given write access (`open`) or made
/// read-only again, by a thread that holds the block's stripe. True if the
/// call succeeded.
fn protect_sub(at: usize, open: bool) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let to = if open { PAGE_READWRITE } else { PAGE_READONLY };
    let mut old = 0;
    // SAFETY: a page of a block we made read-only.
    timed_protect(|| unsafe { VirtualProtect((at / SUB * SUB) as *const _, SUB, to, &mut old) } != 0)
}

/// `VICTORY_WATCH_READ_AHEAD=1` (off unless set, and
/// only with the stripes): a thread whose write faults land one block after
/// the other gets the next blocks opened with the one it faulted on, 2, then
/// 4, then 8 of a descriptor heap's and 2, then 4 of one tracker's, inside
/// the stripe it holds: one fault and one protection call for a run written
/// in order. The blocks opened ahead are marked changed like the first.
fn read_ahead() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::READ_AHEAD.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_WATCH_READ_AHEAD");
        if on {
            tracing::info!("VICTORY_WATCH_READ_AHEAD=1: a write fault in a run written in order opens the next blocks too");
        }
        on
    })
}

/// The stripes' switches are read where the handler is installed, not in it.
pub(super) fn read_switches() {
    read_ahead();
}

/// The read-ahead: after block `page` left the guard set at
/// a write fault, the blocks after it that leave it too, by how many faults
/// in a row this thread had right where the last left off (`streak`): the
/// block after the last. Inside the stripe; only blocks of the same holder
/// (descriptor heaps alone, or the one tracker, at this address or the one
/// other that shows it), none armed.
fn opened_ahead(g: &mut Guards, page: usize, streak: u8) -> usize {
    let stripe_pages = 1usize << PAGE_STRIPE_SHIFT;
    let stripe_end = (page & !(stripe_pages - 1)) + stripe_pages;
    let mut end = page + 1;
    if streak == 0 || end >= stripe_end {
        return end;
    }
    let is_heap_only = |g: &Guards, p: usize| {
        !g.alias_of.contains_key(&p)
            && g.holders.get(&p).is_some_and(|hs| !hs.is_empty() && hs.iter().all(|c| c.5 == crate::nmt_pages::Kind::Heap))
    };
    if is_heap_only(g, page) {
        let max_pages = match streak {
            1 => 2,
            2 => 4,
            _ => 8,
        };
        let limit = (page + max_pages).min(stripe_end);
        while end < limit && g.protected.contains(&end) && is_heap_only(g, end) {
            g.unprotect(end);
            end += 1;
        }
    } else if !g.alias_of.contains_key(&page)
        && let Some(hs) = g.holders.get(&page)
        && hs.len() == 1
        && !hs[0].7.load(Ordering::Acquire)
    {
        let target = Arc::as_ptr(&hs[0]);
        let limit = (page + if streak == 1 { 2 } else { 4 }).min(stripe_end);
        while end < limit
            && g.protected.contains(&end)
            && !g.alias_of.contains_key(&end)
            && g.holders.get(&end).is_some_and(|ehs| ehs.len() == 1 && Arc::as_ptr(&ehs[0]) == target)
        {
            g.unprotect(end);
            end += 1;
        }
    } else if !g.holders.contains_key(&page)
        && let Some(aliases) = g.alias_of.get(&page)
        && aliases.len() == 1
        && let Some(hs) = g.holders.get(&aliases[0])
        && hs.len() == 1
        && !hs[0].7.load(Ordering::Acquire)
    {
        let target = Arc::as_ptr(&hs[0]);
        let limit = (page + if streak == 1 { 2 } else { 4 }).min(stripe_end);
        while end < limit
            && g.protected.contains(&end)
            && !g.holders.contains_key(&end)
            && g.alias_of.get(&end).is_some_and(|ea| {
                ea.len() == 1 && g.holders.get(&ea[0]).is_some_and(|ehs| ehs.len() == 1 && Arc::as_ptr(&ehs[0]) == target)
            })
        {
            g.unprotect(end);
            end += 1;
        }
    }
    end
}

/// A write fault on the guarded block of `at`, under the guard lock: the
/// block (and with `VICTORY_WATCH_READ_AHEAD` the next ones of a run written
/// in order) leaves the guard set and every tracker of it, through every
/// address, is marked; its stripe's holder then opens `[at / PAGE, end)`.
/// The `end`; 0 if the block is not guarded.
fn fault_opens(g: &mut Guards, at: usize) -> usize {
    let page = at / PAGE;
    if !g.unprotect(page) {
        return 0;
    }
    let end = if read_ahead() {
        let streak = LAST_FAULT.with(|c| {
            let (next, s) = c.get();
            if next == page { s.saturating_add(1) } else { 0 }
        });
        let end = opened_ahead(g, page, streak);
        LAST_FAULT.with(|c| c.set((end, streak)));
        end
    } else {
        page + 1
    };
    let why = crate::memory_kinds::marking(crate::memory_kinds::Why::Fault);
    mark_changed_with_aliases(g, page, end, true);
    drop(why);
    // The counts of the faults on descriptor heaps' blocks.
    let is_heap_page = !g.alias_of.contains_key(&page)
        && g.holders.get(&page).is_some_and(|hs| !hs.is_empty() && hs.iter().all(|c| c.5 == crate::nmt_pages::Kind::Heap));
    if is_heap_page {
        TM_DIAG[9].fetch_add(1, Ordering::Relaxed);
        if faulted_this_frame(page, crate::frame::current()) {
            TM_DIAG[8].fetch_add(1, Ordering::Relaxed);
        }
        let prev = LAST_HEAP_PAGE.swap(end, Ordering::Relaxed);
        let delta = if prev == page {
            7
        } else if page > prev && page - prev <= 16 {
            8
        } else if prev > page && prev - page <= 2 {
            9
        } else {
            10
        };
        DIAG[delta].fetch_add(1, Ordering::Relaxed);
    }
    // The blocks written, and the addresses that show them, count as faulted
    // lately: what `VICTORY_HOT_OPEN` asks before it leaves a block open.
    for p in page..end {
        note_faulted(p);
        if let Some(others) = g.alias_of.get(&p) {
            for &a in others {
                note_faulted(a);
            }
        }
    }
    if end > page + 1 {
        DIAG[6].fetch_add((end - page - 1) as u64, Ordering::Relaxed);
    }
    // mac: by what holds the page (`VICTORY_NMT_PAGES`; one load without it).
    count_fault(g, page);
    // mac: by the trackers on the 4 KiB page written (`VICTORY_METAL_EXCEPTIONS`).
    fault_sites(g, at);
    end
}

/// The write fault at `at` (the instruction at `from`) with the stripes:
/// what the handler does once it has found that this thread holds no watch
/// lock ([`install`]). The block's stripe is held from the look at the
/// tables to the protection call, so no take can guard the block again in
/// between; the guard lock only for the look.
pub(super) fn fault_striped(at: usize, from: usize) -> i32 {
    use windows_sys::Win32::System::Diagnostics::Debug::{EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH};
    let page = at / PAGE;
    IN_FAULT.with(|f| f.set(true));
    let stripe = page_lock(page_stripe(page));
    let (sub, mut open_end) = {
        let mut g = guards();
        IN_FAULT.with(|f| f.set(false));
        // mac: a write to a part of a guarded block no tracker's bytes lie
        // on opens that 4 KiB page alone (`VICTORY_WATCH_SUBPAGES`).
        match subpages().then(|| sub_to_open(&g, at)).flatten() {
            Some(bit) => {
                *g.exempt.entry(page).or_default() |= bit;
                (Some(bit), 0)
            }
            None => (None, fault_opens(&mut g, at)),
        }
    };
    if let Some(bit) = sub {
        if protect_sub(at, true) {
            SUB_COUNTS[0].fetch_add(1, Ordering::Relaxed);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // The page alone could not be opened: the block is, as without the switch.
        let mut g = guards();
        if let Some(open) = g.exempt.get_mut(&page) {
            *open &= !bit;
            if *open == 0 {
                g.exempt.remove(&page);
            }
        }
        open_end = fault_opens(&mut g, at);
    }
    if open_end > page {
        DIAG[2].fetch_add(1, Ordering::Relaxed);
        // Write access back outside the guard lock, under the stripe's alone.
        protect_rw_raw(page, open_end);
        // Every tracker holding them is marked: other threads' faults on
        // them need no lock.
        for p in page..open_end {
            note_opened(p);
        }
        drop(stripe);
        fault(0);
        for p in page..open_end {
            crate::hot_pages::faulted(p);
        }
        // mac: by the kind of memory (`VICTORY_MEMORY_KINDS`; one load without it).
        crate::memory_kinds::faulted(at);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardFaults, 1);
        // mac: who wrote a block of the title's view heap last
        // (`VICTORY_HEAP_REPORTS`; one load without it).
        crate::descriptor::reports::faulted(at, from);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    // The stripe is held across the look: no take on it can guard the block
    // again before this sees that another thread opened it.
    let is_writable = writable(at);
    drop(stripe);
    if is_writable {
        fault(1);
        EXCEPTION_CONTINUE_EXECUTION
    } else {
        fault(2);
        EXCEPTION_CONTINUE_SEARCH
    }
}

/// [`guard_subs`] with the stripes: the 4 KiB pages `mask` of each block of
/// `blocks`, and of every address that shows it, that a write fault opened
/// are guarded again, each under its block's stripe and outside the guard
/// lock. True if a page was guarded. The caller holds no watch lock.
///
/// Between the caller's change to the tables (a new tracker, a new address)
/// and the call here such a page is still open, and a write to it goes
/// unseen: a new tracker starts changed, so it copies after; a caller that
/// gave old trackers a new address marks them changed after this returns.
pub(super) fn guard_subs_striped(blocks: &[(usize, u16)]) -> bool {
    let mut all: Vec<(usize, u16)> = {
        let g = guards_read();
        if g.exempt.is_empty() {
            return false;
        }
        blocks
            .iter()
            .flat_map(|&(block, mask)| {
                std::iter::once(block).chain(g.alias_of.get(&block).into_iter().flatten().copied()).map(move |q| (q, mask))
            })
            .filter(|(q, _)| g.exempt.contains_key(q))
            .collect()
    };
    all.sort_unstable();
    let mut any = false;
    let mut i = 0;
    while i < all.len() {
        let q = all[i].0;
        let mut mask = 0;
        while i < all.len() && all[i].0 == q {
            mask |= all[i].1;
            i += 1;
        }
        let _stripe = page_lock(page_stripe(q));
        let seq = OPENED_SEQ.load(Ordering::Acquire);
        let again = {
            let mut g = guards();
            let Some(open) = g.exempt.get_mut(&q) else {
                continue;
            };
            let again = *open & mask;
            *open &= !mask;
            if *open == 0 {
                g.exempt.remove(&q);
            }
            again
        };
        let subs = || (0..PAGE / SUB).filter(move |i| again & (1 << i) != 0).map(move |i| q * PAGE + i * SUB);
        for at in subs() {
            protect_sub(at, false);
            SUB_COUNTS[1].fetch_add(1, Ordering::Relaxed);
            any = true;
        }
        // A fault under a lock opened the block whole meanwhile
        // ([`open_under_lock`], without its stripe): it is leaving the guard
        // set (the next holder of the guard lock takes it out, this one if
        // none came before), and no page of it may stay read-only.
        if again != 0 && OPENED_SEQ.load(Ordering::Acquire) != seq && !guards().protected.contains(&q) {
            for at in subs() {
                protect_sub(at, true);
            }
        }
    }
    any
}

/// After addresses were linked ([`title_memory_aliased_striped`] and its
/// batch): what the 4 KiB pages of the blocks `blocks` hold is asked again
/// (`VICTORY_WATCH_SUBPAGES`), as without the stripes, where it is done in
/// the hold that links them. Here a write to such a page between the link
/// and its guard goes unseen, so if one was guarded the blocks `new` (the
/// addresses just mapped) are marked changed in every tracker, through
/// every address: the copy made after has that write.
pub(super) fn subs_after_alias(blocks: Vec<usize>, new: &[usize]) {
    if !subpages() || blocks.is_empty() {
        return;
    }
    let blocks: Vec<(usize, u16)> = blocks.into_iter().map(|b| (b, u16::MAX)).collect();
    if guard_subs_striped(&blocks) {
        let mut g = guards();
        let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Alias);
        for &page in new {
            mark_changed_with_aliases(&mut g, page, page + 1, false);
        }
    }
}
