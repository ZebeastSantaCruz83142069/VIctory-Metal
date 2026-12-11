//! macOS port: the title's budget for streamed memory (texture levels and
//! geometry), made smaller.
//!
//! The title's pager stays, and a detour at its init (`crate::detour`)
//! lowers the budgets before it runs.
//!
//! The title (the supported build) sets its streaming budgets at
//! its graphics init by the console it sees (+0x2479690): the pool's
//! (+0x9c3e060; 6236 MB as a Series X, 3977 MB as a Series S) and one for
//! each of ten categories (+0x98d26e0). They are constants sized for a
//! console's memory; the title asks the system nothing. The init then reads
//! the pool's budget for one thing, the arguments of its pager's init
//! (+0x19f519d, through +0x5c4ceb0 to `xmem_pager_init(4 * pool, pool)` at
//! +0x1e6c110), and no memory is handed out before that.
//!
//! The memory the host's textures take follows what the title streams, so a
//! Mac with less memory than the console needs the title to stream less,
//! and the budgets are the title's own means for that: its fit lowers the
//! level caps of the lowest priority owners of a category that is over its
//! budget, and a hand-out past the pool's is refused. Lowering the pool's
//! alone would refuse loads without telling the fit what to thin, hence the
//! categories, each lowered in the pool's ratio.
//!
//! `VICTORY_STREAM_BUDGET=<MB>` asks for a pool budget. Only lower: one at
//! or above the title's leaves the title's. A budget is a multiple of
//! 64 KiB, as the title counts its use. The pager's own arguments are left
//! as the title gave them, so its windows and pool are the console's size
//! and only what is handed out of them is less. Too low and textures load
//! and drop in turn.
//!
//! `VICTORY_STREAM_POOL=1`, with a budget asked for: the pager's init is
//! also given the lowered size, as the title itself would have given it had
//! its constant been the lower one (`xmem_pager_init(4 * pool, pool)`:
//! [`pager_arguments`]). The pager then makes its pool's physical pages and
//! its windows for the lower size. On a Mac that is the point of it: the
//! pool is one section of physical pages (3,977 MiB as a Series S) that the
//! Metal backend wraps and keeps resident whole, whatever is handed out of
//! it. The title's pager stays and only its size changes. A switch of its own, so
//! that the budget alone and the budget with the smaller pool can be told
//! apart.
//!
//! Only offsets and short byte patterns of the build are stored here
//! (docs/asset-policy.md).

/// The switch.
pub const SWITCH: &str = "VICTORY_STREAM_BUDGET";
/// The switch for the pager's pool made for the lowered budget.
pub const POOL_SWITCH: &str = "VICTORY_STREAM_POOL";

/// The title's streaming categories, each with a budget of its own.
pub const CATEGORIES: usize = 10;

/// `xmem_pager_init(window_size, pool_size) -> bool`: four pushes (r15,
/// r14, r13, r12).
const INIT: u32 = 0x01E6_C110;
const INIT_ENTRY: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
/// `g_mem_stream_pool_budget` and `g_mem_stream_category_budgets`.
const POOL: u32 = 0x09C3_E060;
const CATEGORY_BUDGETS: u32 = 0x098D_26E0;
/// What names the build beyond the init's pushes, which many functions
/// begin with: the code that holds the offsets above.
/// - the graphics init reads the pool's budget: `mov rcx, [rip + POOL]`;
/// - its one use, the tail call of the pager's init: `jmp INIT`;
/// - the budgets' setter stores the first category's: `mov [rip + CATEGORY_BUDGETS], rcx`.
const SITES: [(u32, &[u8]); 3] = [
    (0x019F_519D, &[0x48, 0x8B, 0x0D, 0xBC, 0x8E, 0x24, 0x08]),
    (0x05C4_CECD, &[0xE9, 0x3E, 0xF2, 0x21, 0xFC]),
    (0x0247_9706, &[0x48, 0x89, 0x0D, 0xD3, 0x8F, 0x45, 0x07]),
];

/// Where the budgets are: the pager's init (detoured: its first whole
/// instructions, and the offsets of RIP-relative displacements in them),
/// the pool's budget and the first category's (`CATEGORIES` of eight bytes
/// each), and code that names the build beyond the init's pushes, with the
/// bytes there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Table {
    pub init: u32,
    pub init_entry: Vec<u8>,
    pub init_rip_relative: Vec<usize>,
    pub pool: u32,
    pub category_budgets: u32,
    pub categories: usize,
    pub sites: Vec<(u32, Vec<u8>)>,
}

/// The table of the build this was written for.
pub fn built_in() -> Table {
    Table {
        init: INIT,
        init_entry: INIT_ENTRY.to_vec(),
        init_rip_relative: Vec::new(),
        pool: POOL,
        category_budgets: CATEGORY_BUDGETS,
        categories: CATEGORIES,
        sites: SITES.iter().map(|(at, bytes)| (*at, bytes.to_vec())).collect(),
    }
}

/// Whether `table` is what this is written for: the title's ten categories
/// and an entry a detour can displace.
pub fn fits(table: &Table) -> Result<(), &'static str> {
    if table.categories != CATEGORIES {
        return Err("not the title's ten streaming categories");
    }
    if table.init_entry.len() < 5 {
        return Err("the pager's init has no entry of five bytes or more");
    }
    Ok(())
}

/// The pool budget the switch's value asks for, in bytes; `None` leaves the
/// title as it is (unset, 0 or not a number of MB of up to seven digits).
pub fn wanted(value: Option<&str>) -> Option<u64> {
    let mb: u64 = value?.trim().parse().ok()?;
    (1..=9_999_999).contains(&mb).then_some(mb << 20)
}

/// The budgets for a pool budget of `asked` bytes in place of `own`: the
/// pool's, and each category's lowered in the same ratio, all multiples of
/// 64 KiB. `None` where `asked` is not below the title's.
pub fn lowered(own: u64, categories: [u64; CATEGORIES], asked: u64) -> Option<(u64, [u64; CATEGORIES])> {
    let asked = asked & !0xFFFF;
    if asked == 0 || own == 0 || asked >= own {
        return None;
    }
    Some((asked, categories.map(|c| ((u128::from(c) * u128::from(asked) / u128::from(own)) as u64) & !0xFFFF)))
}

/// The arguments of the pager's init for a pool budget lowered from `own`
/// to `new` bytes, where the title gave it `window_size` and `pool_size`:
/// the pool's size becomes the budget's and the window keeps the title's
/// ratio to it (four times, in the build this was written for). `None`,
/// and the title's stand, where the pool the title asks for is not its
/// budget (not the call this was written for), where nothing was lowered,
/// or where the window is no whole multiple of the pool.
pub fn pager_arguments(window_size: u64, pool_size: u64, own: u64, new: u64) -> Option<(u64, u64)> {
    if own == 0 || pool_size != own || new == 0 || new >= own || new & 0xFFFF != 0 || window_size % pool_size != 0 {
        return None;
    }
    Some(((window_size / pool_size).checked_mul(new)?, new))
}

#[cfg(windows)]
mod hook {
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    use std::sync::atomic::AtomicU32;

    use super::{CATEGORIES, lowered, pager_arguments};

    /// The pager's init as it was, the image's base, the budgets' offsets in
    /// it (the table's) and the budget asked for.
    pub(super) static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
    pub(super) static BASE: AtomicU64 = AtomicU64::new(0);
    pub(super) static POOL: AtomicU32 = AtomicU32::new(0);
    pub(super) static CATEGORY_BUDGETS: AtomicU32 = AtomicU32::new(0);
    pub(super) static ASKED: AtomicU64 = AtomicU64::new(0);
    /// Whether the pager's pool is made for the lowered budget
    /// (`VICTORY_STREAM_POOL`).
    pub(super) static SMALLER_POOL: AtomicBool = AtomicBool::new(false);

    /// Lowers the title's budgets in the image at `base`; says what it did.
    /// The pool's budget as it was and as it is now, where it was lowered.
    fn lower(base: u64, asked: u64) -> Option<(u64, u64)> {
        let pool = (base + u64::from(POOL.load(Ordering::Relaxed))) as *mut u64;
        let categories_at = CATEGORY_BUDGETS.load(Ordering::Relaxed);
        let category = |i: usize| (base + u64::from(categories_at) + 8 * i as u64) as *mut u64;
        // SAFETY: the title's budgets, eight bytes each, in its mapped image.
        // Its init thread set them and is in the pager's init; nothing reads
        // them before a hand-out.
        let (own, categories) =
            unsafe { (pool.read_volatile(), std::array::from_fn::<u64, CATEGORIES, _>(|i| category(i).read_volatile())) };
        let Some((new, new_categories)) = lowered(own, categories, asked) else {
            tracing::warn!(
                asked_mb = asked >> 20,
                title_mb = own >> 20,
                "streamed memory: the budget asked for (VICTORY_STREAM_BUDGET) is not below the title's, which stays"
            );
            return None;
        };
        // SAFETY: as above.
        unsafe {
            for (i, c) in new_categories.iter().enumerate() {
                category(i).write_volatile(*c);
            }
            pool.write_volatile(new);
        }
        let mb = |budgets: &[u64]| budgets.iter().map(|c| format!("{:.1}", *c as f64 / 1048576.0)).collect::<Vec<_>>().join(", ");
        tracing::info!(
            "streamed memory: the title's pool budget lowered from {} MB to {} MB (VICTORY_STREAM_BUDGET), its category budgets from {} MB to {} MB",
            own >> 20,
            new >> 20,
            mb(&categories),
            mb(&new_categories)
        );
        Some((own, new))
    }

    /// In place of `xmem_pager_init(window_size, pool_size)`: the budgets
    /// lowered, then the title's own, with the arguments it was given, or
    /// with `VICTORY_STREAM_POOL` those it would have given for the lowered
    /// budget ([`pager_arguments`]).
    pub(super) extern "system" fn pager_init(window_size: u64, pool_size: u64) -> u8 {
        let lowered = lower(BASE.load(Ordering::Relaxed), ASKED.load(Ordering::Relaxed));
        let mut arguments = (window_size, pool_size);
        if SMALLER_POOL.load(Ordering::Relaxed) {
            match lowered.and_then(|(own, new)| pager_arguments(window_size, pool_size, own, new)) {
                Some(smaller) => {
                    tracing::info!(
                        "streamed memory: the pager's init is given a pool of {} MB and a window of {} MB where the title \
                         gave {} MB and {} MB (VICTORY_STREAM_POOL)",
                        smaller.1 >> 20,
                        smaller.0 >> 20,
                        pool_size >> 20,
                        window_size >> 20
                    );
                    arguments = smaller;
                }
                None => tracing::warn!(
                    pool_mb = pool_size >> 20,
                    window_mb = window_size >> 20,
                    lowered = lowered.is_some(),
                    "streamed memory: the pager's pool stays as the title asked for it (VICTORY_STREAM_POOL): no budget was \
                     lowered, or the init's arguments are not the budget and a whole multiple of it"
                ),
            }
        }
        // SAFETY: the address the detour stored, of the function's moved start.
        let original: extern "system" fn(u64, u64) -> u8 = unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
        let made = original(arguments.0, arguments.1);
        if SMALLER_POOL.load(Ordering::Relaxed) {
            tracing::info!(
                made,
                pool_mb = arguments.1 >> 20,
                window_mb = arguments.0 >> 20,
                "streamed memory: the title's pager init returned (VICTORY_STREAM_POOL; 0: it made nothing, the windows \
                 were set already or it could not reserve)"
            );
        }
        made
    }
}

/// Makes the title in the image mapped at `base` lower its streaming
/// budgets, where `table` names them, to a pool budget of `asked` bytes
/// when its graphics init has set them; with `smaller_pool` its pager's
/// pool and windows are made for that budget too (`VICTORY_STREAM_POOL`).
/// Before any title thread runs. Says why if it does not.
#[cfg(windows)]
pub fn patch(base: u64, asked: u64, smaller_pool: bool, table: &Table) -> Result<(), String> {
    use std::sync::atomic::Ordering;
    fits(table)?;
    let differs = |(rva, bytes): &(u32, Vec<u8>)| {
        // SAFETY: the image is mapped and the site is inside its code (the
        // profile's checked, the built-in table this build's).
        unsafe { std::slice::from_raw_parts((base + u64::from(*rva)) as *const u8, bytes.len()) != &bytes[..] }
    };
    if table.sites.iter().any(differs) {
        return Err("not the build it was written for (bytes differ)".into());
    }
    hook::BASE.store(base, Ordering::Relaxed);
    hook::POOL.store(table.pool, Ordering::Relaxed);
    hook::CATEGORY_BUDGETS.store(table.category_budgets, Ordering::Relaxed);
    hook::ASKED.store(asked, Ordering::Relaxed);
    hook::SMALLER_POOL.store(smaller_pool, Ordering::Relaxed);
    // SAFETY: the init's entry is whole instructions that no branch
    // targets, its RIP-relative displacements named (compared by the detour
    // before it writes); the hook has the init's signature and nothing of
    // the title runs yet.
    unsafe {
        crate::detour::detour(
            (base + u64::from(table.init)) as usize,
            &table.init_entry,
            &table.init_rip_relative,
            hook::pager_init as *const () as usize,
            &hook::ORIGINAL,
        )
    }
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;
    /// The budgets the title sets as a Series S, in the order it keeps them.
    const SERIES_S: (u64, [u64; CATEGORIES]) = (
        0xF890_0000,
        [0x4050_0000, 0x600_0000, 0x640_0000, 0x500_0000, 0x640_0000, 0x100_0000, 0x80_0000, 0x100_0000, 0x10_0000, 0],
    );

    #[test]
    fn the_switch_takes_megabytes() {
        assert_eq!(wanted(Some("2000")), Some(2000 * MB));
        assert_eq!(wanted(Some(" 1 ")), Some(MB));
        assert_eq!(wanted(Some("9999999")), Some(9_999_999 * MB));
        for off in [None, Some(""), Some("0"), Some("10000000"), Some("-4"), Some("default"), Some("2.5")] {
            assert_eq!(wanted(off), None, "{off:?}");
        }
    }

    #[test]
    fn only_a_lower_budget_is_taken() {
        let (own, categories) = SERIES_S;
        assert_eq!(own / MB, 3977);
        assert_eq!(lowered(own, categories, own), None);
        assert_eq!(lowered(own, categories, own + MB), None);
        assert_eq!(lowered(own, categories, 0xFFFF), None, "under one 64 KiB unit");
        assert_eq!(lowered(0, categories, MB), None, "budgets not set");
        assert!(lowered(own, categories, own - 0x1_0000).is_some());
    }

    #[test]
    fn the_categories_follow_the_pool() {
        let (own, categories) = SERIES_S;
        let (pool, lower) = lowered(own, categories, 2000 * MB + 12345).unwrap();
        assert_eq!(pool, 2000 * MB, "a multiple of 64 KiB");
        for (was, now) in categories.iter().zip(lower) {
            assert_eq!(now % 0x1_0000, 0);
            assert!(now <= *was);
            let exact = u128::from(*was) * u128::from(pool) / u128::from(own);
            assert!(exact - u128::from(now) < 0x1_0000, "{was:#x} -> {now:#x}");
        }
        assert_eq!(lower[9], 0);
        // The largest category, textures: 1029 MB of 3977 becomes 517 of 2000.
        assert_eq!(lower[0] / MB, 517);
    }

    /// As a Series S the title gives its pager a pool of its budget and a
    /// window of four times that; for 2,500 MB (a budget for a card of
    /// 8 GB) the same call with the lower budget.
    #[test]
    fn the_pagers_arguments_follow_the_budget() {
        let own = SERIES_S.0;
        let (new, _) = lowered(own, SERIES_S.1, 2500 * MB).unwrap();
        assert_eq!(pager_arguments(4 * own, own, own, new), Some((10_000 * MB, 2500 * MB)));
        // Another ratio is kept as it is.
        assert_eq!(pager_arguments(2 * own, own, own, new), Some((5000 * MB, 2500 * MB)));
        // Not the call this was written for: the pool is not the budget, or the window no multiple of it.
        assert_eq!(pager_arguments(4 * own, own - 0x1_0000, own, new), None);
        assert_eq!(pager_arguments(4 * own + 0x1_0000, own, own, new), None);
        // Nothing lowered, nothing changed.
        assert_eq!(pager_arguments(4 * own, own, own, own), None);
        assert_eq!(pager_arguments(4 * own, own, own, own + MB), None);
        assert_eq!(pager_arguments(4 * own, own, own, 0), None);
        assert_eq!(pager_arguments(4 * own, own, 0, new), None);
        // A budget is a multiple of 64 KiB, as `lowered` makes it.
        assert_eq!(pager_arguments(4 * own, own, own, new + 1), None);
        assert_eq!(pager_arguments(u64::MAX - u64::MAX % own, own, own, new), Some(((u64::MAX / own) * new, new)));
    }

    /// The sites' displacements name the offsets the hook writes at.
    #[test]
    fn the_sites_hold_the_offsets() {
        let aimed = |(rva, bytes): (u32, &[u8]), at: usize| {
            let displacement = i32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            (i64::from(rva) + bytes.len() as i64 + i64::from(displacement)) as u32
        };
        assert_eq!(aimed(SITES[0], 3), POOL);
        assert_eq!(aimed(SITES[1], 1), INIT);
        assert_eq!(aimed(SITES[2], 3), CATEGORY_BUDGETS);
        assert_eq!(fits(&built_in()), Ok(()));
    }

    #[test]
    fn a_table_of_other_categories_or_no_entry_does_not_fit() {
        let mut more = built_in();
        more.categories = 11;
        assert!(fits(&more).is_err());
        let mut short = built_in();
        short.init_entry.truncate(4);
        assert!(fits(&short).is_err());
    }
}
