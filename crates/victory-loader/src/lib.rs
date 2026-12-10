//! Runs a title's original x86-64 code natively, inside our process.
//!
//! Xbox Series X|S executables are x86-64 PE32+ images built for a Zen 2
//! CPU, so the machine code needs no translation. What differs is the
//! platform underneath, so the loader's job is to:
//!
//! 1. [`prepare()`] a lightly patched copy of the image (pure, portable): mark
//!    it as a DLL, remove its entry point and import directory, and detach
//!    its TLS callbacks, so the Windows loader maps it, relocates it,
//!    allocates its static TLS and registers its unwind tables, but runs
//!    none of its code and resolves none of its imports;
//! 2. load that copy as a real module (debuggers, profilers, crash dumps
//!    and stack walks all see it); this step is Windows-only;
//! 3. map the DLLs the title ships beside it the same way
//!    (`load_title_dlls`);
//! 4. bind every import ourselves through an [`ImportResolver`], our
//!    runtime (`victory-hle`), the host or the title's DLLs, and route
//!    anything unresolved to a generated stub that reports exactly what
//!    was called;
//! 5. initialise the title's DLLs, then run TLS callbacks and the entry
//!    point on a thread with the stack size the image asks for; from then
//!    on, pass every thread start and end on to the attached images.

#[cfg(windows)]
mod crash;
pub mod descriptor_sites;
#[cfg(windows)]
mod after;
#[cfg(windows)]
pub mod detour;
pub mod relocate;
#[cfg(windows)]
mod replay;
pub mod map_budget;
pub mod map_evict;
pub mod masked;
pub mod pool_watch;
pub mod probe_guard;
pub mod resolution;
pub mod srl_slice;
pub mod stream_budget;
pub mod time_step;
pub mod upscaler_patch;
pub mod wide;
#[cfg(windows)]
mod patch;
pub mod prepare;
pub(crate) mod publish;
pub mod resolve;
#[cfg(windows)]
mod stacks;
#[cfg(windows)]
mod threads;
#[cfg(windows)]
mod thunks;
#[cfg(windows)]
mod tls;
#[cfg(windows)]
mod clzero;
#[cfg(windows)]
pub use clzero::translate_clear_loops;
#[cfg(windows)]
mod insertq;
#[cfg(windows)]
pub mod amd_sites;
#[cfg(windows)]
pub use insertq::translate_insertq;
#[cfg(windows)]
mod rewrite;
#[cfg(windows)]
mod windows;

#[cfg(all(windows, feature = "diagnostics"))]
pub use crash::save_on_crash;
#[cfg(windows)]
pub use crash::{
    locate, log_crash, log_crashes_to, nop_clwb_loops, note_title_output, report_crashes,
    report_unhandled,
};
#[cfg(windows)]
pub use patch::patch_code;
// What the added recording threads are made with
// (`apps/victory/src/subrender.rs`).
#[cfg(windows)]
pub use after::call_after;
#[cfg(windows)]
pub use detour::{DetourError, call_site, call_stub, detour, near_data, patch, replace};
pub use relocate::{MoveError, Moved, function_ends};
#[cfg(windows)]
pub use relocate::move_data;
#[cfg(windows)]
pub use replay::{MAX_ADDED, detour_found, replay_bytes, replay_dirty, replay_for, replay_install, replayed};
#[cfg(windows)]
pub use tls::title_tls_index;
pub use prepare::{PrepareError, PreparedImage, prepare};
pub use resolve::{ImportResolver, Provenance, Resolution};
#[cfg(all(windows, feature = "diagnostics"))]
pub use stacks::dump_stacks_on_schedule;
#[cfg(windows)]
pub use stacks::dump_stacks_now;
#[cfg(windows)]
pub use threads::{disable_thread_calls, in_title_image};
#[cfg(windows)]
pub use thunks::{UnimplementedPolicy, unimplemented_call_count};
#[cfg(windows)]
pub use windows::{
    BindReport, LoadedImage, MissingImport, WithTitleDlls, load, load_title_dll, load_title_dlls,
};

/// `DLL_PROCESS_ATTACH`, for TLS callbacks.
pub const DLL_PROCESS_ATTACH: u32 = 1;
/// `DLL_PROCESS_DETACH`.
pub const DLL_PROCESS_DETACH: u32 = 0;
