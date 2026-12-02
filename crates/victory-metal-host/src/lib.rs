//! The Mac side of VIctory's native Metal backend (see `docs/metal/`): an
//! x86_64 dylib that Wine's process loads through `DYLD_INSERT_LIBRARIES`.
//! When `VICTORY_METAL_BOX` names a file, a thread waits for `victory.exe`
//! to write the address of its shared memory there, checks it, and then
//! executes the command ring (`victory-metal-proto`) with Metal. On other
//! systems the crate is empty.

#[cfg(target_os = "macos")]
mod cache;
#[cfg(target_os = "macos")]
pub mod depth;
#[cfg(target_os = "macos")]
pub mod identity;
#[cfg(target_os = "macos")]
pub mod indirect;
#[cfg(target_os = "macos")]
pub mod lift;
#[cfg(target_os = "macos")]
mod mac;
#[cfg(target_os = "macos")]
pub mod msc;
#[cfg(target_os = "macos")]
pub mod pass;
#[cfg(target_os = "macos")]
pub mod render;
#[cfg(target_os = "macos")]
pub mod residency;
#[cfg(target_os = "macos")]
pub mod sampler;
#[cfg(target_os = "macos")]
mod spy;

#[cfg(target_os = "macos")]
#[used]
#[unsafe(link_section = "__DATA,__mod_init_func")]
static START: extern "C" fn() = mac::start;
