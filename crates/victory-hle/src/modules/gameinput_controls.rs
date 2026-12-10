//! macOS port: the mouse controls as they stand now: the settings menu's Controls page (`crate::settings`,
//! `crate::settings::options::Control`) over the launcher's environment variables. A control left at "default" on
//! the page is as its variable has it. Read by the input poll every 8 ms.
//!
//! - `VICTORY_MOUSE_SENS` (1): the mouse look's speed.

use std::sync::atomic::{AtomicU32, Ordering};

use crate::settings::options::Control;

/// No value from the page: the environment's.
const UNSET: u32 = u32::MAX;
static PAGE: [AtomicU32; 1] = [const { AtomicU32::new(UNSET) }; 1];

fn slot(control: Control) -> &'static AtomicU32 {
    &PAGE[control as usize]
}

/// The page's value for `control` (`None`: "default", the environment's).
pub(crate) fn set(control: Control, value: Option<f64>) {
    let bits = value.map_or(UNSET, |v| (v as f32).to_bits());
    if slot(control).swap(bits, Ordering::Relaxed) != bits {
        tracing::info!(?control, ?value, "controls: set (settings menu)");
    }
}

fn page(control: Control) -> Option<f32> {
    let bits = slot(control).load(Ordering::Relaxed);
    (bits != UNSET).then(|| f32::from_bits(bits))
}

/// The mouse look's speed, the page's over `env` (the environment's, `VICTORY_MOUSE_SENS`).
pub(crate) fn mouse_speed(env: f64) -> f64 {
    page(Control::MouseSpeed).map_or(env, |v| f64::from(v).clamp(0.1, 8.0))
}

/// A line for the menu: how the control stands now.
pub(crate) fn status(control: Control) -> String {
    match control {
        Control::MouseSpeed => String::new(),
    }
}
