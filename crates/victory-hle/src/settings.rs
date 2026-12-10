//! The layer's settings: the settings file beside the saves and the menu
//! over the game that changes it (F10, [`input`]). Every option is the
//! layer's own ([`options`]): the native Metal backend's picture options
//! and the mouse. None is a setting of the title's, which keeps its own.
//! A change takes effect at once and is written to the file at once.

mod file;
mod menu;
pub mod options;

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use options::{SETTINGS, Setting, Target};

pub use menu::{BACK, CONFIRM, DOWN, LEFT, NEXT_PAGE, PREV_PAGE, RIGHT, TOGGLE, UP, input};

/// An option's value: one of its choices, or `None`, its default (what its
/// environment variable says).
type Pick = Option<usize>;

struct Opt {
    def: &'static Setting,
    /// The file's value, which is also this run's.
    wanted: Pick,
}

impl Opt {
    /// The number this run gives the layer, if any.
    fn written(&self) -> Option<f64> {
        self.wanted.map(|i| self.def.choices[i].value)
    }

    fn text(&self, pick: Pick) -> String {
        match pick {
            Some(i) => self.def.choices[i].text.to_owned(),
            None => "default (launcher's)".to_owned(),
        }
    }
}

struct State {
    path: PathBuf,
    file: file::File,
    opts: Vec<Opt>,
    menu: menu::Menu,
    /// Whether a panel shown is drawn in this run ([`load`]).
    drawn: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The choice of `s` whose text is `value` (any case) or whose number it
/// is; `Some(None)` for `default`, `None` if it is neither.
fn parse(s: &Setting, value: &str) -> Option<Pick> {
    if value.eq_ignore_ascii_case("default") {
        return Some(None);
    }
    if let Some(i) = s.choices.iter().position(|c| c.text.eq_ignore_ascii_case(value)) {
        return Some(Some(i));
    }
    let n = value.parse::<f64>().ok()?;
    s.choices.iter().position(|c| (c.value - n).abs() < 1e-4).map(Some)
}

/// The scaler the settings ask of the FidelityFX stand-in (0 MetalFX
/// temporal, 1 MetalFX spatial, 2 bilinear), or [`AS_ENVIRONMENT`]: read
/// at each of the title's upscales (`crate::modules::fidelityfx`).
static UPSCALER: AtomicU32 = AtomicU32::new(AS_ENVIRONMENT);
const AS_ENVIRONMENT: u32 = u32::MAX;

/// The scaler the settings ask for, if they ask for one: `None` leaves
/// what `VICTORY_FIDELITYFX_METALFX` says.
pub fn upscaler_asked() -> Option<u32> {
    match UPSCALER.load(Ordering::Relaxed) {
        AS_ENVIRONMENT => None,
        v => Some(v),
    }
}

/// How the FidelityFX stand-in stands, for the menu.
fn upscaler_status() -> String {
    #[cfg(windows)]
    {
        crate::modules::fidelityfx::metalfx_status()
    }
    #[cfg(not(windows))]
    {
        String::new()
    }
}

/// Gives the layer an option's value (`None`: its default, what the
/// option's environment variable says).
fn ours(target: Target, value: Option<f64>) {
    use victory_gpu::live::{self, Live};
    let number = value.map(|v| v as u32);
    match target {
        Target::Upscaler => UPSCALER.store(number.unwrap_or(AS_ENVIRONMENT), Ordering::Relaxed),
        Target::FrameGeneration => live::ask(Live::FrameGeneration, number),
        Target::FrameGenerationClean => live::ask(Live::FrameGenerationClean, number),
        Target::PresentFilter => live::ask(Live::PresentFilter, number),
        Target::FrameCounter => live::ask(Live::FrameCounter, number),
        Target::Control(control) => crate::modules::gameinput::controls::set(control, value),
    }
}

/// How an option stands, where it can say: a line for the menu, empty
/// with nothing to say.
fn ours_status(target: Target) -> String {
    use victory_gpu::live::{self, Live};
    match target {
        Target::Upscaler => upscaler_status(),
        Target::FrameGeneration => match live::state(Live::FrameGeneration) {
            Some((_, false)) => "Not on this Mac: MetalFX frame interpolation needs macOS 26.".to_owned(),
            Some((1, true)) => "On: needs the temporal upscaler, and shows while the world is drawn.".to_owned(),
            Some((_, true)) => "Off.".to_owned(),
            None => String::new(),
        },
        Target::FrameGenerationClean => match live::state(Live::FrameGenerationClean) {
            Some((1, _)) => "On.".to_owned(),
            Some(_) => "Off: the title's motion vectors as they are, and a fixed camera.".to_owned(),
            None => String::new(),
        },
        Target::PresentFilter => match live::state(Live::PresentFilter) {
            Some((0, _)) => "Nearest texel.".to_owned(),
            Some((1, _)) => "Linear.".to_owned(),
            Some((_, _)) => "MetalFX spatial, where the window is larger than the picture.".to_owned(),
            None => String::new(),
        },
        Target::Control(control) => crate::modules::gameinput::controls::status(control),
        Target::FrameCounter => String::new(),
    }
}

/// Writes the file's text, through a new file put in its place.
fn save(path: &Path, text: &str) -> std::io::Result<()> {
    let new = path.with_extension("ini.new");
    std::fs::write(&new, text)?;
    std::fs::rename(&new, path)
}

/// Reads the settings file at `path`, writing it with its defaults first
/// if there is none, and says in the log what it changes. Call before the
/// title runs. `drawn` says whether this run's backend draws the menu's
/// panel (the native Metal one does, `victory_gpu::overlay`); where none is
/// drawn the menu's key does nothing, and the file alone sets the options.
pub fn load(path: PathBuf, drawn: bool) {
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let text = file::default_text();
            match save(&path, &text) {
                Ok(()) => println!("settings       {} written with its defaults", path.display()),
                Err(e) => tracing::warn!("settings: {} not written ({e}), the defaults are used", path.display()),
            }
            text
        }
        Err(e) => {
            tracing::warn!("settings: {} not read ({e}), the defaults are used", path.display());
            String::new()
        }
    };
    let file = file::File::parse(&text);
    let mut opts: Vec<Opt> = SETTINGS.iter().map(|def| Opt { def, wanted: None }).collect();
    for line in file.strays() {
        tracing::warn!("settings: {} line {line}: not a `key = value` line, ignored", path.display());
    }
    for e in file.entries() {
        let Some(o) = opts.iter_mut().find(|o| o.def.key == e.key) else {
            // Keys of older versions (the title's own settings) are left in
            // the file and not used.
            tracing::info!("settings: {} line {}: `{}` is not an option of this version, ignored", path.display(), e.line, e.key);
            continue;
        };
        match parse(o.def, e.value) {
            Some(pick) => o.wanted = pick,
            None => tracing::warn!(
                "settings: {} line {}: `{}` is not a value of {} ({}), ignored",
                path.display(),
                e.line,
                e.value,
                e.key,
                file::values(o.def)
            ),
        }
    }
    for o in &opts {
        ours(o.def.target, o.written());
    }
    let set: Vec<String> = opts
        .iter()
        .filter(|o| o.wanted.is_some())
        .map(|o| format!("{}={}", o.def.key, o.text(o.wanted)))
        .collect();
    println!(
        "settings       {}: {}",
        path.display(),
        if set.is_empty() {
            "every option at default (the launcher's)".to_owned()
        } else {
            format!("{} of {} options set: {}", set.len(), opts.len(), set.join(", "))
        }
    );
    *state() = Some(State { path, file, opts, menu: menu::Menu::default(), drawn });
}
