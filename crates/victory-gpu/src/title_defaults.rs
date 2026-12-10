//! The defaults of the switches that name the title's shader programs:
//! `VICTORY_UAV_SIZE_LEVEL0`, `VICTORY_HALVES_WHOLE_WAVE_LDS`,
//! `VICTORY_NO_DEPTH_WRITE`, `VICTORY_TEXTURE_BACK`, and the program
//! `VICTORY_EXPOSURE_REALTIME` changes. They come from the user's title
//! profile (its `[shaders]`, which `apps/victory` gives here at start), else
//! from the values built in, until every profile carries them; a switch set
//! in the environment wins over both.
//!
//! Given once, before the first shader is translated; until then (and in a
//! process that gives none, such as a test) no switch has a default and no
//! program is the exposure's.

use std::sync::OnceLock;

/// What a profile or the built-in values give.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Defaults {
    /// Each switch's value, as the switch takes it.
    pub uav_size_level0: Option<String>,
    pub halves_whole_wave_lds: Option<String>,
    pub no_depth_write: Option<String>,
    pub texture_back: Option<String>,
    /// The exposure program's hash (16 digits, as `shader translated` lines
    /// print it) and the byte of its constant buffer b6 that holds the
    /// title's step.
    pub exposure: Option<(String, u32)>,
}

/// The values the launcher gave before profiles carried them.
pub fn built_in() -> Defaults {
    Defaults {
        uav_size_level0: Some("07f451a14b13fecb".into()),
        halves_whole_wave_lds: Some(
            "03e3e26783a5799b,fd8393c7f4e0e3da,7168dd781ca7efb9,d2b169b82f67ec5b,edb8e66237fc38e6,049459e0c78e0d50,\
             11276d0c8bbe180a"
                .into(),
        ),
        no_depth_write: Some("edc1cad8ffb79bc9".into()),
        texture_back: Some("256x256f41,256x256f16,64x64f16,128x128f36".into()),
        // The exposure program; its step is dword 233 of b6.
        exposure: Some(("00fae01469d3945d".into(), 0x3a4)),
    }
}

static GIVEN: OnceLock<Defaults> = OnceLock::new();

/// Makes `defaults` this process's. Once: a later call is ignored (said).
pub fn give(defaults: Defaults) {
    if GIVEN.set(defaults).is_err() {
        tracing::warn!("title defaults given twice: the first stay");
    }
}

/// The defaults given, if any.
fn given() -> Option<&'static Defaults> {
    GIVEN.get()
}

/// The value of `name`, one of the switches above: the environment's, else
/// the given default.
pub(crate) fn switch(name: &str) -> Option<String> {
    std::env::var(name).ok().or_else(|| default_of(given()?, name))
}

fn default_of(d: &Defaults, name: &str) -> Option<String> {
    match name {
        "VICTORY_UAV_SIZE_LEVEL0" => d.uav_size_level0.clone(),
        "VICTORY_HALVES_WHOLE_WAVE_LDS" => d.halves_whole_wave_lds.clone(),
        "VICTORY_NO_DEPTH_WRITE" => d.no_depth_write.clone(),
        "VICTORY_TEXTURE_BACK" => d.texture_back.clone(),
        _ => None,
    }
}

/// The exposure program and its step byte, if given.
pub(crate) fn exposure() -> Option<(&'static str, u32)> {
    given()?.exposure.as_ref().map(|(program, byte)| (program.as_str(), *byte))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_switch_has_its_own_default() {
        let d = Defaults { uav_size_level0: Some("a".into()), no_depth_write: Some("b".into()), ..Default::default() };
        assert_eq!(default_of(&d, "VICTORY_UAV_SIZE_LEVEL0").as_deref(), Some("a"));
        assert_eq!(default_of(&d, "VICTORY_NO_DEPTH_WRITE").as_deref(), Some("b"));
        assert_eq!(default_of(&d, "VICTORY_TEXTURE_BACK"), None);
        assert_eq!(default_of(&d, "VICTORY_SOMETHING_ELSE"), None);
    }

    #[test]
    fn the_built_in_values_are_what_the_switches_take() {
        let d = built_in();
        let hashes = |v: &Option<String>| v.as_deref().unwrap().split(',').all(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(hashes(&d.uav_size_level0) && hashes(&d.halves_whole_wave_lds) && hashes(&d.no_depth_write));
        assert_eq!(d.halves_whole_wave_lds.unwrap().split(',').count(), 7);
        assert!(crate::texback::parse(d.texture_back.as_deref()).is_ok());
    }
}
