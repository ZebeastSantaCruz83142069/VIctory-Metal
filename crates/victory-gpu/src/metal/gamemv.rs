//! Optional stream-ordered captures at CS_CombineVelocityTextures.
//! Recording retains descriptor-table locations. Each execution resolves
//! those locations and gets fresh destinations, including a replayed list.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use super::texture::MetalTexture;
use super::{Handle, Stream, TextureArgs, format};
use crate::descriptor::View;
use crate::object::This;

pub(crate) fn enabled() -> bool {
    mode() != Mode::Off
}

/// `VICTORY_METAL_FRAMEGEN_GAMEMV`: `diag` taps `CS_CombineVelocityTextures` (its UAV is a 192x108 tile
/// velocity, 7 Dec); `taa` taps `CS_TAA2_Resolve` and takes its per-pixel velocity input (the largest
/// two-channel float SRV) and a plain depth SRV, for frame generation's motion (`VICTORY_METAL_FRAMEGEN_MV`).
/// Fixed texel motion takes the identified TAA input at register 133.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Mode {
    Off,
    Combine,
    Taa,
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_METAL_FRAMEGEN_GAMEMV").as_deref() {
        Ok("diag") => Mode::Combine,
        Ok("taa") => Mode::Taa,
        _ => Mode::Off,
    })
}

/// Whether a dispatch of the compute shader `hash` is the one the mode taps.
pub(crate) fn tapped(hash: &str) -> bool {
    match mode() {
        Mode::Off => false,
        Mode::Combine => hash == "57618bcd8cc9101e",
        Mode::Taa => matches!(hash, "22f4971293b8fdcc" | "df11dcd012cd7382"),
    }
}

/// Metal's two-channel float or snorm formats (RG16Snorm 62, RG16Float 65, RG32Float 105): a velocity target.
fn two_channel(format: u64) -> bool {
    matches!(format, 62 | 65 | 105)
}

/// Depth formats a blit copies as they are (Depth16Unorm 250, Depth32Float 252); no combined depth-stencil.
fn plain_depth(format: u64) -> bool {
    matches!(format, 250 | 252)
}

/// `VICTORY_METAL_FRAMEGEN_DEPTH=1`, `2` or `3` (8 Dec, off by default): with fixed texel motion, also snapshot
/// the TAA pass's depth SRV (register 130, Depth32Float_Stencil8, copied whole) so frame generation can put the
/// nearest surface in front where the character and the background cross. The bridge's modes 2 (dilated) and 3
/// (edge) need the same snapshot; until 8 Dec 09:00 only "1" took it, so 2 and 3 ran the flow warp.
const TAA_DEPTH_REGISTER: u32 = 130;

fn depth_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("VICTORY_METAL_FRAMEGEN_DEPTH").as_deref(),
            Ok("1" | "2" | "3")
        )
    })
}

pub(crate) struct Binding {
    pub(crate) uav: bool,
    pub(crate) table: bool,
    pub(crate) slot: u8,
    pub(crate) offset: u32,
    pub(crate) register: u32,
    pub(crate) index: Option<u32>,
}

pub(crate) struct Tap {
    pub(crate) after_word: usize,
    pub(crate) heap: Option<Arc<crate::descriptor::metal::MetalHeap>>,
    pub(crate) bindings: Vec<Binding>,
}

/// The Metal view referenced by the descriptor, including its first mip and slice.
/// Its texture owner also owns the cached view handle.
pub(crate) struct Source {
    pub(crate) owner: Arc<MetalTexture>,
    pub(crate) handle: Handle,
    pub(crate) format: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

struct Copy {
    // Keep this view live until the GPU has completed its snapshot copy.
    _source: Source,
    dst: Handle,
}

impl Drop for Copy {
    fn drop(&mut self) {
        if let Some(m) = super::metal() {
            m.release(self.dst);
        }
    }
}

#[derive(Default)]
pub(crate) struct Pair {
    velocity: Option<Copy>,
    depth: Option<Copy>,
}

impl Pair {
    pub(crate) fn handles(&self) -> [Handle; 2] {
        [
            self.velocity.as_ref().map_or(0, |c| c.dst),
            self.depth.as_ref().map_or(0, |c| c.dst),
        ]
    }
}

// None is an unresolved image candidate. Some(None) is a known buffer/null,
// which cannot make the choice between texture candidates ambiguous.
fn binding(tap: &Tap, b: &Binding, report: bool) -> Option<Option<Source>> {
    if !b.table {
        return Some(None);
    }
    let (desc, id) = tap.heap.as_ref()?.framegen_slot(b.index?)?;
    if matches!(&*desc, View::Placed(_, resource, _) if resource[0] == 1) {
        return Some(None);
    }
    let placed = crate::descriptor::host::placed_texture(&desc);
    let (r, words) = match (placed.as_ref().unwrap_or(&desc), b.uav) {
        (View::Unordered(r, _, words), true) | (View::Shader(r, words), false) => {
            if *r == 0
                || words.as_ref().is_some_and(|d| d[1] == 1)
                || crate::resource::buffer_bytes(*r as This).is_some()
            {
                return Some(None);
            }
            (*r as This, words.as_ref())
        }
        _ => return None,
    };
    let t = match words.map(|d| d[0]) {
        Some(dxgi) if dxgi != 0 => super::texture::texture_as(r, dxgi)?,
        _ => super::texture::texture(r)?,
    };
    let result = t.framegen_view(id);
    if report {
        tracing::info!(uav = b.uav, slot = b.slot, offset = b.offset, register = b.register, index = b.index, resource_id = id, descriptor = ?words,
            format = result.as_ref().map(|v| v.format), resource_format = result.as_ref().map(|v| v.owner.console_format),
            width = result.as_ref().map(|v| v.width), height = result.as_ref().map(|v| v.height),
            "metal framegen diag: combine velocity binding");
    }
    result.map(Some)
}

fn snapshot(source: Source, s: &mut Stream) -> Option<Copy> {
    let m = super::metal()?;
    let dst = m.texture(TextureArgs {
        kind: super::texture::kind::TWO,
        format: source.format,
        width: u64::from(source.width),
        height: u64::from(source.height),
        depth: 1,
        layers: 1,
        levels: 1,
        samples: 1,
        usage: 1,
        storage: 2,
        ..Default::default()
    })?;
    s.copy_texture(
        (source.handle, 0, 0),
        [0; 3],
        [source.width, source.height, 1],
        (dst.handle, 0, 0),
        [0; 3],
    );
    Some(Copy {
        _source: source,
        dst: dst.handle,
    })
}

fn capture(tap: &Tap, stream: &mut Stream) -> Arc<Pair> {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    static TEXEL_MOTION: OnceLock<bool> = OnceLock::new();
    let n = SEEN.fetch_add(1, Ordering::Relaxed);
    let report = n < 4 || n % 300 == 0;
    let taa = mode() == Mode::Taa;
    let fixed = taa
        && *TEXEL_MOTION.get_or_init(|| {
            std::env::var("VICTORY_METAL_FRAMEGEN_MV").as_deref() == Ok("texels")
        });
    let mut velocities = Vec::<Source>::new();
    let mut depths = Vec::<Source>::new();
    let mut unresolved_uav = false;
    let mut unresolved_srv = false;
    // A missing or odd depth binding must never cost the velocity snapshot.
    let mut unresolved_depth = false;
    let fixed_depth = fixed && depth_wanted();
    for b in &tap.bindings {
        let depth_register = fixed_depth && !b.uav && b.register == TAA_DEPTH_REGISTER;
        if fixed && (b.uav || (b.register != 133 && !depth_register)) {
            continue;
        }
        let Some(v) = binding(tap, b, report) else {
            if depth_register {
                unresolved_depth = true;
            } else {
                unresolved_uav |= b.uav;
                unresolved_srv |= !b.uav;
            }
            if report {
                tracing::info!(
                    uav = b.uav,
                    slot = b.slot,
                    offset = b.offset,
                    register = b.register,
                    "metal framegen diag: not a resolved single-sample 2D texture view"
                );
            }
            continue;
        };
        let Some(v) = v else { continue };
        let set = if depth_register {
            if !format::has_depth(v.format) {
                unresolved_depth = true;
                continue;
            }
            &mut depths
        } else if fixed {
            if v.format != format::mtl::RG16_FLOAT {
                unresolved_srv = true;
                continue;
            }
            &mut velocities
        } else if taa {
            if b.uav {
                continue;
            } else if two_channel(v.format) {
                &mut velocities
            } else if plain_depth(v.format) {
                &mut depths
            } else {
                continue;
            }
        } else if b.uav {
            &mut velocities
        } else if format::has_depth(v.format) {
            &mut depths
        } else {
            continue;
        };
        if !set.iter().any(|other| other.handle == v.handle) {
            set.push(v);
        }
    }
    if report {
        tracing::info!(
            uavs = velocities.len(),
            depth_srvs = depths.len(),
            unresolved_uav,
            unresolved_srv,
            "metal framegen diag: candidate counts"
        );
    }
    let mut pair = Pair::default();
    if taa && !fixed {
        // The TAA pass reads several inputs: the per-pixel velocity is the largest two-channel float one.
        velocities.sort_by_key(|v| std::cmp::Reverse(u64::from(v.width) * u64::from(v.height)));
        velocities.truncate(1);
        depths.sort_by_key(|v| std::cmp::Reverse(u64::from(v.width) * u64::from(v.height)));
        depths.truncate(1);
        unresolved_uav = false;
        unresolved_srv = false;
    }
    let velocity_resolved = if fixed { !unresolved_srv } else { !unresolved_uav };
    if velocities.len() == 1 && velocity_resolved {
        pair.velocity = velocities.pop().and_then(|v| snapshot(v, stream));
    }
    let depth_resolved = if fixed { !unresolved_depth } else { !unresolved_srv };
    if depths.len() == 1 && depth_resolved {
        pair.depth = depths.pop().and_then(|v| snapshot(v, stream));
    }
    if report {
        tracing::info!(
            capture = n,
            velocity = pair.velocity.is_some(),
            depth = pair.depth.is_some(),
            "metal framegen diag: snapshot selection (zero for an absent or ambiguous binding)"
        );
    }
    Arc::new(pair)
}

pub(crate) fn append(
    taps: &[Tap],
    words: &[u64],
    batch: &mut Vec<u64>,
    retained: &mut Vec<Arc<Pair>>,
) {
    let mut copied = 0;
    for tap in taps {
        batch.extend_from_slice(&words[copied..tap.after_word]);
        let mut copies = Stream::default();
        // Bound the blit group on both sides for the bridge's relaxed scheduling mode.
        copies.barrier();
        retained.push(capture(tap, &mut copies));
        copies.barrier();
        batch.extend_from_slice(copies.sealed());
        copied = tap.after_word;
    }
    batch.extend_from_slice(&words[copied..]);
}
