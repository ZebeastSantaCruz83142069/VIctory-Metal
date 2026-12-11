//! Standalone disk cache for `VICTORY_METAL_MESH_CV` compute translations.
//!
//! Kept completely separate from `shader_cache.rs` because `shader_cache.rs`
//! hashes its own source bytes into the main translation cache key. Storing CV
//! translations in `<VICTORY_CACHE_DIR>/cv-v2/` avoids re-running RDNA->DXIL
//! translation for ~2,000 mesh shaders on every launch without invalidating
//! the main shader cache.

#![cfg(windows)]

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::emit::{CvShape, HostShader, Options, StaticSampler, UserData};
use victory_shader::{HwStage, RootType};

const MAGIC: &[u8; 8] = b"VMCV0002";
const VERSION: &[u8] = b"mesh-cv-idx-vec4-v2";

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

fn root_dir() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let base = std::env::var_os("VICTORY_CACHE_DIR")?;
        if base.is_empty() {
            return None;
        }
        let dir = PathBuf::from(base).join("cv-v2");
        let _ = std::fs::create_dir_all(&dir);
        Some(dir)
    })
    .as_ref()
}

/// The same identity keys the in-memory translations, compute pipelines and
/// files. Two translations of one program can differ during a shader A/B.
pub(crate) fn key(full_hash: &[u8; 32], options: Options, depth_only: bool) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(VERSION);
    h.update(full_hash);
    h.update(victory_shader::SOURCE_HASH.as_bytes());
    h.update(&victory_shader::emit::loop_limit().to_le_bytes());
    h.update(format!("{options:?}").as_bytes());
    if depth_only {
        h.update(b"depth-only-v3");
    }
    *h.finalize().as_bytes()
}

fn entry_path(key: &[u8; 32]) -> Option<PathBuf> {
    let root = root_dir()?;
    let hex = blake3::Hash::from(*key).to_hex();
    let s = hex.as_str();
    Some(root.join(&s[..2]).join(format!("{s}.cv")))
}

/// Loads a cached `(HostShader, CvShape)` for this translation key, if any.
pub(crate) fn load(key: &[u8; 32]) -> Option<(HostShader, CvShape)> {
    let path = entry_path(key)?;
    let bytes = crate::read_file(&path).ok()?;
    let res = decode(&bytes)?;
    HITS.fetch_add(1, Ordering::Relaxed);
    Some(res)
}

/// Persists a `(HostShader, CvShape)` translation atomically.
pub(crate) fn store(key: &[u8; 32], host: &HostShader, shape: &CvShape) {
    MISSES.fetch_add(1, Ordering::Relaxed);
    let Some(path) = entry_path(key) else { return };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let data = encode(host, shape);
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    if std::fs::write(&tmp, &data).is_ok() {
        if std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

/// `VICTORY_METAL_MESH_MERGE=1`: a mesh program and its pixel program as
/// merged-draw twins (`victory_shader::emit::translate_merged_pair`), kept
/// under `<VICTORY_CACHE_DIR>/mm-v1/` beside the compute twins.
const PAIR_MAGIC: &[u8; 8] = b"VMMM0001";

fn pair_dir() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let base = std::env::var_os("VICTORY_CACHE_DIR")?;
        if base.is_empty() {
            return None;
        }
        let dir = PathBuf::from(base).join("mm-v1");
        let _ = std::fs::create_dir_all(&dir);
        Some(dir)
    })
    .as_ref()
}

/// The identity of a merged pair: both programs, the options, the link level.
pub(crate) fn pair_key(mesh: &[u8; 32], pixel: Option<&[u8; 32]>, options: Options, link: Option<u8>) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"mesh-merge");
    h.update(&victory_shader::emit::MERGE_VERSION.to_le_bytes());
    h.update(mesh);
    h.update(pixel.unwrap_or(&[0; 32]));
    h.update(victory_shader::SOURCE_HASH.as_bytes());
    h.update(&victory_shader::emit::loop_limit().to_le_bytes());
    h.update(format!("{options:?} {link:?}").as_bytes());
    *h.finalize().as_bytes()
}

fn pair_path(key: &[u8; 32]) -> Option<PathBuf> {
    let root = pair_dir()?;
    let hex = blake3::Hash::from(*key).to_hex();
    let s = hex.as_str();
    Some(root.join(&s[..2]).join(format!("{s}.mm")))
}

/// A cached merged pair, if any.
pub(crate) fn load_pair(key: &[u8; 32]) -> Option<(HostShader, Option<HostShader>)> {
    let bytes = crate::read_file(&pair_path(key)?).ok()?;
    let mut b: &[u8] = &bytes;
    if b.len() < 9 || &b[..8] != PAIR_MAGIC {
        return None;
    }
    let both = b[8] != 0;
    b = &b[9..];
    let mesh = decode_host(&mut b)?;
    let pixel = if both { Some(decode_host(&mut b)?) } else { None };
    b.is_empty().then_some((mesh, pixel))
}

/// Persists a merged pair atomically.
pub(crate) fn store_pair(key: &[u8; 32], mesh: &HostShader, pixel: Option<&HostShader>) {
    let Some(path) = pair_path(key) else { return };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut data = Vec::with_capacity(mesh.dxil.len() + pixel.map_or(0, |p| p.dxil.len()) + 1024);
    data.extend_from_slice(PAIR_MAGIC);
    data.push(u8::from(pixel.is_some()));
    encode_host(&mut data, mesh);
    if let Some(p) = pixel {
        encode_host(&mut data, p);
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    if std::fs::write(&tmp, &data).is_ok() && std::fs::rename(&tmp, &path).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

#[allow(dead_code)]
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn stage_to_u8(s: HwStage) -> u8 {
    match s {
        HwStage::Ls => 0,
        HwStage::Hs => 1,
        HwStage::Es => 2,
        HwStage::Gs => 3,
        HwStage::Vs => 4,
        HwStage::Ps => 5,
        HwStage::Ms => 6,
        HwStage::Cs => 7,
    }
}

fn u8_to_stage(v: u8) -> Option<HwStage> {
    Some(match v {
        0 => HwStage::Ls,
        1 => HwStage::Hs,
        2 => HwStage::Es,
        3 => HwStage::Gs,
        4 => HwStage::Vs,
        5 => HwStage::Ps,
        6 => HwStage::Ms,
        7 => HwStage::Cs,
        _ => return None,
    })
}

fn encode(host: &HostShader, shape: &CvShape) -> Vec<u8> {
    let mut out = Vec::with_capacity(host.dxil.len() + 512);
    out.extend_from_slice(MAGIC);
    let shape_bytes = shape.encode();
    put_u32(&mut out, shape_bytes.len() as u32);
    out.extend_from_slice(&shape_bytes);
    encode_host(&mut out, host);
    out
}

fn encode_host(out: &mut Vec<u8>, host: &HostShader) {

    out.push(stage_to_u8(host.stage));
    put_u32(out, host.dxil.len() as u32);
    out.extend_from_slice(&host.dxil);

    put_u32(out, host.user_data.len() as u32);
    for u in &host.user_data {
        put_u32(out, u.index);
        out.push(u.slot);
        match u.root {
            RootType::Constants => out.push(0),
            RootType::Descriptor => out.push(1),
            RootType::Table => out.push(2),
            RootType::ImmediateSampler => out.push(3),
            RootType::ResourceHeap => out.push(4),
            RootType::SamplerHeap => out.push(5),
            RootType::Other(code) => {
                out.push(6);
                put_u32(out, code);
            }
        }
        put_u32(out, u.dword);
    }

    put_u32(out, host.samplers.len() as u32);
    for s in &host.samplers {
        for w in s {
            put_u32(out, *w);
        }
    }

    put_u32(out, host.static_samplers.len() as u32);
    for s in &host.static_samplers {
        put_u32(out, s.filter);
        for a in s.address {
            put_u32(out, a);
        }
        put_f32(out, s.mip_lod_bias);
        put_u32(out, s.max_anisotropy);
        put_u32(out, s.comparison);
        put_u32(out, s.border);
        put_f32(out, s.min_lod);
        put_f32(out, s.max_lod);
    }

    for list in [&host.root_cbvs, &host.root_srvs, &host.root_uavs] {
        put_u32(out, list.len() as u32);
        out.extend_from_slice(list);
    }

    put_u32(out, host.root_srv_bytes.len() as u32);
    for &(slot, n) in &host.root_srv_bytes {
        out.push(slot);
        put_u32(out, n);
    }

    let flags = u8::from(host.memory)
        | (u8::from(host.memory_writes) << 1)
        | (u8::from(host.view_addresses) << 2)
        | (u8::from(host.heap) << 3)
        | (u8::from(host.heap_writes) << 4)
        | (u8::from(host.view_marks) << 5);
    out.push(flags);

    put_u32(out, host.host_reads.len() as u32);
    for row in host.host_reads.iter() {
        put_u32(out, row.len() as u32);
        for &w in row {
            put_u32(out, w);
        }
    }
}

fn decode(mut b: &[u8]) -> Option<(HostShader, CvShape)> {
    fn take<'a>(b: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
        if b.len() < n {
            return None;
        }
        let (h, t) = b.split_at(n);
        *b = t;
        Some(h)
    }
    let get_u32 = |b: &mut &[u8]| -> Option<u32> { Some(u32::from_le_bytes(take(b, 4)?.try_into().ok()?)) };

    if take(&mut b, 8)? != MAGIC {
        return None;
    }
    let slen = get_u32(&mut b)? as usize;
    let shape = CvShape::decode(take(&mut b, slen)?)?;
    let host = decode_host(&mut b)?;
    if !b.is_empty() {
        return None;
    }
    Some((host, shape))
}

fn decode_host(b: &mut &[u8]) -> Option<HostShader> {
    fn take<'a>(b: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
        if b.len() < n {
            return None;
        }
        let (h, t) = b.split_at(n);
        *b = t;
        Some(h)
    }
    let get_u8 = |b: &mut &[u8]| -> Option<u8> { Some(take(b, 1)?[0]) };
    let get_u32 = |b: &mut &[u8]| -> Option<u32> { Some(u32::from_le_bytes(take(b, 4)?.try_into().ok()?)) };
    let get_f32 = |b: &mut &[u8]| -> Option<f32> { Some(f32::from_bits(get_u32(b)?)) };


    let stage = u8_to_stage(get_u8(b)?)?;
    let dlen = get_u32(b)? as usize;
    let dxil = take(b, dlen)?.to_vec();

    let ulen = get_u32(b)? as usize;
    let mut user_data = Vec::with_capacity(ulen.min(256));
    for _ in 0..ulen {
        let index = get_u32(b)?;
        let slot = get_u8(b)?;
        let root = match get_u8(b)? {
            0 => RootType::Constants,
            1 => RootType::Descriptor,
            2 => RootType::Table,
            3 => RootType::ImmediateSampler,
            4 => RootType::ResourceHeap,
            5 => RootType::SamplerHeap,
            6 => RootType::Other(get_u32(b)?),
            _ => return None,
        };
        let dword = get_u32(b)?;
        user_data.push(UserData { index, slot, root, dword });
    }

    let sam_len = get_u32(b)? as usize;
    let mut samplers = Vec::with_capacity(sam_len.min(64));
    for _ in 0..sam_len {
        samplers.push([get_u32(b)?, get_u32(b)?, get_u32(b)?, get_u32(b)?]);
    }

    let ss_len = get_u32(b)? as usize;
    let mut static_samplers = Vec::with_capacity(ss_len.min(64));
    for _ in 0..ss_len {
        static_samplers.push(StaticSampler {
            filter: get_u32(b)?,
            address: [get_u32(b)?, get_u32(b)?, get_u32(b)?],
            mip_lod_bias: get_f32(b)?,
            max_anisotropy: get_u32(b)?,
            comparison: get_u32(b)?,
            border: get_u32(b)?,
            min_lod: get_f32(b)?,
            max_lod: get_f32(b)?,
        });
    }

    let read_u8s = |b: &mut &[u8]| -> Option<Vec<u8>> {
        let n = get_u32(b)? as usize;
        Some(take(b, n)?.to_vec())
    };
    let root_cbvs = read_u8s(b)?;
    let root_srvs = read_u8s(b)?;
    let root_uavs = read_u8s(b)?;

    let sb_len = get_u32(b)? as usize;
    let mut root_srv_bytes = Vec::with_capacity(sb_len.min(64));
    for _ in 0..sb_len {
        root_srv_bytes.push((get_u8(b)?, get_u32(b)?));
    }

    let flags = get_u8(b)?;
    let hr_len = get_u32(b)? as usize;
    let mut host_reads = Vec::with_capacity(hr_len.min(64));
    for _ in 0..hr_len {
        let rlen = get_u32(b)? as usize;
        let mut row = Vec::with_capacity(rlen.min(64));
        for _ in 0..rlen {
            row.push(get_u32(b)?);
        }
        host_reads.push(row);
    }

    Some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_srv_bytes,
        memory: flags & 1 != 0,
        memory_writes: flags & 2 != 0,
        view_addresses: flags & 4 != 0,
        heap: flags & 8 != 0,
        heap_writes: flags & 16 != 0,
        view_marks: flags & 32 != 0,
        host_reads: std::sync::Arc::new(host_reads),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_twin_keys_distinguish_translations_of_the_same_program() {
        let options = Options::default();
        let alternate = Options { f16_host: !options.f16_host, ..options };
        assert_ne!(key(&[1; 32], options, false), key(&[1; 32], alternate, false));
        assert_ne!(key(&[1; 32], options, false), key(&[2; 32], options, false));
        assert_ne!(key(&[1; 32], options, false), key(&[1; 32], options, true));
    }
}
