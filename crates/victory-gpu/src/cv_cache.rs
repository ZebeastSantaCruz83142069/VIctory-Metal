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

    out.push(stage_to_u8(host.stage));
    put_u32(&mut out, host.dxil.len() as u32);
    out.extend_from_slice(&host.dxil);

    put_u32(&mut out, host.user_data.len() as u32);
    for u in &host.user_data {
        put_u32(&mut out, u.index);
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
                put_u32(&mut out, code);
            }
        }
        put_u32(&mut out, u.dword);
    }

    put_u32(&mut out, host.samplers.len() as u32);
    for s in &host.samplers {
        for w in s {
            put_u32(&mut out, *w);
        }
    }

    put_u32(&mut out, host.static_samplers.len() as u32);
    for s in &host.static_samplers {
        put_u32(&mut out, s.filter);
        for a in s.address {
            put_u32(&mut out, a);
        }
        put_f32(&mut out, s.mip_lod_bias);
        put_u32(&mut out, s.max_anisotropy);
        put_u32(&mut out, s.comparison);
        put_u32(&mut out, s.border);
        put_f32(&mut out, s.min_lod);
        put_f32(&mut out, s.max_lod);
    }

    for list in [&host.root_cbvs, &host.root_srvs, &host.root_uavs] {
        put_u32(&mut out, list.len() as u32);
        out.extend_from_slice(list);
    }

    put_u32(&mut out, host.root_srv_bytes.len() as u32);
    for &(slot, n) in &host.root_srv_bytes {
        out.push(slot);
        put_u32(&mut out, n);
    }

    let flags = u8::from(host.memory)
        | (u8::from(host.memory_writes) << 1)
        | (u8::from(host.view_addresses) << 2)
        | (u8::from(host.heap) << 3)
        | (u8::from(host.heap_writes) << 4)
        | (u8::from(host.view_marks) << 5);
    out.push(flags);

    put_u32(&mut out, host.host_reads.len() as u32);
    for row in host.host_reads.iter() {
        put_u32(&mut out, row.len() as u32);
        for &w in row {
            put_u32(&mut out, w);
        }
    }
    out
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
    let get_u8 = |b: &mut &[u8]| -> Option<u8> { Some(take(b, 1)?[0]) };
    let get_u32 = |b: &mut &[u8]| -> Option<u32> { Some(u32::from_le_bytes(take(b, 4)?.try_into().ok()?)) };
    let get_f32 = |b: &mut &[u8]| -> Option<f32> { Some(f32::from_bits(get_u32(b)?)) };

    if take(&mut b, 8)? != MAGIC {
        return None;
    }
    let slen = get_u32(&mut b)? as usize;
    let shape = CvShape::decode(take(&mut b, slen)?)?;

    let stage = u8_to_stage(get_u8(&mut b)?)?;
    let dlen = get_u32(&mut b)? as usize;
    let dxil = take(&mut b, dlen)?.to_vec();

    let ulen = get_u32(&mut b)? as usize;
    let mut user_data = Vec::with_capacity(ulen.min(256));
    for _ in 0..ulen {
        let index = get_u32(&mut b)?;
        let slot = get_u8(&mut b)?;
        let root = match get_u8(&mut b)? {
            0 => RootType::Constants,
            1 => RootType::Descriptor,
            2 => RootType::Table,
            3 => RootType::ImmediateSampler,
            4 => RootType::ResourceHeap,
            5 => RootType::SamplerHeap,
            6 => RootType::Other(get_u32(&mut b)?),
            _ => return None,
        };
        let dword = get_u32(&mut b)?;
        user_data.push(UserData { index, slot, root, dword });
    }

    let sam_len = get_u32(&mut b)? as usize;
    let mut samplers = Vec::with_capacity(sam_len.min(64));
    for _ in 0..sam_len {
        samplers.push([get_u32(&mut b)?, get_u32(&mut b)?, get_u32(&mut b)?, get_u32(&mut b)?]);
    }

    let ss_len = get_u32(&mut b)? as usize;
    let mut static_samplers = Vec::with_capacity(ss_len.min(64));
    for _ in 0..ss_len {
        static_samplers.push(StaticSampler {
            filter: get_u32(&mut b)?,
            address: [get_u32(&mut b)?, get_u32(&mut b)?, get_u32(&mut b)?],
            mip_lod_bias: get_f32(&mut b)?,
            max_anisotropy: get_u32(&mut b)?,
            comparison: get_u32(&mut b)?,
            border: get_u32(&mut b)?,
            min_lod: get_f32(&mut b)?,
            max_lod: get_f32(&mut b)?,
        });
    }

    let read_u8s = |b: &mut &[u8]| -> Option<Vec<u8>> {
        let n = get_u32(b)? as usize;
        Some(take(b, n)?.to_vec())
    };
    let root_cbvs = read_u8s(&mut b)?;
    let root_srvs = read_u8s(&mut b)?;
    let root_uavs = read_u8s(&mut b)?;

    let sb_len = get_u32(&mut b)? as usize;
    let mut root_srv_bytes = Vec::with_capacity(sb_len.min(64));
    for _ in 0..sb_len {
        root_srv_bytes.push((get_u8(&mut b)?, get_u32(&mut b)?));
    }

    let flags = get_u8(&mut b)?;
    let hr_len = get_u32(&mut b)? as usize;
    let mut host_reads = Vec::with_capacity(hr_len.min(64));
    for _ in 0..hr_len {
        let rlen = get_u32(&mut b)? as usize;
        let mut row = Vec::with_capacity(rlen.min(64));
        for _ in 0..rlen {
            row.push(get_u32(&mut b)?);
        }
        host_reads.push(row);
    }

    if !b.is_empty() {
        return None;
    }

    Some((
        HostShader {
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
        },
        shape,
    ))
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
