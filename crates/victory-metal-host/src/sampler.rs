//! Static samplers for argument buffers ([`victory_metal_proto::Cmd::MakeSamplers`]):
//! D3D12's static sampler descriptions as `MTLSamplerState`s, one per
//! distinct description, and Metal Shader Converter's table of them.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCompareFunction, MTLDevice, MTLSamplerAddressMode, MTLSamplerBorderColor,
    MTLSamplerDescriptor, MTLSamplerMinMagFilter, MTLSamplerMipFilter, MTLSamplerReductionMode,
    MTLSamplerState,
};
use std::collections::HashMap;

pub type Sampler = Retained<ProtocolObject<dyn MTLSamplerState>>;

/// A `D3D12_STATIC_SAMPLER_DESC` as its 13 dwords.
mod word {
    pub const FILTER: usize = 0;
    pub const ADDRESS: usize = 1;
    pub const LOD_BIAS: usize = 4;
    pub const ANISOTROPY: usize = 5;
    pub const COMPARISON: usize = 6;
    pub const BORDER: usize = 7;
    pub const MIN_LOD: usize = 8;
    pub const MAX_LOD: usize = 9;
    /// What a sampler state is made from: everything before the register,
    /// space and visibility, which only place it.
    pub const STATE: usize = 10;
}

/// Metal's settings for a D3D12 static sampler description, or why there
/// are none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub min: MTLSamplerMinMagFilter,
    pub mag: MTLSamplerMinMagFilter,
    pub mip: MTLSamplerMipFilter,
    pub anisotropy: usize,
    pub address: [MTLSamplerAddressMode; 3],
    pub border: MTLSamplerBorderColor,
    /// `None`: not a comparison sampler.
    pub compare: Option<MTLCompareFunction>,
    pub reduction: MTLSamplerReductionMode,
    pub lod: (f32, f32),
}

pub fn settings(d: &[u32; 13]) -> Result<Settings, String> {
    let filter = d[word::FILTER];
    let linear = |bit: u32| filter >> bit & 1 != 0;
    let pick = |bit: u32| {
        if linear(bit) {
            MTLSamplerMinMagFilter::Linear
        } else {
            MTLSamplerMinMagFilter::Nearest
        }
    };
    // D3D12_FILTER: mip in bit 0, mag in bit 2, min in bit 4, anisotropic in
    // bit 6, the reduction (standard, comparison, minimum, maximum) in 7-8.
    let anisotropic = linear(6);
    let reduction = filter >> 7 & 3;
    if filter & !0x1d5 != 0 {
        return Err(format!("filter {filter:#x}"));
    }
    let address = |w: u32| {
        Ok(match w {
            1 => MTLSamplerAddressMode::Repeat,
            2 => MTLSamplerAddressMode::MirrorRepeat,
            3 => MTLSamplerAddressMode::ClampToEdge,
            4 => MTLSamplerAddressMode::ClampToBorderColor,
            5 => MTLSamplerAddressMode::MirrorClampToEdge,
            _ => return Err(format!("address mode {w}")),
        })
    };
    let a = word::ADDRESS;
    let compare = if reduction == 1 {
        let c = d[word::COMPARISON];
        // D3D12_COMPARISON_FUNC runs from never (1) to always (8), Metal's
        // in the same order from 0.
        if !(1..=8).contains(&c) {
            return Err(format!("comparison {c}"));
        }
        Some(MTLCompareFunction((c - 1) as usize))
    } else {
        None
    };
    Ok(Settings {
        min: if anisotropic { MTLSamplerMinMagFilter::Linear } else { pick(4) },
        mag: if anisotropic { MTLSamplerMinMagFilter::Linear } else { pick(2) },
        mip: if linear(0) {
            MTLSamplerMipFilter::Linear
        } else {
            MTLSamplerMipFilter::Nearest
        },
        anisotropy: if anisotropic {
            d[word::ANISOTROPY].clamp(1, 16) as usize
        } else {
            1
        },
        address: [address(d[a])?, address(d[a + 1])?, address(d[a + 2])?],
        border: match d[word::BORDER] {
            0 => MTLSamplerBorderColor::TransparentBlack,
            1 | 3 => MTLSamplerBorderColor::OpaqueBlack,
            2 | 4 => MTLSamplerBorderColor::OpaqueWhite,
            b => return Err(format!("border color {b}")),
        },
        compare,
        reduction: match reduction {
            2 => MTLSamplerReductionMode::Minimum,
            3 => MTLSamplerReductionMode::Maximum,
            _ => MTLSamplerReductionMode::WeightedAverage,
        },
        lod: (
            f32::from_bits(d[word::MIN_LOD]),
            f32::from_bits(d[word::MAX_LOD]),
        ),
    })
}

/// The sampler states made so far, by their descriptions; they live as
/// long as the bridge, since tables keep naming them.
#[derive(Default)]
pub struct Samplers {
    made: HashMap<[u32; word::STATE], Sampler>,
}

impl Samplers {
    fn get(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        d: &[u32; 13],
    ) -> Result<&Sampler, String> {
        let key: [u32; word::STATE] = d[..word::STATE].try_into().unwrap();
        if let std::collections::hash_map::Entry::Vacant(slot) = self.made.entry(key) {
            let s = settings(d)?;
            let desc = MTLSamplerDescriptor::new();
            desc.setMinFilter(s.min);
            desc.setMagFilter(s.mag);
            desc.setMipFilter(s.mip);
            desc.setMaxAnisotropy(s.anisotropy);
            desc.setSAddressMode(s.address[0]);
            desc.setTAddressMode(s.address[1]);
            desc.setRAddressMode(s.address[2]);
            desc.setBorderColor(s.border);
            if let Some(c) = s.compare {
                desc.setCompareFunction(c);
            }
            desc.setReductionMode(s.reduction);
            desc.setLodMinClamp(s.lod.0);
            desc.setLodMaxClamp(s.lod.1);
            desc.setSupportArgumentBuffers(true);
            let state = device
                .newSamplerStateWithDescriptor(&desc)
                .ok_or_else(|| "refused by Metal".to_string())?;
            slot.insert(state);
        }
        Ok(&self.made[&key])
    }

    /// Writes the table of `samplers` (52 bytes each) at `table`: entry i
    /// `{gpuResourceID, 0, MipLODBias's bits}` for sampler i (Metal Shader
    /// Converter's `IRDescriptorTableSetSampler`). The LOD bias is applied
    /// by the converted shader from the entry, not by the sampler state.
    ///
    /// # Safety
    /// `table` names `24 * count` writable bytes.
    pub unsafe fn table(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        samplers: &[u8],
        table: u64,
    ) -> Result<(), String> {
        for (i, c) in samplers.as_chunks::<52>().0.iter().enumerate() {
            let d: [u32; 13] = std::array::from_fn(|k| {
                u32::from_le_bytes(c[4 * k..4 * k + 4].try_into().unwrap())
            });
            let id = self.get(device, &d)?.gpuResourceID().to_raw();
            let entry = [id, 0, u64::from(d[word::LOD_BIAS])];
            // SAFETY: as the caller says.
            unsafe { ((table as usize + 24 * i) as *mut [u64; 3]).write_unaligned(entry) };
        }
        Ok(())
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.made.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(filter: u32, address: u32, comparison: u32) -> [u32; 13] {
        [
            filter,
            address,
            address,
            address,
            0,
            16,
            comparison,
            2,
            0,
            f32::MAX.to_bits(),
            0,
            0,
            0,
        ]
    }

    #[test]
    fn filters() {
        // MIN_MAG_MIP_LINEAR, wrap.
        let s = settings(&desc(0x15, 1, 0)).unwrap();
        assert_eq!((s.min, s.mag, s.mip), (MTLSamplerMinMagFilter::Linear, MTLSamplerMinMagFilter::Linear, MTLSamplerMipFilter::Linear));
        assert_eq!((s.anisotropy, s.compare, s.address[0]), (1, None, MTLSamplerAddressMode::Repeat));
        // MIN_LINEAR_MAG_MIP_POINT.
        let s = settings(&desc(0x10, 3, 0)).unwrap();
        assert_eq!((s.min, s.mag, s.mip), (MTLSamplerMinMagFilter::Linear, MTLSamplerMinMagFilter::Nearest, MTLSamplerMipFilter::Nearest));
        // ANISOTROPIC: 16 taps, linear everywhere.
        let s = settings(&desc(0x55, 1, 0)).unwrap();
        assert_eq!((s.anisotropy, s.min, s.mip), (16, MTLSamplerMinMagFilter::Linear, MTLSamplerMipFilter::Linear));
        // MIN_MAG_ANISOTROPIC_MIP_POINT.
        let s = settings(&desc(0x54, 1, 0)).unwrap();
        assert_eq!((s.anisotropy, s.mip), (16, MTLSamplerMipFilter::Nearest));
        // COMPARISON_MIN_MAG_LINEAR_MIP_POINT with LESS_EQUAL, border.
        let s = settings(&desc(0x94, 4, 4)).unwrap();
        assert_eq!(s.compare, Some(MTLCompareFunction::LessEqual));
        assert_eq!((s.address[0], s.border), (MTLSamplerAddressMode::ClampToBorderColor, MTLSamplerBorderColor::OpaqueWhite));
        // MAXIMUM_MIN_MAG_MIP_POINT.
        let s = settings(&desc(0x180, 3, 0)).unwrap();
        assert_eq!((s.reduction, s.compare), (MTLSamplerReductionMode::Maximum, None));
    }

    #[test]
    fn table_on_the_gpu() {
        let Some(device) = objc2_metal::MTLCreateSystemDefaultDevice() else {
            return;
        };
        // Two descriptions that differ only in register and visibility share
        // a state; the bias is in the entry.
        let mut a = desc(0x15, 1, 0);
        a[4] = 1.5f32.to_bits();
        let mut b = a;
        b[10] = 3;
        b[12] = 5;
        let c = desc(0x0, 3, 0);
        let bytes: Vec<u8> = [a, b, c].iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
        let mut table = [[0u64; 3]; 3];
        let mut samplers = Samplers::default();
        // SAFETY: three entries.
        unsafe { samplers.table(&device, &bytes, table.as_mut_ptr() as u64) }.unwrap();
        assert_eq!(samplers.len(), 2);
        assert_eq!(table[0], table[1]);
        assert_ne!(table[0][0], table[2][0]);
        assert!(table.iter().all(|e| e[0] != 0 && e[1] == 0));
        assert_eq!((f32::from_bits(table[0][2] as u32), table[2][2]), (1.5, 0));
    }

    #[test]
    fn refusals() {
        assert!(settings(&desc(0x15, 0, 0)).is_err());
        assert!(settings(&desc(0x15, 6, 0)).is_err());
        assert!(settings(&desc(0x95, 1, 0)).is_err());
        assert!(settings(&desc(0x200, 1, 0)).is_err());
    }
}
