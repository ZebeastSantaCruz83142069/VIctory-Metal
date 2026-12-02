//! Depth and stencil states ([`victory_metal_proto::Cmd::MakeDepthStencil`]):
//! D3D12's depth and stencil descriptions as `MTLDepthStencilState`s, one per
//! id (the PE side sends each distinct description once).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCompareFunction, MTLDepthStencilDescriptor, MTLDepthStencilState, MTLDevice,
    MTLStencilDescriptor, MTLStencilOperation,
};
use std::collections::HashMap;
use victory_metal_proto::DepthStencilDesc;

pub type State = Retained<ProtocolObject<dyn MTLDepthStencilState>>;

/// One face's stencil test in Metal's terms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    pub fail: MTLStencilOperation,
    pub depth_fail: MTLStencilOperation,
    pub pass: MTLStencilOperation,
    pub compare: MTLCompareFunction,
}

/// Metal's settings for a [`DepthStencilDesc`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub compare: MTLCompareFunction,
    pub write: bool,
    /// `None`: no stencil test (Metal's default, keep and always).
    pub stencil: Option<([Face; 2], u32, u32)>,
}

/// D3D12_COMPARISON_FUNC runs from never (1) to always (8), Metal's in the
/// same order from 0.
fn compare(c: u32) -> Result<MTLCompareFunction, String> {
    if !(1..=8).contains(&c) {
        return Err(format!("comparison {c}"));
    }
    Ok(MTLCompareFunction((c - 1) as usize))
}

/// D3D12_STENCIL_OP runs keep, zero, replace, increment and decrement with
/// saturation, invert, increment and decrement with wrap from 1; Metal's are
/// in the same order from 0.
fn operation(o: u32) -> Result<MTLStencilOperation, String> {
    if !(1..=8).contains(&o) {
        return Err(format!("stencil operation {o}"));
    }
    Ok(MTLStencilOperation((o - 1) as usize))
}

pub fn settings(d: &DepthStencilDesc) -> Result<Settings, String> {
    let face = |at: usize| {
        Ok::<_, String>(Face {
            fail: operation(d[at])?,
            depth_fail: operation(d[at + 1])?,
            pass: operation(d[at + 2])?,
            compare: compare(d[at + 3])?,
        })
    };
    let depth = d[0] != 0;
    Ok(Settings {
        // D3D12 with the depth test off neither tests nor writes depth.
        compare: if depth { compare(d[2])? } else { MTLCompareFunction::Always },
        write: depth && d[1] != 0,
        stencil: if d[3] != 0 {
            Some(([face(6)?, face(10)?], d[4] & 0xff, d[5] & 0xff))
        } else {
            None
        },
    })
}

/// The states made so far, by id; they live as long as the bridge.
#[derive(Default)]
pub struct DepthStates {
    made: HashMap<u32, State>,
}

impl DepthStates {
    pub fn make(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        id: u32,
        d: &DepthStencilDesc,
    ) -> Result<(), String> {
        let s = settings(d)?;
        let desc = MTLDepthStencilDescriptor::new();
        desc.setDepthCompareFunction(s.compare);
        desc.setDepthWriteEnabled(s.write);
        if let Some((faces, read, write)) = s.stencil {
            let stencil = |f: Face| {
                let t = MTLStencilDescriptor::new();
                t.setStencilFailureOperation(f.fail);
                t.setDepthFailureOperation(f.depth_fail);
                t.setDepthStencilPassOperation(f.pass);
                t.setStencilCompareFunction(f.compare);
                t.setReadMask(read);
                t.setWriteMask(write);
                t
            };
            desc.setFrontFaceStencil(Some(&stencil(faces[0])));
            desc.setBackFaceStencil(Some(&stencil(faces[1])));
        }
        let state = device
            .newDepthStencilStateWithDescriptor(&desc)
            .ok_or_else(|| "refused by Metal".to_string())?;
        self.made.insert(id, state);
        Ok(())
    }

    /// Depth and stencil state `id`, once made.
    pub fn get(&self, id: u32) -> Option<&State> {
        self.made.get(&id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Depth on with `func`, writes, and stencil `stencil` with face ops
    /// keep, keep, replace and function always (front), and decrement with
    /// wrap and not equal (back).
    fn desc(depth: u32, func: u32, stencil: u32) -> DepthStencilDesc {
        [depth, 1, func, stencil, 0x1ff, 0x0f, 1, 1, 3, 8, 8, 1, 1, 6]
    }

    #[test]
    fn depth_and_stencil() {
        let s = settings(&desc(1, 4, 0)).unwrap();
        assert_eq!((s.compare, s.write, s.stencil), (MTLCompareFunction::LessEqual, true, None));
        // The depth test off: always, no writes, whatever the mask.
        let s = settings(&desc(0, 4, 0)).unwrap();
        assert_eq!((s.compare, s.write), (MTLCompareFunction::Always, false));
        // Greater equal (reversed depth), stencil on.
        let s = settings(&desc(1, 7, 1)).unwrap();
        assert_eq!(s.compare, MTLCompareFunction::GreaterEqual);
        let ([front, back], read, write) = s.stencil.unwrap();
        assert_eq!((front.pass, front.compare), (MTLStencilOperation::Replace, MTLCompareFunction::Always));
        assert_eq!((back.fail, back.compare), (MTLStencilOperation::DecrementWrap, MTLCompareFunction::NotEqual));
        assert_eq!((read, write), (0xff, 0x0f));
        // A zero write mask: no depth writes.
        let mut d = desc(1, 2, 0);
        d[1] = 0;
        assert!(!settings(&d).unwrap().write);
    }

    #[test]
    fn refusals() {
        assert!(settings(&desc(1, 0, 0)).is_err());
        assert!(settings(&desc(1, 9, 0)).is_err());
        let mut d = desc(1, 2, 1);
        d[8] = 9;
        assert!(settings(&d).is_err());
        // Stencil off: its faces aren't read.
        d[3] = 0;
        assert!(settings(&d).is_ok());
        // Depth off: its function isn't read.
        assert!(settings(&desc(0, 0, 0)).is_ok());
    }

    #[test]
    fn made_on_the_gpu() {
        let Some(device) = objc2_metal::MTLCreateSystemDefaultDevice() else {
            return;
        };
        let mut states = DepthStates::default();
        states.make(&device, 3, &desc(1, 7, 1)).unwrap();
        states.make(&device, 4, &desc(0, 0, 0)).unwrap();
        assert!(states.get(3).is_some() && states.get(4).is_some() && states.get(5).is_none());
        assert!(states.make(&device, 6, &desc(1, 9, 0)).is_err());
        assert!(states.get(6).is_none());
    }
}
