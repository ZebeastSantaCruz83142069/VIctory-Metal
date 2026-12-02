# Bindless residency probe

BINDING_SYNC.md §4 probe 5: N NoCopy buffers reached only through their GPU addresses, as MSC's heap reaches title memory. It compares no residency, `useResources` per encoder and one `MTLResidencySet`. Results are in BINDING_SYNC.md §7.

```bash
tools/metal/bindless-residency/run.sh            # N = 1024 4096 8192, x86_64 (Rosetta)
tools/metal/bindless-residency/run.sh 2048 16384
PROBE_ARCH=arm64 tools/metal/bindless-residency/run.sh
```
