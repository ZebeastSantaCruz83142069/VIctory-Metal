# Residency microbenchmark: NoCopy title memory on a 16 GB Mac

For `[native] Residency microbenchmark on 16/24/32 GB` (branch `cherrypicker-ottco-native`).

**Question:** the native plan keeps title memory in NoCopy Metal buffers, one per physical section (0.71 + 0.185 + 6.09 GB in the game). Do they stay resident on 16 GB? Are they wired? What does the GPU pay, and what does the rest of the machine pay, when memory runs out?

**Setup:**
- Mac: Apple M4, 16 GB, macOS 27.2.1. `maxBufferLength` 9.53 GB, `recommendedMaxWorkingSetSize` 12.71 GB.
- Tool: `tools/metal/residency/residency.m`, a standalone native tool, not inside Wine. Built x86_64 (Rosetta, as the bridge dylib runs) and arm64.
- Memory made two ways:
  - `shared`: a `MAP_SHARED` file mapping, the way Wine backs sections.
  - `private`: anonymous memory (VirtualAlloc).
- Every page is written by the CPU before the buffers are made: NoCopy over reserved-only pages is refused.
- The 3 buffers use `StorageModeShared` and `HazardTrackingModeUntracked`.
- Each GPU pass is one command buffer, one thread per 16 KiB page. It checks the CPU's word and writes it back + 1; then the CPU checks what the GPU wrote. Every pass and check was correct.
- The "ballast" is other memory the CPU writes (another program, or the rest of the game), so the system has to find room.

## Results (x86_64, shared, 6.99 GB in 3 buffers)

| Case | First GPU pass | Later passes | Wired after first use |
|---|---:|---:|---:|
| cold, no residency set | 997 ms | 3.6–5.7 ms | **+7.3 GB** |
| warm (pages cached), no set | 64–107 ms | 3.5 ms | +7.0 GB |
| residency set, `requestResidency` | 5.3 ms (the request: 63–65 ms) | 3.6 ms | +7.0 GB |

Under pressure: 7 GB of buffers plus 8.5 GB of ballast, more than the RAM.

| Case | Ballast written | First pass after | CPU check | Swapouts |
|---|---:|---:|---:|---:|
| no set (x86_64) | 1.37 s, **wired drops to ~0** | **101 ms** (wired again) | 110 ms | 256 → 336 |
| residency set (x86_64) | 1.45 s, then 2.07 s; wired stays +7.1 | 64–73 ms | 4.5 ms | 0 |
| no set (arm64, one run) | 0.83 s; wired stays +7.1 | 3.4 ms | 3.2 ms | 0 |

With 6 GB of ballast (fits in RAM):
- Without a set, wired dropped to +0.65 GB and the next pass took 139 ms.
- With a set, wired stayed and the next pass took 4.1 ms.
- `private` memory behaved like `shared`: 274 ms first pass, 130 ms after it was unwired.

## What this means for the plan

1. **The NoCopy buffers are wired once the GPU has used them, or once a residency set asks for them:** +7.0–7.3 GB for 6.99 GB. "Not wired" holds only between `newBufferWithBytesNoCopy` and the first command buffer. The difference from #653 is that this wiring is the GPU driver's, and the kernel can take it back (point 2). #653 kept its 7.5 GB wired for good.
2. **Without a residency set, the kernel unwires idle buffers under pressure, and the next use wires them again: ~100–140 ms for 7 GB.** In the game that would be a one-frame hitch each time memory gets tight, as when walking out of the cell. It did not happen in every run (the arm64 run kept them wired), so it depends on what else is in memory.
3. **A residency set removes both costs.** First use goes from 1 s to 5 ms, and there is no re-wiring under pressure. The price: the 7 GB stays wired, other programs pay (the ballast took 2.07 s instead of 1.37 s to write), and on 16 GB only about 9 GB is left for everything else.
4. **Under these tests nothing swapped out of the title buffers themselves.** Shared-file sections were written back to their file instead of to swap, and swap stayed at +0.00–0.01 GB.

**Suggestion for M4 (residency on 16/24 GB):**
- One `MTLResidencySet` for the canonical section buffers, added to the queue once.
- Leave textures and other allocations out of it, so the kernel can still reclaim those. (For the textures a bindless shader reads, whose use a pass cannot declare, DECISIONS.md D12 makes the opposite choice behind a default-off switch; the per-pass alternative was measured in BINDING_SYNC.md section 10.)
- On 16 GB, watch `recommendedMaxWorkingSetSize` (12.71 GB here) minus the sections' 7 GB: that is the budget for everything else the GPU holds.

## Not covered yet
- Inside the Wine process: the buffers here are over memory this tool maps itself, not Wine's. The bridge's own `bridge_smoke` could repeat the same passes over real Wine section views.
- 24 and 32 GB Macs: the same tool runs there unchanged.
- A real frame's access pattern: this touches one word per page, every page, every pass.

## Run it
```
clang -O2 -arch x86_64 -fobjc-arc -framework Metal -framework Foundation residency.m -o residency-x86
./residency-x86 [--kind shared|private] [--residency none|use|set] [--ballast GB] [--passes N] [--sections 0.71,0.185,6.09]
```
Raw outputs of every run above are in the PR description.
