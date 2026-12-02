# Performance

Mac mini M5 Pro, 24 GB, macOS 27.2.1, Series X 1.0.2.1, prison cell with the camera still. The method is `bench-revisions.sh`. It records:
- medians of 30 frame lines with at least 3000 draws;
- frame pacing (p50, p95, p99 and max between presents);
- the opening window: restaurant scene, first world frame to the cell.

Results go to `bench/results.tsv`, `pacing.tsv` and `opening.tsv`. Metal System Trace is recorded with `trace-cell.sh` (xctrace).

## Baseline: Wine and D3DMetal

| Branch | Frame | GPU | Notes |
|---|---:|---:|---|
| `cherrypicker-ottco` | 163–164 ms (6.1 fps) | 45 ms | 12 s freeze in the opening |
| `cherrypicker-ottco-next`, with `ALIAS_BUFFERS=1` and `FLIGHTS_WITH=alias,writes` | 175 ms | 37 ms | More correct; worst opening frame about 4 s |

Where a frame goes:
- The GPU is busy about 25 %.
- About 21 submissions a frame. Each takes about 7 ms of CPU against about 1.7 ms of GPU.
- Refresh copies cost 72–80 ms, guard faults about 25, VirtualProtect about 12, copy-back about 28, heap sync 13–27. About 50–60 ms of all this is Wine calls.

## Estimates for the native routes

These are not measured yet.

| Route | Change | Estimated frame |
|---|---|---|
| A | Wine removed, same guard and copy design | 130–150 ms |
| B | Title memory shared with the GPU | Toward a floor of about 50–60 ms (16–20 fps). The floor is GPU time (36–45 ms) plus the rest. |

Getting to 30 fps needs B plus GPU work (resolution, passes) and textures off the CPU.

## Results of the native work
### M0 (28 Nov 2026; `tools/metal/m0/run.sh`)
| Measurement | Result |
|---|---:|
| Mailbox round trip, PE → dylib → PE | 0.20 µs |
| NoCopy buffer creation, 64 KiB–256 MiB | 11–48 µs (independent of size) |
| Compute check plus write, 64 MiB, including commit and wait | 1.4 ms |
| Compute check plus write, 256 MiB | 3.0 ms |
| Incoherent cases, out of 15 | 0 |

### M1 bridge (28 Nov 2026; `tools/metal/bridge/run.sh`, 3 runs)
| Measurement | Result |
|---|---:|
| Queuing one dispatch on the PE side | 0.07–0.12 µs |
| 10,000 small dispatches from queued to complete | 19.6–20.4 ms (about 2 µs each, Mac side under Rosetta) |
| Submit round trip: 1 dispatch, commit, wait | 170–200 µs |
| Empty commit round trip | 21–105 µs (the Mac thread naps 50 µs after spinning) |
| NoCopy buffer made and freed, 1 MiB | 3.0–5.1 µs |
| 64 MiB check plus write, warm | 1.4–1.65 ms |

### The registry in the game (28 Nov 2026, `bench-revisions.sh`)
| Run | Frame | fps | GPU | Pacing p50/p95/p99 | Shaders translated live |
|---|---:|---:|---:|---|---:|
| N1, `VICTORY_METAL=1`: bridge plus canonical buffers over 710 MB, 185 MB and 6.09 GB | 183 ms | 5.46 | 36 ms | 178/238/251 | 3,265 |
| N0, same build, off | 193 ms | 5.19 | 49 ms | 189/202/207 | 22 |

No measurable cost. Unlike #653's D3DMetal heaps, the canonical buffers do not wire 7 GB.

### Descriptor census (N4, 28 Nov 2026)
| Kind of slot made | Slots | Share |
|---|---:|---:|
| Raw or structured buffer, resolved | 41,975,938 | 70.8 % |
| Buffer outside the registry | 2,031,567 | 3.4 % |
| Typed buffer | 3,636,148 | 6.1 % |
| Texture | 5,218,384 | 8.8 % |
| Other | 6,402,567 | 10.8 % |

Frame time 190 ms (5.27 fps), against 193 ms without the bridge: the census costs nothing measurable.

For comparison, today's D3DMetal path spends about 7 ms of CPU per submission (prison cell, about 21 per frame). These are not the same operation: the bridge does no copies, guards or heap sync.
