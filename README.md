# ApplePickerVI

ApplePickerVI runs the Xbox Series build of GTA VI as a Windows program on Apple Silicon Macs. The program runs under CrossOver Wine (x86-64 code through Rosetta 2). The GPU work goes either through Apple's D3DMetal (the default path) or through our own **native Metal backend** (`VICTORY_GPU=metal`), which talks to Metal directly.

**Source code only. Nothing from the game is in this repository.** You need your own copy of the game.

This repository is a public snapshot of the ApplePickerVI work (state of 2 December 2026, licence GPL-3.0). It exists so that others with the same hardware can reproduce the measured native Metal numbers: start with [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Status (1 December 2026)

Measured on a **MacBook Pro M5 Pro, 24 GB**, macOS 27.2, Series S profile, 1280x720, native Metal, with `VICTORY_METAL_TEX_MIP_DROP=2`:

| Place | Result |
|---|---|
| World after entering, warm shader cache | 26 to 29 fps (34 to 39 ms a frame, 30 ms GPU) |
| Boat / water scene | 21.8 fps median (45.9 ms; 10.9 fps and 91.6 ms before `VICTORY_VIEW_INLINE=all`, now the launcher's default) |
| GPU memory | 13.2 of 17.8 GiB working set |
| GPU errors / out-of-memory errors | 0 / 0 |

How the 24 GB result came about: the world's textures grew from 0.2 to 7.9 GB within seconds of entering it, which with the game's own memory (about 8 GB) filled the GPU working set. Command buffers then failed with `kIOGPUCommandBufferCallbackErrorOutOfMemory` and the game fell to 0.15 fps. Leaving out the 2 finest mip levels of large sampled textures, and making the texture heaps smaller (16 MiB) so they empty out, brought it to the figures above.

What is not yet known or not yet working:

- **Only one 24 GB run of about 8 minutes is measured.** Long sessions, the boat mission and free roam are untested.
- **Boat:** the boat floats on the water since the water's height textures are written back into the game's memory (`VICTORY_TEXTURE_BACK`, set by `play-main-mac.sh`). Other vehicles are untested. One 256x256 R32_FLOAT water texture is still refused (an XOR layout we cannot tile).
- **Texture sharpness:** with mip levels left out, textures are less sharp. `VICTORY_METAL_TEX_MIP_DROP=1` or `0` brings it back, at the cost of memory.
- **The first start after a build is slow** (about 1.7 fps) while every shader is translated again; the cache is warm after a few minutes.
- Three mesh pipelines are about 1 to 2 KB over Metal's 32 KiB mesh output limit; their draws may be dropped.
- Ray tracing is off by default.

**Reproduce the numbers:** [docs/REPRODUCE.md](docs/REPRODUCE.md) has the exact machine, the steps and what to expect (`tools/macos/repro-native.sh`, `tools/macos/bench-native.sh`).

Dated status history: [docs/STATUS-HISTORY.md](docs/STATUS-HISTORY.md). Latest changes: [WHATS-NEW.md](WHATS-NEW.md).

## Requirements

- Apple Silicon Mac (M1 or newer), macOS 15 or newer.
- Rosetta 2 (`softwareupdate --install-rosetta`), the Xcode command line tools and [Homebrew](https://brew.sh).
- About 15 GB of free disk space; the first `setup.sh` run takes about an hour.
- Apple's Game Porting Toolkit, version 4.0 beta 3 or newer (the `.dmg`, left unopened in `~/Downloads`).
- Your own copy of the game, in its original folder layout.
- For the native Metal backend: the Metal shader converter library from the Game Porting Toolkit (`libmetalirconverter.dylib`) and an `x86_64-w64-mingw32-clang` to build the Windows side of the bridge.

Memory:

- **16 GB:** `VICTORY_SET=16gb tools/macos/play-main-mac.sh "<executable>"`.
- **24 GB:** native Metal with `VICTORY_METAL_TEX_MIP_DROP=2` (set automatically by `play-main-mac.sh` when `VICTORY_GPU=metal`); or `tools/macos/play-24gb.sh <game folder>` on the default path.
- **48 GB and more:** no size-specific settings.

## Quick start

1. Get the code and put the Game Porting Toolkit `.dmg` into `~/Downloads`:
   ```bash
   git clone https://github.com/ottco-dev/VIctory-M5-Metal.git
   cd VIctory-M5-Metal
   ```
2. Build everything (finished steps are skipped when you run it again):
   ```bash
   ./setup.sh
   ```
3. Point `game_dir` in `victory.toml` at your game folder. `tools/macos/victory.sh config` shows what was read.
4. Start the game with the default path:
   ```bash
   tools/macos/play-main-mac.sh "Z:\Users\you\Games\gtavi\game_scarlett_master.exe"
   ```

### Native Metal backend

Build the bridge once, then start with `VICTORY_GPU=metal`:

```bash
sh tools/macos/metal-bridge.sh target/metal <path-to-x86_64-w64-mingw32-clang>

VICTORY_GPU=metal \
VICTORY_METAL_DLL="Z:$(pwd | tr '/' '\\')\\target\\metal\\x86_64-windows\\victory_metal.dll" \
WINEDLLPATH="$(pwd)/target/metal:${WINEDLLPATH:-}" \
VICTORY_MSC_LIB="$(pwd)/target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib" \
VICTORY_NATIVE_CLEAR_LOOPS=1 VICTORY_NATIVE_SSE4A=1 \
tools/macos/play-main-mac.sh "<executable>" --console series-s
```

`VICTORY_METAL_FPS_OVERLAY=0` hides the fps pill; `VICTORY_METAL_NO_CACHE=1` bypasses the shader cache on disk (`VICTORY_METAL_CACHE` moves it). The first start is slow while shaders are translated and cached.

`VICTORY_METAL_GPU_TIMES=1` takes GPU timestamps at the start and end of every compute and render encoder. Every 5 s it prints the GPU time per kind, with the encoder, dispatch and draw counts, and the five longest encoders (dispatches or draws, the first dispatch's groups and threads, a pass's size). It makes a counter sample buffer for every submission, so leave it off in measured runs. Each of the five lines names its first pipeline (`first pipeline 0x...`), and each compute pipeline made logs its handle with an FNV-1a hash of its DXIL (`compute pipeline 0x... dxil N bytes fnv ...`), so a slow encoder maps to a shader. Handles are reused after a release: take the latest creation line before the one you look up.

`VICTORY_METAL_CPU_TIMES=1` prints every 5 s the time every call into the bridge took on its calling thread (sums per entry, with call counts; threads overlap, so a sum can pass the wall time) and the GPU's busy time and idle gaps between one command buffer's end and the next one's start (gaps over 1 ms counted separately). It tells a GPU-bound frame (busy about 90 %) from one the CPU feeds too slowly. Off by default.

`VICTORY_METAL_TIMELINE=1` prints every 20 s the last 40 command buffers: when each was committed, when the GPU started and ended it, when its completed handler ran, how many compute encoders, dispatches, passes and draws it holds (the last four with `VICTORY_METAL_GPU_TIMES=1`), and the presents between them, in ms from the first commit. On a 24 GB M5 Pro it showed the game GPU-bound: the CPU commits 15 to 20 ms ahead and the GPU runs the buffers back to back. `VICTORY_METAL_SERIAL_NO_BARRIER=1` leaves the extra memory barrier out in serial compute encoders (the title asks for one after about half of its dispatches); it changed nothing useful (mean 22.9 against 24.5 fps), so it is a probe only.

`VICTORY_METAL_CONCURRENT_RUN=<n>`: a run of n or more dispatches (barriers between them are kept) that would start a compute encoder goes to a concurrent encoder; shorter runs stay serial. `play-main-mac.sh` sets 256 for the native Metal backend; `0` turns it off. Measured on a 24 GB M5 Pro, three interleaved pairs of 5-minute runs against the same build without it (156 five-second windows each): mean 23.7 -> 24.7 fps, median 23.8 -> 25.2, windows at or above 20 fps 83 -> 90 %, at or above 25 fps 43 -> 52 %, the lowest window of a run 9.8 / 10.3 / 11.2 -> 16.4 / 16.1 / 12.4, the 10th percentile 15.5 / 16.0 / 15.4 -> 22.2 / 22.0 / 19.1. The long runs are the ones behind the dips (up to 52 ms in one encoder); short ones stay serial because a fully concurrent compute queue (`VICTORY_METAL_SERIAL_COMPUTE=0`) made the game slower. No pixel comparison was made; frames from a run looked normal (faces, water, boat). Noise between identical runs is about 1.5 fps. `VICTORY_METAL_COMPLETION_EARLY=0` goes back to waiting for the completed handler instead of moving the completion word when the event is signalled (the default; it cut the GPU's idle time by a quarter and left the frame rate alone).

`VICTORY_METAL_TIMELINE=1` also dumps the last 40 command buffers when a frame is slow (a present more than 45 ms after the one before, at most once in 6 s), so a dip can be read buffer by buffer. `VICTORY_METAL_CPU_TIMES=1` also counts the encoders made (compute and blit), the blit-type commands behind them, and the render passes that follow one another with nothing between (`adjacent`), with the same targets (`same-targets`) and without a clear (`mergeable`). On a 24 GB M5 Pro the last two were 0 of 14,000 to 18,000 passes per 5 s: consecutive passes never share their targets, so merging passes is not possible.

`VICTORY_METAL_ASYNC_RESIDENCY=1` commits the residency set from a background thread (about 2 ms after the last added allocation) instead of in `submit`. A commit costs about 0.35 ms per added allocation and holds the residency lock; in the scene change of the boat run that was up to 915 ms in 5 s. Three interleaved pairs on a 24 GB M5 Pro gave +0.2 to +0.3 fps, inside the noise, so it is off by default. `VICTORY_METAL_CPU_TIMES=1` shows the `wrap split` and `residency` lines it is judged by.

`VICTORY_METAL_SERIAL_COMPUTE=0` lets all compute dispatches overlap (the default runs each encoder's dispatches one after another, which keeps back-to-back dispatches on the same buffer apart when the title gives no barrier). `VICTORY_METAL_CONCURRENT_PIPES=<hash,...>` does that for chosen shaders only (the FNV hashes above): their runs of dispatches go to a concurrent encoder, everything else stays serial, and the title's own barriers and the encoders' fences still apply. Use it for shaders whose dispatches write separate cells. Both are off by default. On a 24 GB M5 Pro the global switch took the GPU from 37.4 to 30.1 ms a frame (the hot passes cost 24 to 47 % of before), but the game did not get faster: over 5-minute runs the mean fell from 24.1 to 20.2 fps and the GPU sat idle 41 to 56 % of the time (10 to 14 % with serial dispatch). Leave both off; no picture check was made either.

`VICTORY_METAL_DISPLAY_SYNC=0` presents without waiting for the display's refresh (tearing is possible). Off by default, and leave it off: on a 24 GB M5 Pro with a 165 Hz display it made the run much slower (median 14.8 fps against 25.1 in one full 5-minute run; a first attempt crashed in the title, as runs without it sometimes do).

## Memory switches (native Metal)

| Switch | Effect |
|---|---|
| `VICTORY_METAL_TEX_MIP_DROP=<0-3>` | Leaves out the finest `n` mip levels of plain sampled 2D textures of 1024 texels or more. Each level saves 3/4 of that level's memory. Default 0; `play-main-mac.sh` sets 2 on Macs with 24 GB or less. |
| `VICTORY_METAL_TEX_HEAP_MB=<4-64>` | Size of texture heaps (default 16). Smaller heaps empty out more often. |
| `VICTORY_METAL_BUDGET_GB=<n>` | Above this device size, empty heaps are given back at once. `play-main-mac.sh` sets 45% of RAM on Macs with 32 GB or less. |
| `VICTORY_METAL_KEEP_HEAPS=<tex>,<rt>,<buf>` | Empty heaps kept per pool below the budget (default 2,1,2). |
| `VICTORY_METAL_MEMLOG=1` | Every 5 s: memory by kind (wrapped game memory, buffers, textures, heaps with used bytes); every 60 frames: the textures the game has live and unused. |

Switches for the default path and everything else: [docs/macos.md](docs/macos.md).

## Controls

Without a controller the keyboard drives a stand-in pad while the game window has focus:

| Key | Pad input |
|---|---|
| W / S, A / D | Left stick |
| I / K, J / L | Right stick (camera) |
| C | Right trigger (throttle) |
| Z | Left trigger (brake, reverse) |
| Enter / Backspace / X / Y | A / B / X / Y |
| Arrow keys | D-pad |
| Q / E | Left / right shoulder |
| F / H | Left / right stick click |
| Esc / Tab | Menu / View |

Game controllers: [docs/macos.md](docs/macos.md#controls).

## Repository layout

| Path | What it is |
|---|---|
| `crates/victory-loader` | Maps and patches the game image and starts it |
| `crates/victory-hle` | The console runtime: stand-ins for the console's system libraries, input, memory |
| `crates/victory-gpu` | D3D12.X to PC D3D12; native Metal backend in `src/metal/` (`mod.rs`, `memory.rs`, `texture.rs`, `queue.rs`, `pages.rs`) |
| `crates/victory-shader` | The shader recompiler (console GPU shaders to DXIL / Metal) |
| `crates/victory-formats` | Texture layouts and codecs |
| `tools/macos` | Wine build and patches, launchers, `metal-bridge.sh` (Metal side of the backend), test runner |

Documents: [docs/macos.md](docs/macos.md) (every Mac problem and fix), [docs/architecture.md](docs/architecture.md), [docs/asset-policy.md](docs/asset-policy.md), [DEVELOPING.md](DEVELOPING.md), [CONTRIBUTING.md](CONTRIBUTING.md).

## Development

```bash
cargo test --workspace
tools/macos/test-wine.sh --workspace   # GPU tests, under Wine
cargo xtask policy                     # must pass
```

One fix per commit; new behaviour behind a `VICTORY_*` switch, off until measured. Nothing from the game goes into git (executables, shaders, textures, keys, dumps, screenshots).

## Licence

GPL-3.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE) (code ported from [sahib453/WinMac](https://github.com/sahib453/WinMac), GPL-3.0-or-later). This is an unofficial project and has nothing to do with the game's publisher; it contains no game files.
