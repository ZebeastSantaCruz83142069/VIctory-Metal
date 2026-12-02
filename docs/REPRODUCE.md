# Reproduce the native Metal numbers

This is the exact setup behind the fps numbers in [WHATS-NEW.md](../WHATS-NEW.md) and the Discord posts, so that someone
with the same Mac gets the same result. Nothing from the game is in this repository; you need your own copy.

## The machine the numbers come from

| | |
|---|---|
| Mac | MacBook Pro, Apple M5 Pro (Mac17,16), 15 CPU threads, 16 GPU cores, **24 GB** |
| macOS | 27.2.1 (26B131) |
| Wine | CrossOver Wine built by `tools/macos/build-crossover-wine.sh` (x86-64 through Rosetta 2), with Apple's D3DMetal from the Game Porting Toolkit |
| Rust | 1.98.1 (`rust-toolchain.toml`) |
| Windows side of the bridge | llvm-mingw 20261117 (`x86_64-w64-mingw32-clang`) |
| Profile | Series S (`--console series-s`), 1280x720, native Metal (`VICTORY_GPU=metal`) |

Other memory sizes work but were not measured: results will differ. 16 GB Macs need `VICTORY_SET=16gb`.

## Steps

1. Install the requirements in the [README](../README.md#requirements) (Rosetta 2, Xcode command line tools, Homebrew, the Game
   Porting Toolkit `.dmg` left unopened in `~/Downloads`, llvm-mingw) and run `./setup.sh` (about an hour the first time).
2. Build the native Metal bridge once into `target/metal`:
   ```bash
   sh tools/macos/metal-bridge.sh target/metal /path/to/llvm-mingw/bin/x86_64-w64-mingw32-clang
   ```
3. Build the executable once, so a run does not spend its time compiling:
   ```bash
   export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
   cargo build --release -p victory --target x86_64-pc-windows-gnullvm
   ```
4. **Throw-away warm-up run.** The first start after a build compiles every shader; it runs at 2 to 5 fps for minutes and its
   numbers mean nothing. Start it once, wait until the world is up, close it.
5. Play, with exactly the measured settings:
   ```bash
   tools/macos/repro-native.sh "/path/to/game_scarlett_master.exe"
   ```
   `repro-native.sh` sets the launcher's switches; `tools/macos/play-main-mac.sh` (which it calls) sets the rest. Read both
   before comparing: every number in this repository is for those defaults unless it names a switch.
6. Measure a timed run (5 minutes, passes the first screens by key press, stops only its own processes):
   ```bash
   tools/macos/bench-native.sh "/path/to/game_scarlett_master.exe" mytag 300
   ```
   It prints one line, for example `min=14.6 p5=16.6 p10=22.9 med=27.1 mean=26.3 >=20:95% >=25:78% >=30:9%` (5 s windows). The log
   is `bench-logs/mytag.log`. `DETAIL=1 tools/macos/score-bench.sh bench-logs/mytag.log` shows every window.

## What you should see on the same Mac

Eleven default runs on 2 December 2026 (300 s each, warm shader cache):

| | range |
|---|---|
| median of the 5 s windows | 24.8 to 27.1 fps |
| mean | 24.6 to 26.6 fps |
| windows at 20 fps or more | 88 to 95 % |
| windows at 25 fps or more | 50 to 81 % |
| lowest window | 10 to 16 fps |

- The frame is GPU-bound at about 37 ms in the boat scene; the first 40 s sit at the game's 30 fps cap.
- **A dip to 6 to 20 fps around 150 to 190 s** appears in most runs (a scene change; the cause is not found, see WHATS-NEW.md).
- The title crashes sporadically at load (a page fault), also with every switch off. Start again.
- Two identical runs differ by about 1.5 fps. Compare variants only in **interleaved pairs** (A, B, A, B), 25 s apart, and
  trust a gain only when every pair leans the same way and it is larger than the noise.
- `bench-native.sh` refuses to start while the GPU still holds more than 3 GB from an earlier run (a crashed Wine process can
  keep 14 GB until the Mac restarts).

## Reporting a result

Post the one-line score, `sysctl -n machdep.cpu.brand_string hw.memsize`, `sw_vers -productVersion`, the commit
(`git rev-parse --short HEAD`) and every switch you set. Without these a number cannot be compared.
