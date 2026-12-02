# NoCopy probes

Answers BINDING_SYNC.md §4 probes 1 (alignment half), 3 and 4. Results and what they mean are in BINDING_SYNC.md §6.

```bash
tools/metal/nocopy-probe/run.sh                 # all three, x86_64 (Rosetta, as the bridge dylib)
tools/metal/nocopy-probe/run.sh remap poll      # some of them
NOCOPY_ARCH=arm64 tools/metal/nocopy-probe/run.sh
```

- `align`: NoCopy buffers at 4 KiB steps of pointer and length, anonymous memory and a MAP_SHARED file. GPU reads and writes are checked.
- `remap`: replaces the pages under a live buffer (MAP_FIXED another section, munmap + mmap, Wine-style decommit + recommit, madvise). Shows what the CPU and the GPU see, and where GPU writes land.
- `poll`: a GPU store followed by ~40 ms of GPU work; a CPU polls the word and timestamps it against GPU start and completion.

Needs only clang and the Metal framework (no Xcode, no Wine). It refuses to run while the game runs.
