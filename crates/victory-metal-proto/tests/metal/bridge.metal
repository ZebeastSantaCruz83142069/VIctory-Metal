// Kernels for examples/bridge_smoke.rs. Built by tools/metal/bridge/run.sh.
#include <metal_stdlib>
using namespace metal;

// Checks the CPU's pattern ((i * 2654435761) ^ seed) and writes f(e) = e*3+1.
kernel void check(device uint *b [[buffer(0)]], device atomic_uint *bad [[buffer(1)]],
                  constant uint2 &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.y) return;
    uint e = (i * 2654435761u) ^ p.x;
    if (b[i] != e) atomic_fetch_add_explicit(bad, 1u, memory_order_relaxed);
    b[i] = e * 3u + 1u;
}

// b[i] += 1 for i < n.
kernel void add1(device uint *b [[buffer(0)]], constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) b[i] += 1u;
}

// The data is reached only through a GPU address stored in an argument buffer
// (as Metal Shader Converter's descriptor heap entries do): a[0] = address,
// a[1] = word count. Adds 5.
struct Indirect { device uint *data; uint n; };
kernel void indirect_add(constant Indirect &a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i < a.n) a.data[i] += 5u;
}
