// Probe 2: RWBuffer<uint> (R32Uint) writes through the directly indexed heap.
struct C { uint src; uint dst; uint n; uint pad; };
ConstantBuffer<C> c : register(b0);
[numthreads(64, 1, 1)] void main(uint i : SV_DispatchThreadID) {
    if (i >= c.n) return;
    RWBuffer<uint> dst = ResourceDescriptorHeap[c.dst];
    dst[i] = i * 7 + 1;
}
