// Probe 2: Buffer<float> (R32Float) through the directly indexed heap.
struct C { uint src; uint dst; uint n; uint pad; };
ConstantBuffer<C> c : register(b0);
[numthreads(64, 1, 1)] void main(uint i : SV_DispatchThreadID) {
    if (i >= c.n) return;
    Buffer<float> src = ResourceDescriptorHeap[c.src];
    RWByteAddressBuffer dst = ResourceDescriptorHeap[c.dst];
    dst.Store(i * 4, asuint(src[i]));
}
