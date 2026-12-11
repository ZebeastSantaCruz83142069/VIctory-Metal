// A typed view read as the replacement shaders read one (a replacement in shaders/replace,
// `list_load` and `list_store`): a handle typed RWBuffer<float4> whatever the view's format, a word taken as
// the bits of x. Bound as replace-test.hlsl is. Thread i takes element i of the typed view at table 0 +0x0,
// writes the bits of its x to dword i of table 0 +0x20's raw UAV, and stores the element with those bits
// plus one in x at element 64 + i, keeping its y, z and w.
cbuffer UserData : register(b0, space0) { uint4 ud[2]; };

ByteAddressBuffer table_lists : register(t252, space1);

uint table_entry(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }

[numthreads(64, 1, 1)]
void main(uint index : SV_GroupIndex)
{
    RWBuffer<float4> list = ResourceDescriptorHeap[table_entry(ud[1].x, 0u)];
    RWByteAddressBuffer outb = ResourceDescriptorHeap[table_entry(ud[1].x, 0x20u)];
    float4 e = list[index];
    uint word = asuint(e.x);
    outb.Store(index << 2u, word);
    e.x = asfloat(word + 1u);
    list[index + 64u] = e;
}
