// A program that binds exactly as one of the replacement shaders does (shaders/replace/README.md,
// "Bindings"; src/shader_replace.rs): user data as root constants at b0 space0, the table lists at
// t252 space1 and the shifts at t253 space1, views from the heap at the slots the lists give, and
// the null slot of view_heap_layout.hlsli, which the build defines for the 2,097,152-slot heap.
// Built with no root signature: the test gives it the one the loader's interface makes.
//
// User data, 8 dwords: dword 4 is table 0 and dword 5 table 1 (each a table's dword as this port
// fills it), dword 6 the first group (Other(260)). Thread i of group g writes four dwords at
// byte 16 i of table 1 +0x0's raw UAV: texel (i % 4, i / 4 % 4) of table 0 +0x20's texture, dword i
// of table 0 +0x40's raw SRV, the first dword of the null slot's view, and g.
#include "../../../../shaders/replace/view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

uint table_entry(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    uint g = group.x + ud[1].z;
    uint i = (g << 6u) + index;

    uint oe = table_entry(ud[1].y, 0u);
    uint oshift = view_shifts.Load(min(oe, 2097151u) << 2u);
    RWByteAddressBuffer outb = ResourceDescriptorHeap[min(oe, NULL_SLOT)];

    Texture2D<float4> tex = ResourceDescriptorHeap[min(table_entry(ud[1].x, 0x20u), NULL_SLOT)];

    uint be = table_entry(ud[1].x, 0x40u);
    uint bshift = view_shifts.Load(min(be, 2097151u) << 2u);
    ByteAddressBuffer inb = ResourceDescriptorHeap[min(be, NULL_SLOT)];

    ByteAddressBuffer none = ResourceDescriptorHeap[NULL_SLOT];

    uint4 v;
    v.x = asuint(tex.Load(int3(i & 3u, (i >> 2u) & 3u, 0)).x);
    v.y = inb.Load(bshift + (i << 2u));
    v.z = none.Load(0u);
    v.w = g;
    outb.Store4(oshift + (i << 4u), v);
}
