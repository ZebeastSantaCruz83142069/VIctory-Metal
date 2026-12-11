// A program that traces as one of the tracing replacements does (shaders/replace/README.md; src/shader_replace.rs;
// the roadmap's Stage 5): bound as replace-test.hlsl is, with a host top level at t248 space1 (structure view 0, its
// .views line "0 0 8 positions") and ray queries with the flags and the mask of IrradianceCache_ShadowTrace_WithFar's.
//
// User data, 8 dwords: dword 4 is table 0, dword 5 the first group (Other(260)), dword 6 the structure view's
// word (Other(261)), not read. Ray i of 256 goes straight down from z 10 at x -0.5 + (i % 16 + 0.5) * 3.5 / 16 and
// y -0.5 + (i / 16 + 0.5) * 2 / 16. Thread i writes twelve dwords at byte 64 i of table 0 +0x0's raw UAV (the last
// four: whether the hit's instance has a copy of its triangles' positions that holds the hit triangle, as the
// replacements' rt_triangle finds it through u248 and u254 space1, and from the copy the triangle's first vertex's x, its second's
// y and its third's x): whether a
// triangle was hit, the hit instance's ID, its contribution to the hit group index, bit 0: hit with front faces
// culled, bit 1: hit with back faces culled; then what the title's code indexes its own records by: the hit's
// geometry index, primitive index and instance index, and from a query that does not force opaque, the candidates
// it was handed (each committed) in bits 0 to 7 and whether it ended with a hit in bit 8.
#include "../../../../shaders/replace/view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);
RaytracingAccelerationStructure scene : register(t248, space1);
RWByteAddressBuffer rt_pool : register(u254, space1);
RWByteAddressBuffer rt_instances0 : register(u248, space1);
#define RT_NONE 4294967295u
// As in a tracing replacement.
uint rt_triangle(uint copy, uint geometry, uint primitive)
{
    if (copy == RT_NONE)
        return RT_NONE;
    uint geometries = rt_pool.Load(copy);
    if (geometry >= geometries)
        return RT_NONE;
    uint2 first = rt_pool.Load2(copy + 4u + 4u * geometry);
    if (primitive >= first.y - first.x)
        return RT_NONE;
    return copy + 4u * (geometries + 2u) + 36u * (first.x + primitive);
}

uint table_entry(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    uint g = group.x + ud[1].y;
    uint i = (g << 6u) + index;

    uint oe = table_entry(ud[1].x, 0u);
    uint oshift = view_shifts.Load(min(oe, 2097151u) << 2u);
    RWByteAddressBuffer outb = ResourceDescriptorHeap[min(oe, NULL_SLOT)];

    RayDesc ray;
    ray.Origin = float3(-0.5f + (float(i & 15u) + 0.5f) * 3.5f / 16.0f, -0.5f + (float(i >> 4u) + 0.5f) * 2.0f / 16.0f, 10.0f);
    ray.TMin = 0.0f;
    ray.Direction = float3(0.0f, 0.0f, -1.0f);
    ray.TMax = 100.0f;

    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(scene, 5u, 64u, ray);
    while (q.Proceed()) {}
    bool hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;

    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_FRONT_FACING_TRIANGLES> qf;
    qf.TraceRayInline(scene, 37u, 64u, ray);
    while (qf.Proceed()) {}
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> qb;
    qb.TraceRayInline(scene, 21u, 64u, ray);
    while (qb.Proceed()) {}

    RayQuery<RAY_FLAG_NONE> qc;
    qc.TraceRayInline(scene, 0u, 64u, ray);
    uint candidates = 0u;
    while (qc.Proceed())
    {
        if (qc.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            candidates++;
            qc.CommitNonOpaqueTriangleHit();
        }
    }
    uint4 w;
    w.x = hit ? q.CommittedGeometryIndex() : 0u;
    w.y = hit ? q.CommittedPrimitiveIndex() : 0u;
    w.z = hit ? q.CommittedInstanceIndex() : 0u;
    w.w = candidates | (qc.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 256u : 0u);
    outb.Store4(oshift + (i << 6u) + 16u, w);

    uint4 p = uint4(0u, 0u, 0u, 0u);
    if (hit)
    {
        uint tri = rt_triangle(rt_instances0.Load(4u * q.CommittedInstanceIndex()), q.CommittedGeometryIndex(), q.CommittedPrimitiveIndex());
        if (tri != RT_NONE)
            p = uint4(1u, rt_pool.Load(tri), rt_pool.Load(tri + 12u + 4u), rt_pool.Load(tri + 24u));
    }
    outb.Store4(oshift + (i << 6u) + 32u, p);

    uint4 v;
    v.x = hit ? 1u : 0u;
    v.y = hit ? q.CommittedInstanceID() : 0u;
    v.z = hit ? q.CommittedInstanceContributionToHitGroupIndex() : 0u;
    v.w = (qf.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 1u : 0u) | (qb.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 2u : 0u);
    outb.Store4(oshift + (i << 6u), v);
}
