// Probe 7: a mesh shader of 64 threads. Group 0 draws the lower left half of the target, group 1
// the upper right one. Corner 2 is written by thread 63 only: a group of fewer than 64 threads
// leaves it undefined, so the half does not draw. The converter's reflection has to say 64.
struct V { float4 pos : SV_Position; float4 color : COLOR0; };
[numthreads(64, 1, 1)] [outputtopology("triangle")]
void main(uint t : SV_GroupIndex, uint3 g : SV_GroupID, out vertices V v[3], out indices uint3 i[1]) {
    SetMeshOutputCounts(3, 1);
    float s = g.x == 0 ? 1.0 : -1.0;
    if (t == 0) { v[0].pos = float4(-s, -s, 0.5, 1); v[0].color = float4(0, 1, 1, 1); }
    if (t == 1) { v[1].pos = float4(s, -s, 0.5, 1); v[1].color = float4(0, 1, 1, 1); }
    if (t == 63) { v[2].pos = float4(-s, s, 0.5, 1); v[2].color = float4(0, 1, 1, 1); }
    if (t == 5) i[0] = uint3(0, 1, 2);
}
