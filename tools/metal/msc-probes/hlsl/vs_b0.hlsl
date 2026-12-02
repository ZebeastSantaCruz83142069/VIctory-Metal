// Probe 6: vertex stage reading its own root constants at b0 space0.
struct C { float4 v; };
ConstantBuffer<C> c : register(b0);
struct O { float4 p : SV_Position; float4 col : TEXCOORD0; };
O main(uint id : SV_VertexID) {
    O o;
    float2 uv = float2((id << 1) & 2, id & 2);
    o.p = float4(uv * 2 - 1, 0, 1);
    o.col = c.v;
    return o;
}
