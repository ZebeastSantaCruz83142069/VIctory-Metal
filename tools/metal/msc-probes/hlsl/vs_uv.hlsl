// Probe 6: full-screen triangle with uv in TEXCOORD0, no root parameters.
struct O { float4 p : SV_Position; float4 col : TEXCOORD0; };
O main(uint id : SV_VertexID) {
    O o;
    float2 uv = float2((id << 1) & 2, id & 2);
    o.p = float4(uv * 2 - 1, 0, 1);
    o.col = float4(uv, 0, 0);
    return o;
}
