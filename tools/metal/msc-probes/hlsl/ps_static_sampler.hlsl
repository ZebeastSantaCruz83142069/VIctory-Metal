// Probe 6: a static sampler (s0 space0) with a heap texture.
SamplerState s : register(s0);
float4 main(float4 p : SV_Position, float4 col : TEXCOORD0) : SV_Target0 {
    Texture2D t = ResourceDescriptorHeap[0];
    return t.Sample(s, col.xy);
}
