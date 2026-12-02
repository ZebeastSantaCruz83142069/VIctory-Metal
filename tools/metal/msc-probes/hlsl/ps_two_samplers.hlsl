// Static sampler order: three static samplers declared s3, s5, s0 (space0),
// s5 unused. Red samples through s3, green through s0, at u = 0.375 of a
// texture whose red is 0 on the left and 1 on the right: 0.25 with linear
// filtering, 0 with point.
SamplerState a : register(s3);
SamplerState b : register(s0);
float4 main(float4 p : SV_Position, float4 col : TEXCOORD0) : SV_Target0 {
    Texture2D t = ResourceDescriptorHeap[0];
    return float4(t.Sample(a, col.xy).r, t.Sample(b, col.xy).r, 0, 1);
}
