// Probe 6: pixel stage reading its own root constants, also at b0 space0.
struct C { float4 v; };
ConstantBuffer<C> c : register(b0);
float4 main(float4 p : SV_Position, float4 col : TEXCOORD0) : SV_Target0 { return col + c.v; }
