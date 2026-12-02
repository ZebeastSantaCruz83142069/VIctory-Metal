// Probe 7: the pixel stage of a mesh pipeline, returning the interpolated vertex color.
float4 main(float4 pos : SV_Position, float4 color : COLOR0) : SV_Target0 { return color; }
