// Probe 7: a pixel stage with no inputs but the position, for a mesh stage that exports only
// SV_Position (victory-shader's one-triangle mesh program, `emitted_ms.dxil`).
float4 main(float4 pos : SV_Position) : SV_Target0 { return float4(0, 1, 1, 1); }
