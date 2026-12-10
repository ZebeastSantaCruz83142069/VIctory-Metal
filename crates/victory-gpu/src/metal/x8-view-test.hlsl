// Read only through an actual SRV; a blit would return storage bytes.
cbuffer U : register(b0) { uint4 ud; };
[numthreads(2, 1, 1)]
void main(uint i : SV_DispatchThreadID)
{
    Texture2D<float4> image = ResourceDescriptorHeap[ud.x];
    RWByteAddressBuffer result = ResourceDescriptorHeap[ud.y];
    float4 texel = image.Load(int3(i, 0, 0));
    result.Store4(16 * i, (uint4)round(saturate(texel) * 255.0f));
}
