RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> results : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    RayDesc ray;
    ray.Origin = float3((i % 16 + 0.37f) / 8.0f - 1.0f, (i / 16 + 0.53f) / 8.0f - 1.0f, -1.0f);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0.001f;
    ray.TMax = 100.0f;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    query.Proceed();
    float4 answer = 0;
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        answer = float4(query.CommittedRayT(), query.CommittedTriangleBarycentrics(), 1);
    results[i] = answer;
}
