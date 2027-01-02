#version 460
#extension GL_EXT_ray_tracing : require
//   glslangValidator --target-env vulkan1.2 --vn kBenchHit src/bench.rchit -o src/bench_rchit.h
layout(location = 0) rayPayloadInEXT float far;
void main() { far = gl_HitTEXT; }
