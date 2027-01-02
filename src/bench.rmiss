#version 460
#extension GL_EXT_ray_tracing : require
//   glslangValidator --target-env vulkan1.2 --vn kBenchMiss src/bench.rmiss -o src/bench_rmiss.h
layout(location = 0) rayPayloadInEXT float far;
void main() { far = -1.0; }
