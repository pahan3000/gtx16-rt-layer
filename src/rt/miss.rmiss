#version 460
#extension GL_EXT_ray_tracing : require
struct Hit { vec4 hit; vec4 ids; vec4 more; vec4 place[6]; };
layout(location = 0) rayPayloadInEXT Hit payload;
void main() { payload.hit.w = 0.0; }
