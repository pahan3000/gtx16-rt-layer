#version 460
#extension GL_EXT_ray_tracing : require
struct Hit { vec4 hit; vec4 ids; vec4 more; vec4 place[6]; };
// seen: the nearest see-through triangle at "from" or farther (hit.w 1: there is one).
struct Payload { Hit hit; Hit seen; float from; };
layout(location = 0) rayPayloadInEXT Payload payload;
void main() { payload.hit.hit.w = 0.0; }
