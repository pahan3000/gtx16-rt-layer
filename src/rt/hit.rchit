#version 460
#extension GL_EXT_ray_tracing : require
// Reports the triangle that the driver found, as trace.comp would.
struct Hit { vec4 hit; vec4 ids; vec4 more; vec4 place[6]; };
// seen: the nearest see-through triangle at "from" or farther (hit.w 1: there is one).
struct Payload { Hit hit; Hit seen; float from; };
layout(location = 0) rayPayloadInEXT Payload payload;
// The layer gives each hit record its own number: the object's shader table offset.
layout(shaderRecordEXT) buffer Record { uint offset; };
hitAttributeEXT vec2 bary;
void main() {
    payload.hit.hit = vec4(gl_HitTEXT, bary, 1.0);
    payload.hit.ids = vec4(gl_PrimitiveID, gl_InstanceID, gl_InstanceCustomIndexEXT, offset);
    payload.hit.more = vec4(gl_GeometryIndexEXT, gl_HitKindEXT == gl_HitKindFrontFacingTriangleEXT ? 1.0 : 0.0, 0.0, 0.0);
    for (int r = 0; r < 3; r++) {
        payload.hit.place[r] = vec4(gl_ObjectToWorldEXT[0][r], gl_ObjectToWorldEXT[1][r], gl_ObjectToWorldEXT[2][r], gl_ObjectToWorldEXT[3][r]);
        payload.hit.place[r + 3] = vec4(gl_WorldToObjectEXT[0][r], gl_WorldToObjectEXT[1][r], gl_WorldToObjectEXT[2][r], gl_WorldToObjectEXT[3][r]);
    }
}
