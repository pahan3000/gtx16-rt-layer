import os
H = """#version 460
#extension GL_EXT_ray_query : require
"""
A = """layout(set=0,binding=0) uniform accelerationStructureEXT tlas;
layout(set=0,binding=1) buffer Out { vec4 v[]; };
layout(local_size_x=8) in;
"""
def init(q, a="tlas"):
    return f"rayQueryInitializeEXT({q}, {a}, gl_RayFlagsNoneEXT, 0xff, vec3(0), 0.01, vec3(0,0,1), 100.0);\n"
LOOP = "while (rayQueryProceedEXT(q)) rayQueryConfirmIntersectionEXT(q);\n"
T = "rayQueryGetIntersectionTEXT(q, true)"
def cs(body, top="", a=A):
    return H + a + top + "void main() {\n" + body + "}\n"
ONE = "rayQueryEXT q;\n" + init("q") + LOOP
getters = ONE
for i, g in enumerate(["T", "InstanceCustomIndex", "InstanceId", "InstanceShaderBindingTableRecordOffset",
        "GeometryIndex", "PrimitiveIndex", "Barycentrics", "FrontFace", "ObjectRayDirection",
        "ObjectRayOrigin", "ObjectToWorld", "WorldToObject", "Type"]):
    for c in ("true", "false"):
        e = f"rayQueryGetIntersection{g}EXT(q, {c})"
        if g == "Barycentrics": e = f"vec4({e},0,0)"
        elif g.startswith("ObjectRay"): e = f"vec4({e},0)"
        elif "ToWorld" in g or "WorldTo" in g: e = f"vec4({e}[3],0)"
        else: e = f"vec4(float({e}))"
        getters += f"v[{i*2}] += {e};\n"
getters += ("v[30] = vec4(rayQueryGetWorldRayOriginEXT(q), rayQueryGetRayTMinEXT(q));\n"
            "v[31] = vec4(rayQueryGetWorldRayDirectionEXT(q), float(rayQueryGetRayFlagsEXT(q)));\n"
            "v[32] = vec4(float(rayQueryGetIntersectionCandidateAABBOpaqueEXT(q)));\n"
            "rayQueryTerminateEXT(q);\n")
tests = {
 "basic": cs(ONE + f"v[0].x = {T};\n"),
 "getters": cs(getters),
 "global": cs(init("q") + LOOP + f"v[0].x = {T};\n", "rayQueryEXT q;\n"),
 "array": cs("rayQueryEXT q[3];\nfor (int i = 0; i < 3; i++) {\n" + init("q[i]") +
             "while (rayQueryProceedEXT(q[i])) {}\nv[i].x = rayQueryGetIntersectionTEXT(q[i], true);\n}\n"),
 "two": cs("rayQueryEXT q, r;\n" + init("q") + init("r") + LOOP + "while (rayQueryProceedEXT(r)) {}\n" +
           f"v[0].x = {T} + rayQueryGetIntersectionTEXT(r, true);\n"),
 "helper": cs("v[0].x = shadow();\n", "float shadow() {\n" + ONE + f"return {T};\n}}\n"),
 "branches": cs("rayQueryEXT q;\nif (v[1].x > 0) {\n" + init("q") + "} else {\n" + init("q") + "}\n" + LOOP +
                f"v[0].x = {T};\n"),
 "scene_array": cs(ONE.replace("tlas", "many[nonuniformEXT(gl_GlobalInvocationID.x)]") + f"v[0].x = {T};\n",
     a="#extension GL_EXT_nonuniform_qualifier : require\n" + A.replace("tlas;", "many[];")),
 "scene_param": cs("v[0].x = f(tlas);\n", "float f(accelerationStructureEXT s) {\nrayQueryEXT q;\n" +
                   init("q", "s") + LOOP + f"return {T};\n}}\n"),
 "scene_address": cs("rayQueryEXT q;\n" + init("q", "accelerationStructureEXT(address)") + LOOP + f"v[0].x = {T};\n",
                     "layout(push_constant) uniform P { uvec2 address; };\n"),
 "scene_address64": cs("rayQueryEXT q;\n" + init("q", "accelerationStructureEXT(address)") + LOOP + f"v[0].x = {T};\n",
                      "#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n"
                      "layout(push_constant) uniform P { uint64_t address; };\n"),
 "math": cs("v[2] = vec4(normalize(v[3].xyz), 1);\n" + ONE + f"v[0].x = sqrt({T});\n"),
 "buffer_ref": cs(ONE + f"p.v[0].x = {T};\n",
     "#extension GL_EXT_buffer_reference : require\nlayout(buffer_reference, std430) buffer R { vec4 v[]; };\n"
     "layout(push_constant) uniform P { R p; };\n"),
 "shared": cs(ONE + f"s[gl_LocalInvocationIndex] = {T};\nbarrier();\nv[0].x = s[0];\n", "shared float s[8];\n"),
}
FR = H + "layout(set=0,binding=0) uniform accelerationStructureEXT tlas;\nlayout(location=0) out vec4 o;\n"
tests["builtins"] = cs(ONE + "v[gl_LocalInvocationIndex].x = float(gl_WorkGroupID.x + gl_NumWorkGroups.y + "
    "gl_LocalInvocationID.x + gl_GlobalInvocationID.y + gl_WorkGroupSize.x);\n")
tests["fragment"] = FR + "void main() {\n" + ONE + f"o = vec4({T});\n}}\n"
tests["vertex"] = (H + "layout(set=0,binding=0) uniform accelerationStructureEXT tlas;\nvoid main() {\n" +
                   ONE + f"gl_Position = vec4({T});\n}}\n")

RT = H.replace("#version 460\n", "#version 460\n#extension GL_EXT_ray_tracing : require\n")
S = "layout(set=0,binding=0) uniform accelerationStructureEXT tlas;\n"
tests["raygen"] = (RT + S + "layout(location=0) rayPayloadEXT vec4 p;\nvoid main() {\n" + ONE +
    f"traceRayEXT(tlas, 0, 0xff, 0, 0, 0, vec3(0), 0.1, vec3(1), 10.0, 0);\np.x = {T};\n}}\n")
tests["closesthit"] = RT + S + "layout(location=0) rayPayloadInEXT vec4 p;\nvoid main() {\n" + ONE + f"p.x = {T};\n}}\n"
tests["query_param"] = cs("rayQueryEXT q;\n" + init("q") + "walk(q);\nv[0].x = " + T + ";\n",
    "rayQueryEXT dummy;\n").replace("void main()", "void walk(rayQueryEXT r);\nvoid main()") + "void walk(rayQueryEXT r) { while (rayQueryProceedEXT(r)) {} }\n"
tests["spec_const"] = cs("rayQueryEXT q[N];\n" + init("q[0]") + "while (rayQueryProceedEXT(q[0])) {}\nv[0].x = rayQueryGetIntersectionTEXT(q[0], true);\n",
    "layout(constant_id=0) const int N = 2;\n")
tests["small_types"] = cs(ONE + "int64_t big = int64_t(rayQueryGetIntersectionPrimitiveIndexEXT(q, true));\nsmall = float16_t(" + T + ");\nv[0] = vec4(float(big), float(small), 0, 0);\n",
    "#extension GL_EXT_shader_explicit_arithmetic_types : require\nfloat16_t small;\n")
tests["initialize_only"] = cs("rayQueryEXT q;\n" + init("q") + "v[0].x = 1;\n")
d = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(d, exist_ok=True)
for name, src in tests.items():
    ext = {"fragment": "frag", "vertex": "vert", "raygen": "rgen", "closesthit": "rchit"}.get(name, "comp")
    open(f"{d}/{name}.{ext}", "w").write(src)
