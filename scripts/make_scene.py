# Makes the test scene (random triangles) and its BVH.
# Writes src/scene.h (for the test program) and src/scene.glsl (for trace.comp).
import os, random, struct

COUNT, LEAF = 200, 4
random.seed(16)
f32 = lambda x: struct.unpack("f", struct.pack("f", x))[0]  # same numbers on CPU and GPU

tris = []
for _ in range(COUNT):
    c = (random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(0, 2))
    tris.append([[f32(c[k] + random.uniform(-s, s)) for k, s in enumerate((0.2, 0.2, 0.1))]
                 for _ in range(3)])

nodes, order = [], []

def build(items):
    me = len(nodes)
    nodes.append(None)
    pts = [p for t in items for p in t]
    lo = [f32(min(p[k] for p in pts) - 1e-4) for k in range(3)]
    hi = [f32(max(p[k] for p in pts) + 1e-4) for k in range(3)]
    if len(items) <= LEAF:
        nodes[me] = (lo, hi, len(order), len(items))  # leaf: first triangle, how many
        order.extend(items)
    else:
        axis = max(range(3), key=lambda k: hi[k] - lo[k])
        items = sorted(items, key=lambda t: sum(p[axis] for p in t))
        half = len(items) // 2
        build(items[:half])                           # left child is always me + 1
        right = build(items[half:])
        nodes[me] = (lo, hi, right, 0)
    return me

build(tris)
src = os.path.join(os.path.dirname(__file__), "..", "src")
num = lambda x: "%.9g" % x if any(c in "%.9g" % x for c in ".e") else "%.1f" % x
vec = lambda v, w: "vec4(%s, %s)" % (", ".join(map(num, v)), num(w))

def array(name, rows):
    return "vec4 %s[%d] = vec4[](\n    %s);\n" % (name, len(rows), ",\n    ".join(rows))

with open(os.path.join(src, "scene.glsl"), "w", newline="\n") as f:
    f.write("// Made by scripts/make_scene.py. Do not edit.\n")
    f.write(array("node_lo", [vec(n[0], n[2]) for n in nodes]))
    f.write(array("node_hi", [vec(n[1], n[3]) for n in nodes]))
    for k in range(3):
        f.write(array("corner%d" % k, [vec(t[k], 0) for t in order]))

with open(os.path.join(src, "scene.h"), "w", newline="\n") as f:
    f.write("// Made by scripts/make_scene.py. Do not edit.\n#pragma once\n")
    f.write("static const float kScene[%d][9] = {\n" % COUNT)
    for t in order:
        f.write("    {%s},\n" % ", ".join(num(x) + "f" for p in t for x in p))
    f.write("};\n")
