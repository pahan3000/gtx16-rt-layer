# Makes the test triangles (random). Writes src/scene.h for the test program.
import os, random, struct

COUNT = 200
random.seed(16)
f32 = lambda x: struct.unpack("f", struct.pack("f", x))[0]  # same numbers on CPU and GPU

tris = []
for _ in range(COUNT):
    c = (random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(0, 2))
    tris.append([[f32(c[k] + random.uniform(-s, s)) for k, s in enumerate((0.2, 0.2, 0.1))]
                 for _ in range(3)])

src = os.path.join(os.path.dirname(__file__), "..", "src")
num = lambda x: "%.9g" % x if any(c in "%.9g" % x for c in ".e") else "%.1f" % x

with open(os.path.join(src, "scene.h"), "w", newline="\n") as f:
    f.write("// Made by scripts/make_scene.py. Do not edit.\n#pragma once\n")
    f.write("static const float kScene[%d][9] = {\n" % COUNT)
    for t in tris:
        f.write("    {%s},\n" % ", ".join(num(x) + "f" for p in t for x in p))
    f.write("};\n")
