# Turns the whole shaders of the driver ray tracing path into src/rt_spv.h.
# Only needed by developers: the result is kept in the project.
import os, subprocess, tempfile

root = os.path.join(os.path.dirname(__file__), "..")
out = "// Made by scripts/make_rt.py. Do not edit.\n#pragma once\n#include <cstdint>\n"
for name, source in (("kHitSpv", "hit.rchit"), ("kSeenSpv", "hit.rahit"), ("kMissSpv", "miss.rmiss"), ("kGroupsSpv", "groups.comp")):
    spv = os.path.join(tempfile.mkdtemp(), "t.spv")
    subprocess.run(["glslangValidator", "--target-env", "vulkan1.2", os.path.join(root, "src/rt", source),
                    "-o", spv], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.2", spv], check=True)
    words = memoryview(open(spv, "rb").read()).cast("I")
    out += "\nstatic const uint32_t %s[] = {\n" % name
    out += "".join("    %s,\n" % ", ".join("0x%x" % w for w in words[i:i + 8]) for i in range(0, len(words), 8))
    out += "};\n"
open(os.path.join(root, "src/rt_spv.h"), "w", newline="\n").write(out)
