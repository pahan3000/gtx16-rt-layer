# Turns src/trace.comp into src/trace_lib.h. Needs glslangValidator and spirv-dis.
# Only needed by developers: the result is kept in the project.
import re, subprocess, tempfile, os

root = os.path.join(os.path.dirname(__file__), "..")
def make(source, stage, header, prefix):
    spv = os.path.join(tempfile.mkdtemp(), "t.spv")
    subprocess.run(["glslangValidator", "--target-env", "vulkan1.2", "-S", stage, os.path.join(root, source),
                    "-o", spv], check=True, stdout=subprocess.DEVNULL)
    text = subprocess.run(["spirv-dis", "--raw-id", "--no-header", "--no-indent", spv],
                          check=True, capture_output=True, text=True).stdout
    words = list(memoryview(open(spv, "rb").read()).cast("I"))

    ins, i = [], 5
    for line in text.splitlines():
        n = words[i] >> 16
        tokens = line.split()
        result = None
        if len(tokens) > 1 and tokens[1] == "=":
            result, tokens = tokens[0], tokens[2:]
        name, args = tokens[0], tokens[1:]
        # Which words of this instruction are ids?
        order = list(args)
        if result:
            typed = not name.startswith(("OpType", "OpLabel", "OpExtInstImport", "OpString"))
            order.insert(1 if typed else 0, result)
        mask = sum(1 << (k + 1) for k, a in enumerate(order) if a.startswith("%"))
        # The mask has 32 bits. Only long constant lists may be longer: all their words are ids.
        assert n <= 32 or name in ("OpConstantComposite", "OpName"), name  # names are not copied
        mask &= 0xffffffff
        ins.append((name, words[i:i + n], mask, result))
        i += n

    entry = next(w[2] for name, w, _, _ in ins if name == "OpEntryPoint")
    ext = next(w[1] for name, w, _, _ in ins if name == "OpExtInstImport")
    # The functions of the shader by name ("OpName %4 \"gtx16_end(...\"").
    named = {int(i): n for i, n in re.findall(r'OpName %(\d+) "(gtx16_\w+)\(', text)}
    globals_, body, notes, state, functions = [], [], [], None, {}
    for name, w, mask, _ in ins:
        if name == "OpFunction":
            state = "main" if w[2] == entry else "lib"
            if state == "lib":
                functions[named[w[2]]] = (w[2], w[4])
        if name in ("OpDecorate", "OpMemberDecorate"):
            notes.append((w, mask))
        # 5338: the ray payload, the only global variable that is copied
        if state is None and (name.startswith(("OpType", "OpConstant")) or (name == "OpVariable" and w[3] == 5338)):
            globals_.append((w, mask))
        if state == "lib":
            body.append((w, mask))
        if name == "OpFunctionEnd":
            state = "done"

    # Parameter types of the start function, so the caller can make matching variables. The first
    # points to the query.
    start_type = functions["gtx16_start"][1]
    params = next(w[3:] for w, _ in globals_ if w[0] & 0xffff == 33 and w[1] == start_type)
    query = next(w[3] for w, _ in globals_ if w[0] & 0xffff == 32 and w[1] == params[0])

    # Only the notes about our types are needed.
    type_ids = {w[1] for w, _ in globals_ if w[0] & 0xffff in (29, 30, 32)}
    notes = [(w, mask) for w, mask in notes if w[1] in type_ids]

    def table(label, rows):
        out = "static const uint32_t %s[] = {\n" % label
        for w, mask in rows:
            out += "    0x%x, %s,\n" % (mask, ", ".join("0x%x" % x for x in w))
        return out + ("" if rows else "    0,  // empty: Windows does not allow an array of size 0\n") + "};\n"

    with open(os.path.join(root, header), "w", newline="\n") as f:
        f.write("// Made from " + source + " by scripts/make_trace.py. Do not edit.\n"
                "// Each instruction: a mask of the words that are ids, then its words.\n"
                "#pragma once\n#include <cstdint>\n\n")
        f.write("static const uint32_t " + prefix + "Bound = %d;\n" % words[3])
        f.write("static const uint32_t " + prefix + "Ext = %d;\n" % ext)
        for key in ("start", "proceed", "confirm", "end"):
            f.write("static const uint32_t %s%s = %d;\n" % (prefix, key.title(), functions["gtx16_" + key][0]))
        f.write("static const uint32_t " + prefix + "QueryType = %d;\n" % query)
        f.write("static const uint32_t " + prefix + "Params[%d] = {%s};\n\n" % (len(params), ", ".join(map(str, params))))
        f.write(table(prefix + "Notes", notes) + "\n" + table(prefix + "Globals", globals_) + "\n" + table(prefix + "Body", body))


make("src/trace.comp", "comp", "src/trace_lib.h", "kLib")
make("src/rt/query.comp", "rgen", "src/rt_lib.h", "kRt")
