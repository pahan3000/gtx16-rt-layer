#!/bin/sh
# Rewrites many ray query shaders and checks them with spirv-val.
# Needs g++, python3, glslangValidator and spirv-val.
cd "$(dirname "$0")" || exit 1
rm -rf out && python3 gen.py || exit 1
g++ -std=c++17 -O1 -g rewrite.cpp ../src/rayquery.cpp -o out/rewrite || exit 1
fail=0; count=0
for src in out/*.comp out/*.frag out/*.vert out/*.rgen out/*.rchit; do
    # plain, with debug information, and optimised
    for kind in vulkan1.2 vulkan1.3 debug opt; do
        spv="$src.$kind.spv"; env=vulkan1.3; flags=""
        [ $kind = vulkan1.2 ] && env=vulkan1.2
        [ $kind = debug ] && flags=-gVS
        if ! log=$(glslangValidator --target-env $env $flags "$src" -o "$spv"); then
            echo "TEST BROKEN $src: $log"; fail=1; continue
        fi
        [ $kind = opt ] && spirv-opt -O "$spv" -o "$spv"
        if ! log=$(spirv-val --target-env $env "$spv" 2>&1); then
            echo "skipped, test shader itself not valid: $src $kind"; continue
        fi
        for mode in miss trace; do
            count=$((count + 1))
            out/rewrite "$spv" "$spv.$mode" $mode; r=$?
            if [ $r != 0 ]; then echo "FAIL $src $kind $mode: rewriter $r"; fail=1
            elif ! log=$(spirv-val --target-env $env "$spv.$mode" 2>&1); then
                echo "FAIL $src $kind $mode: $(echo "$log" | head -3)"; fail=1
            fi
        done
        # moved to the driver's ray tracing: only compute shaders, without shared memory
        case "$src" in
        *.comp)
            case "$src" in */shared.comp|*/spec_const.comp) continue;; esac
            count=$((count + 1))
            out/rewrite "$spv" "$spv.raygen" raygen; r=$?
            if [ $r != 0 ]; then echo "FAIL $src $kind raygen: rewriter $r"; fail=1
            elif ! log=$(spirv-val --target-env $env "$spv.raygen" 2>&1); then
                echo "FAIL $src $kind raygen: $(echo "$log" | head -3)"; fail=1
            fi;;
        esac
    done
done
g++ -std=c++17 -O1 scenes.cpp -o out/scenes && out/scenes || fail=1
echo "$count checks done"
exit $fail
