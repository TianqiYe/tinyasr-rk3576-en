#!/usr/bin/env bash
# Smoke test and on-device benchmark. Refuse to report a CPU fallback as NPU work.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -f assets/jfk.wav ]] || { echo 'Run ./scripts/fetch.sh sample first.' >&2; exit 1; }
dir=$(mktemp -d)
trap 'rm -rf -- "$dir"' EXIT
expected='And so my fellow Americans. Ask not what your country can do for you. Ask what you can do for your country.'
for mode in hybrid cpu; do
    echo "=== $mode"
    if ! PASSES=4 ./transcribe "--$mode" assets/jfk.wav >"$dir/$mode.txt" 2>"$dir/$mode.log"; then
        tail -n 15 "$dir/$mode.log" >&2
        exit 1
    fi
    awk -v mode="$mode" '
        /^lang=/ {print}
        /^file=/ {
            print
            delete values
            for (i=1; i<=NF; ++i) {split($i, field, "="); values[field[1]]=field[2]}
            if (!("errors" in values) || values["errors"] != 0 || !("npu_calls" in values) ||
                (mode == "hybrid" ? values["npu_calls"] <= 0 : values["npu_calls"] != 0)) bad=1
            if (values["sec"]+0 <= 0 || values["pass"] != ++passes) bad=1
            if (passes > 1) warm[passes-1] = values["sec"]+0
        }
        END {
            if (bad || passes != 4) { print "Backend or timing check failed" > "/dev/stderr"; exit 1 }
            for (i=1; i<=3; ++i) for (j=i+1; j<=3; ++j)
                if (warm[i]>warm[j]) {temp=warm[i]; warm[i]=warm[j]; warm[j]=temp}
            printf "Warm median: %.4f s\n", warm[2]
        }' "$dir/$mode.log"
    if [[ $(grep -Fxc "$expected" "$dir/$mode.txt" || true) != 4 ]]; then
        echo "Unexpected $mode transcript:" >&2
        tail -n 8 "$dir/$mode.txt" >&2
        exit 1
    fi
done
printf 'PASS: all eight transcripts matched.\n%s\n' "$expected"
