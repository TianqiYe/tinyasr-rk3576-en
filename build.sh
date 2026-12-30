#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(uname -sm) == 'Linux aarch64' ]] || { echo 'Build on the ARM64 Linux target.' >&2; exit 1; }
include=${RKNN_INCLUDE:-build/include}
runtime=${RKNN_RUNTIME:-/usr/lib/aarch64-linux-gnu/librknnrt.so}
for h in rknn_api.h rknn_matmul_api.h; do
    [[ -r "$include/$h" ]] || { echo "Missing $include/$h. See README for SDK setup." >&2; exit 1; }
done
[[ -r $runtime ]] || { echo "Missing Rockchip runtime: $runtime" >&2; exit 1; }
mkdir -p build
ln -sfn "$(realpath "$runtime")" build/librknnrt.so
gcc -std=gnu17 -O3 -mcpu=cortex-a72 -I"$include" -Wall -Wextra -c src/rk.c -o build/rk.o
flags=(--edition 2024 -C opt-level=3 -C panic=abort -C target-cpu=cortex-a72)
rustc "${flags[@]}" --crate-name tinyasr --crate-type rlib --cfg 'feature="std"' \
    vendor/tinyasr/src/lib.rs -o build/libtinyasr.rlib
# Keep the runtime next to the executable without putting all system libraries
# on the search path. This matters when using a Nix toolchain on Debian.
rustc "${flags[@]}" src/main.rs --extern tinyasr=build/libtinyasr.rlib \
    -C link-arg=build/rk.o -C link-arg="$PWD/build/librknnrt.so" \
    -C link-arg=-Wl,--no-as-needed -C link-arg=-lstdc++ -C link-arg=-Wl,--as-needed \
    -C link-arg=-Wl,-rpath,"$(dirname "$(gcc -print-file-name=libstdc++.so.6)")" \
    -C link-arg=-Wl,-rpath,'$ORIGIN' -o build/tinyasr-en
