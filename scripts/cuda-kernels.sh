#!/bin/sh
# Compile the CUDA backend's kernels, src/inference/cuda/kernels.cu, to the PTX the build embeds,
# src/inference/cuda/kernels.ptx. Run it after editing kernels.cu: it needs the CUDA toolkit's nvcc
# and ptxas on PATH, which the build itself does not.
#
# The PTX targets sm_75 (the T4), the oldest GPU funes runs on, and the driver compiles it for the
# GPU it finds. nvcc labels PTX with its own ISA version, and a driver refuses a version newer than
# its CUDA, so the label is lowered to ISA 7.0 (CUDA 11.0): ptxas then checks that the kernels use
# nothing newer. The first line records which kernels.cu the PTX was compiled from, which a unit
# test compares.
set -eu

cd "$(dirname "$0")/.."
src=src/inference/cuda/kernels.cu
out=src/inference/cuda/kernels.ptx
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

nvcc -ptx -arch=compute_75 -O3 "$src" -o "$tmp/nvcc.ptx"
sed 's/^\.version .*/.version 7.0/' "$tmp/nvcc.ptx" >"$tmp/kernels.ptx"
ptxas -arch=sm_75 "$tmp/kernels.ptx" -o /dev/null
{
    echo "// sha256 of kernels.cu: $(sha256sum "$src" | cut -d' ' -f1)"
    cat "$tmp/kernels.ptx"
} >"$out"
echo "wrote $out"
