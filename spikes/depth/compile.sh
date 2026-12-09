#!/usr/bin/env bash
# Compile a full-integer TFLite model for the Edge TPU.
#
# Google's apt repository for Coral (coral-edgetpu-stable) is gone (404 in
# Dec 2026), so the compiler comes from the google-coral/edgetpu GitHub
# repository: a self-contained x86-64 Linux bundle (release "eel2", July
# 2020, the last one there), pinned to its commit and checked by sha256.
# It runs in a Debian container with docker or podman; on Apple Silicon
# through amd64 emulation (podman: CONTAINER_CONNECTION=<machine> if the
# default machine is not the one to use).
#
# Writes <model>_edgetpu.tflite and <model>_edgetpu.log next to the input;
# the log lists which operations run on the TPU.
#
#   spikes/depth/compile.sh path/to/midas_v2_1_small_quant.tflite
set -euo pipefail

COMMIT=3b625cddfe8886f15978221a02cda2e52044b24c
SHA256=5482d4627920e7b0c0c9fb4b1dcaa941bbdb47430fd5a28fbbd13b3bf8415679
FILES="LICENSES NOTICE edgetpu_compiler ld-linux-x86-64.so.2 libc++.so.1 libc++abi.so.1 libc.so.6 libdl.so.2
       libm.so.6 libpthread.so.0 libresolv.so.2 librt.so.1"
cache=${XDG_CACHE_HOME:-$HOME/.cache}/picrawler/edgetpu-compiler-$COMMIT

sha256() {  # sha256sum (Linux, coreutils), else openssl: a stray shasum can be a broken perl script
  if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1
  else openssl dgst -sha256 -r "$1" | cut -d' ' -f1; fi
}

model=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
dir=$(dirname "$model")
engine=$(command -v docker || command -v podman || { echo "needs docker or podman" >&2; exit 1; })

if [ ! -x "$cache/edgetpu_compiler" ]; then
  mkdir -p "$cache.tmp"
  for f in $FILES; do
    curl -fsSL -o "$cache.tmp/$f" \
      "https://raw.githubusercontent.com/google-coral/edgetpu/$COMMIT/compiler/x86_64/edgetpu_compiler_bin/$f"
  done
  got=$(sha256 "$cache.tmp/edgetpu_compiler")
  [ "$got" = "$SHA256" ] \
    || { echo "edgetpu_compiler checksum mismatch: $got" >&2; rm -rf "$cache.tmp"; exit 1; }
  chmod +x "$cache.tmp"/*
  mv "$cache.tmp" "$cache"
fi

"$engine" run --rm --platform linux/amd64 -v "$cache":/compiler:ro -v "$dir":/work -w /work \
  debian:bookworm-slim \
  /compiler/ld-linux-x86-64.so.2 --library-path /compiler /compiler/edgetpu_compiler \
  --show_operations --out_dir /work "/work/$(basename "$model")"
echo "log: ${model%.tflite}_edgetpu.log"
