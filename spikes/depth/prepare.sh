#!/usr/bin/env bash
# On the control machine (Mac/Linux with docker or podman): build the Edge
# TPU model for the depth spike. Downloads NXP's int8 MiDaS (pinned
# checksum), rewrites its resizes (patch_resize.py) and compiles it
# (compile.sh). Ansible copies the result to the Pi when it exists
# (picrawler_depth_edgetpu_src); the CPU models are downloaded on the Pi.
#
#   spikes/depth/prepare.sh                     # -> ~/.cache/picrawler/depth/
#   CONTAINER_CONNECTION=picrawler-build spikes/depth/prepare.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
out=${1:-${XDG_CACHE_HOME:-$HOME/.cache}/picrawler/depth}
url=https://huggingface.co/nxp/midas-v2-imx/resolve/main/assets/quantized_tflite_model/midas_v2_1_small_quant.tflite
sha=a8e71bf6201e5f4af9ef236282672dcb3fc3dd4e4c3d3c22f3786fb919f00a27
python=${PYTHON:-python3}

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1
  else openssl dgst -sha256 -r "$1" | cut -d' ' -f1; fi
}

mkdir -p "$out"
src=$out/midas_v2_1_small_quant.tflite
if [ ! -f "$src" ] || [ "$(sha256 "$src")" != "$sha" ]; then
  curl -fL -o "$src.tmp" "$url"
  [ "$(sha256 "$src.tmp")" = "$sha" ] || { echo "checksum mismatch: $url" >&2; rm -f "$src.tmp"; exit 1; }
  mv "$src.tmp" "$src"
fi
# needs ai-edge-litert (its flatbuffers schema) and flatbuffers in $PYTHON
(cd "$repo" && "$python" -m spikes.depth.patch_resize "$src" "$out/midas_v2_1_small_quant_hpc0.tflite")
"$here/compile.sh" "$out/midas_v2_1_small_quant_hpc0.tflite"
echo "ready: $out/midas_v2_1_small_quant_hpc0_edgetpu.tflite (the next ansible run copies it to the Pi)"
