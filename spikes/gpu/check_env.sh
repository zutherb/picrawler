#!/usr/bin/env bash
# Spike M-V1: facts about the Pi 5 GPU stack before benchmarking LiteRT on it.
set -u

section() { printf '\n== %s\n' "$1"; }
PY="${PYTHON:-python3}"

section "System"
echo "model:     $(tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo unknown)"
. /etc/os-release 2>/dev/null && echo "os:        ${PRETTY_NAME:-unknown}"
echo "kernel:    $(uname -r)"
echo "python:    $($PY --version 2>&1) ($PY)"
echo "throttled: $(vcgencmd get_throttled 2>/dev/null || echo 'vcgencmd n/a')   (0x0 = never throttled)"
echo "temp:      $(vcgencmd measure_temp 2>/dev/null || echo n/a)"
echo "v3d clock: $(vcgencmd measure_clock v3d 2>/dev/null || echo n/a)"

section "GPU device nodes (user needs group render)"
ls -l /dev/dri 2>/dev/null || echo "no /dev/dri"
id -nG | tr ' ' '\n' | grep -qx render && echo "$(id -un) is in group render" || echo "$(id -un) is NOT in group render"

section "Vulkan / Mesa packages"
dpkg -l libvulkan1 mesa-vulkan-drivers vulkan-tools 2>/dev/null | awk '/^ii/ {print $2, $3}'

section "Vulkan devices"
if command -v vulkaninfo >/dev/null; then
    vulkaninfo --summary 2>/dev/null | sed -n '/^Devices:/,$p' | grep -E 'deviceName|deviceType|apiVersion|driverName|driverInfo' || echo "no Vulkan device"
else
    echo "vulkaninfo missing (sudo apt install vulkan-tools)"
fi

section "LiteRT"
$PY - <<'PYEOF' 2>&1
import importlib.metadata, os
try:
    import ai_edge_litert
except ImportError as e:
    print("ai_edge_litert: missing (%s)" % e)
else:
    d = os.path.dirname(ai_edge_litert.__file__)
    print("ai-edge-litert", importlib.metadata.version("ai-edge-litert"))
    for lib in sorted(f for f in os.listdir(d) if f.startswith("libLiteRt")):
        print("  ", lib)
PYEOF

section "PMIC power reading (Pi 5)"
vcgencmd pmic_read_adc 2>/dev/null | grep -cE '_A |_V ' | sed 's/^/rails reported: /' || echo "n/a"
