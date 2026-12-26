#!/bin/bash
# Builds slowcpu.ko for the duck's own kernel, in a Debian container (vm.sh setup).
# /w: this folder and the kernel's config; /k: the kernel source, kept between builds.
# The source is what Pollen's OS builds from; its symbol checksums are not
# published, hence the "no symbol version" warning when the module is loaded.
set -euo pipefail
COMMIT=$1
apt-get update -qq
apt-get install -y -qq --no-install-recommends gcc make bc bison flex libssl-dev libelf-dev curl ca-certificates \
    cpio kmod python3 libc6-dev > /dev/null 2>&1
if [ ! -f /k/.complete ]; then
    curl -fsSL "https://codeload.github.com/armbian/linux-rockchip/tar.gz/$COMMIT" | tar xz -C /k --strip-components=1
    touch /k/.complete
fi
cd /k
cp /w/config .config
: > .scmversion
make -s olddefconfig
make -s -j4 modules_prepare
make -s M=/w KBUILD_MODPOST_WARN=1 modules
modinfo /w/slowcpu.ko | grep vermagic
