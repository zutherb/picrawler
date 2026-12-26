#!/bin/sh
# Runs as root inside the VM after every boot (vm.sh start): points the duck's own
# daemons at the simulator on the host. All of it in /run, the image stays as shipped.
#   inside.sh HOST BODY_PORT CAMERA_PORT DEPTH_PORT RUN_US
set -eu
HOST=$1 BODY=$2 CAMERA=$3 DEPTH=$4 RUN_US=$5
BIN=/opt/robot/daemon/current/bin
cd "$(dirname "$0")"

unit() {    # name, command, further setting
    mkdir -p "/run/systemd/system/$1.service.d"
    printf '[Service]\n%s\nExecStart=\nExecStart=%s\n' "$3" "$2" > "/run/systemd/system/$1.service.d/50-vm.conf"
}
unit robotd "$BIN/robotd --socket /run/robotd.sock --sim $HOST:$BODY" ""
unit tofd "$BIN/tofd --sim $HOST:$DEPTH" "RestrictAddressFamilies=AF_INET"
unit configd "$BIN/configd --allow-user btd,nfcd --simulated sim-vm" ""
unit mediad "$BIN/mediad --sim-camera $HOST:$CAMERA --rotate 90 --config /run/mediad-vm.toml" ""
printf '[media]\nquality = "360p30"\n' > /run/mediad-vm.toml       # what the simulator renders
chmod 644 /run/mediad-vm.toml

if ! grep -q ' /usr/lib/librknnrt.so ' /proc/mounts; then         # the simulated NPU (npu.c)
    install -m 755 librknnrt.so /run/librknnrt.so
    mount --bind /run/librknnrt.so /usr/lib/librknnrt.so
fi
if [ -f slowcpu.ko ] && [ ! -d /sys/module/slowcpu ]; then
    insmod slowcpu.ko run_us="$RUN_US" period_us=2000
fi
systemctl daemon-reload
systemctl restart configd robotd tofd mediad mapd autod
