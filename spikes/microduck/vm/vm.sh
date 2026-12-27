#!/bin/bash
# The Microduck's own operating system in a virtual machine with the duck's limits (4 slow cores,
# 1 GB RAM, one NPU core), moving the duck in the MuJoCo simulator. Apple Silicon only. See docs/microduck.md.
#
#   vm.sh setup                 once, after ../sim.sh setup: download, build (needs podman, uv; about 3 GB)
#   vm.sh start [--headless] [--webcam [NAME]] [--remote SSH_HOST]   the duck in a window, driven from the VM; --webcam: it sees
#                               through this computer's camera, which also stands in for the depth sensor;
#                               (tcp://HOST:PORT: webcam.py --send there); --window-at PORT: the window is elsewhere (window.py);
#                               --stage: a room with a second duck, seen by its own camera (stage.py);
#                               --remote: another computer (Linux, python3) computes the NPU's networks and the depth
#   vm.sh voice [--say TEXT..]  drive it by voice; our vision service runs in the VM on the simulated NPU
#                               --on-duck: the speech sensor (Vosk) too, this computer is only the microphone
#   vm.sh status                health, memory and CPU load in terms of the duck's cores
#   vm.sh shell [command..]     a shell in the VM (password of sudo: microduck)
#   vm.sh cpu US|off            how long a core runs of every 2000 us
#   vm.sh reset                 forget everything changed in the VM (a fresh disk)
#   vm.sh stop
set -euo pipefail
HOME_DIR=${MICRODUCK_SIM_DIR:-$HOME/.cache/picrawler-microduck}
VM=$HOME_DIR/vm
SIM=$HOME_DIR/microduck_rl
RUN=/tmp/microduck-vm-$(id -u)               # a socket path has 104 characters at most
HERE=$(cd "$(dirname "$0")" && pwd)
RELEASE=https://github.com/pollen-robotics/microduck_yocto/releases/download/microduck-os-v1.5.1
IMAGE=microduck-image-microduck-beta.rootfs-20261221132255.wic.zst
IMAGE_SHA256=43c9ab6ea4da0805f6dcb7cb5ae9ed80c5474ce82042c4040f2fca3e19147866
KERNEL_COMMIT=a0e08036e6c71576b1039325033245bbd90b370b     # armbian/linux-rockchip, as in the image's recipe
DISK_BYTES=62537072640                       # its 64 GB eMMC; takes only what is written
MEMORY_MB=1024
RUN_US=${MICRODUCK_VM_RUN_US:-500}           # of 2000, 0: no brake, see docs/microduck.md
HOST=192.168.127.254                         # this computer, as gvproxy shows it to the VM
MAC=5a:94:ef:e4:0c:ee                        # gvproxy gives this one the address it forwards ssh to
SSH_PORT=2222 BODY_PORT=7811 CAMERA_PORT=7911 DEPTH_PORT=7912 NPU_PORT=7950 DEPTH_NET_PORT=7913
MIC_PORT=7916                                # as in voice.py
REMOTE_DIR=picrawler-sim                     # in the home directory there
VIDEO_PORT=8089                              # voice.py: the web UI takes the vision service's stream from here
# Depth Anything V2 metric (Apache 2.0) as ONNX; same distances as the LiteRT export of litert-community
DEPTH_URL=https://huggingface.co/77ukhtar/depth-anything-v2-metric-onnx/resolve/main/model.onnx
DEPTH_SHA256=badcaa28c923da4b0bfaa370ed709acfa00e9f743d295d5443e2149a383413c9
KERNEL_ARGS="root=PARTLABEL=rootfs_a ro rootwait console=hvc0 initcall_blacklist=rockchip_drm_init swiotlb=0"
# masked: the updater and Pollen's fleet server. A VM must not report itself as a duck.
KERNEL_ARGS="$KERNEL_ARGS systemd.wants=microduck-ssh-wifi.service systemd.mask=updaterd.service"
KERNEL_ARGS="$KERNEL_ARGS systemd.mask=microduck-osupdate-hawkbit.timer systemd.mask=microduck-osupdate-hawkbit.service"

fail() { echo "vm: $*" >&2; exit 1; }
running() { [ -f "$RUN/$1.pid" ] && kill -0 "$(cat "$RUN/$1.pid")" 2>/dev/null; }

podman_tool() {     # vfkit and gvproxy come with podman, outside the PATH
    local dir
    for dir in "$(brew --prefix podman 2>/dev/null)/libexec/podman" /opt/podman/bin; do
        [ -x "$dir/$1" ] && { echo "$dir/$1"; return; }
    done
    fail "no $1: brew install podman"
}

guest() {
    env SSH_ASKPASS="$VM/askpass" SSH_ASKPASS_REQUIRE=force ssh -F /dev/null -o PubkeyAuthentication=no \
        -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=3 \
        -p $SSH_PORT microduck@127.0.0.1 "$@"
}

as_root() { guest "echo microduck | sudo -S -p '' $*"; }

setup() {
    [ "$(uname -sm)" = "Darwin arm64" ] || fail "needs a Mac with Apple Silicon"
    [ -d "$SIM/.venv" ] || fail "first: $(dirname "$HERE")/sim.sh setup"
    podman_tool vfkit > /dev/null; podman_tool gvproxy > /dev/null
    if running vm; then fail "it is running, first: $0 stop"; fi
    mkdir -p "$VM/dl" "$VM/kbuild" "$VM/depth"
    local python=$VM/tools/bin/python
    [ -x "$python" ] || uv venv -q --python 3.12 "$VM/tools"
    uv pip install -q --python "$python" ext4==1.4.1 zstandard==0.25.0
    if [ ! -f "$VM/base.img" ]; then
        if [ ! -f "$VM/dl/$IMAGE" ]; then
            curl -fL --progress-bar -o "$VM/dl/$IMAGE.part" "$RELEASE/$IMAGE"
            mv "$VM/dl/$IMAGE.part" "$VM/dl/$IMAGE"
        fi
        [ "$(openssl dgst -sha256 -r "$VM/dl/$IMAGE" | cut -d' ' -f1)" = $IMAGE_SHA256 ] || fail "wrong checksum: $VM/dl/$IMAGE"
        "$python" -I "$HERE/image.py" unpack "$VM/dl/$IMAGE" "$VM/base.img.part"
        mv "$VM/base.img.part" "$VM/base.img"
    fi
    "$python" -I "$HERE/image.py" extract "$VM/base.img" "$VM"
    if [ ! -f "$VM/depth/model.onnx" ]; then           # distances from the webcam
        curl -fsSL -o "$VM/depth/model.part" $DEPTH_URL
        [ "$(openssl dgst -sha256 -r "$VM/depth/model.part" | cut -d' ' -f1)" = $DEPTH_SHA256 ] || fail "wrong checksum: $VM/depth/model.part"
        mv "$VM/depth/model.part" "$VM/depth/model.onnx"
    fi
    cpio -o -H newc < /dev/null 2>/dev/null > "$VM/initrd.img"      # vfkit wants one, the duck has none
    printf '#!/bin/sh\necho microduck\n' > "$VM/askpass"            # the image's documented login
    chmod 700 "$VM/askpass"
    [ -f "$VM/disk.img" ] || reset
    uvx --from ziglang==0.15.1 python-zig cc -target aarch64-linux-gnu.2.36 -O2 -Wall -Wextra -shared -fPIC \
        -fvisibility=hidden -DNPU_HOST="\"$HOST\"" -DNPU_PORT=$NPU_PORT -o "$VM/librknnrt.so" "$HERE/npu.c"
    if [ ! -f "$VM/kbuild/slowcpu.ko" ] || ! cmp -s "$HERE/slowcpu/slowcpu.c" "$VM/kbuild/built.c"; then
        podman info > /dev/null 2>&1 || fail "podman is not running (podman machine start), it builds the slow-down of the CPU"
        cp "$HERE"/slowcpu/* "$VM/config" "$VM/kbuild/"
        podman run --rm -m 3g -v microduck-kernel:/k -v "$VM/kbuild:/w" docker.io/library/debian:trixie-slim \
            bash /w/build.sh $KERNEL_COMMIT || fail "the kernel module was not built"
        cp "$HERE/slowcpu/slowcpu.c" "$VM/kbuild/built.c"
    fi
    echo "ready: $0 start"
}

reset() {
    if running vm; then fail "it is running, first: $0 stop"; fi
    cp -c "$VM/base.img" "$VM/disk.new"      # APFS: shares the blocks
    truncate -s $DISK_BYTES "$VM/disk.new"
    mv -f "$VM/disk.new" "$VM/disk.img"
}

remote_setup() {    # SSH_HOST: our two scripts and the networks, below ~/picrawler-sim
    local file files=(models/person_detect.onnx models/person_detect.rknn models/duck_detect.onnx models/duck_detect.rknn)
    ssh -o BatchMode=yes -o ConnectTimeout=5 "$1" "mkdir -p $REMOTE_DIR/models && cd $REMOTE_DIR && { [ -d venv ] || python3 -m venv venv; } &&
        venv/bin/pip install -q --disable-pip-version-check numpy==2.5.5 onnxruntime==1.32.0" || fail "no python3 with venv on $1"
    scp -q "$HERE/npu.py" "$HERE/webcam.py" "$1:$REMOTE_DIR/"
    for file in "${files[@]}" depth/model.onnx; do
        ssh -o BatchMode=yes "$1" "[ \"\$(stat -c %s $REMOTE_DIR/$file 2>/dev/null)\" = $(stat -f %z "$VM/$file") ]" && continue
        ssh -o BatchMode=yes "$1" "mkdir -p $REMOTE_DIR/$(dirname "$file")"
        scp -q "$VM/$file" "$1:$REMOTE_DIR/$file"
    done
}

start() {
    [ -f "$VM/kbuild/slowcpu.ko" ] && [ -f "$VM/disk.img" ] || fail "first: $0 setup"
    if running vm && running body; then echo "already running"; return; fi
    stop
    local remote= depth=(--depth "$VM/depth/model.onnx")
    local stage= port name python=$SIM/.venv/bin/mjpython window= webcam= tof=$BODY_PORT       # a window needs the main thread on macOS
    local body=(-m mjlab_microduck.sim.body_server)
    local eyes="--frame-port $CAMERA_PORT --cameras a --camera-fps 15"
    while [ $# -gt 0 ]; do
        case $1 in
            --headless) window=--headless python=$SIM/.venv/bin/python ;;
            --window-at) [ -n "${2:-}" ] || fail "--window-at PORT"
                         python=$SIM/.venv/bin/python body=("$HERE/window.py" --serve "$2"); shift ;;
            --stage) stage=--stage ;;
            --webcam) webcam="FaceTime HD Camera" eyes= tof=$DEPTH_PORT
                      if [ -n "${2:-}" ] && [ "${2#--}" = "$2" ]; then webcam=$2; shift; fi ;;
            --remote) [ -n "${2:-}" ] || fail "--remote SSH_HOST"
                      remote=$2 depth=(--depth-at "127.0.0.1:$DEPTH_NET_PORT"); shift ;;
            *) fail "start [--headless | --window-at PORT] [--stage | --webcam [NAME]] [--remote SSH_HOST]" ;;
        esac
        shift
    done
    for port in $SSH_PORT $BODY_PORT $CAMERA_PORT $DEPTH_PORT $NPU_PORT $DEPTH_NET_PORT; do
        if nc -z 127.0.0.1 "$port" 2>/dev/null; then fail "port $port is in use"; fi
    done
    if [ -n "$stage" ]; then
        [ "${body[0]}" = "$HERE/window.py" ] && [ -z "$webcam" ] || fail "--stage needs --window-at PORT and no --webcam"
        body+=(--stage)
    fi
    if [ -n "$remote" ]; then remote_setup "$remote"; fi
    mkdir -p "$RUN" && chmod 700 "$RUN"
    (cd "$SIM" && PYTHONPATH=src exec nohup "$python" "${body[@]}" --port $BODY_PORT \
        $eyes --keyframe SIT $window \
        --scene src/mjlab_microduck/robot/microduck/scene_backlash.xml) > "$RUN/body.log" 2>&1 < /dev/null &
    echo $! > "$RUN/body.pid"
    echo "${webcam:+webcam}" > "$RUN/eyes"
    if [ -n "$webcam" ]; then
        nohup "$SIM/.venv/bin/python" -u "$HERE/webcam.py" --camera "$webcam" --port $CAMERA_PORT \
            "${depth[@]}" --depth-port $DEPTH_PORT --also 127.0.0.1:$BODY_PORT > "$RUN/webcam.log" 2>&1 < /dev/null &
        echo $! > "$RUN/webcam.pid"
    fi
    if [ -n "$remote" ]; then
        # both end with this connection: its input, a pipe that never ends, closes with it
        [ -p "$RUN/remote.in" ] || mkfifo "$RUN/remote.in"
        nohup ssh -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=5 -o ServerAliveCountMax=3 \
            -L "127.0.0.1:$NPU_PORT:127.0.0.1:$NPU_PORT" -L "127.0.0.1:$DEPTH_NET_PORT:127.0.0.1:$DEPTH_NET_PORT" "$remote" \
            "cd $REMOTE_DIR && { venv/bin/python -u npu.py models --port $NPU_PORT --threads 4 & a=\$!
             venv/bin/python -u webcam.py --depth depth/model.onnx --depth-server $DEPTH_NET_PORT & b=\$!
             cat > /dev/null; kill \$a \$b; }" > "$RUN/npu.log" 2>&1 <> "$RUN/remote.in" &
    else
        nohup "$SIM/.venv/bin/python" -u "$HERE/npu.py" "$VM/models" --port $NPU_PORT > "$RUN/npu.log" 2>&1 < /dev/null &
    fi
    echo $! > "$RUN/npu.pid"
    nohup "$(podman_tool gvproxy)" -listen-vfkit "unixgram://$RUN/net.sock" -ssh-port $SSH_PORT > "$RUN/net.log" 2>&1 < /dev/null &
    echo $! > "$RUN/net.pid"
    for _ in $(seq 50); do [ -S "$RUN/net.sock" ] && break; sleep 0.1; done
    nohup "$(podman_tool vfkit)" --cpus 4 --memory $MEMORY_MB --kernel "$VM/Image" --initrd "$VM/initrd.img" \
        --kernel-cmdline "$KERNEL_ARGS" --device "virtio-blk,path=$VM/disk.img" \
        --device "virtio-net,unixSocketPath=$RUN/net.sock,mac=$MAC" --device virtio-rng \
        --device "virtio-serial,logFilePath=$RUN/console.log" > "$RUN/vm.log" 2>&1 < /dev/null &
    echo $! > "$RUN/vm.pid"
    for _ in $(seq 60); do
        for name in vm net npu body; do
            if ! running $name; then stop; fail "$name ended, see $RUN/$name.log"; fi
        done
        guest true 2>/dev/null && break
        sleep 1
    done
    COPYFILE_DISABLE=1 tar cf - -C "$HERE" inside.sh load.sh -C "$VM" librknnrt.so -C "$VM/kbuild" slowcpu.ko |
        guest 'mkdir -p /tmp/vm && tar xf - -C /tmp/vm' || { stop; fail "the VM does not answer, see $RUN/console.log"; }
    as_root -v 2> /dev/null || true          # sudo's lecture, once after every boot
    as_root "sh /tmp/vm/inside.sh $HOST $BODY_PORT $CAMERA_PORT $tof $RUN_US" || { stop; fail "the duck's software did not start"; }
    # closing the window ends the simulator; the VM without it would be a duck without a body
    nohup bash -c 'while kill -0 "$1" 2>/dev/null; do sleep 1; done
        [ "$(cat "$2/body.pid" 2>/dev/null)" = "$1" ] && exec "$3" stop' _ \
        "$(cat "$RUN/body.pid")" "$RUN" "$HERE/vm.sh" > /dev/null 2>&1 < /dev/null &
    for _ in $(seq 20); do guest 'robotctl health > /dev/null 2>&1' && break; sleep 1; done
    guest 'robotctl health | head -4' || true
    echo "the duck runs: $0 status | shell | stop"
}

stop() {
    local name
    if running vm; then                      # its disk is mounted: shut down, do not pull the plug
        as_root systemctl poweroff > /dev/null 2>&1 || true
        for _ in $(seq 15); do running vm || break; sleep 1; done
    fi
    for name in tunnel webcam vm net npu body; do
        if running $name; then kill "$(cat "$RUN/$name.pid")" || true; fi
        for _ in $(seq 20); do running $name || break; sleep 0.1; done
        if running $name; then kill -9 "$(cat "$RUN/$name.pid")" || true; fi      # vfkit waits for a guest that hangs
        rm -f "${RUN:?}/${name:?}.pid"
    done
    rm -f "${RUN:?}/net.sock" "${RUN:?}/robotd.sock" "${RUN:?}/tof.sock" "${RUN:?}/web-login.txt"
}

speech_on_duck() {      # as deploy/ansible/roles/microduck sets it up, but the VM has no sound card
    local dir=$1 model=vosk-model-small-de-0.15
    guest "[ -d $dir/speech/$model ]" || {
        (cd "$HOME_DIR" && COPYFILE_DISABLE=1 tar --no-xattrs -cf - $model) | guest "cat > /tmp/vm/model.tar"
        as_root mkdir -p $dir/speech
        as_root tar xf /tmp/vm/model.tar -C $dir/speech
        guest rm /tmp/vm/model.tar
    }
    (cd "$HERE/../../.." && "$HOME_DIR/venv/bin/python" -c "
import pathlib
from spikes.microduck.voice import words
print(words(pathlib.Path('$RUN')).read_text('utf-8'))") | guest 'cat > /tmp/vm/words.json'
    guest "mkdir -p /tmp/vm/bin && printf '#!/bin/sh\nexec nc $HOST $MIC_PORT\n' > /tmp/vm/bin/arecord && chmod 755 /tmp/vm/bin/arecord"
    guest 'cat > /tmp/vm/speech.toml' <<T
[mqtt]
host = "$HOST"
port = 18831
[sensor]
language = "de"
asr = "vosk"
vosk_model = "$dir/speech/$model"
vosk_words = "/tmp/vm/words.json"
device_name = "alsa:default"
vad_min_level = 30.0
T
    as_root systemctl stop picrawler-speech 2> /dev/null || true
    # restarts until voice.py serves the broker and the microphone
    as_root "systemd-run -q --collect --unit=picrawler-speech --slice=picrawler.slice -p User=microduck -p MemoryMax=300M" \
        "-p Restart=always -p RestartSec=2 -p TimeoutStopSec=10 -p WorkingDirectory=$dir/src-vm" \
        "-E PYTHONUNBUFFERED=1 -E PATH=/tmp/vm/bin:/usr/bin:/bin" \
        "$dir/env/bin/python3 -m services.sensor_speech --config /tmp/vm/speech.toml"
}

voice() {       # speech, agent, arbiter and body here, vision in the VM; it needs sim.sh voice's packages
    running vm || fail "first: $0 start [--webcam]"
    [ -d "$HOME_DIR/vosk-model-small-de-0.15" ] || fail "first, once: $(dirname "$HERE")/sim.sh voice"
    local repo dir=/var/lib/robot/picrawler fov="hfov_deg = 45.0
vfov_deg = 72.8"                             # the simulator's camera, upright
    if [ "$(cat "$RUN/eyes")" = webcam ]; then fov="hfov_deg = 24.0
vfov_deg = 42.0"; fi                          # the middle of a laptop's camera, about
    repo=$(cd "$HERE/../../.." && pwd)
    guest 'cat > /tmp/vm/python-env.sh' < "$repo/deploy/ansible/roles/microduck/files/python-env.sh"
    as_root "sh /tmp/vm/python-env.sh $dir" > /dev/null
    as_root mkdir -p $dir/src-vm
    (cd "$repo" && COPYFILE_DISABLE=1 tar --exclude __pycache__ --no-xattrs -cf - picrawler services) |
        guest "cat > /tmp/vm/src.tar"
    as_root tar xf /tmp/vm/src.tar -C $dir/src-vm
    # for the video in the web UI; not among the duck's packages (python-env.sh)
    guest "[ -d $dir/src-vm/lib/PIL ]" || as_root "$dir/env/bin/python3 -m pip install -q --no-cache-dir --root-user-action=ignore" \
        "--only-binary :all: --target $dir/src-vm/lib pillow==13.0.0"
    guest 'cat > /tmp/vm/vision.toml' <<T
[mqtt]
host = "$HOST"
port = 18831
[vision]
rest_rate_hz = 0
[camera]
source = "mediad"
fps = 5
stream_fps = 15
size = [360, 640]
[stream]
host = "127.0.0.1"
port = 8081
[privacy]
blur_faces = false      # no face network for the NPU; this picture stays on this computer
[detect]
model = ["/opt/robot/detector/person/current/person_detect.rknn", "/opt/robot/detector/duck/current/duck_detect.rknn"]
threshold = 0.4
[floor]
enabled = false
flow = false
place = false
[geometry]
$fov
height_cm = 25.0
tilt_deg = 0.0
T
    if ! running tunnel; then                # robotd and tofd of the VM as sockets here
        rm -f "${RUN:?}/robotd.sock" "${RUN:?}/tof.sock"
        guest -N -o ExitOnForwardFailure=yes -L "$RUN/robotd.sock:/run/robotd.sock" -L "$RUN/tof.sock:/run/tofd/tof.sock" \
            -L "127.0.0.1:$VIDEO_PORT:127.0.0.1:8081" \
            > "$RUN/tunnel.log" 2>&1 < /dev/null &
        echo $! > "$RUN/tunnel.pid"
        for _ in $(seq 50); do [ -S "$RUN/tof.sock" ] && break; sleep 0.1; done
    fi
    as_root systemctl stop picrawler-vision 2> /dev/null || true
    # restarts until the broker, which voice.py starts, is there
    as_root "systemd-run -q --collect --unit=picrawler-vision --slice=picrawler.slice -p User=microduck -p MemoryMax=400M" \
        "-p Restart=always -p RestartSec=2 -p WorkingDirectory=$dir/src-vm -E PYTHONUNBUFFERED=1 -E PYTHONPATH=$dir/src-vm/lib" \
        "$dir/env/bin/python3 -m services.vision --config /tmp/vm/vision.toml"
    trap 'as_root systemctl stop picrawler-vision picrawler-speech 2> /dev/null || true' EXIT
    case " $* " in *" --on-duck "*) speech_on_duck "$dir" ;; esac
    cd "$repo"
    "$HOME_DIR/venv/bin/python" -u -m spikes.microduck.voice --run "$RUN" --model "$HOME_DIR/vosk-model-small-de-0.15" --vision "$@"
}

cpu() {
    local us=${1:-}
    if [ "$us" = off ]; then us=0; fi
    case $us in ''|*[!0-9]*) fail "cpu US|off" ;; esac
    as_root "sh -c 'echo $us > /sys/module/slowcpu/parameters/run_us'"
}

case ${1:-} in
    setup) setup ;;
    start) shift; start "$@" ;;
    voice) shift; voice "$@" ;;
    status) guest sh /tmp/vm/load.sh ;;
    shell) shift; guest "$@" ;;
    cpu) cpu "${2:-}" ;;
    reset) reset ;;
    stop) stop ;;
    *) sed -n '2,19s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac
