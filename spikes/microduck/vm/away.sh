#!/bin/bash
# vm.sh on another Mac (Apple Silicon): VM, physics, services and web UI run there. Here are the
# window (simulator and web UI, logged in: cockpit.py), the camera, the microphone and the spoken replies. Everything goes through one ssh login
# with a key; no port is open to the network. See docs/microduck.md.
#
#   away.sh SSH_HOST setup      once, after vm.sh setup here: copies what was built here, installs the rest there
#   away.sh SSH_HOST start [--headless] [--camera NAME] [--mic NAME] [--stage] [--no-mic]
#                               --stage: no camera here, the duck sees a room with a second duck (stage.py)
#                               prints the web UI's address; Ctrl-C ends voice control, the duck stays
#   away.sh SSH_HOST status
#   away.sh SSH_HOST stop       everything, there and here
set -euo pipefail
HOME_DIR=${MICRODUCK_SIM_DIR:-$HOME/.cache/picrawler-microduck}
RUN=/tmp/microduck-away-$(id -u)
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
THERE=.cache/picrawler-microduck             # in the home directory there
SEND_PORT=7914 WINDOW_PORT=7915 WEB_PORT=8088 BROKER_PORT=18831
RUN_US=${MICRODUCK_VM_RUN_US:-0}

fail() { echo "away: $*" >&2; exit 1; }
running() { [ -f "$RUN/$1.pid" ] && kill -0 "$(cat "$RUN/$1.pid")" 2>/dev/null; }
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=5 -o ServerAliveCountMax=3)      # no function: $! must be ssh
# uv and ffmpeg are in boot/bin there, podman (vfkit, gvproxy) in Homebrew
there() { "${SSH[@]}" "$HOST" "export PATH=\$HOME/$THERE/boot/bin:/opt/homebrew/bin:\$PATH MICRODUCK_VM_RUN_US=$RUN_US; $*"; }

copy_code() {
    (cd "$REPO" && git ls-files -z --cached --others --exclude-standard picrawler services spikes/microduck deploy/ansible/roles/microduck/files |
        COPYFILE_DISABLE=1 tar --no-xattrs --null -T - -cf -) |
        there "rm -rf $THERE/repo.new && mkdir -p $THERE/repo.new && tar xf - -C $THERE/repo.new &&
               rm -rf $THERE/repo && mv $THERE/repo.new $THERE/repo"
}

setup() {
    [ -f "$HOME_DIR/vm/kbuild/built.c" ] || fail "first: $HERE/vm.sh setup"
    there '[ "$(uname -sm)" = "Darwin arm64" ]' || fail "$HOST is not a Mac with Apple Silicon"
    there 'ls "$(brew --prefix podman)/libexec/podman/vfkit" > /dev/null' || fail "on $HOST: brew install podman"
    there "mkdir -p $THERE && { $THERE/boot/bin/python -c '' 2> /dev/null || python3 -m venv --clear $THERE/boot; } &&
        $THERE/boot/bin/pip install -q --disable-pip-version-check uv imageio-ffmpeg &&
        ln -sf \"\$($THERE/boot/bin/python -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')\" $THERE/boot/bin/ffmpeg"
    copy_code
    # the image, the kernel module (no podman machine there) and the depth network; checked again there
    (cd "$HOME_DIR" && COPYFILE_DISABLE=1 tar --no-xattrs -cf - vm/dl/*.zst vm/kbuild/slowcpu.ko vm/kbuild/built.c vm/depth/model.onnx) |
        there "tar xf - -C $THERE"
    there "cd $THERE/repo && spikes/microduck/sim.sh setup --body && spikes/microduck/sim.sh setup --voice && spikes/microduck/vm/vm.sh setup"
}

end() {
    local name
    for name in "$@"; do
        if running "$name"; then kill "$(cat "$RUN/$name.pid")" 2>/dev/null || true; fi
        rm -f "$RUN/$name.pid"
    done
}

start() {
    local window=--window camera="FaceTime HD Camera" mic=() port stage= deaf= eyes="--webcam tcp://127.0.0.1:$SEND_PORT"
    while [ $# -gt 0 ]; do
        case $1 in
            --headless) window= ;;
            --camera) camera=${2:?NAME}; shift ;;
            --mic) mic=(--mic "${2:?NAME}"); shift ;;
            --stage) stage=--stage eyes=--stage ;;
            --no-mic) deaf=1 ;;
            *) fail "start [--headless] [--camera NAME] [--mic NAME] [--stage] [--no-mic]" ;;
        esac
        shift
    done
    mkdir -p "$RUN" && chmod 700 "$RUN"
    end ears speechtail speechlog voice window tunnel camera
    sleep 1
    for port in $SEND_PORT $WINDOW_PORT $WEB_PORT $BROKER_PORT; do
        if nc -z 127.0.0.1 "$port" 2>/dev/null; then fail "port $port is in use"; fi
    done
    rm -f "$RUN"/*.log
    [ -p "$RUN/open" ] || mkfifo "$RUN/open"       # never ends: what runs there ends when the connection does
    if [ -z "$stage" ]; then
        nohup "$HOME_DIR/microduck_rl/.venv/bin/python" -u "$HERE/webcam.py" --camera "$camera" --send $SEND_PORT \
            > "$RUN/camera.log" 2>&1 < /dev/null &
        echo $! > "$RUN/camera.pid"
    fi
    nohup ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=5 -o ServerAliveCountMax=3 \
        -R "127.0.0.1:$SEND_PORT:127.0.0.1:$SEND_PORT" -L "127.0.0.1:$WEB_PORT:127.0.0.1:$WEB_PORT" \
        -L "127.0.0.1:$WINDOW_PORT:127.0.0.1:$WINDOW_PORT" -L "127.0.0.1:$BROKER_PORT:127.0.0.1:$BROKER_PORT" "$HOST" > "$RUN/tunnel.log" 2>&1 < /dev/null &
    echo $! > "$RUN/tunnel.pid"
    for _ in $(seq 50); do nc -z 127.0.0.1 $WEB_PORT 2>/dev/null && break; sleep 0.2; done
    running tunnel || fail "no tunnel, see $RUN/tunnel.log"
    if ! there "kill -0 \$(cat /tmp/microduck-vm-\$(id -u)/vm.pid) 2>/dev/null"; then
        copy_code
        # caffeinate: that Mac does not sleep while the VM runs
        there "cd $THERE/repo && spikes/microduck/vm/vm.sh start $eyes --window-at $WINDOW_PORT &&
            { nohup caffeinate -i -w \$(cat /tmp/microduck-vm-\$(id -u)/vm.pid) > /dev/null 2>&1 < /dev/null & }" || { stop; fail "it did not start on $HOST"; }
    fi
    rm -f "$RUN/web-login.txt"
    if [ -n "$window" ]; then                  # closing it does not stop the duck
        "$HOME_DIR/microduck_rl/.venv/bin/python" -c 'import paho.mqtt, Quartz, WebKit' 2> /dev/null ||
            uv pip install -q --python "$HOME_DIR/microduck_rl/.venv/bin/python" pyobjc-framework-WebKit==13.1 pyobjc-framework-Quartz==13.1 paho-mqtt==2.1.0
        nohup "$HOME_DIR/microduck_rl/.venv/bin/python" -u "$HERE/cockpit.py" $stage --state $WINDOW_PORT --web http://127.0.0.1:$WEB_PORT --broker $BROKER_PORT --login "$RUN/web-login.txt" \
            --scene "$HOME_DIR/microduck_rl/src/mjlab_microduck/robot/microduck/scene_backlash.xml" > "$RUN/window.log" 2>&1 < /dev/null &
        echo $! > "$RUN/window.pid"
    fi
    trap 'end speechtail speechlog voice' EXIT
    "${SSH[@]}" "$HOST" "export PATH=\$HOME/$THERE/boot/bin:/opt/homebrew/bin:\$PATH; R=/tmp/microduck-vm-\$(id -u); rm -f \$R/voice.pid
        cd $THERE/repo && { spikes/microduck/vm/vm.sh voice --speech-elsewhere < /dev/null & p=\$!
        cat > /dev/null; kill \$(cat \$R/voice.pid 2>/dev/null || echo \$p); wait \$p; }" > "$RUN/voice.log" 2>&1 <> "$RUN/open" &
    echo $! > "$RUN/voice.pid"
    : >> "$RUN/sensor_speech.log"
    # its log for the web UI there
    tail -n 0 -F "$RUN/sensor_speech.log" 2>/dev/null | "${SSH[@]}" "$HOST" "R=/tmp/microduck-vm-\$(id -u); echo \$\$ > \$R/sensor_speech.pid
        exec cat > \$R/sensor_speech.log" &
    echo $! > "$RUN/speechlog.pid"
    jobs -p %% > "$RUN/speechtail.pid"
    (for _ in $(seq 180); do grep -m 1 -E 'web UI|^voice: |^vm: ' "$RUN/voice.log" && break; sleep 1; done
        sed -n 's/^web UI: .*, password //p' "$RUN/voice.log" > "$RUN/web-login.new" && mv "$RUN/web-login.new" "$RUN/web-login.txt") &
    cd "$REPO"
    if [ -n "$deaf" ]; then while running voice; do sleep 1; done; return; fi
    "$HOME_DIR/venv/bin/python" -u -m spikes.microduck.voice --ears --run "$RUN" --model "$HOME_DIR/vosk-model-small-de-0.15" \
        ${mic[@]+"${mic[@]}"}
}

stop() {
    end ears speechtail speechlog voice
    there "[ ! -d $THERE/repo ] || $THERE/repo/spikes/microduck/vm/vm.sh stop"
    end window tunnel camera
    rm -f "$RUN/web-login.txt"
}

HOST=${1:-}
case ${2:-} in
    setup) setup ;;
    start) shift 2; start "$@" ;;
    status) there "$THERE/repo/spikes/microduck/vm/vm.sh status" ;;
    stop) stop ;;
    *) sed -n '2,13s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac
