#!/bin/bash
# A simulated Microduck on this computer (macOS or Linux): Pollen Robotics' own robotd and
# tofd with their MuJoCo body, and our shadow mode. See docs/microduck.md.
#
#   sim.sh setup                 once: download and build (needs git, uv, cargo; about 3 GB)
#   sim.sh setup --body          the same without robotd and tofd, for vm/vm.sh (no cargo)
#   sim.sh setup --voice         Vosk model and packages of "voice", without the microphone's
#   sim.sh start [--headless]    the duck, in a window
#   sim.sh shadow [user@host]    start it, and let it copy the PiCrawler (default picrawler@picrawler.local)
#   sim.sh shadow --web [user@host]   one window with its web UI; the duck hears and sees what the crawler
#                                does and decides for itself (mirror.py; needs vm/vm.sh setup for its networks, and ffmpeg)
#   sim.sh voice [--say TEXT..]  start it, and drive it by voice (German); without --say from the microphone
#   sim.sh stop
set -euo pipefail
HOME_DIR=${MICRODUCK_SIM_DIR:-$HOME/.cache/picrawler-microduck}
RUN=/tmp/microduck-sim-$(id -u)              # a socket path has 104 characters at most
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DAEMON_COMMIT=40f02ee9a4d21d5dd97a4194ff83a688341cf137
SIM_COMMIT=5cb94acc14fdaeca0e0e2b20e076b18761db0aaf
POLICIES=https://huggingface.co/pollen-robotics/microduck-policies/resolve/v12
PORT=7801 STATE_PORT=7915
SCENE=src/mjlab_microduck/robot/microduck/scene_backlash.xml
BIN=$HOME_DIR/microduck/target/debug
SIM=$HOME_DIR/microduck_rl

checkout() {    # repository, commit: exactly this version, without history
    local dir=$HOME_DIR/$1
    [ -d "$dir/.git" ] || git init -q "$dir"
    [ "$(git -C "$dir" rev-parse -q --verify HEAD || true)" = "$2" ] && return
    git -C "$dir" fetch -q --depth 1 "https://github.com/pollen-robotics/$1.git" "$2"
    git -C "$dir" checkout -q --detach FETCH_HEAD
}

sha256() {      # not shasum or sha256sum: which of them exists, and works, differs per computer
    "$HOME_DIR/venv/bin/python" -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$1"
}

setup() {
    mkdir -p "$HOME_DIR/policies"
    checkout microduck_rl $SIM_COMMIT
    if [ "${1:-}" != --body ]; then
        checkout microduck $DAEMON_COMMIT
        (cd "$HOME_DIR/microduck" && nice cargo build -q -j 4 -p robotd -p tof)
    fi
    [ -d "$SIM/.venv" ] || uv venv -q --python 3.12 "$SIM/.venv"
    uv pip install -q --python "$SIM/.venv/bin/python" mujoco==3.10.0 numpy==2.5.5 pillow==13.0.0 onnxruntime==1.32.0
    [ -d "$HOME_DIR/venv" ] || uv venv -q --python 3.12 "$HOME_DIR/venv"      # for our own code, no packages needed
    (cd "$HOME_DIR/policies" && while read -r sum name; do
        [ -f "$name" ] && [ "$(sha256 "$name")" = "$sum" ] && continue
        curl -fsSL -o "$name.part" "$POLICIES/$name"
        [ "$(sha256 "$name.part")" = "$sum" ] || { echo "wrong checksum: $name" >&2; exit 1; }
        mv "$name.part" "$name"
    done) <<'SUMS'
ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a velstand.onnx
a6f102d9fd655782ba85bfffe18175c34621da719cffcdd673be7982a06fc254 alpha_sitstand.onnx
ffbf5109982ff999b0ba53afe86b9ae731bbec679d67fb7f8ab4c52152c88872 alpha_ground_pick.onnx
d6928284dccd3dd61e08bf2f760effa74309fbefd97b2b31afb2a60f526d196a ball_kick_left.onnx
147a32c388c6b19111b3ac3b550a9a6dc8b8bf267118af4d8c3712522eedb5af ball_kick_right.onnx
SUMS
    echo "ready: $0 start"
}

running() { [ -f "$RUN/$1.pid" ] && kill -0 "$(cat "$RUN/$1.pid")" 2>/dev/null; }

start() {
    # the last file setup fetches: without the policies the duck would start, but never stand up
    [ -x "$BIN/robotd" ] && [ -f "$HOME_DIR/policies/ball_kick_right.onnx" ] || { echo "first: $0 setup" >&2; exit 1; }
    if running body && running robotd; then return; fi
    stop
    mkdir -p "$RUN" && chmod 700 "$RUN"
    local python=$SIM/.venv/bin/python window= ort p=$HOME_DIR/policies body=(-m mjlab_microduck.sim.body_server)
    if [ "${1:-}" = --serve ]; then body=("$REPO/spikes/microduck/vm/window.py" --serve $STATE_PORT)      # cockpit.py draws it
    elif [ "${1:-}" = --headless ]; then window=--headless
    elif [ "$(uname)" = Darwin ]; then python=$SIM/.venv/bin/mjpython; fi     # a window needs the main thread there
    ort=$(find "$SIM/.venv/lib" -type f \( -name 'libonnxruntime*.dylib' -o -name 'libonnxruntime.so*' \) | head -1)
    cat > "$RUN/robotd.toml" <<T
[policy]
enabled = true
walk = "$p/velstand.onnx"
stand = "none"
sitstand = "$p/alpha_sitstand.onnx"
ground_pick = "$p/alpha_ground_pick.onnx"
kick_left = "$p/ball_kick_left.onnx"
kick_right = "$p/ball_kick_right.onnx"
roulade = "none"
[emotions]
dir = "$HOME_DIR/microduck/robotd/emotions"
T
    export DUCK_IDENTITY=duck-a DUCK_RUNTIME_DIR=$RUN
    (cd "$SIM" && PYTHONPATH=src exec nohup "$python" "${body[@]}" --port $PORT --keyframe SIT $window \
        --scene $SCENE) > "$RUN/body.log" 2>&1 < /dev/null &
    echo $! > "$RUN/body.pid"
    for _ in $(seq 100); do nc -z 127.0.0.1 $PORT 2>/dev/null && break; sleep 0.2; done
    nohup "$BIN/tofd" --sim 127.0.0.1:$PORT --socket "$RUN/tof.sock" > "$RUN/tof.log" 2>&1 < /dev/null &
    echo $! > "$RUN/tof.pid"
    ORT_DYLIB_PATH=$ort nohup "$BIN/robotd" --sim 127.0.0.1:$PORT --params "$RUN/robotd.toml" --socket "$RUN/robotd.sock" \
        > "$RUN/robotd.log" 2>&1 < /dev/null &
    echo $! > "$RUN/robotd.pid"
    # closing the window ends only the body; without it the daemons would fill their logs with errors
    nohup bash -c 'while kill -0 "$1" 2>/dev/null; do sleep 1; done; kill "$2" "$3" 2>/dev/null' _ \
        "$(cat "$RUN/body.pid")" "$(cat "$RUN/tof.pid")" "$(cat "$RUN/robotd.pid")" > /dev/null 2>&1 < /dev/null &
    for _ in $(seq 50); do [ -S "$RUN/robotd.sock" ] && break; sleep 0.2; done
    [ -S "$RUN/robotd.sock" ] && running body || { echo "the simulator did not start, see $RUN/*.log" >&2; exit 1; }
    echo "duck: $RUN/robotd.sock"
}

stop() {
    local name
    for name in robotd tof body; do
        if running $name; then kill "$(cat "$RUN/$name.pid")" || true; fi
        rm -f "$RUN/$name.pid"
    done
    rm -f "$RUN"/*.sock "$RUN"/*.lock
}

shadow_web() {
    [ -f "$HOME_DIR/vm/models/person_detect.onnx" ] || { echo "first, for the duck's networks: $REPO/spikes/microduck/vm/vm.sh setup" >&2; exit 1; }
    command -v ffmpeg > /dev/null || { echo "ffmpeg is missing (brew install ffmpeg)" >&2; exit 1; }
    voice_setup
    uv pip install -q --python "$HOME_DIR/venv/bin/python" pillow==13.0.0      # the video in the web UI
    mkdir -p "$HOME_DIR/npu"
    cc -O2 -shared -fPIC -fvisibility=hidden -DNPU_HOST='"127.0.0.1"' -DNPU_PORT=7950 -o "$HOME_DIR/npu/librknnrt.so" "$REPO/spikes/microduck/vm/npu.c"
    stop                        # a duck in a window of its own does not tell its state
    "$SIM/.venv/bin/python" -c 'import paho.mqtt, Quartz, WebKit' 2> /dev/null ||
        uv pip install -q --python "$SIM/.venv/bin/python" pyobjc-framework-WebKit==13.1 pyobjc-framework-Quartz==13.1 paho-mqtt==2.1.0
    start --serve
    trap stop EXIT
    cd "$REPO"
    "$HOME_DIR/venv/bin/python" -m spikes.microduck.mirror --run "$RUN" --crawler "${1:-picrawler@picrawler.local}" \
        --models "$HOME_DIR/vm/models" --npu "$HOME_DIR/npu" --cockpit "$SIM/.venv/bin/python" $STATE_PORT "$SIM/$SCENE"
}

shadow() {
    if [ "${1:-}" = --web ]; then shadow_web "${2:-}"; return; fi
    start
    cd "$REPO"
    # no password and no open broker port here: the crawler's own command line tool prints the messages
    ssh -o ServerAliveInterval=2 -o ServerAliveCountMax=2 "${1:-picrawler@picrawler.local}" \
        "picrawler mqtt --width 5000 'cmd/#' 'event/#' state/motion" < /dev/null |
        "$HOME_DIR/venv/bin/python" -m services.body.microduck.shadow --socket "$RUN/robotd.sock"
}

voice_setup() {
    local python=$HOME_DIR/venv/bin/python model=$HOME_DIR/vosk-model-small-de-0.15 zip
    if [ ! -d "$model" ]; then
        zip=$model.zip
        curl -fsSL -o "$zip" "https://alphacephei.com/vosk/models/$(basename "$zip")"
        [ "$(sha256 "$zip")" = b7e53c90b1f0a38456f4cd62b366ecd58803cd97cd42b06438e2c131713d5e43 ] ||
            { echo "wrong checksum: $zip" >&2; exit 1; }
        unzip -q "$zip" -d "$HOME_DIR"
        rm "$zip"
    fi
    uv pip install -q --python "$python" amqtt==0.12.2 paho-mqtt==2.1.0 numpy vosk==0.3.44 aiohttp==3.14.5
}

voice() {       # needs the German Vosk model, and for the microphone PortAudio (brew install portaudio)
    local python=$HOME_DIR/venv/bin/python model=$HOME_DIR/vosk-model-small-de-0.15
    voice_setup
    case " $* " in *" --say "*) ;; *)
        local brew=/opt/homebrew/opt/portaudio
        CFLAGS="-I$brew/include" LDFLAGS="-L$brew/lib" uv pip install -q --python "$python" pyaudio==0.2.14 ;;
    esac
    start
    cd "$REPO"
    "$python" -m spikes.microduck.voice --run "$RUN" --model "$model" "$@"
}

case ${1:-} in
    setup) if [ "${2:-}" = --voice ]; then voice_setup; else setup "${2:-}"; fi ;;
    start) start "${2:-}" ;;
    stop) stop ;;
    voice) shift; voice "$@" ;;
    shadow) shift; shadow "$@" ;;
    *) sed -n '2,15s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac
