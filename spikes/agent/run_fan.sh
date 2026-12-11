#!/bin/bash
# Re-run of the Pi benchmarks with the fan (2026-12-11). Expects in $B: src/ (a copy of
# this checkout), ggml-small.bin and the round 5c .litertlm. Results in $B/results-fan.
set -u
B=/mnt/picrawler-data/bench
R=$B/results-fan
mkdir -p $R
SRC=$B/src
LIMITS="sudo systemd-run --quiet --scope -p CPUQuota=300% --nice=10 --uid=crawler --gid=crawler"
PY="env PICRAWLER_SRC=$SRC /opt/picrawler/venv/bin/python"
VPID=$(systemctl show -p MainPID --value picrawler-vision)
FAN=$(grep -l pwmfan /sys/class/hwmon/hwmon*/name | xargs dirname)
mkdir -p /tmp/fg5c-cache && chmod 777 /tmp/fg5c-cache

# thermal log: time, temp, throttled, fan rpm, pwm, arm freq
( while true; do
    echo "$(date +%s),$(vcgencmd measure_temp | tr -dc '0-9.'),$(vcgencmd get_throttled | cut -d= -f2),$(cat $FAN/fan1_input),$(cat $FAN/pwm1),$(vcgencmd measure_clock arm | cut -d= -f2)"
    sleep 2
  done ) > $R/thermal.csv &
TPID=$!
mark() { echo "$(date +%s) $1" >> $R/phases.txt; echo "== $(date +%T) $1"; }

mark gemma-start
$LIMITS $PY $SRC/spikes/agent/bench_agent.py --vision-pid $VPID --label "unit limits, fan" > $R/gemma-unit.json 2> $R/gemma-unit.log
mark gemma-end

mark fg5c-start
$LIMITS $PY $SRC/spikes/functiongemma/bench_brain.py --model $B/picrawler-functiongemma_q8_ekv1536.litertlm \
  --cache-dir /tmp/fg5c-cache --missions > $R/fg5c-missions.json 2> $R/fg5c-missions.log
mark fg5c-end

mark asr-start
sudo -u crawler nice -n 10 /opt/picrawler/whisper.cpp/build/bin/whisper-server \
  -m $B/ggml-small.bin -l de -t 3 --host 127.0.0.1 --port 8092 > $R/whisper-small.log 2>&1 &
sleep 20
sudo -u crawler $PY $SRC/spikes/agent/bench_asr.py --noise-db 30 --noise-db 20 \
  --server base=http://127.0.0.1:8082/inference --server small=http://127.0.0.1:8092/inference > $R/asr.jsonl 2> $R/asr.log
sudo pkill -u crawler -f "whisper-server.*8092"
mark asr-end

sleep 30
kill $TPID
mark done
