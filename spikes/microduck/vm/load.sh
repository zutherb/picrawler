#!/bin/sh
# Runs inside the VM (vm.sh status): memory, and CPU time as shares of the slowed-down cores.
# From the cgroups: /proc/stat counts by the timer tick, which the slow-down distorts.
P=/sys/module/slowcpu/parameters
run=$(cat $P/run_us 2>/dev/null || echo 0) period=$(cat $P/period_us 2>/dev/null || echo 2000)
if [ "$run" -lt 10 ] || [ "$run" -ge "$period" ]; then run=$period; fi
used() {
    for f in /sys/fs/cgroup/system.slice/*.service/cpu.stat /sys/fs/cgroup/picrawler.slice/*.service/cpu.stat; do
        [ -f "$f" ] && awk -v n="$(basename "$(dirname "$f")" .service)" '$1 == "usage_usec" {print n, $2}' "$f"
    done
}
before=$(used); start=$(cut -d' ' -f1 /proc/uptime)
sleep 4
after=$(used); end=$(cut -d' ' -f1 /proc/uptime)
robotctl health | sed -n '1,4p'
free -m | awk 'NR == 2 {printf "memory    %d of %d MB in use, %d MB available\n", $3, $2, $7}'
echo "cpu       100% = one core of the duck, it has $(nproc); cores run $run of every $period us"
{ echo "$before"; echo "$after"; } | awk -v s="$start" -v e="$end" -v run="$run" -v period="$period" '
    BEGIN {wall = (e - s) * 1e6 * run / period}
    $1 in first {p = 100 * ($2 - first[$1]) / wall; all += p; if (p >= 1) printf "%6.0f%%  %s\n", p, $1; next}
    {first[$1] = $2}
    END {printf "%6.0f%%  all services\n", all}' | sort -rn
