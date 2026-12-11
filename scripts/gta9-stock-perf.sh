#!/system/bin/sh
# GTA9 stock One UI runtime performance push (SM-X115 gta9 / SM-X110 gta9wifi, MT8781).
#
# Temp-root friendly by construction:
#   * writes ONLY runtime kernel sysfs: cpufreq scaling_max_freq (+ optional
#     governor), Mali devfreq min_freq/max_freq, and the two GED custom-boost
#     lock nodes. Never /system, /vendor, or any partition; nothing persists.
#   * reboot returns stock One UI exactly. `--restore` also writes back the
#     stock governor/ceiling/floor captured on the first run.
# Values are the ones already proven on this tablet in guest_start.sh
# (4552-4581, 4617-4627): CPU ceiling = vendor hardware max (policy0 2.0 GHz,
# policy6 2.2 GHz, read from cpuinfo_max_freq, never hardcoded as an
# overclock); Mali-G57 ceiling = highest entry in available_frequencies
# (1100 MHz), floor = smallest table entry >= 700 MHz with GED scaling from
# there (390 MHz vendor idle while battery saver is on). The Mali governor
# stays "dummy"/GED: simple_ondemand's load node reads empty on this SoC.
#
# Usage (needs root):
#   su -c 'sh gta9-stock-perf.sh'                ceilings + GPU floor, governor untouched
#   su -c 'sh gta9-stock-perf.sh performance'    same, plus pin governor=performance
#   GTA9_PERF_LOOP=1 su -c 'sh .../gta9-stock-perf.sh'
#                                                detached 10 s loop re-asserting the GPU
#                                                floor + GED locks (hyper-service rewrites them)
#   su -c 'sh gta9-stock-perf.sh restore'        stop loop, write captured stock values back
#   GTA9_PERF_DRYRUN=1 sh gta9-stock-perf.sh     print what would be written, write nothing
#
# Governor note: the default leaves schedutil in charge, so clocks drop at
# idle (no heat/battery cost at rest). `performance` pins every core at its
# ceiling permanently: snappier under bursty load, hotter and thirstier, and
# Samsung's thermal framework will still cap scaling_max_freq when hot.

STATE="${GTA9_PERF_STATE:-/data/local/tmp/gta9-stock-perf.state}"
LOOPPID="${GTA9_PERF_STATE:-/data/local/tmp/gta9-stock-perf.state}.looppid"
GPU=/sys/class/devfreq/13000000.mali
GED_BOOST=/sys/kernel/ged/hal/custom_boost_gpu_freq
GED_UPBOUND=/sys/kernel/ged/hal/custom_upbound_gpu_freq
MODE="${1:-apply}"
DRY="${GTA9_PERF_DRYRUN:-}"

wr() { # wr <file> <value>
    if [ -n "$DRY" ]; then
        echo "would: echo $2 > $1"
    else
        echo "$2" > "$1" 2>/dev/null || true
    fi
}

gpu_floor() {
    # Smallest available_frequencies entry >= 700 MHz, else the table maximum.
    _avail=$(tr ' ' '\n' < "$GPU/available_frequencies" 2>/dev/null | sort -n)
    _f=$(echo "$_avail" | awk '$1 >= 700000000 { print; exit }')
    [ -z "$_f" ] && _f=$(echo "$_avail" | tail -n 1)
    # Honour the user's own battery-saver choice: vendor idle floor.
    if [ -z "$DRY" ]; then
        _lp=$(timeout 3 settings get global low_power 2>/dev/null)
        [ "$_lp" = "1" ] && _f=390000000
    fi
    echo "${_f:-700000000}"
}

gpu_ceiling() {
    tr ' ' '\n' < "$GPU/available_frequencies" 2>/dev/null | sort -n | tail -n 1
}

capture_stock() {
    [ -n "$DRY" ] && return 0
    [ -s "$STATE" ] && return 0
    {
        for _p in /sys/devices/system/cpu/cpufreq/policy*; do
            [ -d "$_p" ] || continue
            echo "cpu $_p $(cat "$_p/scaling_governor" 2>/dev/null) $(cat "$_p/scaling_max_freq" 2>/dev/null) $(cat "$_p/scaling_min_freq" 2>/dev/null)"
        done
        echo "gpu $GPU $(cat "$GPU/min_freq" 2>/dev/null) $(cat "$GPU/max_freq" 2>/dev/null)"
    } > "$STATE" 2>/dev/null || true
}

apply() {
    capture_stock
    for _p in /sys/devices/system/cpu/cpufreq/policy*; do
        [ -d "$_p" ] || continue
        _hw=$(cat "$_p/cpuinfo_max_freq" 2>/dev/null)
        # Ceiling only: vendor hardware max from the kernel, no overclock.
        [ -n "$_hw" ] && wr "$_p/scaling_max_freq" "$_hw"
        if [ "$MODE" = "performance" ]; then
            case " $(cat "$_p/scaling_available_governors" 2>/dev/null) " in
                *" performance "*) wr "$_p/scaling_governor" performance ;;
                *) echo "gta9-stock-perf: $_p has no performance governor, left unchanged" ;;
            esac
        fi
    done
    if [ -r "$GPU/available_frequencies" ]; then
        _gmax=$(gpu_ceiling)
        [ -n "$_gmax" ] && wr "$GPU/max_freq" "$_gmax"
        wr "$GPU/min_freq" "$(gpu_floor)"
        # Clear hyper-service's GED boost locks, as in guest_start.sh.
        [ -w "$GED_BOOST" ] && wr "$GED_BOOST" 0
        [ -w "$GED_UPBOUND" ] && wr "$GED_UPBOUND" 0
    else
        echo "gta9-stock-perf: $GPU not found (not an MT8781 Mali tablet?), CPU only"
    fi
}

reassert_gpu() {
    [ -r "$GPU/available_frequencies" ] || return 0
    _g=$(gpu_floor)
    _m=$(cat "$GPU/min_freq" 2>/dev/null)
    [ "$_m" != "$_g" ] && wr "$GPU/min_freq" "$_g"
    for _n in "$GED_BOOST" "$GED_UPBOUND"; do
        [ -w "$_n" ] || continue
        _v=$(head -1 "$_n" 2>/dev/null | tr -d ' \n')
        [ "${_v:-0}" != "0" ] && wr "$_n" 0
    done
}

report() {
    echo "--- cpufreq (governor cur/max/hw kHz) ---"
    for _p in /sys/devices/system/cpu/cpufreq/policy*; do
        [ -d "$_p" ] || continue
        echo "${_p##*/} $(cat "$_p/scaling_governor" 2>/dev/null) $(cat "$_p/scaling_cur_freq" 2>/dev/null)/$(cat "$_p/scaling_max_freq" 2>/dev/null)/$(cat "$_p/cpuinfo_max_freq" 2>/dev/null)"
    done
    echo "--- Mali devfreq (min/cur/max Hz) ---"
    echo "$GPU $(cat "$GPU/min_freq" 2>/dev/null)/$(cat "$GPU/cur_freq" 2>/dev/null)/$(cat "$GPU/max_freq" 2>/dev/null) governor=$(cat "$GPU/governor" 2>/dev/null)"
}

stop_loop() {
    if [ -f "$LOOPPID" ]; then
        _pid=$(cat "$LOOPPID" 2>/dev/null)
        [ -n "$_pid" ] && kill "$_pid" 2>/dev/null || true
        rm -f "$LOOPPID"
    fi
}

restore() {
    stop_loop
    if [ -z "$DRY" ] && [ ! -s "$STATE" ]; then
        echo "gta9-stock-perf: no captured stock state at $STATE; reboot returns stock"
        return 0
    fi
    while read -r _kind _path _a _b _c; do
        case "$_kind" in
            cpu)
                [ -n "$_a" ] && wr "$_path/scaling_governor" "$_a"
                [ -n "$_b" ] && wr "$_path/scaling_max_freq" "$_b"
                [ -n "$_c" ] && wr "$_path/scaling_min_freq" "$_c"
                ;;
            gpu)
                [ -n "$_a" ] && wr "$_path/min_freq" "$_a"
                [ -n "$_b" ] && wr "$_path/max_freq" "$_b"
                ;;
        esac
    done <<EOF
$(cat "$STATE" 2>/dev/null)
EOF
    echo "gta9-stock-perf: stock values restored (governor/ceilings/floor)"
}

case "$MODE" in
    restore)
        restore
        ;;
    loop-internal)
        while true; do
            sleep 10
            reassert_gpu
        done
        ;;
    apply|performance)
        apply
        if [ -z "$DRY" ] && [ "${GTA9_PERF_LOOP:-}" = "1" ]; then
            stop_loop
            nohup sh "$0" loop-internal >/dev/null 2>&1 &
            echo $! > "$LOOPPID"
            echo "gta9-stock-perf: GPU floor loop started (pid $(cat "$LOOPPID" 2>/dev/null))"
        fi
        ;;
    *)
        echo "usage: $0 [performance|restore]" >&2
        exit 2
        ;;
esac

[ -z "$DRY" ] && report
exit 0
