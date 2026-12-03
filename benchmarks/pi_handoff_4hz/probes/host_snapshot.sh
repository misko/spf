#!/usr/bin/env bash
set -euo pipefail
bundle="$(cd -- "$(dirname -- "$0")/.." && pwd)"
date -Is
uptime
nproc
free -m
df -h /home/pi /dev/shm
cat /sys/class/thermal/thermal_zone0/temp /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq \
    /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
vcgencmd get_throttled
lsblk -o NAME,SIZE,TYPE,MOUNTPOINTS
for path in "$bundle/../2026_11_28_fp32_paired_100k/input/capture.zarr/data.mdb" "$bundle/results"; do
    resolved=$(realpath -- "$path")
    printf '%s\n' "$resolved"
    findmnt -T "$resolved" -o TARGET,SOURCE,FSTYPE,OPTIONS
done
for device_type in /sys/block/mmcblk*/device/type; do
    printf '%s %s\n' "$device_type" "$(cat -- "$device_type")"
done
ps -eo pid,ppid,ni,pcpu,pmem,comm,args --sort=-pcpu | sed -n '1,30p'
lsusb -t
