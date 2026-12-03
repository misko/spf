"""Watch Pi memory and temperature during a benchmark process tree."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import subprocess
import time


RSS_LIMIT_KIB = 3 * 1024 * 1024
MIN_AVAILABLE_KIB = 640 * 1024


def processes(root):
    rows = subprocess.check_output(("ps", "-eo", "pid=,ppid=,pgid=,rss="), text=True)
    active = {root}
    entries = [tuple(map(int, line.split())) for line in rows.splitlines()]
    while True:
        descendants = {pid for pid, ppid, _, _ in entries if ppid in active}
        if descendants <= active:
            break
        active.update(descendants)
    return {pid: (pgid, rss) for pid, _, pgid, rss in entries if pid in active}


def meminfo():
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in {"MemAvailable", "SwapFree"}:
            values[key] = int(value.split()[0])
    return values


def send(groups, sig):
    for group in groups - {os.getpgrp()}:
        try:
            os.killpg(group, sig)
        except ProcessLookupError:
            pass


def stop(job, tree):
    groups = {pgid for pgid, _ in tree.values()} | {job.pid}
    send(groups, signal.SIGTERM)
    try:
        job.wait(timeout=20)
    except subprocess.TimeoutExpired:
        groups.update(pgid for pgid, _ in processes(job.pid).values())
    send(groups, signal.SIGKILL)
    job.wait(timeout=3)


def interrupt(signum, _frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timespan", type=int, required=True)
    parser.add_argument("--monitor", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if os.getpriority(os.PRIO_PROCESS, 0) != 19:
        raise RuntimeError("Use nice +19")
    with args.log.open("x", buffering=1) as log, args.monitor.open("x", buffering=1) as monitor:
        monitor.write("utc\tmonotonic_ns\trss_sum_kib\tmem_available_kib\tswap_free_kib\t"
                      "temp_milli_c\tarm_clock_hz\tthrottled\tpid_rss_kib\tload_1m\t"
                      "read_bytes\twrite_bytes\tmain_cpu_ticks\tclock_ticks_per_second\n")
        job = subprocess.Popen(args.command[1:], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + args.timespan
        stopping_signals = (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)
        try:
            for signum in stopping_signals:
                signal.signal(signum, interrupt)
            while job.poll() is None:
                tree = processes(job.pid)
                mem = meminfo()
                temp = Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()
                throttle = subprocess.check_output(("vcgencmd", "get_throttled"), text=True, timeout=3).strip()
                arm_clock = int(subprocess.check_output(("vcgencmd", "measure_clock", "arm"), text=True, timeout=3).strip().split("=")[1])
                total = sum(rss for _, rss in tree.values())
                process_rss = ",".join(f"{pid}:{rss}" for pid, (_, rss) in tree.items())
                load = Path("/proc/loadavg").read_text().split()[0]
                try:
                    io = dict(line.split(":", 1) for line in Path(f"/proc/{job.pid}/io").read_text().splitlines())
                except (FileNotFoundError, PermissionError):
                    io = {}
                try:
                    stat = Path(f"/proc/{job.pid}/stat").read_text().rsplit(")", 1)[1].split()
                    cpu_ticks = int(stat[11]) + int(stat[12])
                except FileNotFoundError:
                    cpu_ticks = -1
                values = (datetime.now(timezone.utc).isoformat(), time.monotonic_ns(), total, mem["MemAvailable"],
                          mem["SwapFree"], temp, arm_clock, throttle, process_rss, load,
                          int(io.get("read_bytes", -1)), int(io.get("write_bytes", -1)),
                          cpu_ticks, os.sysconf("SC_CLK_TCK"))
                monitor.write("\t".join(map(str, values)) + "\n")
                limits = (
                    (total >= RSS_LIMIT_KIB, "process-tree RSS reached 3 GiB", 125),
                    (mem["MemAvailable"] < MIN_AVAILABLE_KIB, "less than 640 MiB available on host", 125),
                    (time.monotonic() >= deadline, "job deadline exceeded", 124),
                )
                for crossed, reason, status in limits:
                    if crossed:
                        log.write(f"Watchdog stopped benchmark: {reason}\n")
                        raise SystemExit(status)
                time.sleep(2)
        finally:
            for signum in stopping_signals:
                signal.signal(signum, signal.SIG_IGN)
            if job.poll() is None:
                stop(job, processes(job.pid))
    raise SystemExit(job.returncode)


if __name__ == "__main__":
    main()
