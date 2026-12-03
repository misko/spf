"""Reclaim unused glibc pages after every 64 measured PF completions."""

import ctypes
from pathlib import Path
from time import monotonic_ns


TRIM_INTERVAL = 64


def anonymous_rss_kib():
    with Path("/proc/self/status").open() as status:
        for line in status:
            if line.startswith("RssAnon:"):
                return int(line.split()[1])
    raise RuntimeError("Missing process RssAnon")


class PeriodicTrim:
    def __init__(self, interval=TRIM_INTERVAL):
        self.interval = interval
        self.trim = ctypes.CDLL(None).malloc_trim
        self.trim.argtypes = (ctypes.c_size_t,)
        self.trim.restype = ctypes.c_int

    def after_completion(self, completed):
        if completed == 0 or completed % self.interval:
            return None
        policy_start_ns = monotonic_ns()
        rss_before = anonymous_rss_kib()
        trim_begin_ns = monotonic_ns()
        result = self.trim(0)
        trim_end_ns = monotonic_ns()
        rss_after = anonymous_rss_kib()
        policy_end_ns = monotonic_ns()
        return dict(
            completed_pairs=completed, policy_start_ns=policy_start_ns, policy_end_ns=policy_end_ns,
            trim_begin_ns=trim_begin_ns, trim_end_ns=trim_end_ns, trim_ns=trim_end_ns - trim_begin_ns,
            policy_ns=policy_end_ns - policy_start_ns, result=result,
            rss_anon_before_kib=rss_before, rss_anon_after_kib=rss_after,
        )


def trimmed_window(window_type, policy):
    class Window(window_type):
        trim_calls = 0
        trim_max_policy_ns = 0

        def complete(self, pair):
            # The ordinary completion logs processing_done and frees the pair
            # under its Condition. Run native reclaim after that lock releases.
            super().complete(pair)
            if self.name != "measured":
                return
            report = policy.after_completion(self.completed)
            if report is not None:
                self.trim_calls += 1
                self.trim_max_policy_ns = max(self.trim_max_policy_ns, report["policy_ns"])
                pair.gate.emit("allocator_trim", at_ns=report["policy_end_ns"], frame=pair.frame, **report)

        def summary(self):
            return dict(super().summary(), allocator_trim=dict(
                interval_completed_pairs=policy.interval, calls=self.trim_calls,
                max_policy_ns=self.trim_max_policy_ns,
            ))

    return Window


def main():
    from run_capacity3 import load_runner

    base = load_runner()
    options, _ = base.parse_options()
    if options.mode != "pf" or options.record or options.describe:
        raise SystemExit("Periodic trim requires live PF mode with recording off")
    base.PAIR_CAPACITY = 2
    policy = PeriodicTrim()
    original_window_type = base.window_type

    def window_type(*args, **kwargs):
        return trimmed_window(original_window_type(*args, **kwargs), policy)

    class Evidence(base.Evidence):
        def emit(self, event, **details):
            if event == "run_start":
                details.update(allocator_trim_interval_completed_pairs=policy.interval)
            super().emit(event, **details)

    base.window_type = window_type
    base.Evidence = Evidence
    base.main()


if __name__ == "__main__":
    main()
