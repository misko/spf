"""Pace live admission while one captured pair is processed."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from queue import SimpleQueue
from threading import Event, Lock, Thread
from time import monotonic_ns


PERIOD_NS = 250_000_000


@contextmanager
def scheduled_pairs(
    source,
    stop_event,
    *,
    first_index,
    limit,
    expire_ready=False,
    on_release=None,
    on_summary=None,
):
    """Yield admitted pairs and drain the capture worker before releasing the source."""
    pending = SimpleQueue()
    cancelled = Event()
    lock = Lock()
    counts = Counter()
    acquiring = False
    occupied = 0

    def capture(index, due):
        nonlocal acquiring
        try:
            pair = replace(
                source.capture(index),
                scheduled_monotonic_ns=due,
                ready_monotonic_ns=monotonic_ns(),
            )
            with lock:
                acquiring = False
            pending.put(pair)
        except BaseException as error:
            cancelled.set()
            pending.put(error)

    def offer():
        nonlocal acquiring, occupied
        tick = 0
        start = monotonic_ns()
        try:
            with ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="pi-pair-capture"
            ) as executor:
                while not cancelled.is_set():
                    due = start + tick * PERIOD_NS
                    if (
                        stop_event.wait(max(0, (due - monotonic_ns()) / 1e9))
                        or cancelled.is_set()
                    ):
                        break

                    # A delayed wakeup cannot dispatch a burst of old opportunities.
                    current = max(tick, (monotonic_ns() - start) // PERIOD_NS)
                    due = start + current * PERIOD_NS
                    with lock:
                        if limit is not None and counts["completed"] == limit:
                            break
                        counts["expired_offer"] += current - tick
                        if acquiring:
                            counts["acquisition_busy"] += 1
                        elif occupied >= 2:
                            counts["downstream_full"] += 1
                        elif limit is not None and counts["completed"] + occupied >= limit:
                            counts["completion_limit_reserved"] += 1
                        else:
                            occupied += 1
                            acquiring = True
                            counts["admitted"] += 1
                            executor.submit(capture, first_index + current, due)
                    tick = current + 1
        except BaseException as error:
            pending.put(error)
        finally:
            pending.put(None)

    def receive():
        nonlocal occupied
        while (item := pending.get()) is not None:
            if isinstance(item, BaseException):
                raise item
            if expire_ready and monotonic_ns() - item.ready_monotonic_ns >= PERIOD_NS:
                with lock:
                    occupied -= 1
                    counts["expired_ready"] += 1
                continue
            try:
                yield item
            except BaseException:
                with lock:
                    occupied -= 1
                raise
            with lock:
                occupied -= 1
                counts["completed"] += 1
                done = counts["completed"] == limit
            if on_release is not None:
                on_release()
            if done:
                return

    worker = Thread(target=offer, name="pi-admission")
    pairs = receive()
    worker.start()
    try:
        yield pairs
    finally:
        cancelled.set()
        pairs.close()
        worker.join()
        if on_summary is not None:
            on_summary(dict(counts))
