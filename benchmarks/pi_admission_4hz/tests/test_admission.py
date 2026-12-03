"""Exercise the 4 Hz admission controller with two synthetic receivers."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Barrier, Event, current_thread
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "probes"))
import admission


NANOSECONDS = 1_000_000_000
PERIOD_NS = 100_000_000


class Receiver:
    def __init__(self, index, work):
        self.identity = {"serial": f"fake-{index}"}
        self.calls = []
        self.work = work

    def capture(self):
        start_ns = time.monotonic_ns()
        self.calls.append(start_ns)
        self.work(len(self.calls))
        return object(), dict(
            start_ns=start_ns, refill_ns=time.monotonic_ns(),
            iq_sha256=f"{self.identity['serial']}/{len(self.calls)}",
            complex64_bytes=512, transport_iq_bytes=256,
        )


def capture_ids(events, event):
    return [entry["capture_id"] for entry in events if entry["event"] == event]


class AdmissionTest(unittest.TestCase):
    def setUp(self):
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.addCleanup(self.executor.shutdown, cancel_futures=True)

    def start_window(self, work=lambda _count: None, **kwargs):
        receivers = [Receiver(index, work) for index in range(2)]
        window = admission.Window("measured", receivers, self.executor, period_ns=PERIOD_NS, **kwargs)
        window.start()
        self.addCleanup(window.close)
        return window, receivers

    def test_pair_prefetch_overlaps_processing_and_skips_before_calls(self):
        window, receivers = self.start_window(ticks=5)
        first_pair = window.claim(frame=0)
        self.assertEqual(first_pair.capture_id, "measured:0")
        # A blocked consumer retains the processing pair. The next pair can
        # finish capture, but a ready pending pair keeps all later ticks busy.
        window.clock.join(timeout=2)
        self.assertFalse(window.clock.is_alive())
        self.assertEqual([len(receiver.calls) for receiver in receivers], [2, 2])
        self.assertEqual([row["outcome"] for row in window.opportunities],
                         ["admitted", "admitted", "busy", "busy", "busy"])
        self.assertEqual(window.opportunities[1]["processing_capture_id"], first_pair.capture_id)
        self.assertEqual(window.opportunities[4]["pending_capture_id"], "measured:1")
        self.assertEqual(window.opportunities[4]["pending_state"], "ready")
        self.assertEqual(capture_ids(window.events, "capture_call"),
                         ["measured:0", "measured:0", "measured:1", "measured:1"])

        window.complete(first_pair)
        self.assertIsNone(window.claim(frame=1))
        self.assertEqual(capture_ids(window.events, "ready_expired"), ["measured:1"])
        self.assertEqual(window.summary()["admitted"], 2)
        self.assertEqual(window.summary()["completed"], 1)
        self.assertEqual(window.summary()["expired_ready"], 1)

    def test_ready_expiry_leaves_next_processing_index_contiguous(self):
        window, _ = self.start_window(ticks=8)
        first_pair = window.claim(frame=0)
        hold_until = window.start_ns + 3 * PERIOD_NS + PERIOD_NS // 4
        time.sleep(max(0, (hold_until - time.monotonic_ns()) / NANOSECONDS))
        window.complete(first_pair)
        next_pair = window.claim(frame=1)
        self.assertGreaterEqual(next_pair.tick, 4)
        self.assertEqual(next_pair.frame, 1)
        self.assertEqual(capture_ids(window.events, "ready_expired"), ["measured:1"])
        claims = [event["frame"] for event in window.events if event["event"] == "claim"]
        self.assertEqual(claims, [0, 1])
        window.complete(next_pair)

    def test_clock_marks_late_ticks_without_dispatching_them(self):
        jumped = Event()
        main_thread = current_thread()

        def late_clock():
            if current_thread() is not main_thread:
                jumped.set()
            offset = 3 * PERIOD_NS if jumped.is_set() else 0
            return time.monotonic_ns() + offset

        window, receivers = self.start_window(ticks=4, now=late_clock)
        pair = window.claim(frame=0)
        self.assertEqual(pair.capture_id, "measured:3")
        self.assertTrue(pair.due_ns <= pair.dispatch_ns < pair.due_ns + PERIOD_NS)
        window.complete(pair)
        self.assertIsNone(window.claim(frame=1))
        self.assertEqual([row["outcome"] for row in window.opportunities],
                         ["expired", "expired", "expired", "admitted"])
        self.assertEqual([len(receiver.calls) for receiver in receivers], [1, 1])

    def test_last_accepted_pair_drains_after_opportunities_close(self):
        return_iq = Event()
        self.addCleanup(return_iq.set)
        window, receivers = self.start_window(lambda _count: return_iq.wait(2), ticks=1)
        window.clock.join(timeout=2)
        self.assertFalse(window.clock.is_alive())
        self.assertEqual(len(window.opportunities), 1)
        self.assertEqual([len(receiver.calls) for receiver in receivers], [1, 1])
        return_iq.set()
        pair = window.claim(frame=8)
        self.assertGreater(pair.capture_ready_ns, window.summary()["end_ns"])
        self.assertEqual(pair.frame, 8)
        window.complete(pair)
        self.assertIsNone(window.claim(frame=9))
        self.assertGreater(window.summary()["drain_ns"], 0)
        self.assertEqual(len(window.opportunities), 1)

    def test_warmup_has_accepted_target_and_preserves_aged_ready_pair(self):
        window, receivers = self.start_window(target_admissions=2)
        first_pair = window.claim(frame=0)
        window.clock.join(timeout=2)
        self.assertFalse(window.clock.is_alive())
        time.sleep(PERIOD_NS / NANOSECONDS * 2)
        window.complete(first_pair)
        second_pair = window.claim(frame=1)
        self.assertGreaterEqual(second_pair.claim_ns - second_pair.capture_ready_ns, PERIOD_NS)
        window.complete(second_pair)
        self.assertIsNone(window.claim(frame=2))
        self.assertEqual(window.summary()["admitted"], 2)
        self.assertEqual(window.summary()["completed"], 2)
        self.assertEqual([len(receiver.calls) for receiver in receivers], [2, 2])

    def test_partial_error_aborts_without_retry_or_half_pair(self):
        call_barrier = Barrier(2)
        return_after_abort = Event()
        self.addCleanup(return_after_abort.set)

        def work(_count):
            if call_barrier.wait(timeout=2) == 0:
                raise OSError("synthetic receive failure")
            return_after_abort.wait(timeout=2)

        window, receivers = self.start_window(work, ticks=10)
        with self.assertRaisesRegex(OSError, "synthetic receive failure"):
            window.claim(frame=0)
        self.assertEqual(capture_ids(window.events, "capture_return"), [])
        return_after_abort.set()
        window.close()
        self.assertEqual([len(receiver.calls) for receiver in receivers], [1, 1])
        self.assertEqual(capture_ids(window.events, "capture_error"), ["measured:0"])
        self.assertEqual(capture_ids(window.events, "capture_return"), ["measured:0"])
        self.assertEqual(capture_ids(window.events, "pair_ready"), [])
        self.assertEqual(capture_ids(window.events, "claim"), [])
        self.assertEqual(window.summary()["admitted"], 1)
        self.assertEqual(window.summary()["completed"], 0)
        self.assertEqual(window.summary()["opportunity_count"], 1)

    def test_unreturned_capture_fails_bounded_drain(self):
        release = Event()
        self.addCleanup(release.set)
        with patch.object(admission, "DRAIN_TIMEOUT_NS", PERIOD_NS):
            window, _ = self.start_window(lambda _count: release.wait(2), ticks=1)
            with self.assertRaisesRegex(TimeoutError, "did not drain"):
                window.claim(frame=0)
        release.set()
        window.close()
        self.assertIsNone(window.summary()["drained_ns"])
        self.assertEqual(capture_ids(window.events, "claim"), [])


if __name__ == "__main__":
    unittest.main()
