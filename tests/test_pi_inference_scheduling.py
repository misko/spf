from dataclasses import dataclass
from threading import Event
from time import sleep

from spf.pi_inference import scheduling


@dataclass(frozen=True)
class Pair:
    index: int
    scheduled_monotonic_ns: int | None = None
    ready_monotonic_ns: int | None = None


def test_busy_capture_skips_timed_offers(monkeypatch):
    monkeypatch.setattr(scheduling, "PERIOD_NS", 20_000_000)
    captured = []
    summaries = []

    class Source:
        def capture(self, index):
            captured.append(index)
            if len(captured) == 1:
                sleep(0.10)
            return Pair(index)

    with scheduling.scheduled_pairs(
        Source(), Event(), first_index=10, limit=2, on_summary=summaries.append
    ) as pairs:
        completed = list(pairs)

    assert [pair.index for pair in completed] == captured
    assert len(completed) == 2
    assert captured[1] - captured[0] >= 4
    assert summaries[0]["acquisition_busy"] > 0
    assert summaries[0]["completed"] == 2


def test_expired_ready_pair_is_replaced_before_completion_limit(monkeypatch):
    monkeypatch.setattr(scheduling, "PERIOD_NS", 20_000_000)
    captured = []
    summaries = []
    released = []
    second_capture = Event()

    class Source:
        def capture(self, index):
            captured.append(index)
            if len(captured) == 2:
                second_capture.set()
            return Pair(index)

    with scheduling.scheduled_pairs(
        Source(),
        Event(),
        first_index=0,
        limit=2,
        expire_ready=True,
        on_release=lambda: released.append(True),
        on_summary=summaries.append,
    ) as pairs:
        first = next(pairs)
        assert second_capture.wait(2)
        sleep(0.10)
        last = next(pairs)
        assert list(pairs) == []

    assert captured == [first.index, captured[1], last.index]
    assert captured[0] < captured[1] < captured[2]
    assert summaries[0]["expired_ready"] == 1
    assert summaries[0]["completed"] == 2
    assert released == [True, True]


def test_stop_drains_work_already_in_capture(monkeypatch):
    monkeypatch.setattr(scheduling, "PERIOD_NS", 20_000_000)
    stop = Event()
    entered = Event()
    unblock = Event()
    captured = []

    class Source:
        def capture(self, index):
            captured.append(index)
            entered.set()
            assert unblock.wait(2)
            return Pair(index)

    with scheduling.scheduled_pairs(Source(), stop, first_index=0, limit=None) as pairs:
        assert entered.wait(2)
        stop.set()
        unblock.set()
        completed = list(pairs)

    assert len(completed) == 1
    assert [pair.index for pair in completed] == captured
