"""Paired capture admission against an absolute monotonic opportunity clock."""

from concurrent.futures import CancelledError, wait
from dataclasses import dataclass, field
from threading import Condition, Event, Thread
from time import monotonic_ns
from typing import Literal


PERIOD_NS = 250_000_000
CAPTURE_TIMEOUT_NS = 8_000_000_000
DRAIN_TIMEOUT_NS = 12_000_000_000


@dataclass
class Pair:
    capture_id: str
    tick: int
    due_ns: int
    dispatch_ns: int
    state: Literal["reserved", "capturing", "ready"] = "reserved"
    results: dict = field(default_factory=dict)
    capture_ready_ns: int | None = None
    claim_ns: int | None = None
    frame: int | None = None


class Window:
    def __init__(self, name, receivers, executor, *, ticks=None, target_admissions=None,
                 period_ns=PERIOD_NS, now=monotonic_ns):
        if len(receivers) != 2 or (ticks is None) == (target_admissions is None):
            raise ValueError("Two receivers and exactly one window limit are required")
        self.name = name
        self.receivers = receivers
        self.executor = executor
        self.ticks = ticks
        self.target_admissions = target_admissions
        self.period_ns = period_ns
        self.now = now
        self.condition = Condition()
        self.stop = Event()
        self.clock = Thread(target=self._run_clock, name=f"opportunities-{name}", daemon=True)
        self.opportunities = []
        self.events = []
        self.jobs = set()
        self.pending = None
        self.processing = None
        self.error = None
        self.closed = False
        self.admitted = 0
        self.expired_ready = 0
        self.claimed = 0
        self.completed = 0
        self.end_ns = None
        self.clock_closed_ns = None
        self.drained_ns = None

    def start(self):
        self.start_ns = self.now()
        if self.ticks is not None:
            self.end_ns = self.start_ns + self.ticks * self.period_ns
        self.clock.start()

    def _state(self):
        return {
            "pending_capture_id": self.pending.capture_id if self.pending else None,
            "pending_state": self.pending.state if self.pending else None,
            "processing_capture_id": self.processing.capture_id if self.processing else None,
        }

    def _event(self, event, pair=None, *, at_ns=None, **details):
        self.events.append(dict(
            epoch=self.name, seq=len(self.events), event=event,
            at_ns=self.now() if at_ns is None else at_ns,
            capture_id=pair.capture_id if pair else None, **self._state(), **details,
        ))

    def _fail(self, error):
        if self.error is None:
            self.error = error
            self._event("aborted", error=repr(error))
        self.stop.set()
        self.condition.notify_all()

    def _radio(self, pair, ridx):
        with self.condition:
            if self.stop.is_set():
                raise CancelledError()
            if self.pending is not pair:
                raise RuntimeError("Receiver call without a pending pair reservation")
            pair.state = "capturing"
            self._event("capture_call", pair, receiver=ridx,
                        serial=self.receivers[ridx].identity["serial"])
        return self.receivers[ridx].capture()

    def _radio_done(self, pair, ridx, future):
        with self.condition:
            self.jobs.discard(future)
            try:
                snapshot, metadata = future.result()
                timing = dict(
                    receiver_start_ns=metadata["start_ns"], refill_ns=metadata["refill_ns"],
                    iq_sha256=metadata["iq_sha256"], complex64_bytes=metadata["complex64_bytes"],
                    transport_iq_bytes=metadata["transport_iq_bytes"],
                )
            except BaseException as error:
                self._event("capture_error", pair, receiver=ridx, error=repr(error))
                self._fail(error)
                return

            self._event("capture_return", pair, receiver=ridx, **timing)
            if self.error is not None:
                return
            pair.results[ridx] = (snapshot, metadata)
            if len(pair.results) == 2:
                pair.state = "ready"
                pair.capture_ready_ns = self.now()
                self._event("pair_ready", pair, at_ns=pair.capture_ready_ns)
                self.condition.notify_all()

    def _run_clock(self):
        try:
            self._run_opportunities()
        except BaseException as error:
            with self.condition:
                self._fail(error)

    def _run_opportunities(self):
        tick = 0
        while self.ticks is None or tick < self.ticks:
            due = self.start_ns + tick * self.period_ns
            expires = due + self.period_ns
            # A delayed clock may log several expired ticks, with zero capture calls.
            while True:
                remaining = (due - self.now()) / 1e9
                if remaining <= 0:
                    break
                if self.stop.wait(remaining):
                    return
            with self.condition:
                if self.stop.is_set():
                    return
                decision = self.now()
                self._check_deadlines(decision)
                prior_state = self._state()
                pair = None
                if decision >= expires:
                    outcome = "expired"
                elif self.pending is not None:
                    outcome = "busy"
                else:
                    outcome = "admitted"
                    pair = Pair(f"{self.name}:{tick}", tick, due, decision)
                    self.pending = pair
                    self.admitted += 1
                self.opportunities.append(dict(
                    epoch=self.name, tick=tick, due_ns=due, expires_ns=expires,
                    decision_ns=decision, outcome=outcome,
                    capture_id=pair.capture_id if pair else None, **prior_state,
                ))
                self._event("opportunity", pair, at_ns=decision, tick=tick, outcome=outcome)
                if pair is not None:
                    for ridx in range(2):
                        future = self.executor.submit(self._radio, pair, ridx)
                        self.jobs.add(future)
                        future.add_done_callback(
                            lambda done, ridx=ridx, pair=pair: self._radio_done(pair, ridx, done)
                        )
                if self.admitted == self.target_admissions:
                    self.end_ns = self.now()
                    break
            tick += 1

        # A measured window has the same absolute length on empty and busy ticks.
        if self.stop.wait(max(0, (self.end_ns - self.now()) / 1e9)):
            return
        with self.condition:
            if self.stop.is_set():
                return
            self.closed = True
            self.clock_closed_ns = self.now()
            self._event("window_closed", at_ns=self.clock_closed_ns,
                        window_end_ns=self.end_ns)
            self.condition.notify_all()

    def _check_deadlines(self, at_ns):
        if self.error is not None:
            raise self.error
        if self.pending is not None and self.pending.state != "ready":
            if at_ns >= self.pending.dispatch_ns + CAPTURE_TIMEOUT_NS:
                raise TimeoutError(f"Paired capture did not complete: {self.pending.capture_id}")
        if self.end_ns is not None and at_ns >= self.end_ns + DRAIN_TIMEOUT_NS:
            raise TimeoutError(f"Accepted captures did not drain in window {self.name}")

    def claim(self, frame):
        with self.condition:
            if self.processing is not None:
                raise RuntimeError("The previous pair still owns the processing stage")
            try:
                while True:
                    now = self.now()
                    self._check_deadlines(now)
                    if self.pending is not None and self.pending.state == "ready":
                        pair = self.pending
                        self.pending = None
                        ready_wait_ns = now - pair.capture_ready_ns
                        if self.ticks is not None and ready_wait_ns >= self.period_ns:
                            self.expired_ready += 1
                            self._event("ready_expired", pair, at_ns=now,
                                        capture_ready_ns=pair.capture_ready_ns,
                                        ready_wait_ns=ready_wait_ns)
                            pair.results.clear()
                            continue
                        self.processing = pair
                        pair.claim_ns = now
                        pair.frame = frame
                        self.claimed += 1
                        self._event("claim", pair, at_ns=now, frame=frame)
                        return pair
                    if self.closed and self.pending is None:
                        self.drained_ns = self.now()
                        self._event("drained", at_ns=self.drained_ns)
                        return None
                    deadlines = []
                    if self.pending is not None:
                        deadlines.append(self.pending.dispatch_ns + CAPTURE_TIMEOUT_NS)
                    if self.end_ns is not None:
                        deadlines.append(self.end_ns + DRAIN_TIMEOUT_NS)
                    timeout = max(0, (min(deadlines) - now) / 1e9) if deadlines else None
                    self.condition.wait(timeout)
            except BaseException as error:
                self._fail(error)
                raise

    def complete(self, pair):
        with self.condition:
            if self.processing is not pair:
                raise RuntimeError("Completed pair lacks processing ownership")
            self.processing = None
            self.completed += 1
            self._event("processing_done", pair, frame=pair.frame)

    def close(self, error=None):
        with self.condition:
            if error is not None:
                self._fail(error)
            self.stop.set()
            self.condition.notify_all()
            outstanding = self.jobs.copy()
        self.clock.join(CAPTURE_TIMEOUT_NS / 1e9)
        for future in outstanding:
            future.cancel()
        _, outstanding = wait(outstanding, timeout=CAPTURE_TIMEOUT_NS / 1e9)
        if self.clock.is_alive() or outstanding:
            raise TimeoutError(f"Window {self.name} could not stop its capture workers")

    def summary(self):
        calls = [event for event in self.events if event["event"] == "capture_call"]
        return dict(
            epoch=self.name, start_ns=self.start_ns, end_ns=self.end_ns,
            clock_closed_ns=self.clock_closed_ns, drained_ns=self.drained_ns,
            drain_ns=None if self.drained_ns is None else max(0, self.drained_ns - self.end_ns),
            opportunity_count=len(self.opportunities), admitted=self.admitted,
            busy=sum(row["outcome"] == "busy" for row in self.opportunities),
            expired=sum(row["outcome"] == "expired" for row in self.opportunities),
            expired_ready=self.expired_ready,
            claimed=self.claimed, completed=self.completed,
            receiver_calls=[sum(call["receiver"] == ridx for call in calls) for ridx in range(2)],
            error=repr(self.error) if self.error is not None else None, **self._state(),
        )
