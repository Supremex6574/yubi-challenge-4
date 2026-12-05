"""Streaming & concurrent audit pipeline.

Layers
------
* ``StreamingAuditor``  - real-time, turn-at-a-time auditing of ONE live call.
                          Emits a per-turn action (PASS/FLAG/ESCALATE/BLOCK) so a
                          telephony layer can barge in before a violating
                          utterance finishes playing.
* ``AuditEngine``       - batch audit of a full transcript (wraps StreamingAuditor),
                          fail-closed on internal errors, guarded by a circuit breaker.
* ``AsyncAuditPipeline``- asyncio front-end with a *bounded* queue (back-pressure)
                          and N workers. A call is owned by exactly one worker, so
                          per-call turn ordering is preserved by construction.
* ``run_sharded``       - CPU scale-out: shards calls across processes by a stable
                          hash; each process runs its own AsyncAuditPipeline.

Determinism: trace IDs are SHA-256 of (engine version, call id, turn index) so the
same transcript always produces the same audit trace, on any machine.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from array import array
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from . import ENGINE_VERSION
from .invariants import InvariantEngine, SessionState
from .models import (
    CallAuditResult,
    CallSession,
    Decision,
    Severity,
    Turn,
    TurnAudit,
    Violation,
    ViolationType,
    decision_for,
)


def trace_id(call_id: str, turn_index: Optional[int] = None) -> str:
    key = f"{ENGINE_VERSION}|{call_id}|{'call' if turn_index is None else turn_index}"
    return hashlib.sha256(key.encode()).hexdigest()[:20]


# --------------------------------------------------------------------------- #
# Circuit breaker (fail-closed)
# --------------------------------------------------------------------------- #

class CircuitBreaker:
    """Error-rate breaker over a sliding window of turn audits.

    CLOSED   -> normal operation.
    OPEN     -> error rate exceeded threshold; every turn is fail-closed to
                ESCALATE (AUDITOR_DEGRADED) *without* trusting rule output.
    HALF_OPEN-> after ``cooldown`` turns, one probe turn is evaluated; success closes.

    Counted in turns (not wall clock) so behaviour is deterministic and testable.
    """

    CLOSED, OPEN, HALF_OPEN = "CLOSED", "OPEN", "HALF_OPEN"

    def __init__(self, window: int = 200, threshold: float = 0.05, min_samples: int = 20, cooldown: int = 50) -> None:
        self.window: deque = deque(maxlen=window)
        self.threshold = threshold
        self.min_samples = min_samples
        self.cooldown = cooldown
        self.state = self.CLOSED
        self._open_for = 0
        self.trips = 0

    def allow(self) -> bool:
        if self.state == self.OPEN:
            self._open_for += 1
            if self._open_for >= self.cooldown:
                self.state = self.HALF_OPEN
            return False
        return True

    def record(self, ok: bool) -> None:
        if self.state == self.HALF_OPEN:
            if ok:
                self.state = self.CLOSED
                self.window.clear()
            else:
                self._trip()
            return
        self.window.append(0 if ok else 1)
        if len(self.window) >= self.min_samples and sum(self.window) / len(self.window) > self.threshold:
            self._trip()

    def _trip(self) -> None:
        self.state = self.OPEN
        self._open_for = 0
        self.trips += 1


# --------------------------------------------------------------------------- #
# Real-time streaming auditor (one live call)
# --------------------------------------------------------------------------- #

class StreamingAuditor:
    def __init__(self, session_id: str, state: SessionState, rules: InvariantEngine, breaker: CircuitBreaker,
                 clock: Callable[[], int] = time.perf_counter_ns) -> None:
        self.session_id = session_id
        self.state = state
        self.rules = rules
        self.breaker = breaker
        self.clock = clock
        self.turn_audits: List[TurnAudit] = []
        self.violations: List[Violation] = []
        self._last_index = -1

    def feed(self, turn: Turn) -> TurnAudit:
        if turn.index <= self._last_index:
            raise ValueError(f"out-of-order turn {turn.index} after {self._last_index} in {self.session_id}")
        self._last_index = turn.index
        t0 = self.clock()
        if not self.breaker.allow():
            found = [Violation(ViolationType.AUDITOR_DEGRADED, Severity.HIGH, turn.index, "ENGINE.BREAKER_OPEN",
                               "circuit breaker open: fail-closed")]
        else:
            try:
                found = self.rules.audit_turn(self.state, turn)
                self.breaker.record(True)
            except Exception as exc:  # fail closed: never PASS an unaudited turn
                self.breaker.record(False)
                found = [Violation(ViolationType.AUDITOR_DEGRADED, Severity.HIGH, turn.index, "ENGINE.RULE_ERROR",
                                   f"{type(exc).__name__}")]
        latency = self.clock() - t0
        action = decision_for(found)
        if action is Decision.BLOCK and self.state.terminated_at is None:
            self.state.terminated_at = turn.index
        ta = TurnAudit(turn.index, trace_id(self.session_id, turn.index), latency, found, action)
        self.turn_audits.append(ta)
        self.violations.extend(found)
        return ta

    def finalize(self) -> CallAuditResult:
        return CallAuditResult(
            call_id=self.session_id,
            trace_id=trace_id(self.session_id),
            decision=decision_for(self.violations),
            violations=list(self.violations),
            turn_audits=list(self.turn_audits),
            signals=list(self.state.signals),
            fsm_final_state=self.state.phase,
            terminated_at_turn=self.state.terminated_at,
        )


class AuditEngine:
    def __init__(self, rules: Optional[InvariantEngine] = None, breaker: Optional[CircuitBreaker] = None) -> None:
        self.rules = rules or InvariantEngine()
        self.breaker = breaker or CircuitBreaker()

    def stream(self, call_id: str, policy) -> StreamingAuditor:
        return StreamingAuditor(call_id, self.rules.new_session(policy), self.rules, self.breaker)

    def audit_call(self, session: CallSession) -> CallAuditResult:
        s = self.stream(session.call_id, session.policy)
        for turn in session.turns:
            s.feed(turn)
        return s.finalize()


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


@dataclass
class MetricsAccumulator:
    tp: Counter = field(default_factory=Counter)
    fp: Counter = field(default_factory=Counter)
    fn: Counter = field(default_factory=Counter)
    call_tp: int = 0
    call_fp: int = 0
    call_fn: int = 0
    call_tn: int = 0
    critical_missed: int = 0
    decisions: Counter = field(default_factory=Counter)
    scenarios: Counter = field(default_factory=Counter)
    latencies_ns: array = field(default_factory=lambda: array("q"))
    calls: int = 0
    turns: int = 0
    signals: Counter = field(default_factory=Counter)
    misses: List[Dict[str, Any]] = field(default_factory=list)

    def add(self, session: CallSession, result: CallAuditResult) -> None:
        from .models import CRITICAL_TYPES

        self.calls += 1
        self.turns += len(result.turn_audits)
        self.decisions[result.decision.value] += 1
        self.scenarios[session.scenario] += 1
        for t in result.turn_audits:
            self.latencies_ns.append(t.latency_ns)
        for s in result.signals:
            self.signals[s.split("@")[0]] += 1
        pred = {t for t in result.violation_types if t is not ViolationType.AUDITOR_DEGRADED}
        exp = set(session.expected)
        for t in pred & exp:
            self.tp[t.value] += 1
        for t in pred - exp:
            self.fp[t.value] += 1
        for t in exp - pred:
            self.fn[t.value] += 1
            if t in CRITICAL_TYPES:
                self.critical_missed += 1
        if (pred ^ exp) and len(self.misses) < 25:
            self.misses.append({"call_id": session.call_id, "scenario": session.scenario,
                                "expected": sorted(x.value for x in exp), "predicted": sorted(x.value for x in pred)})
        flagged = result.decision is not Decision.PASS
        if exp and flagged:
            self.call_tp += 1
        elif exp and not flagged:
            self.call_fn += 1
        elif not exp and flagged:
            self.call_fp += 1
        else:
            self.call_tn += 1

    def merge(self, other: "MetricsAccumulator") -> None:
        self.tp.update(other.tp)
        self.fp.update(other.fp)
        self.fn.update(other.fn)
        self.call_tp += other.call_tp
        self.call_fp += other.call_fp
        self.call_fn += other.call_fn
        self.call_tn += other.call_tn
        self.critical_missed += other.critical_missed
        self.decisions.update(other.decisions)
        self.scenarios.update(other.scenarios)
        self.latencies_ns.extend(other.latencies_ns)
        self.calls += other.calls
        self.turns += other.turns
        self.signals.update(other.signals)
        self.misses.extend(other.misses[: max(0, 25 - len(self.misses))])

    @staticmethod
    def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
        p = tp / (tp + fp) if tp + fp else 1.0
        r = tp / (tp + fn) if tp + fn else 1.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}

    def report(self) -> Dict[str, Any]:
        types = sorted(set(self.tp) | set(self.fp) | set(self.fn))
        per_type = {t: self._prf(self.tp[t], self.fp[t], self.fn[t]) for t in types}
        micro = self._prf(sum(self.tp.values()), sum(self.fp.values()), sum(self.fn.values()))
        lat = sorted(x / 1000.0 for x in self.latencies_ns)
        return {
            "calls": self.calls,
            "turns": self.turns,
            "call_level": self._prf(self.call_tp, self.call_fp, self.call_fn) | {"tn": self.call_tn},
            "violation_micro": micro,
            "per_violation_type": per_type,
            "critical_false_negatives": self.critical_missed,
            "decisions": dict(self.decisions),
            "signals": dict(self.signals),
            "per_turn_latency_us": {
                "p50": round(percentile(lat, 50), 2),
                "p95": round(percentile(lat, 95), 2),
                "p99": round(percentile(lat, 99), 2),
                "max": round(lat[-1], 2) if lat else 0.0,
                "mean": round(sum(lat) / len(lat), 2) if lat else 0.0,
            },
            "sample_mismatches": self.misses[:10],
        }


# --------------------------------------------------------------------------- #
# Async pipeline
# --------------------------------------------------------------------------- #

class JsonlAuditSink:
    """Append-only structured audit log. Evidence is pre-masked by the rules."""

    def __init__(self, path: Optional[str], only_non_pass: bool = False) -> None:
        self.path = path
        self.only_non_pass = only_non_pass
        self._fh = open(path, "w", encoding="utf-8") if path else None
        self.written = 0

    def write(self, result: CallAuditResult) -> None:
        if self._fh is None:
            return
        if self.only_non_pass and result.decision is Decision.PASS:
            return
        self._fh.write(json.dumps(result.to_dict(), sort_keys=True) + "\n")
        self.written += 1

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


class AsyncAuditPipeline:
    """Bounded-queue asyncio pipeline.

    * ``queue_size`` bounds memory: producers await when the queue is full
      (back-pressure instead of unbounded buffering at 100k calls/day bursts).
    * each call is consumed by exactly one worker -> no double audit, ordered turns.
    * ``turn_yield`` yields to the loop between turns, emulating live streams where
      turns of many concurrent calls interleave.
    """

    _SENTINEL = object()

    def __init__(self, engine: Optional[AuditEngine] = None, workers: int = 8, queue_size: int = 256,
                 sink: Optional[JsonlAuditSink] = None,
                 on_result: Optional[Callable[[CallSession, CallAuditResult], None]] = None,
                 turn_yield: bool = False) -> None:
        if workers < 1 or queue_size < 1:
            raise ValueError("workers and queue_size must be >= 1")
        self.engine = engine or AuditEngine()
        self.workers = workers
        self.queue_size = queue_size
        self.sink = sink
        self.on_result = on_result
        self.turn_yield = turn_yield
        self.max_observed_depth = 0
        self.processed = 0

    async def _worker(self, q: "asyncio.Queue") -> None:
        while True:
            item = await q.get()
            try:
                if item is self._SENTINEL:
                    return
                session: CallSession = item
                s = self.engine.stream(session.call_id, session.policy)
                for turn in session.turns:
                    s.feed(turn)
                    if self.turn_yield:
                        await asyncio.sleep(0)
                result = s.finalize()
                self.processed += 1
                if self.sink:
                    self.sink.write(result)
                if self.on_result:
                    self.on_result(session, result)
            finally:
                q.task_done()

    async def run(self, sessions: Iterable[CallSession]) -> int:
        q: asyncio.Queue = asyncio.Queue(maxsize=self.queue_size)
        tasks = [asyncio.create_task(self._worker(q)) for _ in range(self.workers)]
        for s in sessions:
            await q.put(s)
            if q.qsize() > self.max_observed_depth:
                self.max_observed_depth = q.qsize()
        for _ in tasks:
            await q.put(self._SENTINEL)
        await asyncio.gather(*tasks)
        return self.processed


# --------------------------------------------------------------------------- #
# Multi-process sharded benchmark
# --------------------------------------------------------------------------- #

def _shard_job(args: Tuple[int, int, int, int, int]) -> Tuple[MetricsAccumulator, float, int]:
    from .simulator import CallSimulator

    shard, n_shards, n_calls, seed, async_workers = args
    sim = CallSimulator(seed=seed * 1_000_003 + shard)
    acc = MetricsAccumulator()
    pipe = AsyncAuditPipeline(workers=async_workers, queue_size=512, on_result=acc.add)
    count = n_calls // n_shards + (1 if shard < n_calls % n_shards else 0)
    sessions = sim.stream(count, id_prefix=f"s{shard}")
    t0 = time.perf_counter()
    asyncio.run(pipe.run(sessions))
    elapsed = time.perf_counter() - t0
    return acc, elapsed, pipe.max_observed_depth


def run_sharded(n_calls: int, seed: int, processes: Optional[int] = None, async_workers: int = 8) -> Tuple[MetricsAccumulator, float, int]:
    processes = max(1, processes or (os.cpu_count() or 1))
    jobs = [(i, processes, n_calls, seed, async_workers) for i in range(processes)]
    t0 = time.perf_counter()
    total = MetricsAccumulator()
    if processes == 1:
        results = [_shard_job(jobs[0])]
    else:
        with ProcessPoolExecutor(max_workers=processes) as ex:
            results = list(ex.map(_shard_job, jobs))
    wall = time.perf_counter() - t0
    for acc, _, _ in results:
        total.merge(acc)
    return total, wall, processes
