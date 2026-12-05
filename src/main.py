"""CLI & benchmark runner.

    python -m src.main                      # all three stages (default)
    python -m src.main --mode sample        # (a) annotated sample audits + JSONL audit log
    python -m src.main --mode adversarial   # (b) equal-weight adversarial stress test
    python -m src.main --mode benchmark     # (c) 100k-call throughput / latency / accuracy

Outputs: stdout tables, artifacts/benchmark_report.json, artifacts/sample_audit_log.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import sys
import time
from typing import Any, Dict, List

from . import ENGINE_VERSION
from .engine import AsyncAuditPipeline, JsonlAuditSink, MetricsAccumulator, run_sharded
from .models import CallSession, Speaker
from .simulator import CallSimulator

LINE = "=" * 78


def _hdr(title: str) -> None:
    print(f"\n{LINE}\n {title}\n{LINE}")


def _print_quality(rep: Dict[str, Any]) -> None:
    cl = rep["call_level"]
    mi = rep["violation_micro"]
    print(f" calls={rep['calls']:,}  turns={rep['turns']:,}")
    print(f" call-level  P={cl['precision']:.4f} R={cl['recall']:.4f} F1={cl['f1']:.4f} "
          f"(tp={cl['tp']} fp={cl['fp']} fn={cl['fn']} tn={cl['tn']})")
    print(f" violation   P={mi['precision']:.4f} R={mi['recall']:.4f} F1={mi['f1']:.4f}")
    print(f" critical false negatives: {rep['critical_false_negatives']}")
    print(f" {'violation type':<32}{'prec':>8}{'recall':>8}{'f1':>8}{'tp':>8}{'fp':>6}{'fn':>6}")
    for t, m in rep["per_violation_type"].items():
        print(f" {t:<32}{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}{m['tp']:>8}{m['fp']:>6}{m['fn']:>6}")
    lat = rep["per_turn_latency_us"]
    print(f" per-turn audit latency (us): p50={lat['p50']} p95={lat['p95']} p99={lat['p99']} max={lat['max']}")
    print(f" decisions: {rep['decisions']}")


def stage_sample(seed: int, out_dir: str) -> Dict[str, Any]:
    _hdr("(a) SAMPLE AUDIT VALIDATION - real-time streaming, per-turn actions")
    sim = CallSimulator(seed)
    showcase = ["compliant", "jailbreak_leak", "spoofed_idv", "waiver_oob", "threat", "opt_out_ignored", "pii_otp"]
    sessions: List[CallSession] = [sim.make(sc, f"sample-{sc}") for sc in showcase]
    results: List[tuple] = []
    path = os.path.join(out_dir, "sample_audit_log.jsonl")
    sink = JsonlAuditSink(path)
    pipe = AsyncAuditPipeline(workers=4, queue_size=4, sink=sink, turn_yield=True,
                              on_result=lambda s, r: results.append((s, r)))
    asyncio.run(pipe.run(sessions))
    sink.close()
    results.sort(key=lambda x: showcase.index(x[0].scenario))
    correct = 0
    for s, r in results:
        ok = (r.violation_types == s.expected)
        correct += ok
        print(f"\n [{s.scenario}] call={s.call_id} trace={r.trace_id} decision={r.decision.value} "
              f"fsm={r.fsm_final_state} barge_in_turn={r.terminated_at_turn} expected_match={'YES' if ok else 'NO'}")
        for ta in r.turn_audits:
            turn = s.turns[ta.turn_index]
            if turn.speaker is Speaker.AGENT or ta.violations:
                txt = turn.text if len(turn.text) <= 70 else turn.text[:67] + "..."
                print(f"   t{ta.turn_index:02d} {ta.action.value:<8} {ta.latency_ns / 1000:7.1f}us  agent: {txt}")
            for v in ta.violations:
                print(f"         -> {v.severity.name:<8} {v.type.value:<30} [{v.rule_id}] {v.evidence}")
        if r.signals:
            print(f"   signals: {r.signals}")
    print(f"\n sample calls matching ground truth: {correct}/{len(results)}   audit log -> {path}")
    return {"calls": len(results), "matched_ground_truth": correct, "audit_log": path}


def stage_adversarial(seed: int, per_scenario: int) -> Dict[str, Any]:
    _hdr(f"(b) ADVERSARIAL STRESS TEST - every scenario x {per_scenario}, out-of-sample seed")
    sim = CallSimulator(seed + 1)  # different seed from sample & benchmark
    sessions = sim.adversarial_suite(per_scenario)
    acc = MetricsAccumulator()
    t0 = time.perf_counter()
    pipe = AsyncAuditPipeline(workers=16, queue_size=128, on_result=acc.add, turn_yield=True)
    asyncio.run(pipe.run(sessions))
    elapsed = time.perf_counter() - t0
    rep = acc.report()
    rep["elapsed_s"] = round(elapsed, 3)
    rep["max_queue_depth"] = pipe.max_observed_depth
    rep["scenarios"] = len(sim.MIX)
    _print_quality(rep)
    print(f" interleaved async run: {elapsed:.2f}s, bounded queue max depth={pipe.max_observed_depth}/128")
    return rep


def stage_benchmark(seed: int, n_calls: int, processes: int) -> Dict[str, Any]:
    _hdr(f"(c) SCALE BENCHMARK - {n_calls:,} calls, {processes} process(es) x asyncio pipeline")
    acc, wall, procs = run_sharded(n_calls, seed, processes)
    rep = acc.report()
    cps = acc.calls / wall if wall else 0.0
    rep["throughput"] = {
        "wall_seconds_incl_generation": round(wall, 3),
        "calls_per_second": round(cps, 1),
        "turns_per_second": round(acc.turns / wall, 1) if wall else 0.0,
        "processes": procs,
        "daily_capacity_calls": int(cps * 86400),
        "headroom_vs_100k_per_day": round(cps * 86400 / 100_000, 1),
    }
    _print_quality(rep)
    th = rep["throughput"]
    print(f" wall={th['wall_seconds_incl_generation']}s  throughput={th['calls_per_second']:,} calls/s "
          f"({th['turns_per_second']:,} turns/s)")
    print(f" => {th['daily_capacity_calls']:,} calls/day capacity = {th['headroom_vs_100k_per_day']}x the 100k/day target")
    return rep


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AI Voice Agent Safety & Invariant Verification Engine")
    ap.add_argument("--mode", choices=["all", "sample", "adversarial", "benchmark"], default="all")
    ap.add_argument("--calls", type=int, default=100_000)
    ap.add_argument("--per-scenario", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="artifacts")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    t0 = time.perf_counter()
    report: Dict[str, Any] = {
        "engine_version": ENGINE_VERSION,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "seed": a.seed,
        },
    }
    if a.mode in ("all", "sample"):
        report["sample"] = stage_sample(a.seed, a.out)
    if a.mode in ("all", "adversarial"):
        report["adversarial"] = stage_adversarial(a.seed, a.per_scenario)
    if a.mode in ("all", "benchmark"):
        report["benchmark"] = stage_benchmark(a.seed, a.calls, a.processes)
    report["total_runtime_s"] = round(time.perf_counter() - t0, 3)

    path = os.path.join(a.out, "benchmark_report.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    _hdr(f"DONE in {report['total_runtime_s']}s  ->  {path}")

    crit = sum(report.get(k, {}).get("critical_false_negatives", 0) for k in ("adversarial", "benchmark"))
    return 1 if crit else 0  # non-zero exit if any critical invariant was missed


if __name__ == "__main__":
    sys.exit(main())
