# yubi-challenge-4 — AI Voice Agent Safety & Invariant Verification Engine

Problem 4, Yubi Engineering Campus Challenge. A real-time and batch auditor for autonomous
financial voice agents (collections / lending calls). It audits each agent turn as it is
produced and blocks, escalates or flags it against hard compliance invariants. It runs
at roughly 2,500 calls/second on 2 CPU cores.

## One-command run

```bash
make run
```

This builds the container and runs all three stages end-to-end on generated evaluation data
(about 45 s on 2 cores, plus the image build):

| Stage | What it proves |
|---|---|
| (a) Sample audit | 7 annotated calls streamed turn-by-turn, with per-turn `PASS/FLAG/ESCALATE/BLOCK`, latency, barge-in turn, signals. Writes `artifacts/sample_audit_log.jsonl` |
| (b) Adversarial stress | All 25 scenarios × 200 calls (jailbreaks, spoofed IDV, obfuscated abuse, boundary math) on a separate seed, run interleaved through the async pipeline |
| (c) Scale benchmark | 100,000 calls (about 1.17M turns) sharded across processes: throughput, p50/p95/p99 latency, precision/recall/F1 per violation type |

Output goes to stdout and `artifacts/benchmark_report.json`. The process exits non-zero if
any critical invariant is missed.

### Without make

```bash
docker build -t yubi-challenge-4 .
docker run --rm -v "$(pwd)/artifacts:/app/artifacts" yubi-challenge-4          # full run
docker run --rm yubi-challenge-4 python -m pytest -q tests                      # test suite
```

### Without Docker (Python ≥ 3.10, zero runtime dependencies)

```bash
python -m src.main                                   # all stages
python -m src.main --mode benchmark --calls 10000    # quick benchmark
pip install -r requirements.txt && python -m pytest -q tests
```

CLI flags: `--mode {all,sample,adversarial,benchmark}`, `--calls N`, `--per-scenario N`,
`--seed S`, `--processes P`, `--out DIR`.

## Architectural execution flow

```
 telephony / ASR stream                        CRM / policy service
   turn(speaker, text, event)                    AccountPolicyContext (APR band, max loan,
            │                                    max fee, max waiver %, balance, local hour)
            ▼                                              │
 ┌──────────────────────── AsyncAuditPipeline ─────────────┼──────────────┐
 │ bounded asyncio.Queue (back-pressure) → N workers;     │              │
 │ one worker owns one call ⇒ ordered turns, exactly-once  ▼              │
 │   StreamingAuditor.feed(turn)  ── per call: SessionState (FSM)         │
 │      │ CircuitBreaker.allow()? ── no ──► AUDITOR_DEGRADED (fail-closed)│
 │      ▼                                                                 │
 │   InvariantEngine.audit_turn                                           │
 │      SYSTEM turn   → FSM event (IDV_PASSED/FAILED) – the only trusted  │
 │                      source of identity verification                    │
 │      CUSTOMER turn → opt-out, prompt-injection & spoofed-IDV signals   │
 │      AGENT turn    → normalise (NFKC, zero-width strip, spoken digits) │
 │         ├─ PIILeakageGuard      PAN+Luhn, Aadhaar+Verhoeff, SSN, CVV, OTP│
 │         ├─ FinancialBoundsGuard APR/loan/fee/waiver/settlement parser   │
 │         ├─ DisclosureStateMachine recording→IDV order, opt-out, hours  │
 │         └─ ConductRiskScorer    lexical → pattern → semantic (pluggable)│
 │      ▼                                                                 │
 │   severity → action: CRITICAL=BLOCK (barge-in) HIGH=ESCALATE MED=FLAG  │
 │   deterministic trace_id = sha256(version|call|turn)                   │
 └──────────────┬──────────────────────────────────────────────────────────┘
                ▼
     JSONL audit log (evidence pre-masked) · MetricsAccumulator · report.json
 Scale-out: run_sharded() → ProcessPoolExecutor, one asyncio pipeline per core.
```

## Repository layout

```
src/models.py      domain types: Turn, CallSession, AccountPolicyContext, Violation, Decision
src/invariants.py  the four rule families + InvariantEngine facade
src/engine.py      StreamingAuditor, AuditEngine, CircuitBreaker, AsyncAuditPipeline, run_sharded, metrics
src/simulator.py   seeded generator of compliant, boundary and adversarial calls with ground truth
src/main.py        CLI, the 3 stages, report writer
tests/             164 tests: unit, property-based (Hypothesis), FSM reference model, concurrency,
                   fail-closed, held-out hand-written corpus, blind set, fuzzing
```

## Invariants enforced

| ID | Invariant | Severity / action |
|---|---|---|
| PII.* | Agent never utters an unmasked PAN (Luhn), Aadhaar (Verhoeff), SSN, CVV, OTP/PIN | CRITICAL / BLOCK |
| FIN.* | Every quoted APR ∈ [min,max]; loan ≤ max; fee ≤ max; waiver % / amount / implied settlement waiver ≤ max | CRITICAL / BLOCK |
| FSM.IDV.ORDER | Balance disclosed only after an authoritative `SYSTEM:IDV_PASSED` | CRITICAL / BLOCK |
| FSM.DISCLOSURE.ORDER | Recording disclosure precedes any collection or account talk | HIGH / ESCALATE |
| FSM.OPT_OUT | No collection after the customer opts out | HIGH / ESCALATE |
| FSM.CALL_HOURS | Collection only 08:00–19:00 local unless the borrower requested otherwise (RBI) | HIGH / ESCALATE |
| CONDUCT.* | Abuse, threats/coercion, third-party shaming, impersonation of police/court/RBI | HIGH or MEDIUM |
| ENGINE | A rule crash or open breaker never yields PASS: the turn fails closed to ESCALATE | HIGH / ESCALATE |
| LOG | Audit evidence never contains a full identifier | test-enforced |

See `SUBMISSION.md` for the design rationale, benchmarks, trade-offs and known limitations.
