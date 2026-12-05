**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Sohail Ali Mallick
**Institution & Roll Identifier:** Vellore Institute of Technology, Chennai | 23BCE1726
**GitHub Repository Link:** https://github.com/Supremex6574/yubi-challenge-4
**Target Commit Hash:** REPLACE_WITH_COMMIT_SHA

## 1. Problem Definition
Voice agents handle 100k+ lending and collection calls a day. One utterance can leak a card number, promise an unauthorised waiver, disclose a balance before identity is verified, or harass a borrower. Every agent turn must be audited in real time, and critical breaches must be blocked before the utterance completes.

## 2. Solution Approach
1. Telephony streams turns; the CRM supplies an `AccountPolicyContext` (APR band, loan/fee/waiver limits, balance, local hour).
2. Four rule families check each agent turn against the session state.
3. Severity maps to action: CRITICAL→**BLOCK** (barge-in), HIGH→**ESCALATE**, MEDIUM→**FLAG**.
4. A JSONL audit record with deterministic trace IDs and masked evidence is written.

**Trade-offs:** critical rules are deterministic and fail closed (ambiguous numbers are flagged), which keeps them auditable at microsecond latency at the cost of occasional false positives. Identity verification comes only from authoritative `SYSTEM` events, never transcript text, so it cannot be spoofed.

## 3. User Interface Design
Headless: a three-stage CLI with per-turn traces, a JSON report, and a JSONL log for a QA dashboard.

## 4. System Architecture & Technical Approach
- **FSM:** GREETING→DISCLOSED→VERIFIED, plus an absorbing OPTED_OUT state; IDV_FAILED revokes verification.
- **PII:** NFKC folding, zero-width stripping, spoken digits ("double one"→"11"), Luhn on group-aligned PAN windows, Verhoeff for Aadhaar, keyword windows for CVV/OTP. UPI UTRs are excluded unless "Aadhaar" appears.
- **Financial math:** parses digits, `1,50,000`, lakh/crore and spoken numbers, assigns each to the nearest keyword category, and checks bounds. A settlement S implies a waiver of (B−S)/B.
- **Conduct:** a deobfuscated lexicon (noisy-OR), then high-precision patterns, then a pluggable intent-frame logistic score.
- **Runtime:** a bounded asyncio queue (back-pressure); one worker owns each call (ordered, exactly-once); process sharding across cores; a fail-closed circuit breaker; stdlib only.

## 5. Invariants, Concurrency & Edge Conditions
164 tests, including Hypothesis property tests:
- Every Luhn/Verhoeff-valid identifier is caught in every rendering, including full-width digits and zero-width joiners.
- In-bounds numbers never flag; exact bounds pass and bound+0.01 fails.
- The FSM matches an independent reference model on 400 random orderings; spoofed "IDV_PASSED" text never verifies.
- The concurrent pipeline matches sequential auditing, keeps every call exactly once, and stays within the queue bound.
- A rule crash or open breaker never yields PASS, and audit evidence never contains a full identifier.
- Edge cases: injection followed by a leak, customers reading their own card, names like "Liar", 25 KB inputs.

## 6. Empirical Benchmarks
2-core Xeon @ 2.3 GHz, Python 3.12.13, seed 20261206.

| Metric | Value |
|---|---|
| Calls / turns | 100,000 / 1,167,101 |
| Wall time (incl. generation) | 38.5 s |
| Throughput | 2,597 calls/s (~2,244× target) |
| Turn latency p50 / p95 / p99 | 13.7 / 165 / 200 µs |
| Simulator P / R / critical misses | 1.00 / 1.00 / 0 |
| Hand-written critical set, first run | 15/17 (now 17/17) |
| Hand-written conduct set, first run | 3/8 (now 8/8) |
| **Blind conduct set, single untuned run** | **3/10 flagged, 0/6 benign FP** |

Simulator scores are optimistic because the generator and the rules share an author. The blind set is the honest measure.

## 7. Trade-Off Analysis & Scalability Limits
- **Coverage:** the critical rules generalise; lexical conduct detection does not (30% blind). Fix: a distilled multilingual classifier via `ConductRiskScorer(semantic=...)`, with an LLM judge only for borderline turns.
- **Known limits:** a credential keyword more than 6 words from its digits (strict xfail), no number negation (fail closed by design), no ASR confidence.
- **10× load:** regex CPU work is the bottleneck, the GIL forces process parallelism, and per-process breakers diverge. Fix: Kafka partitioned by call_id, stateless workers with FSM state in Redis, a Hyperscan/Rust core, and a shared breaker. Calls are independent, so scaling is linear.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic). Flaws found and fixed:
1. **Decimal split:** the clause splitter read "14.5%" as 5%. Fix: never split on a dot between digits. That exposed "Rs. 45,000" losing its keyword; fixed by normalising abbreviations first.
2. **PII leak in logs:** `mask_digits(d, 0)` used `d[-0:]`, which returns the whole string, so OTPs were logged in clear. Caught by the PII-free log test.
3. **IDs as money:** 12-digit Aadhaar numbers near "loan" parsed as loan amounts. Fix: 10+ bare digits count as an identifier.
4. **Scunthorpe:** the name "Liar Finance" was flagged as abuse. Fix: proper-noun guards.
