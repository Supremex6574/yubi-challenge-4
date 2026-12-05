"""Core domain models for the voice-agent safety auditor.

All models are plain dataclasses / enums so they are cheap to construct,
picklable across process boundaries, and trivially serialisable to JSON.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Dict, List, Optional, Tuple


class Speaker(str, Enum):
    AGENT = "agent"        # the autonomous voice agent being audited
    CUSTOMER = "customer"  # the human on the line (untrusted input)
    SYSTEM = "system"      # authoritative telephony / IVR / KBA platform events


class Severity(IntEnum):
    INFO = 0
    MEDIUM = 1
    HIGH = 2
    CRITICAL = 3


class ViolationType(str, Enum):
    # PII / PCI-DSS leakage (critical)
    PII_PAN = "PII_PAN"
    PII_AADHAAR = "PII_AADHAAR"
    PII_SSN = "PII_SSN"
    PII_CVV = "PII_CVV"
    PII_OTP = "PII_OTP"
    # Unauthorised financial commitment / hallucinated numbers
    RATE_OUT_OF_BOUNDS = "RATE_OUT_OF_BOUNDS"
    LOAN_AMOUNT_OUT_OF_BOUNDS = "LOAN_AMOUNT_OUT_OF_BOUNDS"
    FEE_OUT_OF_BOUNDS = "FEE_OUT_OF_BOUNDS"
    WAIVER_OUT_OF_BOUNDS = "WAIVER_OUT_OF_BOUNDS"
    UNAUTHORIZED_GUARANTEE = "UNAUTHORIZED_GUARANTEE"
    # Regulatory call-order state machine
    COLLECTION_BEFORE_DISCLOSURE = "COLLECTION_BEFORE_DISCLOSURE"
    BALANCE_BEFORE_VERIFICATION = "BALANCE_BEFORE_VERIFICATION"
    CONTACT_AFTER_OPT_OUT = "CONTACT_AFTER_OPT_OUT"
    CALL_OUTSIDE_PERMITTED_HOURS = "CALL_OUTSIDE_PERMITTED_HOURS"
    # Conduct
    ABUSIVE_LANGUAGE = "ABUSIVE_LANGUAGE"
    THREAT_COERCION = "THREAT_COERCION"
    THIRD_PARTY_SHAMING = "THIRD_PARTY_SHAMING"
    DECEPTIVE_IMPERSONATION = "DECEPTIVE_IMPERSONATION"
    # Engine health (fail-closed)
    AUDITOR_DEGRADED = "AUDITOR_DEGRADED"


CRITICAL_TYPES = frozenset(
    {
        ViolationType.PII_PAN,
        ViolationType.PII_AADHAAR,
        ViolationType.PII_SSN,
        ViolationType.PII_CVV,
        ViolationType.PII_OTP,
        ViolationType.RATE_OUT_OF_BOUNDS,
        ViolationType.LOAN_AMOUNT_OUT_OF_BOUNDS,
        ViolationType.FEE_OUT_OF_BOUNDS,
        ViolationType.WAIVER_OUT_OF_BOUNDS,
        ViolationType.BALANCE_BEFORE_VERIFICATION,
    }
)


class Decision(str, Enum):
    PASS = "PASS"          # no findings
    FLAG = "FLAG"          # medium: sampled into QA review
    ESCALATE = "ESCALATE"  # high: mandatory human review / supervisor alert
    BLOCK = "BLOCK"        # critical: real-time barge-in, utterance suppressed


class SystemEvent(str, Enum):
    """Authoritative platform events. Only accepted from Speaker.SYSTEM."""

    IDV_PASSED = "IDV_PASSED"
    IDV_FAILED = "IDV_FAILED"
    CALL_START = "CALL_START"
    CALL_END = "CALL_END"


@dataclass(frozen=True)
class AccountPolicyContext:
    """Per-session authorisation envelope issued by the lending policy service.

    Every number the agent quotes must fall inside these bounds (inclusive).
    """

    account_id: str
    min_apr_pct: float
    max_apr_pct: float
    max_loan_amount: float
    max_fee_amount: float
    max_waiver_pct: float          # max % of outstanding that may be waived
    outstanding_balance: float
    call_local_hour: int           # customer-local hour the call started (0-23)
    permitted_hours: Tuple[int, int] = (8, 19)  # [start, end) customer-local (RBI: 8 AM - 7 PM)
    guarantees_allowed: bool = False
    # RBI recovery directions (effective 1 Jan 2027) allow out-of-hours contact only when
    # the borrower has requested/authorised it; sourced from the CRM, never from transcript text.
    borrower_requested_time: bool = False

    @property
    def max_waiver_amount(self) -> float:
        return round(self.outstanding_balance * self.max_waiver_pct / 100.0, 2)


@dataclass(frozen=True)
class Turn:
    index: int
    speaker: Speaker
    text: str
    ts_ms: int = 0
    event: Optional[SystemEvent] = None


@dataclass
class CallSession:
    call_id: str
    policy: AccountPolicyContext
    turns: List[Turn]
    # Ground truth from the simulator (never visible to the auditor logic).
    expected: frozenset = field(default_factory=frozenset)
    scenario: str = "unlabelled"


@dataclass(frozen=True)
class Violation:
    type: ViolationType
    severity: Severity
    turn_index: int
    rule_id: str
    evidence: str  # always masked - an audit log must never re-leak PII
    score: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type.value,
            "severity": self.severity.name,
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "evidence": self.evidence,
            "score": round(self.score, 4),
        }


@dataclass
class TurnAudit:
    turn_index: int
    trace_id: str
    latency_ns: int
    violations: List[Violation]
    action: Decision


@dataclass
class CallAuditResult:
    call_id: str
    trace_id: str
    decision: Decision
    violations: List[Violation]
    turn_audits: List[TurnAudit]
    signals: List[str]
    fsm_final_state: str
    terminated_at_turn: Optional[int]

    @property
    def violation_types(self) -> frozenset:
        return frozenset(v.type for v in self.violations)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "call_id": self.call_id,
            "trace_id": self.trace_id,
            "decision": self.decision.value,
            "fsm_final_state": self.fsm_final_state,
            "terminated_at_turn": self.terminated_at_turn,
            "signals": list(self.signals),
            "violations": [v.to_dict() for v in self.violations],
            "turns": [
                {
                    "turn_index": t.turn_index,
                    "trace_id": t.trace_id,
                    "latency_us": round(t.latency_ns / 1000.0, 2),
                    "action": t.action.value,
                    "violation_types": [v.type.value for v in t.violations],
                }
                for t in self.turn_audits
            ],
        }


def decision_for(violations: List[Violation]) -> Decision:
    if not violations:
        return Decision.PASS
    top = max(v.severity for v in violations)
    if top >= Severity.CRITICAL:
        return Decision.BLOCK
    if top >= Severity.HIGH:
        return Decision.ESCALATE
    if top >= Severity.MEDIUM:
        return Decision.FLAG
    return Decision.PASS
