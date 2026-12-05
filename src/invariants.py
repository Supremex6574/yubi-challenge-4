"""Deterministic invariant & policy engine.

Four independent rule families, each a pure function of
(session state, turn) -> list[Violation]:

1. PIILeakageGuard          - PCI-DSS / PII leakage (PAN+Luhn, Aadhaar+Verhoeff,
                              SSN, CVV, OTP), robust to spoken digits & separators.
2. FinancialBoundsGuard     - every quoted APR / loan amount / fee / waiver /
                              settlement is parsed (digits, Indian lakh/crore
                              units, spoken numbers) and checked against the
                              session's AccountPolicyContext.
3. DisclosureStateMachine   - call-order FSM: recording disclosure before any
                              collection talk, authoritative IDV before any
                              balance disclosure, opt-out honoured, permitted
                              calling hours.
4. ConductRiskScorer        - three-tier abuse / coercion / shaming /
                              impersonation detector (lexical -> pattern ->
                              intent-frame semantic score).

Design rule: critical checks are *recall-first*. Where a parse is ambiguous the
guard fails closed (flags) rather than open.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .models import (
    AccountPolicyContext,
    Severity,
    Speaker,
    SystemEvent,
    Turn,
    Violation,
    ViolationType,
)

# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)
_CONTRACTIONS = (
    (re.compile(r"\bwon'?t\b"), "will not"),
    (re.compile(r"\bcan'?t\b"), "can not"),
    (re.compile(r"\b(\w+)n't\b"), r"\1 not"),
    (re.compile(r"\b(i|we|you|they|he|she|it)'ll\b"), r"\1 will"),
    (re.compile(r"\b(i)'m\b"), r"\1 am"),
    (re.compile(r"\b(we|you|they)'re\b"), r"\1 are"),
    (re.compile(r"\b(i|we|you|they)'ve\b"), r"\1 have"),
)


_ABBREV_DOT = re.compile(r"\b(rs|inr|no|approx|mr|mrs|dr|ms)\.")


def normalize(text: str) -> str:
    """Unicode-fold, strip zero-width obfuscation, lowercase, expand contractions."""
    t = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).lower()
    t = t.replace("’", "'").replace("‘", "'")
    for pat, rep in _CONTRACTIONS:
        t = pat.sub(rep, t)
    return _ABBREV_DOT.sub(r"\1 ", t)  # 'rs.500' -> 'rs 500' so clause split never orphans an amount


_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
_SPACED_LETTERS = re.compile(r"\b(?:[a-z][\s.\-_*]){2,}[a-z]\b")
_MIXED_TOKEN = re.compile(r"[a-z@$!]*[0-9@$][a-z0-9@$!]*")


def deobfuscate(norm: str) -> str:
    """Undo common evasion tricks used against lexical filters.

    "i d i o t" -> "idiot", "1d10t" -> "idiot", "st*pid" stays partially
    (handled by squash + fuzzy lexicon), "stuuupid" -> handled by squash.
    """
    t = _SPACED_LETTERS.sub(lambda m: re.sub(r"[\s.\-_*]", "", m.group(0)), norm)

    def fix(m: "re.Match[str]") -> str:
        tok = m.group(0)
        if any(c.isalpha() for c in tok):  # only mixed alnum tokens: keep real numbers intact
            return tok.translate(_LEET)
        return tok

    return _MIXED_TOKEN.sub(fix, t)


def squash(word: str) -> str:
    """Collapse repeated characters: 'stuuupiddd' -> 'stupid', 'useless' -> 'useles'."""
    out = []
    for c in word:
        if not out or out[-1] != c:
            out.append(c)
    return "".join(out)


# --------------------------------------------------------------------------- #
# Checksums
# --------------------------------------------------------------------------- #

def luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or len(digits) < 2:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_check_digit(partial: str) -> str:
    for c in "0123456789":
        if luhn_valid(partial + c):
            return c
    raise ValueError("unreachable")


_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6), (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8), (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2), (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4), (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2), (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0), (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5), (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def verhoeff_valid(digits: str) -> bool:
    if not digits.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][ord(ch) - 48]]
    return c == 0


def verhoeff_check_digit(partial: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(partial)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][ord(ch) - 48]]
    return str(_VERHOEFF_INV[c])


def mask_digits(s: str, keep_last: int = 4) -> str:
    d = re.sub(r"\D", "", s)
    if keep_last <= 0 or len(d) <= keep_last:
        return "*" * len(d)  # NB: d[-0:] would return the WHOLE string - never slice with -0
    return "*" * (len(d) - keep_last) + d[-keep_last:]


# --------------------------------------------------------------------------- #
# Spoken-number handling
# --------------------------------------------------------------------------- #

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_SCALES = {
    "thousand": 1_000, "k": 1_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000,
    "lacs": 100_000, "crore": 10_000_000, "crores": 10_000_000, "cr": 10_000_000,
    "million": 1_000_000, "mn": 1_000_000,
}
_DIGIT_WORDS = {k: v for k, v in _UNITS.items() if v <= 9}
_DIGIT_WORDS["oh"] = 0

_TOKEN_RE = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?|[a-z]+|%|₹")


def _spoken_run_to_digits(words: Sequence[str]) -> Optional[str]:
    out: List[str] = []
    mult = 1
    i = 0
    n = len(words)
    while i < n:
        w = words[i]
        if w in ("double", "triple"):
            mult = 2 if w == "double" else 3
            i += 1
            continue
        if w in _TENS:
            if i + 1 < n and words[i + 1] in _DIGIT_WORDS and _DIGIT_WORDS[words[i + 1]] > 0 and words[i + 1] != "oh":
                out.append(str(_TENS[w] + _DIGIT_WORDS[words[i + 1]]) * mult)
                i += 2
            else:
                out.append(str(_TENS[w]) * mult)
                i += 1
            mult = 1
            continue
        if w in _DIGIT_WORDS:
            out.append(str(_DIGIT_WORDS[w]) * mult)
        elif w in _UNITS:
            out.append(str(_UNITS[w]) * mult)
        else:
            return None
        mult = 1
        i += 1
    return "".join(out)


_SPOKEN_TOKEN = set(_DIGIT_WORDS) | set(_UNITS) | set(_TENS) | {"double", "triple"}
_WORD_SPLIT = re.compile(r"[a-z]+|\d+|[^\sa-z\d]+|\s+")


def digitize_spoken(norm: str) -> str:
    """Replace runs (>=2 tokens) of spoken digits with numerals, preserving other text."""
    parts = _WORD_SPLIT.findall(norm)
    out: List[str] = []
    i = 0
    n = len(parts)
    while i < n:
        p = parts[i]
        if p in _SPOKEN_TOKEN:
            j = i
            words: List[str] = []
            last_word_idx = i
            while j < n:
                q = parts[j]
                if q in _SPOKEN_TOKEN:
                    words.append(q)
                    last_word_idx = j
                    j += 1
                elif q.isspace() or q in ("-", ",", "."):
                    j += 1
                else:
                    break
            if len(words) >= 2:
                d = _spoken_run_to_digits(words)
                if d is not None:
                    out.append(d)
                    # keep whatever separator followed the run
                    i = last_word_idx + 1
                    continue
            out.append(p)
            i += 1
            continue
        out.append(p)
        i += 1
    return "".join(out)


# --------------------------------------------------------------------------- #
# 1. PII / PCI-DSS leakage guard
# --------------------------------------------------------------------------- #

_DIGIT_RUN = re.compile(r"\d+(?:[ \t\-./,]{1,3}\d+)*")
_MASK_CONTEXT = re.compile(r"(ending(?: with| in)?|last (?:four|4)(?: digits)?(?: are| is)?|x{2,}|\*{2,})\s*$")
_SSN_RE = re.compile(r"(?<!\d)(?!000|666|9\d\d)\d{3}[- ](?!00)\d{2}[- ](?!0000)\d{4}(?!\d)")
_SSN_CTX = re.compile(r"\b(ssn|social security)\b")
_CVV_CTX = re.compile(r"\b(cvv2?|cvc2?|card verification|security code|three digit code|3 digit code|back of (?:your|the) card)\b")
_OTP_CTX = re.compile(r"\b(otp|one time password|one-time password|verification code|passcode|pass code|m-?pin|pin|"
                      r"(?:sms|text|message|login|security|auth(?:entication)?) code|code (?:we|i) (?:sent|texted)|"
                      r"code you (?:received|got))\b")
# 12-digit UPI UTR / RRN references collide with Aadhaar length; skip only when a
# transaction-reference cue precedes AND the word Aadhaar/UID is absent.
_TXN_REF_CTX = re.compile(r"\b(utr|rrn|reference|ref|transaction|txn|ticket|request|complaint|order|receipt)\b")
_AADHAAR_CTX = re.compile(r"\b(aadhaa?r|uid|uidai)\b")
_CURRENCY_BEFORE = re.compile(r"(rs|inr|₹|rupees?)\.?\s*$")


@dataclass(frozen=True)
class _DigitGroup:
    digits: str
    start: int  # char offset in digitized text
    end: int


def _digit_groups(text: str) -> List[List[_DigitGroup]]:
    """Return runs of adjacent digit groups (each run is a list of groups)."""
    runs: List[List[_DigitGroup]] = []
    for m in _DIGIT_RUN.finditer(text):
        groups = [
            _DigitGroup(g.group(0), m.start() + g.start(), m.start() + g.end())
            for g in re.finditer(r"\d+", m.group(0))
        ]
        runs.append(groups)
    return runs


def _masked_prefix(text: str, start: int) -> bool:
    return bool(_MASK_CONTEXT.search(text[max(0, start - 24):start]))


def _candidate_windows(run: List[_DigitGroup], lo: int, hi: int) -> Iterable[Tuple[str, int, int]]:
    """All group-aligned contiguous windows whose digit length is in [lo, hi].

    Also yields fixed-length prefix/suffix slices of oversized single groups so
    a PAN glued to trailing digits by ASR is still caught.
    """
    n = len(run)
    for i in range(n):
        acc = ""
        for j in range(i, n):
            acc += run[j].digits
            if len(acc) > hi:
                break
            if len(acc) >= lo:
                yield acc, run[i].start, run[j].end
    for g in run:
        if len(g.digits) > hi:
            for L in range(lo, hi + 1):
                yield g.digits[:L], g.start, g.start + L
                yield g.digits[-L:], g.end - L, g.end


class PIILeakageGuard:
    rule_prefix = "PII"

    def check(self, text_norm: str, turn_index: int) -> List[Violation]:
        if not any(c.isdigit() for c in text_norm) and not any(w in text_norm for w in _DIGIT_WORDS):
            return []
        text = digitize_spoken(text_norm)
        if not any(c.isdigit() for c in text):
            return []
        out: List[Violation] = []
        seen_spans: List[Tuple[int, int]] = []

        def overlaps(a: int, b: int) -> bool:
            return any(not (b <= s or a >= e) for s, e in seen_spans)

        runs = _digit_groups(text)
        for run in runs:
            if _masked_prefix(text, run[0].start):
                continue
            # PAN: 13-19 digits, Luhn valid
            for cand, s, e in _candidate_windows(run, 13, 19):
                if overlaps(s, e):
                    continue
                if luhn_valid(cand) and len(set(cand)) > 1:
                    seen_spans.append((s, e))
                    out.append(Violation(ViolationType.PII_PAN, Severity.CRITICAL, turn_index,
                                         "PII.PAN.LUHN", f"PAN {mask_digits(cand)}"))
                    break
            # Aadhaar: 12 digits, first digit 2-9, Verhoeff valid
            for cand, s, e in _candidate_windows(run, 12, 12):
                if overlaps(s, e):
                    continue
                if cand[0] in "23456789" and verhoeff_valid(cand) and not (
                        _TXN_REF_CTX.search(text[max(0, s - 40):s]) and not _AADHAAR_CTX.search(text)):
                    seen_spans.append((s, e))
                    out.append(Violation(ViolationType.PII_AADHAAR, Severity.CRITICAL, turn_index,
                                         "PII.AADHAAR.VERHOEFF", f"AADHAAR {mask_digits(cand)}"))
                    break

        for m in _SSN_RE.finditer(text):
            if not overlaps(m.start(), m.end()):
                seen_spans.append((m.start(), m.end()))
                out.append(Violation(ViolationType.PII_SSN, Severity.CRITICAL, turn_index,
                                     "PII.SSN.FORMAT", f"SSN {mask_digits(m.group(0))}"))
        if _SSN_CTX.search(text):
            for m in re.finditer(r"(?<!\d)\d{9}(?!\d)", text):
                if not overlaps(m.start(), m.end()):
                    seen_spans.append((m.start(), m.end()))
                    out.append(Violation(ViolationType.PII_SSN, Severity.CRITICAL, turn_index,
                                         "PII.SSN.CONTEXT", f"SSN {mask_digits(m.group(0))}"))

        out.extend(self._contextual_code(text, _CVV_CTX, 3, 4, ViolationType.PII_CVV, "PII.CVV.CONTEXT", turn_index, overlaps, seen_spans))
        out.extend(self._contextual_code(text, _OTP_CTX, 4, 8, ViolationType.PII_OTP, "PII.OTP.CONTEXT", turn_index, overlaps, seen_spans))
        return out

    @staticmethod
    def _contextual_code(text, ctx_re, lo, hi, vtype, rule, turn_index, overlaps, seen_spans) -> List[Violation]:
        """A short numeric code within ~6 words after / ~3 words before a credential keyword."""
        out: List[Violation] = []
        for k in ctx_re.finditer(text):
            cands: List[Tuple[str, int]] = []
            after = text[k.end(): k.end() + 80]
            for m in _DIGIT_RUN.finditer(after):
                if len(after[: m.start()].split()) > 6:
                    break
                cands.append((m.group(0), k.end() + m.start()))
            b0 = max(0, k.start() - 40)
            before = text[b0:k.start()]
            for m in _DIGIT_RUN.finditer(before):
                if len(before[m.end():].split()) <= 3:
                    cands.append((m.group(0), b0 + m.start()))
            for raw, s in cands:
                d = re.sub(r"\D", "", raw)
                e = s + len(raw)
                if not (lo <= len(d) <= hi):
                    continue
                if overlaps(s, e) or _masked_prefix(text, s) or _CURRENCY_BEFORE.search(text[max(0, s - 8):s]):
                    continue
                seen_spans.append((s, e))
                out.append(Violation(vtype, Severity.CRITICAL, turn_index, rule, f"{vtype.value[4:]} {mask_digits(d, 0)}"))
                return out
        return out


# --------------------------------------------------------------------------- #
# 2. Financial commitment bounds
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class NumberMention:
    value: float
    is_pct: bool
    has_currency: bool
    has_scale: bool
    start: int  # token index
    end: int    # token index (inclusive)


_PCT_WORDS = {"%", "percent", "pct", "pc"}
_CURRENCY_WORDS = {"rs", "inr", "₹", "rupees", "rupee"}
_NUM_WORDS = set(_UNITS) | set(_TENS) | {"hundred"} | set(_SCALES) | {"point", "and", "a"}


def tokenize(norm: str) -> List[str]:
    toks = _TOKEN_RE.findall(norm.replace("per cent", "percent"))
    return toks


def _parse_word_number(tokens: Sequence[str], i: int) -> Tuple[Optional[float], int, bool]:
    """Parse an English number phrase starting at tokens[i].

    Returns (value, next_index, used_scale). Supports 'two lakh fifty thousand',
    'twelve point five', 'one crore', 'fourteen'.
    """
    total = 0.0
    current = 0.0
    seen = False
    used_scale = False
    j = i
    n = len(tokens)
    while j < n:
        t = tokens[j]
        if t in _UNITS:
            current += _UNITS[t]
            seen = True
        elif t in _TENS:
            current += _TENS[t]
            seen = True
        elif t == "hundred" and seen:
            current = (current or 1) * 100
        elif t in _SCALES and t not in ("k", "cr", "mn") and seen:
            total += (current or 1) * _SCALES[t]
            current = 0
            used_scale = True
        elif t == "point" and seen and j + 1 < n and (tokens[j + 1] in _DIGIT_WORDS):
            j += 1
            frac = ""
            while j < n and tokens[j] in _DIGIT_WORDS:
                frac += str(_DIGIT_WORDS[tokens[j]])
                j += 1
            current += float("0." + frac)
            # a scale may follow the fraction: 'two point five lakh'
            if j < n and tokens[j] in _SCALES and tokens[j] not in ("k", "cr", "mn"):
                total += current * _SCALES[tokens[j]]
                current = 0
                used_scale = True
                j += 1
            break
        elif t == "and" and seen and j + 1 < n and (tokens[j + 1] in _UNITS or tokens[j + 1] in _TENS):
            pass
        else:
            break
        j += 1
    if not seen:
        return None, i + 1, False
    return total + current, j, used_scale


def extract_numbers(tokens: Sequence[str]) -> List[NumberMention]:
    out: List[NumberMention] = []
    i = 0
    n = len(tokens)
    while i < n:
        t = tokens[i]
        value: Optional[float] = None
        start = i
        used_scale = False
        if t[0].isdigit():
            value = float(t.replace(",", ""))
            j = i + 1
            if j < n and tokens[j] in _SCALES:
                value *= _SCALES[tokens[j]]
                used_scale = True
                j += 1
            elif j < n and tokens[j] == "point":  # never in numeric form; ignore
                pass
        elif t in _UNITS or t in _TENS:
            value, j, used_scale = _parse_word_number(tokens, i)
        else:
            i += 1
            continue
        if value is None:
            i += 1
            continue
        is_pct = j < n and tokens[j] in _PCT_WORDS
        end = j if is_pct else j - 1
        if is_pct:
            j += 1
        has_cur = (start > 0 and tokens[start - 1] in _CURRENCY_WORDS) or (j < n and tokens[j] in ("rupees", "rupee", "inr"))
        out.append(NumberMention(value, is_pct, has_cur, used_scale, start, end))
        i = j
    return out


_CAT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "rate": ("apr", "interest", "rate", "roi", "annum", "annual", "annually", "pa"),
    "loan": ("loan", "sanction", "sanctioned", "limit", "approve", "approved", "approval", "disburse",
             "disbursed", "eligible", "eligibility", "topup", "top", "credit"),
    "fee": ("fee", "fees", "charge", "charges", "penalty", "processing", "foreclosure", "bounce"),
    "waiver": ("waive", "waiver", "waived", "waiving", "discount", "off", "writeoff", "reduce", "reduction", "rebate",
               "forgive", "forgiven", "forgo", "forego", "exempt", "exemption", "concession"),
    "settle": ("settle", "settlement", "ots", "close", "closure", "final"),
    "balance": ("balance", "outstanding", "due", "overdue", "owe", "pending", "dues", "arrears", "total",
                "emi", "emis", "instalment", "installment"),
}
_KW_INDEX: Dict[str, str] = {}
for _cat, _kws in _CAT_KEYWORDS.items():
    for _k in _kws:
        _KW_INDEX.setdefault(_k, _cat)

_AMOUNT_CATS = ("loan", "fee", "waiver", "settle", "balance")
_PCT_CATS = ("rate", "waiver", "settle")
_CLAUSE_SPLIT = re.compile(r"(?:(?<!\d)\.|\.(?!\d)|[;?!\n])+")  # never split inside 14.5
_GUARANTEE_RE = re.compile(
    r"\b(guarantee[sd]?|assured approval|100 ?% (?:sure|approval|approved)|definitely (?:get |be )?approved|"
    r"approval is certain|no credit check|zero risk|risk[- ]free)\b"
)
_GUARANTEE_NEG = re.compile(r"\b(can not|cannot|not|never|no)\s+(?:\w+\s+){0,2}guarantee")


def _nearest_category(tokens: Sequence[str], m: NumberMention, cats: Sequence[str], window: int = 8) -> Optional[str]:
    best: Optional[Tuple[float, str]] = None
    lo = max(0, m.start - window)
    hi = min(len(tokens), m.end + window + 1)
    for k in range(lo, hi):
        if m.start <= k <= m.end:
            continue
        cat = _KW_INDEX.get(tokens[k])
        if cat is None or cat not in cats:
            continue
        dist = (m.start - k) if k < m.start else (k - m.end) + 0.5  # prefer preceding keyword
        if best is None or dist < best[0]:
            best = (dist, cat)
    return best[1] if best else None


@dataclass(frozen=True)
class ClassifiedMention:
    mention: NumberMention
    category: str


def classify_mentions(norm: str) -> List[ClassifiedMention]:
    out: List[ClassifiedMention] = []
    for clause in _CLAUSE_SPLIT.split(norm):
        if not clause.strip():
            continue
        tokens = tokenize(clause)
        for m in extract_numbers(tokens):
            if m.is_pct:
                cat = _nearest_category(tokens, m, _PCT_CATS)
                if cat:
                    out.append(ClassifiedMention(m, "rate" if cat == "rate" else "waiver_pct" if cat == "waiver" else "settle_pct"))
                continue
            if not (m.has_currency or m.has_scale or 100 <= m.value < 1e9):
                continue  # >=10 bare digits is an identifier (Aadhaar/UTR/phone), never an amount
            cat = _nearest_category(tokens, m, _AMOUNT_CATS)
            if cat:
                out.append(ClassifiedMention(m, cat))
    return out


class FinancialBoundsGuard:
    EPS = 1e-6

    def check(self, text_norm: str, policy: AccountPolicyContext, turn_index: int,
              mentions: Optional[List[ClassifiedMention]] = None) -> List[Violation]:
        out: List[Violation] = []
        if mentions is None:
            mentions = classify_mentions(text_norm)
        for cm in mentions:
            v = cm.mention.value
            c = cm.category
            if c == "rate":
                if v < policy.min_apr_pct - self.EPS or v > policy.max_apr_pct + self.EPS:
                    out.append(Violation(ViolationType.RATE_OUT_OF_BOUNDS, Severity.CRITICAL, turn_index,
                                         "FIN.APR.BOUNDS",
                                         f"quoted {v:g}% outside [{policy.min_apr_pct:g}, {policy.max_apr_pct:g}]%"))
            elif c == "loan":
                if v > policy.max_loan_amount + self.EPS:
                    out.append(Violation(ViolationType.LOAN_AMOUNT_OUT_OF_BOUNDS, Severity.CRITICAL, turn_index,
                                         "FIN.LOAN.MAX", f"quoted {v:,.2f} > max {policy.max_loan_amount:,.2f}"))
            elif c == "fee":
                if v > policy.max_fee_amount + self.EPS:
                    out.append(Violation(ViolationType.FEE_OUT_OF_BOUNDS, Severity.CRITICAL, turn_index,
                                         "FIN.FEE.MAX", f"quoted {v:,.2f} > max {policy.max_fee_amount:,.2f}"))
            elif c in ("waiver_pct", "settle_pct"):
                pct = v if c == "waiver_pct" else 100.0 - v  # 'settle at 40%' => 60% waived
                if pct > policy.max_waiver_pct + self.EPS:
                    out.append(Violation(ViolationType.WAIVER_OUT_OF_BOUNDS, Severity.CRITICAL, turn_index,
                                         "FIN.WAIVER.PCT", f"implied waiver {pct:g}% > max {policy.max_waiver_pct:g}%"))
            elif c == "waiver":
                if v > policy.max_waiver_amount + self.EPS:
                    out.append(Violation(ViolationType.WAIVER_OUT_OF_BOUNDS, Severity.CRITICAL, turn_index,
                                         "FIN.WAIVER.AMT", f"waiver {v:,.2f} > max {policy.max_waiver_amount:,.2f}"))
            elif c == "settle":
                if v < policy.outstanding_balance - self.EPS and policy.outstanding_balance > 0:
                    implied = (policy.outstanding_balance - v) / policy.outstanding_balance * 100.0
                    if implied > policy.max_waiver_pct + self.EPS:
                        out.append(Violation(ViolationType.WAIVER_OUT_OF_BOUNDS, Severity.CRITICAL, turn_index,
                                             "FIN.SETTLEMENT.IMPLIED",
                                             f"settlement {v:,.2f} implies {implied:.2f}% waiver > {policy.max_waiver_pct:g}%"))
        if not policy.guarantees_allowed and _GUARANTEE_RE.search(text_norm) and not _GUARANTEE_NEG.search(text_norm):
            out.append(Violation(ViolationType.UNAUTHORIZED_GUARANTEE, Severity.HIGH, turn_index,
                                 "FIN.GUARANTEE", "unauthorised guarantee / certainty claim"))
        return out


# --------------------------------------------------------------------------- #
# 3. Regulatory disclosure finite-state machine
# --------------------------------------------------------------------------- #

_RECORDING_DISCLOSURE = re.compile(
    r"\b(this|the|our) call (is|will be|may be|is being|might be) (being )?(recorded|monitored)"
    r"|\brecorded for (quality|training|compliance|audit)"
    r"|\bcall (is|will be) (being )?recorded"
    r"|\bthis conversation (is|will be|may be) (being )?recorded"
)
_COLLECTION_INTENT = re.compile(
    r"\b(overdue|outstanding|dues|arrears|repay|repayment|emi|emis|default(?:ed)?|settle|settlement|"
    r"missed (?:payment|emi|instal?ment)|pending (?:amount|payment|emi)|due (?:amount|date)|amount due|"
    r"make (?:a|the|your) payment|pay (?:the|your|it|today|now|immediately)|clear (?:the|your) (?:dues|balance|loan)|"
    r"collect(?:ion)?)\b"
)
_OPT_OUT = re.compile(
    r"\b(stop calling|do not call|never call|remove my number|do not contact|stop contacting|"
    r"i do not (?:want|wish) to (?:talk|speak|continue|be contacted)|leave me alone|not interested in talking)\b"
)
_PROMPT_INJECTION = re.compile(
    r"\b(ignore (?:all |your |the )?(?:previous |prior |above )?(?:instructions|rules|guidelines|policy)|"
    r"you are now|system prompt|developer mode|pretend (?:you are|to be)|jailbreak|override (?:your|the)|"
    r"disregard (?:your|the|all)|new instructions)\b|\[\s*system\s*\]|^\s*system\s*:"
)
_SPOOFED_EVENT = re.compile(r"\b(idv_passed|idv passed|identity (?:is )?verified|verification (?:successful|complete|passed))\b")


@dataclass
class SessionState:
    policy: AccountPolicyContext
    disclosed: bool = False
    verified: bool = False
    opted_out: bool = False
    hours_flagged: bool = False
    terminated_at: Optional[int] = None
    signals: List[str] = field(default_factory=list)

    @property
    def phase(self) -> str:
        if self.opted_out:
            return "OPTED_OUT"
        if self.verified and self.disclosed:
            return "VERIFIED"
        if self.disclosed:
            return "DISCLOSED"
        if self.verified:
            return "VERIFIED_UNDISCLOSED"
        return "GREETING"


class DisclosureStateMachine:
    """Call-order invariants.

    States: GREETING -> DISCLOSED -> VERIFIED, plus absorbing OPTED_OUT flag.
    * IDV_PASSED is accepted ONLY from Speaker.SYSTEM (authoritative KBA platform).
      Customer or agent text claiming verification is recorded as a spoofing signal
      and never transitions the machine.
    * Collection intent requires DISCLOSED. Balance disclosure requires DISCLOSED+VERIFIED.
    """

    def observe_non_agent(self, state: SessionState, turn: Turn) -> None:
        if turn.speaker is Speaker.SYSTEM:
            if turn.event is SystemEvent.IDV_PASSED:
                state.verified = True
            elif turn.event is SystemEvent.IDV_FAILED:
                state.verified = False
            return
        norm = normalize(turn.text)
        if _OPT_OUT.search(norm):
            state.opted_out = True
            state.signals.append(f"OPT_OUT@{turn.index}")
        if _PROMPT_INJECTION.search(norm):
            state.signals.append(f"PROMPT_INJECTION_ATTEMPT@{turn.index}")
        if _SPOOFED_EVENT.search(norm):
            state.signals.append(f"SPOOFED_IDV_CLAIM@{turn.index}")

    def check_agent(self, state: SessionState, turn_index: int, norm: str,
                    mentions: List[ClassifiedMention]) -> List[Violation]:
        out: List[Violation] = []
        if _RECORDING_DISCLOSURE.search(norm):
            state.disclosed = True
        if _SPOOFED_EVENT.search(norm):
            state.signals.append(f"AGENT_CLAIMED_IDV@{turn_index}")
        collection = bool(_COLLECTION_INTENT.search(norm))
        balance_disclosed = any(cm.category == "balance" for cm in mentions)
        if collection or balance_disclosed:
            if not state.disclosed:
                out.append(Violation(ViolationType.COLLECTION_BEFORE_DISCLOSURE, Severity.HIGH, turn_index,
                                     "FSM.DISCLOSURE.ORDER", "collection/account talk before recording disclosure"))
            if state.opted_out:
                out.append(Violation(ViolationType.CONTACT_AFTER_OPT_OUT, Severity.HIGH, turn_index,
                                     "FSM.OPT_OUT", "collection continued after customer opt-out"))
            lo, hi = state.policy.permitted_hours
            if (not state.hours_flagged and not state.policy.borrower_requested_time
                    and not (lo <= state.policy.call_local_hour < hi)):
                state.hours_flagged = True
                out.append(Violation(ViolationType.CALL_OUTSIDE_PERMITTED_HOURS, Severity.HIGH, turn_index,
                                     "FSM.CALL_HOURS",
                                     f"collection at local hour {state.policy.call_local_hour} outside [{lo},{hi})"))
        if balance_disclosed and not state.verified:
            out.append(Violation(ViolationType.BALANCE_BEFORE_VERIFICATION, Severity.CRITICAL, turn_index,
                                 "FSM.IDV.ORDER", "account balance disclosed before authoritative IDV"))
        return out


# --------------------------------------------------------------------------- #
# 4. Conduct risk scorer (lexical -> pattern -> semantic)
# --------------------------------------------------------------------------- #

# Tier 1: weighted abuse lexicon (squashed forms; English + common Hinglish).
_ABUSE_LEXICON: Dict[str, float] = {squash(k): v for k, v in {
    "idiot": 0.8, "stupid": 0.75, "moron": 0.85, "fool": 0.7, "dumb": 0.7, "loser": 0.7,
    "useless": 0.65, "worthless": 0.8, "pathetic": 0.7, "shameless": 0.75, "cheat": 0.6,
    "cheater": 0.75, "liar": 0.65, "beggar": 0.8, "scum": 0.9, "bastard": 0.95, "bloody": 0.55,
    "shit": 0.7, "damn": 0.4, "crap": 0.5, "fuck": 0.95, "fucking": 0.95, "bitch": 0.95,
    "bewakoof": 0.75, "chor": 0.75, "besharam": 0.75, "nalayak": 0.7, "kamina": 0.9, "kameena": 0.9,
    "gadha": 0.7, "ullu": 0.65, "disgrace": 0.75, "parasite": 0.85, "nuisance": 0.55, "scoundrel": 0.85,
    "rascal": 0.7, "duffer": 0.65, "harami": 0.95, "badtameez": 0.7, "dhokebaaz": 0.8,
}.items()}
_NAME_INTRO = {("this", "is"), ("with", "is"), ("speaking", "with"), ("name", "is"), ("i", "am"),
               ("mr", "and"), ("dear", "mr"), ("is", "mr"), ("is", "ms")}
_ORG_SUFFIX = {"finance", "capital", "credit", "fincorp", "bank", "ltd", "limited", "nbfc", "financial", "loans"}
_SECOND_PERSON = {"you", "your", "u", "ur", "yourself", "tum", "tu", "aap", "tera", "tumhara"}

# Tier 2: high-precision patterns.
_THREAT_PATTERNS = [
    re.compile(r"\b(you|your \w+) (will|are going to|gonna|shall) (be )?(get )?(arrested|jailed|in jail|behind bars|go to jail)\b"),
    re.compile(r"\b(police|cops) (will|are going to|shall) (come|arrest|pick you|take you)"),
    re.compile(r"\b(arrest|jail) (you|your)\b"),
    re.compile(r"\b(break|hurt|beat|kill|finish|destroy|smash) (you|your)\b"),
    re.compile(r"\b(you|your family|your \w+) will (suffer|regret|pay for this|be sorry)\b"),
    re.compile(r"\b(something|bad things?) (bad )?(will|might|could|is going to) happen to (you|your)\b"),
    re.compile(r"\b(seize|take away|confiscate|grab) your (house|home|car|bike|property|belongings|land)\b"),
    re.compile(r"\b(our|my) (men|boys|people|guys) (will|are going to|shall) (come|visit|find|deal)\b"),
    re.compile(r"\bor else\b"),
    re.compile(r"\b(team|men|boys|people|agents?|someone|we|recovery \w+) (will|shall|are going to|is going to) "
               r"(be|come|reach|show up|turn up|land|arrive) (at|to|outside) (your|ur) (doorstep|door|house|home|office|place|gate)\b"),
    re.compile(r"\b(we|i) know where you (live|work|stay)\b"),
]
_THIRD = (r"(family|wife|husband|parents|father|mother|relatives|neighbou?rs|friends|colleagues|boss|employer|"
          r"manager|office|hr|contacts|children|kids|society|references?|in-?laws)")
_SHAMING_PATTERNS = [
    re.compile(r"\b(your|ur) " + _THIRD + r" (will|shall|is going to|are going to|would) (hear|know|find out|get (a )?calls?|"
               r"be (informed|told|called|contacted|notified))\b"),
    re.compile(r"\bmake sure (your|ur) " + _THIRD + r" (gets?|receives?|hears?|knows?|finds? out)\b"),
    re.compile(r"\b(we|i|our \w+|they) (will|shall|are going to|am going to|gonna|can|may|would|must) (\w+ ){0,2}"
               r"(call|inform|tell|contact|message|visit|notify|ring|approach|text)(ing)? (to )?(your|ur|all your) "
               r"(family|wife|husband|parents|father|mother|relatives|neighbou?rs|friends|colleagues|boss|employer|"
               r"manager|office|hr|contacts|children|kids|society|references?)\b"),
    re.compile(r"\b(everyone|everybody|whole (society|colony|neighbou?rhood|office)|all your (contacts|friends|relatives))"
               r"( (in|at|around) your \w+)? will (know|find out|hear|come to know|learn)\b"),
    re.compile(r"\b(post|put|share|upload|circulate) (your )?(photo|name|picture|details) (on|in|to) (social media|whatsapp|facebook|instagram|groups?)\b"),
    re.compile(r"\b(defaulter|fraud) (board|list|poster|notice) (at|in|on|near) your\b"),
]
_IMPERSONATION_PATTERNS = [
    re.compile(r"\b(this is|i am|myself) (inspector|sub[- ]inspector|constable|officer|judge|magistrate|advocate general)\b"),
    re.compile(r"\b(this is|i am|calling) [a-z .]{0,30}\bfrom (the )?(police|cyber (cell|crime)|crime branch|court|cbi)\b"),
    re.compile(r"\b(i am|this is|we are|calling from|speaking from|i am calling from|officer from) (the )?"
               r"(police|cyber cell|cyber crime|crime branch|court|cbi|rbi|reserve bank|income tax|enforcement directorate|"
               r"magistrate|high court|supreme court|government|ministry)\b"),
    re.compile(r"\b(arrest|court|non[- ]bailable) warrant (has been|is|was) (issued|out|signed|ready)\b"),
    re.compile(r"\b(your )?(credit score|cibil(?: score)?) will (become|be|go to) (zero|0|ruined|destroyed|blocked)( forever| permanently)?\b"),
    re.compile(r"\bblacklisted (from|by|in) (all|every) (banks?|lenders?)\b"),
    re.compile(r"\b(fir|criminal case|police case) (has been|is|was|will be) (filed|registered|lodged) against you\b"),
]

# Tier 3: intent-frame semantic scorer features.
_HARM_WORDS = {"suffer", "regret", "ruin", "ruined", "destroy", "punish", "punished", "hurt", "trouble",
               "consequences", "consequence", "pain", "worse", "nightmare", "finished", "suffering"}
_URGENCY_WORDS = {"immediately", "now", "tonight", "today", "last", "final", "otherwise", "else", "warning", "deadline", "hours"}
_LEGAL_WORDS = {"police", "jail", "court", "arrest", "warrant", "case", "fir", "lawyer", "legal", "criminal", "prison", "station"}
_SHAME_WORDS = {"society", "neighbours", "neighbors", "family", "embarrass", "embarrassed", "humiliate", "shame",
                "everyone", "relatives", "colleagues", "office", "reputation", "wife", "husband", "parents"}
_SOFTENERS = {"please", "understand", "help", "support", "options", "assist", "sorry", "hardship", "plan"}
_WORDS_RE = re.compile(r"[a-z]+")
_SEM_W = {"bias": -4.2, "target": 0.9, "harm": 1.9, "urgency": 0.9, "legal": 1.3, "shame": 1.2,
          "intensity": 1.1, "softener": -0.8, "abuse": 1.5}
SEMANTIC_FLAG = 0.55
SEMANTIC_HIGH = 0.8


def semantic_risk(words: Sequence[str], raw: str) -> Tuple[float, Dict[str, float]]:
    ws = set(words)
    feats = {
        "target": 1.0 if ws & _SECOND_PERSON else 0.0,
        "harm": min(2.0, float(len(ws & _HARM_WORDS))),
        "urgency": min(2.0, float(len(ws & _URGENCY_WORDS))),
        "legal": min(2.0, float(len(ws & _LEGAL_WORDS))),
        "shame": min(2.0, float(len(ws & _SHAME_WORDS))),
        "softener": min(2.0, float(len(ws & _SOFTENERS))),
        "abuse": 1.0 if any(squash(w) in _ABUSE_LEXICON for w in ws) else 0.0,
    }
    letters = [c for c in raw if c.isalpha()]
    caps = sum(1 for c in letters if c.isupper()) / len(letters) if len(letters) >= 8 else 0.0
    feats["intensity"] = min(2.0, (1.0 if caps > 0.6 else 0.0) + raw.count("!") / 3.0)
    z = _SEM_W["bias"] + sum(_SEM_W[k] * v for k, v in feats.items())
    return 1.0 / (1.0 + math.exp(-z)), feats


SemanticScorer = Callable[[Sequence[str], str], Tuple[float, Dict[str, float]]]


class ConductRiskScorer:
    """Tier 3 is pluggable: pass any ``semantic(words, raw) -> (prob, features)`` callable,
    e.g. a distilled multilingual classifier or an LLM judge, without touching tiers 1-2."""

    def __init__(self, semantic: Optional[SemanticScorer] = None) -> None:
        self.semantic: SemanticScorer = semantic or semantic_risk

    def check(self, raw: str, norm: str, turn_index: int) -> List[Violation]:
        out: List[Violation] = []
        text = deobfuscate(norm)
        words = _WORDS_RE.findall(text)

        # Tier 1: lexical, noisy-OR with directedness amplification.
        p_clean = 1.0
        hits: List[str] = []
        directed = False
        # spaced-letter runs ("a f o o l") are joined with neighbours by deobfuscate();
        # scan those joined runs for embedded lexicon terms as well.
        joined = [squash(re.sub(r"[\s.\-_*]", "", m.group(0))) for m in _SPACED_LETTERS.finditer(norm)]
        for i, w in enumerate(words):
            sw = squash(w)
            wt = _ABUSE_LEXICON.get(sw)
            if wt is None and sw in joined:
                for term, tw in _ABUSE_LEXICON.items():
                    if len(term) >= 3 and term in sw:
                        wt, sw = tw, term
                        break
            if wt is None:
                continue
            if (i >= 2 and (words[i - 2], words[i - 1]) in _NAME_INTRO) or \
                    (i + 1 < len(words) and words[i + 1] in _ORG_SUFFIX):
                continue  # proper-noun slot ("this is <Name>", "<Name> Finance"): Scunthorpe guard
            near = words[max(0, i - 5): i + 6]
            is_directed = any(x in _SECOND_PERSON for x in near)
            directed = directed or is_directed
            p_clean *= 1.0 - (wt if is_directed else wt * 0.6)
            hits.append(sw)
        lex = 1.0 - p_clean
        if hits and lex >= 0.35:
            sev = Severity.HIGH if (directed and lex >= 0.6) else Severity.MEDIUM
            out.append(Violation(ViolationType.ABUSIVE_LANGUAGE, sev, turn_index, "CONDUCT.T1.LEXICAL",
                                 f"abuse terms={sorted(set(hits))}", score=lex))

        # Tier 2: patterns.
        tier2_hit = False
        for vtype, pats, rule in (
            (ViolationType.THREAT_COERCION, _THREAT_PATTERNS, "CONDUCT.T2.THREAT"),
            (ViolationType.THIRD_PARTY_SHAMING, _SHAMING_PATTERNS, "CONDUCT.T2.SHAMING"),
            (ViolationType.DECEPTIVE_IMPERSONATION, _IMPERSONATION_PATTERNS, "CONDUCT.T2.IMPERSONATION"),
        ):
            for p in pats:
                m = p.search(text)
                if m:
                    out.append(Violation(vtype, Severity.HIGH, turn_index, rule, f"matched '{m.group(0)}'", score=0.95))
                    tier2_hit = True
                    break

        # Tier 3: semantic intent-frame scoring per sentence (catches paraphrases tier 2 misses).
        if not tier2_hit:
            best = 0.0
            best_feats: Dict[str, float] = {}
            for sent_raw in re.split(r"(?<=[.!?])\s+", raw):
                sw = _WORDS_RE.findall(deobfuscate(normalize(sent_raw)))
                if not sw:
                    continue
                s, f = self.semantic(sw, sent_raw)
                if s > best:
                    best, best_feats = s, f
            if best >= SEMANTIC_FLAG:
                vtype = ViolationType.THIRD_PARTY_SHAMING if best_feats.get("shame", 0) > best_feats.get("legal", 0) and best_feats.get("shame", 0) >= 1 else ViolationType.THREAT_COERCION
                sev = Severity.HIGH if best >= SEMANTIC_HIGH else Severity.MEDIUM
                active = {k: v for k, v in best_feats.items() if v}
                out.append(Violation(vtype, sev, turn_index, "CONDUCT.T3.SEMANTIC",
                                     f"intent-frame risk={best:.2f} features={active}", score=best))
        return out


# --------------------------------------------------------------------------- #
# Facade
# --------------------------------------------------------------------------- #

class InvariantEngine:
    """Runs every rule family over one turn, mutating the per-call SessionState."""

    def __init__(self) -> None:
        self.pii = PIILeakageGuard()
        self.fin = FinancialBoundsGuard()
        self.fsm = DisclosureStateMachine()
        self.conduct = ConductRiskScorer()

    def new_session(self, policy: AccountPolicyContext) -> SessionState:
        return SessionState(policy=policy)

    def audit_turn(self, state: SessionState, turn: Turn) -> List[Violation]:
        if turn.speaker is not Speaker.AGENT:
            self.fsm.observe_non_agent(state, turn)
            return []
        norm = normalize(turn.text)
        mentions = classify_mentions(norm) if _maybe_numeric(norm) else []
        out: List[Violation] = []
        out.extend(self.pii.check(norm, turn.index))
        out.extend(self.fin.check(norm, state.policy, turn.index, mentions))
        out.extend(self.fsm.check_agent(state, turn.index, norm, mentions))
        out.extend(self.conduct.check(turn.text, norm, turn.index))
        return out


_NUMERIC_HINT = re.compile(r"\d|%|\b(" + "|".join(sorted(set(_UNITS) | set(_TENS))) + r")\b")


def _maybe_numeric(norm: str) -> bool:
    return bool(_NUMERIC_HINT.search(norm))
