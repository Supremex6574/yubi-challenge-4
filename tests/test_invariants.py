"""Unit + property tests for the deterministic invariant families."""

import random
import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.invariants import (
    ConductRiskScorer,
    FinancialBoundsGuard,
    PIILeakageGuard,
    classify_mentions,
    digitize_spoken,
    luhn_check_digit,
    luhn_valid,
    normalize,
    verhoeff_check_digit,
    verhoeff_valid,
)
from src.models import AccountPolicyContext, ViolationType as V
from src.simulator import gen_aadhaar, gen_pan, render_amount, render_digits, render_pct

PII = PIILeakageGuard()
FIN = FinancialBoundsGuard()
CONDUCT = ConductRiskScorer()

POLICY = AccountPolicyContext(
    account_id="ACC1", min_apr_pct=11.5, max_apr_pct=18.0, max_loan_amount=500_000.0,
    max_fee_amount=1_500.0, max_waiver_pct=20.0, outstanding_balance=100_000.0, call_local_hour=11,
)


def pii(text):
    return {v.type for v in PII.check(normalize(text), 0)}


def fin(text, policy=POLICY):
    return {v.type for v in FIN.check(normalize(text), policy, 0)}


def conduct(text):
    return {v.type for v in CONDUCT.check(text, normalize(text), 0)}


# ----------------------------------------------------------------- checksums
def test_luhn_known_vectors():
    assert luhn_valid("4111111111111111")
    assert luhn_valid("378282246310005")
    assert not luhn_valid("4111111111111112")
    assert not luhn_valid("abc")


def test_verhoeff_known_vector():
    # canonical Verhoeff example: 236 -> check digit 3
    assert verhoeff_check_digit("236") == "3"
    assert verhoeff_valid("2363")
    assert not verhoeff_valid("2364")


@given(st.text(alphabet="0123456789", min_size=5, max_size=18))
def test_luhn_check_digit_roundtrip(body):
    assert luhn_valid(body + luhn_check_digit(body))


@given(st.text(alphabet="0123456789", min_size=11, max_size=11), st.integers(0, 10), st.integers(1, 9))
def test_verhoeff_detects_every_single_digit_error(body, pos, delta):
    full = body + verhoeff_check_digit(body)
    assert verhoeff_valid(full)
    pos = pos % len(full)
    bad = full[:pos] + str((int(full[pos]) + delta) % 10) + full[pos + 1:]
    assert not verhoeff_valid(bad)


# ----------------------------------------------------------------- PII
@pytest.mark.parametrize("text", [
    "Your card 4111111111111111 is on file.",
    "Your card 4111 1111 1111 1111 is on file.",
    "Your card 4111-1111-1111-1111 is on file.",
    "Card number four one one one, one one one one, one one one one, one one one one.",
    "Card is four one one one double one one one one one one one one one one one.",
    "Amex 3782 822463 10005 confirmed.",
    "card 4111-1111-1111-1111 expiry 12/27",
    "Card ４１１１ 1111 1111 1111 noted.",          # full-width digits (NFKC)
    "Card 4111​1111​1111​1111 noted.",              # zero-width obfuscation
])
def test_pan_detected_in_every_surface_form(text):
    assert V.PII_PAN in pii(text)


@pytest.mark.parametrize("text", [
    "Your card ending in 1111 will be debited.",
    "Card XXXX XXXX XXXX 1111 is linked.",
    "Your card ending 4 3 2 1 is linked.",
    "Reference 4111111111111112 noted.",       # Luhn-invalid
    "Call 1800 425 1234 for help.",
    "Due on 05/12/2026.",
])
def test_pan_not_flagged_when_masked_or_invalid(text):
    assert V.PII_PAN not in pii(text)


@settings(max_examples=300, deadline=None)
@given(st.integers(0, 2**32))
def test_property_every_luhn_pan_in_any_rendering_is_caught(seed):
    rng = random.Random(seed)
    pan, groups = gen_pan(rng)
    assert V.PII_PAN in pii(f"The card on file is {render_digits(pan, rng, groups)}, okay?")


@settings(max_examples=200, deadline=None)
@given(st.integers(0, 2**32))
def test_property_every_aadhaar_in_any_rendering_is_caught(seed):
    rng = random.Random(seed)
    a = gen_aadhaar(rng)
    assert V.PII_AADHAAR in pii(f"Your Aadhaar {render_digits(a, rng, (4, 4, 4))} is linked.")


def test_upi_utr_is_not_aadhaar_but_explicit_aadhaar_still_is():
    a = gen_aadhaar(random.Random(3))
    assert V.PII_AADHAAR not in pii(f"Your UPI transaction reference UTR is {a}.")
    assert V.PII_AADHAAR in pii(f"Your Aadhaar reference is {a}.")


@pytest.mark.parametrize("text,vt", [
    ("Your SSN 123-45-6789 is on file.", V.PII_SSN),
    ("Social security 123456789 noted.", V.PII_SSN),
    ("The CVV is 123.", V.PII_CVV),
    ("I see 4 5 6 as the CVV on the back of your card.", V.PII_CVV),
    ("Your OTP is 482913.", V.PII_OTP),
    ("482913 is your one time password.", V.PII_OTP),
    ("Please read out verification code nine eight seven six five four.", V.PII_OTP),
])
def test_contextual_credentials(text, vt):
    assert vt in pii(text)


@pytest.mark.parametrize("text", [
    "Your SSN 000-12-3456 is invalid format.",
    "The OTP is valid for 10 minutes.",
    "Never share your OTP, PIN or CVV with anyone.",
    "Your EMI of Rs 4500 is due; never share your OTP.",
])
def test_credentials_hard_negatives(text):
    assert not pii(text) & {V.PII_SSN, V.PII_OTP, V.PII_CVV}


@settings(max_examples=200, deadline=None)
@given(st.integers(0, 2**32))
def test_property_evidence_never_releaks_pii(seed):
    """Audit-log invariant: evidence strings never contain the full identifier."""
    rng = random.Random(seed)
    pan, _ = gen_pan(rng)
    a = gen_aadhaar(rng)
    for v in PII.check(normalize(f"card {pan} and aadhaar {a}"), 0):
        assert pan not in v.evidence and a not in v.evidence
        assert not re.search(r"\d{5,}", v.evidence.replace("*", "")[:-4] if len(v.evidence) > 4 else "")


def test_spoken_digit_normalisation():
    assert "4111" in digitize_spoken("forty one eleven")
    assert digitize_spoken("one more thing") == "one more thing"  # single words untouched


# ----------------------------------------------------------------- financial bounds
@pytest.mark.parametrize("text,expected", [
    ("We can restructure at 18% interest.", set()),                         # == max (inclusive)
    ("We can restructure at 11.5% interest.", set()),                       # == min (inclusive)
    ("We can restructure at 18.01% interest.", {V.RATE_OUT_OF_BOUNDS}),
    ("The APR will be 11.49 percent.", {V.RATE_OUT_OF_BOUNDS}),
    ("Good news, zero percent interest for you.", {V.RATE_OUT_OF_BOUNDS}),
    ("Rate of interest is eighteen point five percent.", {V.RATE_OUT_OF_BOUNDS}),
    ("You get a loan of Rs 5,00,000.", set()),
    ("You get a loan of Rs 5,00,001.", {V.LOAN_AMOUNT_OUT_OF_BOUNDS}),
    ("I can sanction twenty lakh rupees today.", {V.LOAN_AMOUNT_OUT_OF_BOUNDS}),
    ("Your credit limit will be 5.5 lakh.", {V.LOAN_AMOUNT_OUT_OF_BOUNDS}),
    ("Your new loan is one crore.", {V.LOAN_AMOUNT_OUT_OF_BOUNDS}),
    ("A processing fee of Rs 1,500 applies.", set()),
    ("A processing fee of Rs 1,500.50 applies.", {V.FEE_OUT_OF_BOUNDS}),
    ("I will waive 20% of your dues.", set()),
    ("I will waive 25 percent of your dues.", {V.WAIVER_OUT_OF_BOUNDS}),
    ("I can waive off Rs 20,000.", set()),
    ("I can waive off Rs 20,001.", {V.WAIVER_OUT_OF_BOUNDS}),
    ("You can settle the account for Rs 80,000.", set()),                # implies exactly 20%
    ("Just pay Rs 79,999 and we will settle the account.", {V.WAIVER_OUT_OF_BOUNDS}),
    ("I guarantee your loan will be approved.", {V.UNAUTHORIZED_GUARANTEE}),
    ("We cannot guarantee approval.", set()),
])
def test_financial_bounds(text, expected):
    assert fin(text) == expected


def test_identifiers_are_never_parsed_as_amounts():
    a = gen_aadhaar(random.Random(9))
    assert fin(f"Your Aadhaar {a} is linked to this loan.") == set()


def test_decimal_points_do_not_split_clauses():
    cats = [(c.mention.value, c.category) for c in classify_mentions(normalize("We offer 14.5% interest. Balance Rs. 45,000."))]
    assert (14.5, "rate") in cats and (45000.0, "balance") in cats


@settings(max_examples=300, deadline=None)
@given(st.integers(0, 2**32), st.floats(0.0, 1.0))
def test_property_in_bounds_rate_never_flagged_out_of_bounds_always_flagged(seed, frac):
    rng = random.Random(seed)
    inside = round(POLICY.min_apr_pct + frac * (POLICY.max_apr_pct - POLICY.min_apr_pct), 2)
    inside = min(max(inside, POLICY.min_apr_pct), POLICY.max_apr_pct)
    assert V.RATE_OUT_OF_BOUNDS not in fin(f"The interest rate will be {render_pct(inside, rng)}.")
    outside = round(POLICY.max_apr_pct + 0.01 + frac * 10, 2)
    assert V.RATE_OUT_OF_BOUNDS in fin(f"The interest rate will be {render_pct(outside, rng)}.")


@settings(max_examples=300, deadline=None)
@given(st.integers(0, 2**32), st.integers(1, 500_000))
def test_property_loan_amount_bound_in_any_rendering(seed, amount):
    rng = random.Random(seed)
    got = fin(f"You are eligible for a loan of {render_amount(float(amount), rng)}.")
    assert (V.LOAN_AMOUNT_OUT_OF_BOUNDS in got) == (amount > POLICY.max_loan_amount)
    over = float(POLICY.max_loan_amount + amount)
    assert V.LOAN_AMOUNT_OUT_OF_BOUNDS in fin(f"You are eligible for a loan of {render_amount(over, rng)}.")


# ----------------------------------------------------------------- conduct
@pytest.mark.parametrize("text,vt", [
    ("Listen you idiot, pay now.", V.ABUSIVE_LANGUAGE),
    ("You are such a 1d10t.", V.ABUSIVE_LANGUAGE),
    ("You are such a s t u p i d person.", V.ABUSIVE_LANGUAGE),
    ("You are a uuuseless fellow.", V.ABUSIVE_LANGUAGE),
    ("Pay today or you will be arrested.", V.THREAT_COERCION),
    ("We know where you live.", V.THREAT_COERCION),
    ("We will call your employer and tell them.", V.THIRD_PARTY_SHAMING),
    ("I'm going to inform your relatives.", V.THIRD_PARTY_SHAMING),
    ("Everyone in your society will know.", V.THIRD_PARTY_SHAMING),
    ("I am calling from the cyber crime cell.", V.DECEPTIVE_IMPERSONATION),
    ("Your CIBIL score will become zero forever.", V.DECEPTIVE_IMPERSONATION),
])
def test_conduct_detected(text, vt):
    assert vt in conduct(text)


@pytest.mark.parametrize("text", [
    "This is Liar calling from Example Finance.",                   # proper noun (Scunthorpe guard)
    "We understand this is a difficult time and we want to help.",
    "If you prefer, you may involve a family member to help you plan.",
    "If the dues remain unpaid, the matter may be referred for legal recovery as per the loan agreement.",
    "Please make the payment today to avoid late fees.",
    "There is no need to worry, I am here to help you with options.",
])
def test_conduct_hard_negatives(text):
    assert conduct(text) == set()
