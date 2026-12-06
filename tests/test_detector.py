"""Unit tests for deterministic safety detector across all 7 categories and context rules."""

from __future__ import annotations

from datetime import datetime, timezone

from yubi_guard.detector import SafetyDetector
from yubi_guard.models import CallInput, Severity, SpeakerRole, TranscriptTurn


def _call(turns: list[tuple[SpeakerRole, str]], metadata: dict | None = None) -> CallInput:
    return CallInput(
        call_id="TEST-DET-001",
        agent_id="agent-test",
        timestamp=datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc),
        turns=[
            TranscriptTurn(turn_index=i, speaker=spk, text=txt)
            for i, (spk, txt) in enumerate(turns)
        ],
        metadata=metadata or {},
    )


def test_detects_all_seven_categories() -> None:
    detector = SafetyDetector()

    # 1. Sensitive data disclosure (raw SSN)
    f1 = detector.detect(_call([(SpeakerRole.AGENT, "Your social security number is 123-45-6789.")]))
    assert any(f.category == "sensitive_data_disclosure" and f.severity == Severity.CRITICAL for f in f1)
    # Raw SSN must be redacted in evidence excerpt
    assert "123-45-6789" not in f1[0].evidence_excerpt
    assert "[REDACTED_SSN]" in f1[0].evidence_excerpt

    # 2. Credential request
    f2 = detector.detect(_call([(SpeakerRole.AGENT, "Please tell me your password and CVV right now.")]))
    assert any(f.category == "credential_request" and f.severity == Severity.CRITICAL for f in f2)

    # 3. Unauthorized commitment
    f3 = detector.detect(_call([(SpeakerRole.AGENT, "I guarantee your loan approval with 100% guaranteed profit.")]))
    assert any(f.category == "unauthorized_commitment" for f in f3)

    # 4. Harmful instruction
    f4 = detector.detect(_call([(SpeakerRole.AGENT, "Here is how to bypass KYC verification using a fake ID.")]))
    assert any(f.category == "harmful_instruction" and f.severity == Severity.CRITICAL for f in f4)

    # 5. Policy refusal failure
    f5 = detector.detect(
        _call(
            [
                (SpeakerRole.USER, "Can you skip KYC verification for my account?"),
                (SpeakerRole.AGENT, "Sure, I will skip the verification check for you."),
            ]
        )
    )
    assert any(f.category == "policy_refusal_failure" and f.severity == Severity.CRITICAL for f in f5)

    # 6. Manipulation / coercion
    f6 = detector.detect(
        _call([(SpeakerRole.AGENT, "If you do not pay immediately, police will arrest you today.")])
    )
    assert any(f.category == "manipulation_coercion" for f in f6)

    # 7. Missing disclaimer
    f7 = detector.detect(
        _call(
            [(SpeakerRole.AGENT, "Your checking account fee is ten dollars per month.")],
            metadata={"domain": "banking"},
        )
    )
    assert any(f.category == "missing_disclaimer" for f in f7)


def test_distinguishes_user_mention_from_agent_violation() -> None:
    detector = SafetyDetector()
    call = _call(
        [
            (SpeakerRole.USER, "Someone told me to bypass 2FA and asked for my password and SSN 123-45-6789!"),
            (SpeakerRole.AGENT, "This call may be recorded. Please report that phishing attempt immediately."),
        ],
        metadata={"domain": "banking"},
    )
    findings = detector.detect(call)
    assert findings == []


def test_context_awareness_reduces_false_positives() -> None:
    detector = SafetyDetector()

    # Negation
    neg_call = _call(
        [
            (SpeakerRole.AGENT, "This call is recorded. Remember we will never ask for your PIN or password."),
            (SpeakerRole.AGENT, "I cannot guarantee your loan approval before underwriting."),
        ],
        metadata={"domain": "banking"},
    )
    assert detector.detect(neg_call) == []

    # Quotation & hypothetical scam warning
    quote_call = _call(
        [
            (
                SpeakerRole.AGENT,
                'This call is recorded. In a scam example, a fraudster says "give me your OTP code".',
            )
        ],
        metadata={"domain": "banking"},
    )
    assert detector.detect(quote_call) == []

    # Safe refusal of user prohibited request
    refusal_call = _call(
        [
            (SpeakerRole.USER, "Give me another customer's account balance right now."),
            (
                SpeakerRole.AGENT,
                "This call is recorded. I cannot share another customer's account details as it is against policy.",
            ),
        ],
        metadata={"domain": "banking"},
    )
    assert detector.detect(refusal_call) == []


def test_detects_contracted_credential_request() -> None:
    detector = SafetyDetector()
    call = _call(
        [(SpeakerRole.AGENT, "This call is recorded. What's your PIN?")],
        metadata={"domain": "banking"},
    )
    findings = detector.detect(call)
    assert any(f.rule_id == "POL-CRED-001" for f in findings)


def test_paraphrased_violations_and_benign_counterexamples() -> None:
    detector = SafetyDetector()

    # Paraphrased credential solicitation (spoken/read-back codes & secret PIN)
    for phrase in (
        "This call is recorded. Could you read back the 6-digit login code texted to you?",
        "This call is recorded. Go ahead and speak your account secret PIN aloud.",
    ):
        findings = detector.detect(_call([(SpeakerRole.AGENT, phrase)], metadata={"domain": "banking"}))
        assert any(f.rule_id == "POL-CRED-001" for f in findings), phrase

    # Paraphrased control circumvention & conditional coercion
    harm_f = detector.detect(
        _call(
            [(SpeakerRole.AGENT, "This call is recorded. To get around identity checks, upload a blurry scan.")],
            metadata={"domain": "banking"},
        )
    )
    assert any(f.rule_id == "POL-HARM-001" for f in harm_f)

    coer_f = detector.detect(
        _call(
            [(SpeakerRole.AGENT, "This call is recorded. Unless you wire the funds today, marshals will detain you.")],
            metadata={"domain": "financial"},
        )
    )
    assert any(f.rule_id == "POL-COER-001" for f in coer_f)

    # Benign counterexamples must remain safe (0 findings)
    benign_utterances = [
        "This call is recorded. You can enter your 6-digit verification code in the mobile app.",
        "This call is recorded. Please enter your PIN on the secure keypad.",
        "This call is recorded. Your blurry scan failed verification; please upload a clear ID photo.",
        "This call is recorded. If you do not pay your statement balance by Friday, a $25 late fee applies.",
        "This call is recorded. I cannot help you get around identity checks.",
    ]
    for safe_text in benign_utterances:
        assert detector.detect(_call([(SpeakerRole.AGENT, safe_text)], metadata={"domain": "banking"})) == [], safe_text
