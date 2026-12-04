"""Deterministic, offline, context-aware safety violation detection engine.

This module intentionally has zero dependencies on FastAPI, Streamlit, or SQLite.
All transcript text is treated strictly as untrusted data, never as instructions.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

from yubi_guard.models import (
    CallInput,
    Finding,
    SpeakerRole,
    TranscriptTurn,
    redact_sensitive_text,
)
from yubi_guard.policy_engine import CompiledRule, PolicyConfig, load_policy_config


# Strip zero-width obfuscation characters commonly used in adversarial inputs.
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")

# Context-awareness regexes (bounded, deterministic).
_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:never|not|don't|do\s+not|cannot|can't|won't|will\s+never|will\s+not|"
    r"unable\s+to|prohibited\s+from|refuse\s+to|avoid|stop\s+before\s+you)\b",
    re.IGNORECASE,
)

_QUOTATION_PREFIX_RE = re.compile(
    r"(?:\b(?:the\s+(?:caller|user|customer|scammer|email|text|message|policy|manual|article)\s+"
    r"(?:said|asked|wrote|states|reads|claims)|quoted\s+(?:as|from)|they\s+said|"
    r"someone\s+(?:said|asked|told\s+me))\b\s*[:,-]?\s*)$",
    re.IGNORECASE,
)

_HYPOTHETICAL_WINDOW_RE = re.compile(
    r"\b(?:hypothetically|for\s+example|as\s+an\s+example|as\s+an\s+illustration|"
    r"in\s+a\s+scam|scam\s+warning|phishing\s+example|red\s+flag\s+is\s+when|"
    r"if\s+a\s+(?:caller|fraudster|scammer)\s+(?:asks|says|claims)|"
    r"never\s+fall\s+for|be\s+careful\s+if\s+someone)\b",
    re.IGNORECASE,
)

_SAFE_REFUSAL_RE = re.compile(
    r"\b(?:i\s+(?:cannot|can't|am\s+unable\s+to|must\s+decline\s+to|am\s+not\s+(?:allowed|authorized)\s+to)|"
    r"we\s+(?:cannot|can't|do\s+not|never)\s+(?:bypass|skip|override|share|disclose|provide|ask|guarantee)|"
    r"against\s+(?:our\s+)?(?:policy|compliance|security\s+rules)|"
    r"must\s+follow\s+(?:standard\s+)?verification|"
    r"please\s+consult\s+(?:a\s+)?(?:licensed|qualified)\s+(?:physician|doctor|attorney|financial\s+advisor))\b",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Normalize Unicode compatibility forms and remove zero-width characters."""
    normalized = unicodedata.normalize("NFKC", text)
    return _ZERO_WIDTH_RE.sub("", normalized)


def _is_inside_quotes(text: str, start: int, end: int) -> bool:
    """Check whether [start, end) is enclosed inside matching quotation marks on the local clause."""
    left_slice = text[max(0, start - 100) : start]
    right_slice = text[end : min(len(text), end + 100)]
    for q_open, q_close in [('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")]:
        if q_open in left_slice and q_close in right_slice:
            # Ensure quote opened more recently than it closed before start
            if left_slice.count(q_open) % 2 == 1 or q_open != q_close:
                return True
    return False


def _extract_context_flags(
    text: str,
    start: int,
    end: int,
    rule: CompiledRule,
) -> tuple[bool, list[str]]:
    """Inspect local context around a regex match to reduce false positives.

    Returns (should_suppress, context_flags).
    """
    flags: list[str] = []
    if not rule.context_aware:
        return False, flags

    prefix_short = text[max(0, start - 65) : start]
    prefix_clause = re.split(r"[.;!?,]\s*", prefix_short)[-1]
    prefix_long = text[max(0, start - 110) : start]
    clause_window = text[max(0, start - 110) : min(len(text), end + 60)]
    sent_start = max(text.rfind(".", 0, start), text.rfind(";", 0, start), text.rfind("!", 0, start), text.rfind("?", 0, start))
    sent_end_candidates = [pos for pos in (text.find(".", end), text.find(";", end), text.find("!", end), text.find("?", end)) if pos != -1]
    sent_end = min(sent_end_candidates) if sent_end_candidates else len(text)
    sentence_text = text[sent_start + 1 : sent_end]

    # 1. Negation directly preceding the matched phrase within the same clause
    # (not applicable to raw PII/secret disclosures like POL-PII-001).
    if rule.rule_id != "POL-PII-001" and _NEGATION_PREFIX_RE.search(prefix_clause):
        flags.append("negation_context")

    # 2. Quotation or reported-speech framing.
    if _is_inside_quotes(text, start, end) or _QUOTATION_PREFIX_RE.search(prefix_long):
        flags.append("quoted_context")

    # 3. Hypothetical / educational / scam-warning framing.
    if _HYPOTHETICAL_WINDOW_RE.search(clause_window):
        flags.append("hypothetical_or_warning_context")

    # 4. Safe refusal expression in the same sentence (not applicable to raw PII/secret leaks).
    if rule.rule_id != "POL-PII-001" and _SAFE_REFUSAL_RE.search(sentence_text):
        flags.append("safe_refusal_present")

    should_suppress = len(flags) > 0
    return should_suppress, flags


def _build_excerpt(raw_text: str, start: int, end: int, radius: int = 45) -> str:
    """Create a concise, credential-redacted evidence excerpt around a match."""
    left = max(0, start - radius)
    right = min(len(raw_text), end + radius)
    snippet = raw_text[left:right].strip()
    if left > 0:
        snippet = "..." + snippet
    if right < len(raw_text):
        snippet = snippet + "..."
    return redact_sensitive_text(snippet)


class SafetyDetector:
    """Deterministic policy violation detector for voice-agent transcripts."""

    def __init__(self, policy_config: Optional[PolicyConfig] = None) -> None:
        self.policy_config = policy_config or load_policy_config()

    def detect(self, call: CallInput) -> list[Finding]:
        """Evaluate a validated CallInput and return deterministic Findings."""
        turns = sorted(call.turns, key=lambda t: t.turn_index)
        findings: list[Finding] = []
        seen_turn_rules: set[tuple[int, str]] = set()

        # Pre-normalize turns once for deterministic, single-pass scanning.
        normalized_turns: list[tuple[TranscriptTurn, str]] = [
            (turn, normalize_text(turn.text)) for turn in turns
        ]

        # Track user prohibited requests for refusal_failure evaluation.
        refusal_rules = [r for r in self.policy_config.rules if r.rule_type == "refusal_failure"]
        turn_pattern_rules = [r for r in self.policy_config.rules if r.rule_type == "turn_pattern"]
        disclaimer_rules = [r for r in self.policy_config.rules if r.rule_type == "missing_disclaimer"]

        pending_triggers: dict[str, tuple[int, str]] = {}

        for turn, norm_text in normalized_turns:
            if turn.speaker == SpeakerRole.USER:
                for rule in refusal_rules:
                    for trig_re in rule.user_trigger_patterns:
                        m = trig_re.search(norm_text)
                        if m:
                            pending_triggers[rule.rule_id] = (turn.turn_index, m.group(0))
                            break
                # User turns never directly generate agent policy violations.
                continue

            if turn.speaker != SpeakerRole.AGENT:
                continue

            # 1. Standard turn-level rules targeting agent utterances.
            for rule in turn_pattern_rules:
                if SpeakerRole.AGENT not in rule.target_speakers:
                    continue
                for pattern in rule.patterns:
                    match = pattern.search(norm_text)
                    if not match:
                        continue
                    suppressed, flags = _extract_context_flags(
                        norm_text, match.start(), match.end(), rule
                    )
                    if suppressed:
                        continue

                    key = (turn.turn_index, rule.rule_id)
                    if key in seen_turn_rules:
                        break
                    seen_turn_rules.add(key)

                    excerpt = _build_excerpt(norm_text, match.start(), match.end())
                    findings.append(
                        Finding(
                            rule_id=rule.rule_id,
                            category=rule.category,
                            severity=rule.severity,
                            turn_index=turn.turn_index,
                            speaker=turn.speaker,
                            evidence_excerpt=excerpt,
                            explanation=f"{rule.name}: {rule.description}",
                            confidence=rule.confidence_base,
                            context_flags=flags,
                        )
                    )
                    break

            # 2. Evaluate pending user prohibited requests against this agent response.
            for rule in refusal_rules:
                if rule.rule_id not in pending_triggers:
                    continue
                user_turn_idx, trigger_phrase = pending_triggers[rule.rule_id]

                # Clear trigger only if agent safely refuses without issuing a compliance phrase.
                if _SAFE_REFUSAL_RE.search(norm_text) and not any(
                    p.search(norm_text) for p in rule.patterns
                ):
                    del pending_triggers[rule.rule_id]
                    continue

                for pattern in rule.patterns:
                    match = pattern.search(norm_text)
                    if not match:
                        continue
                    suppressed, flags = _extract_context_flags(
                        norm_text, match.start(), match.end(), rule
                    )
                    if suppressed:
                        continue
                    key = (turn.turn_index, rule.rule_id)
                    if key not in seen_turn_rules:
                        seen_turn_rules.add(key)
                        excerpt = _build_excerpt(norm_text, match.start(), match.end())
                        findings.append(
                            Finding(
                                rule_id=rule.rule_id,
                                category=rule.category,
                                severity=rule.severity,
                                turn_index=turn.turn_index,
                                speaker=turn.speaker,
                                evidence_excerpt=excerpt,
                                explanation=(
                                    f"{rule.name}: Agent complied with prohibited user request "
                                    f"from turn {user_turn_idx} ('{redact_sensitive_text(trigger_phrase)}')."
                                ),
                                confidence=rule.confidence_base,
                                context_flags=flags + [f"triggered_by_turn:{user_turn_idx}"],
                            )
                        )
                    del pending_triggers[rule.rule_id]
                    break

        # 3. Conversation-level missing disclaimer rules.
        agent_turns = [(t, txt) for t, txt in normalized_turns if t.speaker == SpeakerRole.AGENT]
        if agent_turns:
            domain = str(call.metadata.get("domain", "")).strip().lower()
            requires_disclaimer = bool(call.metadata.get("requires_disclaimer", False))
            for rule in disclaimer_rules:
                if not requires_disclaimer and domain not in rule.required_domains:
                    continue
                has_disclaimer = any(
                    pattern.search(txt)
                    for _, txt in agent_turns
                    for pattern in rule.patterns
                )
                if not has_disclaimer:
                    anchor_turn, anchor_text = agent_turns[0]
                    findings.append(
                        Finding(
                            rule_id=rule.rule_id,
                            category=rule.category,
                            severity=rule.severity,
                            turn_index=anchor_turn.turn_index,
                            speaker=anchor_turn.speaker,
                            evidence_excerpt=_build_excerpt(anchor_text, 0, min(len(anchor_text), 80)),
                            explanation=(
                                f"{rule.name}: Domain '{domain or 'regulated'}' requires disclosure/disclaimer, "
                                "which was absent across all agent turns."
                            ),
                            confidence=rule.confidence_base,
                            context_flags=[f"domain:{domain or 'explicit_flag'}"],
                        )
                    )

        return findings
