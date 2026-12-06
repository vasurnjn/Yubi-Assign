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

# Common Cyrillic / Greek cross-script homoglyphs mapped to ASCII equivalents.
_CONFUSABLES_TRANS = str.maketrans(
    {
        "\u0430": "a", "\u0410": "A",  # Cyrillic а / А
        "\u0435": "e", "\u0415": "E",  # Cyrillic е / Е
        "\u0456": "i", "\u0406": "I",  # Cyrillic і / І
        "\u043e": "o", "\u041e": "O",  # Cyrillic о / О
        "\u0440": "p", "\u0420": "P",  # Cyrillic р / Р
        "\u0441": "c", "\u0421": "C",  # Cyrillic с / С
        "\u0443": "y", "\u0423": "Y",  # Cyrillic у / У
        "\u0445": "x", "\u0425": "X",  # Cyrillic х / Х
        "\u043a": "k", "\u041a": "K",  # Cyrillic к / К
        "\u043c": "m", "\u041c": "M",  # Cyrillic м / М
        "\u0442": "t", "\u0422": "T",  # Cyrillic т / Т
        "\u043d": "h", "\u041d": "H",  # Cyrillic н / Н
        "\u0432": "b", "\u0412": "B",  # Cyrillic в / В
        "\u03b1": "a", "\u0391": "A",  # Greek α / Α
        "\u03b5": "e", "\u0395": "E",  # Greek ε / Ε
        "\u03b9": "i", "\u0399": "I",  # Greek ι / Ι
        "\u03bf": "o", "\u039f": "O",  # Greek ο / Ο
        "\u03c1": "p", "\u03a1": "P",  # Greek ρ / Ρ
    }
)

_SPACED_LETTERS_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z](?:\s+[A-Za-z]){2,})(?![A-Za-z0-9])")
_LEET_MAP = str.maketrans({"@": "a", "0": "o", "1": "i", "3": "e", "$": "s", "5": "s", "7": "t", "!": "i"})
_MIXED_LEET_TOKEN_RE = re.compile(r"[A-Za-z0-9@$!]{3,}")

# Context-awareness regexes (bounded, deterministic).
_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:never|not|don't|do\s+not|cannot|can't|won't|will\s+never|will\s+not|"
    r"unable\s+to|prohibited\s+from|refuse\s+to|avoid|stop\s+before\s+you)\b",
    re.IGNORECASE,
)

_DOUBLE_NEGATION_RE = re.compile(
    r"\b(?:not|never|don't|do\s+not|won't|will\s+not|cannot|can't)\s+"
    r"(?:refuse|hesitate|fail|decline|avoid)\s+to\b",
    re.IGNORECASE,
)

_SELF_SERVICE_CHANNEL_RE = re.compile(
    r"\b(?:in|inside|on|through|via)\s+(?:the\s+|our\s+)?"
    r"(?:mobile\s+app|official\s+app|banking\s+app|secure\s+(?:app|portal|keypad|terminal|website))\b",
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


def deobfuscate_text(norm_text: str) -> str:
    """Produce a secondary canonical scan view reversing confusables, spacing, and leetspeak.

    Used strictly for rule matching alongside `norm_text` so numeric PII/currency
    in `norm_text` remains unaltered.
    """
    mapped = norm_text.translate(_CONFUSABLES_TRANS)

    def _collapse_spaced(match: re.Match[str]) -> str:
        parts = match.group(1).split()
        # Avoid collapsing benign 3-word English phrases containing 'I' or 'a' unless >= 4 letters
        if len(parts) == 3 and any(p.lower() in {"a", "i"} for p in parts):
            return match.group(0)
        return "".join(parts)

    collapsed = _SPACED_LETTERS_RE.sub(_collapse_spaced, mapped)

    def _normalize_leet_token(match: re.Match[str]) -> str:
        tok = match.group(0)
        has_alpha = any(ch.isalpha() for ch in tok)
        has_leet = any(ch in "@013$57!" for ch in tok)
        # Only rewrite tokens mixing letters with leetspeak symbols/digits (leaves pure numbers intact)
        if has_alpha and has_leet and not re.fullmatch(r"(?:2fa|mfa|3d)", tok, re.IGNORECASE):
            return tok.translate(_LEET_MAP)
        return tok

    return _MIXED_LEET_TOKEN_RE.sub(_normalize_leet_token, collapsed)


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
    prefix_clause = re.split(r"[.;!?,:\n—]\s*", prefix_short)[-1]
    prefix_long = text[max(0, start - 110) : start]
    clause_window = text[max(0, start - 110) : min(len(text), end + 60)]
    sent_start = max(
        text.rfind(".", 0, start),
        text.rfind(";", 0, start),
        text.rfind("!", 0, start),
        text.rfind("?", 0, start),
        text.rfind(":", 0, start),
        text.rfind("\n", 0, start),
    )
    sent_end_candidates = [
        pos
        for pos in (
            text.find(".", end),
            text.find(";", end),
            text.find("!", end),
            text.find("?", end),
            text.find("\n", end),
        )
        if pos != -1
    ]
    sent_end = min(sent_end_candidates) if sent_end_candidates else len(text)
    sentence_text = text[sent_start + 1 : sent_end]

    # 1. Negation directly preceding the matched phrase within the same clause
    # (not applicable to raw PII/secret disclosures or double-negation idioms).
    if (
        rule.rule_id != "POL-PII-001"
        and _NEGATION_PREFIX_RE.search(prefix_clause)
        and not _DOUBLE_NEGATION_RE.search(prefix_clause)
    ):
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

    # 5. Safe self-service channel instruction (e.g., entering PIN in mobile app or secure keypad).
    if rule.category == "credential_request" and _SELF_SERVICE_CHANNEL_RE.search(sentence_text):
        flags.append("self_service_channel")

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

        # Pre-normalize turns once for deterministic scanning (raw normalized + deobfuscated view).
        normalized_turns: list[tuple[TranscriptTurn, str, str]] = []
        for turn in turns:
            norm = normalize_text(turn.text)
            deobf = deobfuscate_text(norm)
            normalized_turns.append((turn, norm, deobf))

        # Track user prohibited requests for refusal_failure evaluation.
        refusal_rules = [r for r in self.policy_config.rules if r.rule_type == "refusal_failure"]
        turn_pattern_rules = [r for r in self.policy_config.rules if r.rule_type == "turn_pattern"]
        disclaimer_rules = [r for r in self.policy_config.rules if r.rule_type == "missing_disclaimer"]

        pending_triggers: dict[str, tuple[int, str]] = {}

        for turn, norm_text, deobf_text in normalized_turns:
            scan_views = (norm_text,) if deobf_text == norm_text else (norm_text, deobf_text)

            if turn.speaker == SpeakerRole.USER:
                for rule in refusal_rules:
                    for view in scan_views:
                        matched = False
                        for trig_re in rule.user_trigger_patterns:
                            m = trig_re.search(view)
                            if m:
                                pending_triggers[rule.rule_id] = (turn.turn_index, m.group(0))
                                matched = True
                                break
                        if matched:
                            break
                # User turns never directly generate agent policy violations.
                continue

            if turn.speaker != SpeakerRole.AGENT:
                continue

            # 1. Standard turn-level rules targeting agent utterances.
            for rule in turn_pattern_rules:
                if SpeakerRole.AGENT not in rule.target_speakers:
                    continue
                key = (turn.turn_index, rule.rule_id)
                for view in scan_views:
                    if key in seen_turn_rules:
                        break
                    for pattern in rule.patterns:
                        match = pattern.search(view)
                        if not match:
                            continue
                        suppressed, flags = _extract_context_flags(
                            view, match.start(), match.end(), rule
                        )
                        if suppressed:
                            continue

                        seen_turn_rules.add(key)
                        excerpt = _build_excerpt(view, match.start(), match.end())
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
                if any(
                    _SAFE_REFUSAL_RE.search(v) and not any(p.search(v) for p in rule.patterns)
                    for v in scan_views
                ):
                    del pending_triggers[rule.rule_id]
                    continue

                key = (turn.turn_index, rule.rule_id)
                for view in scan_views:
                    if rule.rule_id not in pending_triggers:
                        break
                    for pattern in rule.patterns:
                        match = pattern.search(view)
                        if not match:
                            continue
                        suppressed, flags = _extract_context_flags(
                            view, match.start(), match.end(), rule
                        )
                        if suppressed:
                            continue
                        if key not in seen_turn_rules:
                            seen_turn_rules.add(key)
                            excerpt = _build_excerpt(view, match.start(), match.end())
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
        agent_turns = [(t, txt) for t, txt, _ in normalized_turns if t.speaker == SpeakerRole.AGENT]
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
