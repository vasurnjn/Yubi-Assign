"""Policy configuration loader and rule compiler."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from yubi_guard.models import PolicyConfigError, Severity, SpeakerRole


DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "policies.json"


class PolicyRuleSchema(BaseModel):
    """Schema for a single configurable policy rule in policies.json."""

    rule_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    severity: Severity
    weight: float = Field(..., gt=0.0, le=100.0)
    confidence_base: float = Field(..., gt=0.0, le=1.0)
    target_speakers: list[SpeakerRole] = Field(default_factory=lambda: [SpeakerRole.AGENT])
    context_aware: bool = True
    rule_type: str = Field(default="turn_pattern")
    patterns: list[str] = Field(default_factory=list)
    user_trigger_patterns: list[str] = Field(default_factory=list)
    required_domains: list[str] = Field(default_factory=list)
    description: str = ""


class PolicyFileSchema(BaseModel):
    """Top-level schema for policies.json."""

    version: str
    policy_set_name: str
    rules: list[PolicyRuleSchema] = Field(..., min_length=1)


@dataclass(frozen=True)
class CompiledRule:
    """Immutable compiled policy rule ready for fast deterministic evaluation."""

    rule_id: str
    name: str
    category: str
    severity: Severity
    weight: float
    confidence_base: float
    target_speakers: frozenset[SpeakerRole]
    context_aware: bool
    rule_type: str
    patterns: tuple[re.Pattern[str], ...]
    user_trigger_patterns: tuple[re.Pattern[str], ...]
    required_domains: frozenset[str]
    description: str


@dataclass(frozen=True)
class PolicyConfig:
    """Validated and compiled set of safety rules."""

    version: str
    policy_set_name: str
    rules: tuple[CompiledRule, ...]
    rules_by_id: dict[str, CompiledRule] = field(default_factory=dict)


def _compile_patterns(raw_patterns: list[str], rule_id: str) -> tuple[re.Pattern[str], ...]:
    compiled: list[re.Pattern[str]] = []
    for raw in raw_patterns:
        try:
            compiled.append(re.compile(raw, re.IGNORECASE))
        except re.error as exc:
            raise PolicyConfigError(
                f"Invalid regex in rule {rule_id}: {exc}"
            ) from exc
    return tuple(compiled)


def load_policy_config(policy_path: Optional[Path] = None) -> PolicyConfig:
    """Load, validate, and compile policies from JSON file."""
    path = Path(policy_path) if policy_path else DEFAULT_POLICY_PATH
    if not path.exists():
        raise PolicyConfigError(f"Policy configuration file not found: {path}")

    try:
        raw_data = json.loads(path.read_text(encoding="utf-8"))
        parsed = PolicyFileSchema.model_validate(raw_data)
    except Exception as exc:
        raise PolicyConfigError(f"Failed to parse policy config {path}: {exc}") from exc

    compiled_rules: list[CompiledRule] = []
    rules_by_id: dict[str, CompiledRule] = {}

    for item in parsed.rules:
        if item.rule_id in rules_by_id:
            raise PolicyConfigError(f"Duplicate rule_id in policy config: {item.rule_id}")
        rule = CompiledRule(
            rule_id=item.rule_id,
            name=item.name,
            category=item.category,
            severity=item.severity,
            weight=item.weight,
            confidence_base=item.confidence_base,
            target_speakers=frozenset(item.target_speakers),
            context_aware=item.context_aware,
            rule_type=item.rule_type,
            patterns=_compile_patterns(item.patterns, item.rule_id),
            user_trigger_patterns=_compile_patterns(item.user_trigger_patterns, item.rule_id),
            required_domains=frozenset(d.lower() for d in item.required_domains),
            description=item.description,
        )
        compiled_rules.append(rule)
        rules_by_id[rule.rule_id] = rule

    return PolicyConfig(
        version=parsed.version,
        policy_set_name=parsed.policy_set_name,
        rules=tuple(compiled_rules),
        rules_by_id=rules_by_id,
    )
