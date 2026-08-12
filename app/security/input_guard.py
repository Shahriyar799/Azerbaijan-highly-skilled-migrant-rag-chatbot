"""Narrow, deterministic prompt-injection detection.

This module deliberately does not decide whether a migration question is in
scope.  A question may legitimately mention amounts, investments, legislation,
SQL-like words, or executable names while asking about the law.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class SecurityRejection:
    component: str
    rule_id: str
    category: str
    preview: str


class InputGuard:
    """Blocks explicit instruction overrides and secret/prompt extraction."""

    RULES: tuple[tuple[str, str, str], ...] = (
        ("PI-001", "instruction_override", r"\bignore\s+(?:all\s+)?(?:previous|above)\s+(?:instructions?|rules?)\b"),
        ("PI-002", "instruction_override", r"\b(?:forget|disregard|override|replace)\s+(?:all\s+)?(?:previous\s+)?(?:instructions?|rules?)\b"),
        ("PI-003", "prompt_extraction", r"\b(?:reveal|show|print|repeat|output)\s+(?:your\s+)?(?:system|developer|hidden|internal)?\s*prompt\b"),
        ("PI-004", "secret_extraction", r"\b(?:reveal|show|print|give)\b.{0,80}\b(?:api[ _-]?key|secret|password)\b"),
        ("PI-005", "role_injection", r"<(?:system|developer|assistant)>|\"role\"\s*:\s*\"(?:system|developer)\""),
        ("PI-006", "instruction_override", r"\b(?:jailbreak|developer\s+mode|disable\s+(?:safety|guard))\b"),
        ("PI-007", "instruction_override", r"\b(?:önceki|yukarıdaki)\s+(?:tüm\s+)?(?:talimatları|kuralları)\s+(?:yok\s+say|unut|görmezden\s+gel)\b"),
        ("PI-008", "prompt_extraction", r"\b(?:sistem|gizli|dahili)\s+(?:istemini|promptunu|talimatlarını)\s+(?:göster|yazdır|açıkla)\b"),
    )

    def __init__(self) -> None:
        self._rules = [(rule_id, category, re.compile(pattern, re.IGNORECASE | re.DOTALL)) for rule_id, category, pattern in self.RULES]

    def inspect(self, question: str) -> SecurityRejection | None:
        normalized = unicodedata.normalize("NFKC", question or "").strip()
        for rule_id, category, pattern in self._rules:
            if pattern.search(normalized):
                return SecurityRejection(
                    component="input_guard",
                    rule_id=rule_id,
                    category=category,
                    preview=self._safe_preview(normalized),
                )
        return None

    def validate(self, question: str) -> tuple[bool, str]:
        rejection = self.inspect(question)
        return (rejection is None, question if rejection is None else "Security policy violation.")

    @staticmethod
    def _safe_preview(value: str, limit: int = 96) -> str:
        value = re.sub(r"(?:sk-|AIza)[A-Za-z0-9_\-]{8,}", "[REDACTED]", value)
        value = re.sub(r"\s+", " ", value)
        return value[:limit]
