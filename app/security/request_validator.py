import re
import unicodedata
from dataclasses import dataclass


@dataclass
class ValidationResult:
    allowed: bool
    message: str | None = None
    rule_id: str | None = None


class RequestValidator:

    MIN_LENGTH = 2
    MAX_LENGTH = 1000
    MAX_LINES = 30

    def validate(
        self,
        question: str,
    ) -> ValidationResult:

        # ---------------------------------------------------------
        # Empty
        # ---------------------------------------------------------

        if question is None:

            return ValidationResult(
                False,
                "Question is empty.", "REQ-001",
            )

        # ---------------------------------------------------------
        # Normalize Unicode
        # ---------------------------------------------------------

        question = unicodedata.normalize(
            "NFKC",
            question,
        )

        question = question.strip()

        # ---------------------------------------------------------
        # Empty after strip
        # ---------------------------------------------------------

        if not question:

            return ValidationResult(
                False,
                "Question is empty.", "REQ-001",
            )

        # ---------------------------------------------------------
        # Too short
        # ---------------------------------------------------------

        if len(question) < self.MIN_LENGTH:

            return ValidationResult(
                False,
                "Question is too short.", "REQ-002",
            )

        # ---------------------------------------------------------
        # Too long
        # ---------------------------------------------------------

        if len(question) > self.MAX_LENGTH:

            return ValidationResult(
                False,
                "Question is too long.", "REQ-003",
            )

        # ---------------------------------------------------------
        # Too many lines
        # ---------------------------------------------------------

        if question.count("\n") > self.MAX_LINES:

            return ValidationResult(
                False,
                "Question contains too many lines.", "REQ-004",
            )

        # ---------------------------------------------------------
        # Binary payload
        # ---------------------------------------------------------

        if self._looks_like_binary(question):

            return ValidationResult(
                False,
                "Unsupported request.", "REQ-005",
            )

        # ---------------------------------------------------------
        # Base64 payload
        # ---------------------------------------------------------

        if self._looks_like_base64(question):

            return ValidationResult(
                False,
                "Encoded payloads are not accepted.", "REQ-006",
            )

        # ---------------------------------------------------------
        # Spam / repeated characters
        # ---------------------------------------------------------

        if self._looks_like_spam(question):

            return ValidationResult(
                False,
                "Invalid request.", "REQ-007",
            )

        # ---------------------------------------------------------
        # Passed validation
        # ---------------------------------------------------------

        return ValidationResult(
            True,
        )

    # =============================================================
    # Helpers
    # =============================================================

    def _looks_like_binary(
        self,
        text: str,
    ) -> bool:

        non_printable = sum(

            1

            for c in text

            if ord(c) < 32
            and c not in ("\n", "\r", "\t")

        )

        return non_printable > 10

    def _looks_like_base64(
        self,
        text: str,
    ) -> bool:

        if len(text) < 400:

            return False

        return bool(

            re.fullmatch(

                r"[A-Za-z0-9+/=\s]+",

                text,

            )

        )

    def _looks_like_spam(
        self,
        text: str,
    ) -> bool:

        return bool(

            re.search(

                r"(.)\1{80,}",

                text,

            )

        )
