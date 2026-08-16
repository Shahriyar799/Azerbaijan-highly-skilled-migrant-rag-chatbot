"""Short, deterministic answers for explicitly requested migration abbreviations."""
from __future__ import annotations

import re
import unicodedata

from app.query.query_normalizer import QueryNormalizer


class MigrationTerminology:
    """Answer an acronym-expansion question without sending it to RAG."""

    _DEFINITION_CUE = re.compile(
        r"\b(?:nədir|nedir|açılışı|acilisi|what(?:\s+is|'s)|what\s+does|"
        r"что(?:\s+такое|\s+это|\s+значит)?|ne\s+demek)\b",
        re.IGNORECASE,
    )

    _ANSWERS = {
        "dyi": {
            "az": "DYİ — daimi yaşamaq üçün icazədir.",
            "en": "DYİ means a permanent residence permit.",
            "ru": "DYİ означает разрешение на постоянное проживание.",
            "tr": "DYİ, daimi ikamet izni demektir.",
        },
        "myi": {
            "az": "MYİ — müvəqqəti yaşamaq üçün icazədir.",
            "en": "MYİ means a temporary residence permit.",
            "ru": "MYİ означает разрешение на временное проживание.",
            "tr": "MYİ, geçici ikamet izni demektir.",
        },
        "trp": {
            "az": "TRP — müvəqqəti yaşamaq üçün icazədir (temporary residence permit).",
            "en": "TRP means temporary residence permit.",
            "ru": "TRP означает разрешение на временное проживание.",
            "tr": "TRP, geçici ikamet izni demektir.",
        },
        "вмж": {
            "az": "ВМЖ — müvəqqəti yaşamaq üçün icazədir (временный вид на жительство).",
            "en": "ВМЖ means a temporary residence permit.",
            "ru": "ВМЖ — временный вид на жительство.",
            "tr": "ВМЖ, geçici ikamet izni demektir.",
        },
        "yim": {
            "az": "YİM — yüksəkixtisaslı miqrantdır.",
            "en": "YİM means highly skilled migrant.",
            "ru": "YİM означает высококвалифицированного мигранта.",
            "tr": "YİM, yüksek nitelikli göçmen demektir.",
        },
    }

    def abbreviation_answer(self, question: str, language: str) -> str | None:
        abbreviation = QueryNormalizer.find_abbreviation(question)
        if not abbreviation or not self._is_definition_question(question, abbreviation):
            return None
        answers = self._ANSWERS[abbreviation]
        return answers.get(language, answers["az"])

    @classmethod
    def _is_definition_question(cls, question: str, abbreviation: str) -> bool:
        raw = unicodedata.normalize("NFKC", question or "").casefold()
        raw = raw.replace("\u0307", "")
        words = QueryNormalizer.WORD_PATTERN.findall(raw)
        if words == [abbreviation]:
            return True
        return bool(cls._DEFINITION_CUE.search(question or ""))
