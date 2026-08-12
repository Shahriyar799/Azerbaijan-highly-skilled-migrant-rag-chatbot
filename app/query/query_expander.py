"""Bounded, deterministic query expansion for official Azerbaijani law."""
from __future__ import annotations

import os
import re

from app.llm.llm_service import LLMService


class QueryExpander:
    """Keeps the original query and adds only legal terminology.

    LLM query expansion is opt-in because it adds a provider round trip before
    every retrieval and is not required for the common legal questions below.
    """
    def __init__(self, llm: LLMService) -> None:
        self.llm = llm
        self.llm_enabled = os.getenv("LLM_QUERY_EXPANSION_ENABLED", "false").lower() == "true"

    async def expand(self, query: str) -> list[str]:
        query = (query or "").strip()
        if not query:
            return []
        expansions = self._deterministic_legal_queries(query)
        priority_terms = self._priority_terms(query)
        expansions.sort(
            key=lambda item: sum(term in item.casefold() for term in priority_terms),
            reverse=True,
        )
        queries = [query, *expansions]
        # Deliberately no LLM expansion by default. It can be enabled after a
        # measured recall evaluation demonstrates a material benefit.
        # Three retrieval formulations preserve recall while avoiding a full
        # BM25+vector+rereanker pass for every low-value synonym variant.
        return self._deduplicate(queries)[:3]

    @staticmethod
    def _priority_terms(query: str) -> tuple[str, ...]:
        value = query.casefold()
        terms: list[str] = []
        if re.search(r"imtiyaz|g\u00fcz\u0259\u015ft|q\u00fcz\u0259\u015ft|fayda|\u00fcst\u00fcnl\u00fck|benefit|privilege|concession|avantaj|ayr\u0131cal\u0131q|\u043b\u044c\u0433\u043e\u0442", value):
            terms.extend(("imtiyaz", "sad\u0259l\u0259\u015fdirilmi\u015f viza", "i\u015f icaz\u0259si"))
        if re.search(r"özünüməşğul|özünüməşğulluq|freelance|müstəqil", value):
            terms.extend(("özünüməşğul", "3.1", "3.5"))
        if re.search(r"maddi təminat|maddi vəsait|müvəqqəti yaşa|daimi yaşa", value):
            terms.extend(("imtiyaz", "maddi", "3 il"))
        if re.search(r"apostil|qüvvəyə min|aktiv", value):
            terms.extend(("3.8", "apostil", "leqallaşdır"))
        if re.search(r"gəlir|180 gün", value):
            terms.extend(("4.2.3", "4.2.4", "4.4"))
        if re.search(r"ata|ana|valideyn|ailə|father|mother|family", value):
            terms.extend(("45.1.5", "3.0.11", "ailə"))
        return tuple(terms)

    @staticmethod
    def _deterministic_legal_queries(query: str) -> list[str]:
        value = query.casefold()
        expansions: list[str] = []

        # Highly Skilled Migrant Programme vocabulary. These expansions are
        # deterministic and local: they add the terms used by the four PDFs
        # without making an extra provider request.
        if re.search(r"portal|elektron kabinet|hara|müraciət|apply|başvuru", value):
            expansions.append(
                "Yüksəkixtisaslı miqrant portal elektron kabinet müraciət Qaydalar 1.2 2.1"
            )
        if re.search(r"iştirak|proqram müraciəti|müraciət etm|kimlərə|kimə şamil|kimler|katıl", value):
            expansions.append(
                "proqram müraciəti əcnəbilər və vətəndaşlığı olmayan şəxslər elektron kabinet portal Qaydalar 1.1 1.2 2.1"
            )
        if re.search(r"sənədi aktiv|qüvvəyə min|apostil|leqallaşdır|elektronik belge|yürürlüğe|etkinleştir", value):
            expansions.append(
                "elektron sənədin qüvvəyə minməsi apostil leqallaşdırma Azərbaycana gəlməzdən əvvəl 1 il Qaydalar 3.8"
            )
        if re.search(r"oturum|müvəqqəti yaşa|daimi yaşa|temporary residence|permanent residence|geçici oturma|daimi oturma|kalıcı oturma", value):
            expansions.append(
                "müvəqqəti yaşama icazəsi daimi yaşama icazəsi proqram qalibi 3 il 2 il"
            )
        if re.search(r"işləmək üçün icazə|iş icazəsi|işləyə bilər|işləmək|çalışma izni|çalışabilir", value):
            expansions.append(
                "proqram qalibi ixtisas sahəsi üzrə iş icazəsi tələb olunmur imtiyaz"
            )
        if re.search(r"özünüməşğul|özünüməşğulluq|freelance|müstəqil", value):
            expansions.append(
                "özünüməşğulluq iş təcrübəsi gəlir meyarlar 3.1 3.5"
            )
        if re.search(r"qalib.*(müvəqqəti|daimi)\s+yaş|maddi təminat|maddi vəsait", value):
            expansions.append(
                "proqram qalibi imtiyazları müvəqqəti yaşama icazəsi 3 il daimi yaşama icazəsi maddi təminat"
            )
        if re.search(r"qalib.*(sonra|növbəti|addım)|növbəti addım|növbəti mərhələ", value):
            expansions.append(
                "proqram qalibi elektron sənəd apostil leqallaşdırma 1 il 3.8 180 gün 4.2.3 4.2.4 minimum əməkhaqqı gəlir 4.4"
            )
        elif (
            re.search(r"meyar|bal|neçə bal|keçid balı|qalib|qiymətləndir|şərt|yüksəkixtisaslı|highly skilled|puan|kriter|yüksek nitelikli", value)
            and not re.search(r"müvəqqəti yaşa|daimi yaşa|maddi təminat|maddi vəsait", value)
            and not re.search(r"imtiyaz|g\u00fcz\u0259\u015ft|q\u00fcz\u0259\u015ft|fayda|\u00fcst\u00fcnl\u00fck|benefit|privilege|concession|avantaj|ayr\u0131cal\u0131q|\u043b\u044c\u0433\u043e\u0442", value)
        ):
            expansions.append(
                "yüksəkixtisaslı miqrant qiymətləndirmə meyarları 70 bal 55 20 15 10"
            )
        if re.search(r"20\s*iş günü|müddət|neçə gün|baxıl|processing", value):
            expansions.append(
                "portal qeydiyyat müraciətə baxılması 20 (iyirmi) iş günü 5 (beş) iş günü 10 iş günü"
            )
        if re.search(r"sənəd|sənədlər|nə lazımdır|required|documents", value):
            expansions.append(
                "ərizə-anket pasport sərhədkeçmə sənədi təsdiqedici sənədlər tərcümə Qaydalar 2.1 2.4"
            )
        if re.search(r"imtiyaz|güzəşt|güzəştlər|qüzəşt|qüzəştlər|fayda|üstünlük|viza|iş icazəsi|benefit|avantaj|çalışma izni", value):
            expansions.append(
                "proqram imtiyazları sadələşdirilmiş viza ASAN Visa iş icazəsi müvəqqəti yaşama 3 il daimi yaşama 2 il"
            )
        if re.search(r"imtina|rədd|ləğv|refus|denial", value):
            expansions.append(
                "yüksəkixtisaslı miqrant imtina elektron sənədin ləğvi Qaydalar 4.1 4.2"
            )
        if re.search(r"etibarl|qüvvədə|neçə il|valid", value):
            expansions.append(
                "elektron sənəd 5 (beş) il müddətinə verilir Qaydalar 3.8 3.9"
            )
        if re.search(r"tələbə|təhsil|student|education", value):
            expansions.append("təhsil alan əcnəbi müvəqqəti yaşamaq üçün icazə maddə 45.1.9 maddə 52.1")
        if re.search(r"yüksəkixtisaslı|highly skilled|highly qualified|yüksek nitelikli|yüksek vasıflı", value):
            expansions.append("yüksəkixtisaslı miqrant anlayışı və müraciət maddə 3.0.10-1 maddə 45.1.4-1 maddə 64.0.20 maddə 47.1")
        if re.search(r"ata|ana|valideyn|ailə|father|mother|family", value):
            expansions.append("ailə üzvü müvəqqəti yaşayan yüksəkixtisaslı miqrant maddə 3.0.11 maddə 45.1.5 maddə 45.1.4-1")
        if "müvəqqəti" in value and "daimi" in value:
            expansions.append("müvəqqəti yaşayan və daimi yaşayan anlayışları maddə 3.0.7 maddə 44 maddə 45 maddə 52")
        if re.search(r"imtina|rədd|refus|denial", value):
            expansions.append("müvəqqəti yaşamaq üçün icazənin verilməsindən imtina maddə 48 maddə 50")
        if re.search(r"bank|əmanət|deposit", value):
            expansions.append("bankda pul vəsaiti müvəqqəti və daimi yaşamaq üçün icazə maddə 45.1.3 maddə 45.1.3-1 maddə 52.1.4")
        elif re.search(r"investisi", value):
            expansions.append("investisiya azı 500.000 manat maddə 45.1.2 maddə 49.2")
        if re.search(r"miqrasiya məcəlləsi.*tənzim|məcəllə.*nəyi", value):
            expansions.append("Miqrasiya Məcəlləsinin tətbiq dairəsi maddə 4")
        if re.search(r"müvəqqəti yaşa|temporary residence", value):
            expansions.append("müvəqqəti yaşamaq üçün icazə maddə 45 maddə 46 maddə 47")
        if re.search(r"daimi yaşa|permanent residence", value):
            expansions.append("daimi yaşamaq üçün icazə maddə 52 maddə 53 maddə 54")
        return expansions

    @staticmethod
    def _deduplicate(queries: list[str]) -> list[str]:
        result, seen = [], set()
        for item in queries:
            cleaned = re.sub(r"\s+", " ", item or "").strip()
            if cleaned and cleaned.casefold() not in seen:
                seen.add(cleaned.casefold()); result.append(cleaned)
        return result
