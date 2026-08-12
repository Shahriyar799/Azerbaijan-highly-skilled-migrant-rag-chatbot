from __future__ import annotations

import re
import unicodedata


class LanguageDetector:
    """Deterministic AZ/EN/RU/TR detector with Azerbaijani typo support."""
    CYRILLIC_PATTERN = re.compile(r"[А-Яа-яЁё]")
    AZ_UNIQUE = re.compile(r"[əƏ]")
    TOKEN_PATTERN = re.compile(r"[a-zA-ZəğıöüşçƏĞIİÖÜŞÇ]+", re.UNICODE)
    AZ_WORDS = {
        "salam", "sag", "sagol", "tesekkur", "duz", "sehv", "deyil", "beli", "yox", "ve",
        "nedir", "nece", "hansi", "hans", "hallarda", "hal", "ferqi", "ucun", "icaze", "icazesi",
        "icazesini", "icazesinin", "muveqqeti", "yashama", "yasama", "daimi", "olma", "muddet",
        "uzadilmasi", "imtina", "edilir", "edilri", "ata", "anam", "atam", "ailə", "aile",
        "yuksekixtisasli", "miqrant", "investisiya", "manat", "maddə", "maddesi",
    }
    EN_WORDS = { "thanks",
    "thank",
    "you",
    "thx","hello", "hi", "hey", "what", "is", "the", "a", "an", "and", "for", "with", "how", "can", "i", "my", "father", "temporary", "permanent", "residence", "permit", "benefit", "benefits", "processing", "time", "migrant"}
    TR_WORDS = {
        "merhaba", "selam", "teşekkür", "tesekkur", "nasıl", "hangi", "kim", "nedir",
        "için", "başvuru", "basvuru", "belge", "elektronik", "göçmen", "gocmen", "program",
        "oturma", "ikamet", "geçici", "gecici", "daimi", "çalışma", "calisma", "izni",
        "puan", "kazanan", "onay", "sonra", "süre", "gun", "gün", "eş", "cocuk", "çocuk",
        "sen", "siz", "kimsin", "kimler", "yapabilirsin", "yapmalıyım", "kaç", "alabilir",
        "miyim", "mıyım", "muyum", "müsün", "musunuz", "belgeler", "başvurabilirim",
    }

    # These are strong Azerbaijani signals in short colloquial questions. They
    # prevent shared words such as "kim" from incorrectly selecting Turkish.
    AZ_SHORT_WORDS = {"amma", "edir", "edirem", "edirsiz", "edirsiniz"}

    # Turkish should be selected only when it has language-specific evidence.
    # Shared words such as "kim", "nedir", "program" and "elektronik" are
    # intentionally not enough to override Azerbaijani as the default.
    TR_DISTINCTIVE_PATTERN = re.compile(
        r"\b(?:merhaba|nas\u0131l|basvuru|ba\u015fvuru|gocmen|g\u00f6\u00e7men|oturma|"
        r"ikamet|gecici|ge\u00e7ici|calisma|\u00e7al\u0131\u015fma|kazanan|onay|"
        r"yapar|yapmal|alabilir|miyim|muyum|musunuz|l\u00fctfen)\b",
        re.IGNORECASE,
    )

    def detect(self, text: str) -> str:
        value = unicodedata.normalize("NFKC", text or "").casefold()
        if not value.strip():
            return "az"
        if self.CYRILLIC_PATTERN.search(value):
            return "ru"
        if re.fullmatch(r"(?:thanks|thank you|thankyou|thx|tnx|ty|tysm|many thanks|how r u|how r you|how are u|hru|what'?s up)[.!?\s]*", value):
            return "en"
        if re.fullmatch(r"(?:nas\u0131ls\u0131n|nas\u0131ls\u0131n\u0131z|ne haber|iyi misin|iyi misiniz)[.!?\s]*", value):
            return "tr"
        az, en, tr = self._scores(value)
        if tr > az and tr >= en and self._has_distinctive_turkish_evidence(value):
            return "tr"
        if az:
            return "az"
        if tr and self._has_distinctive_turkish_evidence(value):
            return "tr"
        return "en" if en else "az"

    def is_ambiguous(self, text: str) -> bool:
        """Return true only when deterministic language evidence is tied or absent."""
        value = unicodedata.normalize("NFKC", text or "").casefold()
        if not value.strip() or self.CYRILLIC_PATTERN.search(value):
            return False
        if re.fullmatch(r"(?:thanks|thank you|thankyou|thx|tnx|ty|tysm|many thanks|how r u|how r you|how are u|hru|what'?s up)[.!?\s]*", value):
            return False
        if re.fullmatch(r"(?:nas\u0131ls\u0131n|nas\u0131ls\u0131n\u0131z|ne haber|iyi misin|iyi misiniz)[.!?\s]*", value):
            return False
        scores = self._scores(value)
        if scores[0] or self._has_distinctive_turkish_evidence(value):
            return False
        highest = max(scores)
        return highest == 0 or sum(score == highest for score in scores) > 1

    @classmethod
    def _has_distinctive_turkish_evidence(cls, value: str) -> bool:
        return bool(cls.TR_DISTINCTIVE_PATTERN.search(value))

    def _scores(self, value: str) -> tuple[int, int, int]:
        tokens = self.TOKEN_PATTERN.findall(value)
        az = sum(token in self.AZ_WORDS or token in self.AZ_SHORT_WORDS for token in tokens)
        en = sum(token in self.EN_WORDS for token in tokens)
        tr = sum(token in self.TR_WORDS for token in tokens)
        if "ə" in value:
            az += 3
        if self.AZ_UNIQUE.search(value):
            az += 1
        if re.search(r"\b(?:başvuru|göçmen|oturma izni|çalışma izni|yüksek nitelikli|kaç|sonra ne)\b", value):
            tr += 3
        # A short malformed ASCII legal question should not silently become
        # English merely because it contains no diacritics.
        if any(token.startswith(("muveq", "yasha", "icaz", "imtina", "hans", "madd", "murac", "cavab", "vaxt", "redd", "biler")) for token in tokens):
            az += 5
        return az, en, tr
