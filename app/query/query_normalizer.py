"""Conservative query normalization for Azerbaijani keyboard input."""
from __future__ import annotations

import re
import unicodedata


class QueryNormalizer:
    WORD_PATTERN = re.compile(r"\b[\w'-]+\b", re.UNICODE)
    # Common migration abbreviations are expanded before retrieval.  The
    # canonical forms below intentionally match the Azerbaijani legal terms
    # used by the indexed sources.
    ABBREVIATIONS = {
        "dyi": "daimi yaşamaq üçün icazə",
        "myi": "müvəqqəti yaşamaq üçün icazə",
        "trp": "müvəqqəti yaşamaq üçün icazə",
        "вмж": "müvəqqəti yaşamaq üçün icazə",
        "yim": "yüksəkixtisaslı miqrant",
    }
    ASCII_TO_AZERBAIJANI = {
        "duz": "düz", "sehv": "səhv", "nedir": "nədir", "nece": "necə",
        "hansi": "hansı", "hans": "hansı", "ferqi": "fərqi", "muveqqeti": "müvəqqəti",
        "muveqqieti": "müvəqqəti", "mueqqeti": "müvəqqəti", "yashama": "yaşama",
        "yasama": "yaşama", "yashamaq": "yaşamaq", "yasamaq": "yaşamaq",
        "yashamanin": "yaşamanın", "yasamanin": "yaşamanın", "muddet": "müddət",
        "muddeti": "müddəti", "muddetinin": "müddətinin", "uzadilmasi": "uzadılması",
        "uzadilmasina": "uzadılmasına", "icaze": "icazə", "icazesi": "icazəsi",
        "icazesinin": "icazəsinin", "icazesini": "icazəsini", "mecelle": "məcəllə", "mecellenin": "məcəllənin",
        "vetendasliq": "vətəndaşlıq", "ecnebi": "əcnəbi", "sened": "sənəd",
        "senedler": "sənədlər", "yaxin": "yaxın", "ish": "iş", "ucun": "üçün",
        "uchun": "üçün", "haqqinda": "haqqında", "yuksekixtisasli": "yüksəkixtisaslı", "hallarda": "hallarda", "edilri": "edilir",
        "ixtisasli": "ixtisaslı", "ustunluk": "üstünlük", "ve": "və",
        "proqrma": "proqram", "program": "proqram", "oturum": "yaşama icazəsi",
        "daimi oturum": "daimi yaşama icazəsi", "müvəqqəti oturum": "müvəqqəti yaşama icazəsi",
        "muraciet": "müraciət", "muraciete": "müraciətə", "muracieti": "müraciəti",
        "senedi": "sənədi", "senedim": "sənədim", "senedde": "sənəddə",
        "formani": "formanı", "dilde": "dildə", "basqa": "başqa", "dovlet": "dövlət",
        "yene": "yenə", "yuklemeliyem": "yükləməliyəm", "cavab": "cavab",
        "gune": "günə", "gunum": "günüm", "elave": "əlavə", "qeder": "qədər",
        "tecrube": "təcrübə", "tecrubeye": "təcrübəyə", "olkenin": "ölkənin",
        "prioritetlerine": "prioritetlərinə", "uygunluga": "uyğunluğa", "maliyye": "maliyyə",
        "gelir": "gəlir", "gelire": "gəlirə", "emek": "əmək", "bazarina": "bazarına",
        "kecmek": "keçmək", "lazimdir": "lazımdır", "yigsam": "yığsam",
        "qalibem": "qalibəm", "qurum": "qurum", "qiymetlendirme": "qiymətləndirmə",
        "bileceyem": "biləcəyəm", "aktivlesdirme": "aktivləşdirmə", "illikdir": "illikdir",
        "yenilenir": "yenilənir", "pese": "peşə", "deyisdim": "dəyişdim",
        "xeber": "xəbər", "melumat": "məlumat", "kecerlidir": "keçərlidir",
        "saxta": "saxta", "legv": "ləğv", "azerbaycana": "Azərbaycana",
        "ise": "işə", "baslamaliyam": "başlamalıyam", "hesabatini": "hesabatını",
        "gondermeliyem": "göndərməliyəm", "redd": "rədd", "tekrar": "təkrar",
        "qerarina": "qərarına", "etiraz": "etiraz", "vizani": "vizanı",
        "hava": "hava", "limaninda": "limanında", "ailemden": "ailəmdən",
        "ozumle": "özümlə", "getire": "gətirə", "heyat": "həyat",
        "yoldasim": "yoldaşım", "yasdan": "yaşdan", "kicik": "kiçik",
        "usagim": "uşağım", "isleye": "işləyə", "biler": "bilər",
        "ne": "nə", "ucundur": "üçündür", "kimler": "kimlər", "qosula": "qoşula",
        "hardan": "haradan", "dildedir": "dildədir", "mene": "mənə", "bali": "balı",
        "neye": "nəyə", "gore": "görə", "en": "ən", "cox": "çox", "dusur": "düşür",
        "illik": "illik", "qurumlarin": "qurumların", "cekir": "çəkir",
        "vermese": "verməsə", "olur": "olur", "senedlerini": "sənədlərini",
        "yoxlayirlar": "yoxlayırlar", "de": "də", "uzre": "üzrə", "muddet": "müddət",
        "gelenden": "gələndən", "muddet": "müddət", "xaricde": "xaricdə",
        "qalsam": "qalsam", "oturumum": "oturumum", "teminati": "təminatı",
        "arayisi": "arayışı", "imtahani": "imtahanı", "aile": "ailə", "is": "iş",
        "qiymetlendirmesi": "qiymətləndirməsi", "melumati": "məlumatı",
        "melumatimi": "məlumatımı", "sirketlere": "şirkətlərə", "menden": "məndən",
        "icazesiz": "icazəsiz", "verirler": "verirlər", "sehvdirse": "səhvdirsə",
        "reyi": "rəyi", "cixir": "çıxır", "menim": "mənim", "ailemin": "ailəmin",
        "gun": "gün",
    }

    def normalize(self, query: str) -> str:
        if not isinstance(query, str):
            raise TypeError("Query must be a string.")
        text = self.expand_abbreviations(query)
        # Users frequently omit the second ``ə`` in ``güzəřtlər`` or type
        # the word phonetically.  Canonicalize these variants before intent
        # matching so the benefits expansion and legal rules are reached.
        benefit_variants = {
            "g\u00fcza\u015ft": "g\u00fcz\u0259\u015ft",
            "g\u00fcza\u015ftl\u0259r": "g\u00fcz\u0259\u015ftl\u0259r",
            "\u00fcza\u015ft": "\u00fcz\u0259\u015ft",
            "\u00fcza\u015ftl\u0259r": "\u00fcz\u0259\u015ftl\u0259r",
            "\u00fczast": "\u00fcz\u0259\u015ft",
            "\u00fczastl\u0259r": "\u00fcz\u0259\u015ftl\u0259r",
            "guzasht": "g\u00fcz\u0259\u015ft",
            "guzashtler": "g\u00fcz\u0259\u015ftl\u0259r",
            "guzest": "g\u00fcz\u0259\u015ft",
            "guzestler": "g\u00fcz\u0259\u015ftl\u0259r",
        }
        for variant, canonical in benefit_variants.items():
            text = re.sub(rf"\b{re.escape(variant)}\b", canonical, text)
        text = text.replace("uzad;lmasina", "uzadilmasina")
        text = re.sub(r"\bdaimi\s+oturum\b", "daimi yaşama icazəsi", text)
        text = re.sub(r"\bmüvəqqəti\s+oturum\b|\boturum\b", "müvəqqəti yaşama icazəsi", text)
        text = re.sub(r"\bqalib\s+oldum\b", "müraciətim müsbət cavablandı", text)
        text = re.sub(r"\bqalib\s+oldumdan\b", "müraciətim müsbət cavablandı", text)
        text = re.sub(r"\bsənədi\s+aktiv\s+etmək\b", "elektron sənədin qüvvəyə minməsi", text)
        text = re.sub(
            r"\belektron\s+sənədi\s+(?:təsdiq|aktiv)(?:\s+etdikdən|\s+edəndən)?\s+sonra\b",
            "elektron sənədi əldə etdikdən sonra onun qüvvəyə minməsi",
            text,
        )
        text = re.sub(r"\bsənədi\s+necə\s+aktiv\s+edim\b", "elektron sənədin qüvvəyə minməsi üçün nə etməliyəm", text)
        text = re.sub(r"\bişləmək\s+üçün\s+icazə\b", "iş icazəsi", text)
        text = re.sub(r"\b(proqrama\s+müraciət|proqramda\s+iştirak)\b", "proqram müraciəti", text)
        text = self.WORD_PATTERN.sub(lambda match: self.ASCII_TO_AZERBAIJANI.get(match.group(0), match.group(0)), text)
        text = re.sub(r"\bmüvəqqəti yaşama icazəsi\b", "müvəqqəti yaşamaq üçün icazə", text)
        text = re.sub(r"\bdaimi yaşama icazəsi\b", "daimi yaşamaq üçün icazə", text)
        # Promote a colloquial phrase only when it is clearly used as a legal
        # permission concept.  It does not rewrite "müvəqqəti olma" (stay).
        text = re.sub(r"\b(müvəqqəti|daimi) yaşama(?:q)?\b(?!\s+üçün\s+icazə)(?=\s*(?:permit|fərqi|şərt|alma|almaq|üçün))", r"\1 yaşamaq üçün icazə", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip(" .,_-")

    @classmethod
    def find_abbreviation(cls, query: str) -> str | None:
        """Return the first supported abbreviation in a user query."""
        text = unicodedata.normalize("NFKC", query or "").casefold()
        # Azerbaijani capital İ case-folds to ``i`` plus a combining dot.
        text = text.replace("\u0307", "")
        for token in cls.WORD_PATTERN.findall(text):
            if token in cls.ABBREVIATIONS:
                return token
        return None

    @classmethod
    def expand_abbreviations(cls, query: str) -> str:
        """Replace supported migration abbreviations with legal terminology."""
        text = unicodedata.normalize("NFKC", query or "").strip().casefold()
        text = text.replace("\u0307", "")
        return cls.WORD_PATTERN.sub(
            lambda match: cls.ABBREVIATIONS.get(match.group(0), match.group(0)),
            text,
        )
