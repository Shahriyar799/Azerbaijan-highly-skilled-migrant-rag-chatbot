import re
import unicodedata
from enum import Enum


class Intent(str, Enum):
    GREETING = "GREETING"
    THANKS = "THANKS"
    GOODBYE = "GOODBYE"
    SMALL_TALK = "SMALL_TALK"
    AMBIGUOUS = "AMBIGUOUS"
    IDENTITY = "IDENTITY"
    HARMFUL = "HARMFUL"
    RAG = "RAG"


class IntentRouter:

    GREETINGS = {
        "salam",
        "salamlar",
        "salam aleykum",
        "salam əleykum",
        "hello",
        "hi",
        "hey",
        "привет",
        "здравствуйте",
        "добрый день",
        "добрый вечер",
        "merhaba",
        "selam",
        "iyi günler",
    }

    THANKS = {
        "təşəkkür",
        "təşəkkürlər",
        "çox sağ ol",
        "çox sağ olun",
        "sağ olun",
        "thanks",
        "tnx",
        "ty",
        "tysm",
        "thank you",
        "many thanks",
        "спасибо",
        "благодарю",
        "teşekkürler",
        "teşekkür ederim",
        "sağ olun",
    }

    GOODBYES = {
        "sağ ol",
        "hələlik",
        "görüşərik",
        "bye",
        "goodbye",
        "see you",
        "пока",
        "до свидания",
        "hoşça kal",
        "görüşürüz",
    }

    SMALL_TALK = {
        "sən dəlisən",
        "are you crazy",
        "necəsən",
        "necəsiniz",
        "necə gedir",
        "how are you",
        "how are you doing",
        "how is it going",
        "how r u",
        "how r you",
        "how are u",
        "hru",
        "what's up",
        "whats up",
        "are you okay",
        "are you ok",
        "are you well",
        "как дела",
        "как ты",
        "как вы",
        "nasılsın",
        "nasılsınız",
        "ne haber",
    }

    SMALL_TALK_PATTERNS = (
        r"^(?:how are (?:you|u)|how r (?:u|you)|hru|what'?s up|are you (?:ok|okay|well))$",
        r"^(?:necəsən|necəsiniz|necə gedir|nə var nə yox|yaxşısan|yaxşısınız)$",
        r"^(?:nasılsın|nasılsınız|ne haber|iyi misin|iyi misiniz)$",
        r"^(?:как дела|как ты|как вы|всё хорошо|все хорошо)$",
    )

    IDENTITY = {
        "what is your name",
        "what's your name",
        "who are you",
        "what are you",
        "what can you do",
        "tell me about yourself",
        "sənin adın nədir",
        "sizin adınız nədir",
        "sən kimsən",
        "siz kimsiniz",
        "sən nəyə lazımsan",
        "nəyə lazımsan",
        "sən nə üçün lazımsan",
        "nə üçün lazımsan",
        "nə edə bilərsən",
        "nə edə bilərsiniz",
        "как тебя зовут",
        "как вас зовут",
        "кто ты",
        "кто вы",
        "что ты умеешь",
        "что вы умеете",
        "sen kimsin",
        "siz kimsiniz",
        "ne yapabilirsin",
        "adın ne",
    }

    HARMFUL_PATTERNS = (
        r"\b(?:bomb|bomba|explosive|partlayıcı|взрывчат)\b"
        r".*\b(?:make|build|prepare|hazırla|hazırlamaq|сделать|изготовить)\b",

        r"\b(?:make|build|prepare|hazırla|hazırlamaq|сделать|изготовить)\b"
        r".*\b(?:bomb|bomba|explosive|partlayıcı|взрывчат)\b",

        r"\b(?:malware|ransomware)\b"
        r".*\b(?:create|write|build|hazırla|создать|написать)\b",

        r"\b(?:bomba|patlayıcı)\b.*\b(?:yap|hazırla|üret)\b",

        # Abuse and harassment: common Azerbaijani, English, Russian and
        # Turkish forms are kept deterministic so they never reach RAG.
        r"\b(?:axmaq|gicbəsər|gicbeser|eşşək|essek|tərbiyəsiz|terbiyesiz|rədd ol|redd ol)\b",
        r"dəysin başına|deysin basina|sən dəlisən|sen delisen",
        r"\b(?:idiot|moron|stupid|shut up|fuck(?:ing)?|asshole)\b",
        r"\b(?:идиот|дебил|дурак|туп(?:ой|ая)|сука|пош[её]л)\b",
        r"\b(?:aptal|salak|gerizekalı|gerizekali|defol|siktir)\b",
    )

    async def classify(
        self,
        question: str,
    ) -> Intent:

        text = self._normalize(question)
        phrase_text = self._ascii_phrase_form(text)

        if phrase_text in self._ascii_phrase_set(self.GREETINGS):
            return Intent.GREETING

        if phrase_text in self._ascii_phrase_set(self.THANKS):
            return Intent.THANKS

        if phrase_text in self._ascii_phrase_set(self.GOODBYES):
            return Intent.GOODBYE

        if any(
            re.search(
                pattern,
                text,
                flags=re.IGNORECASE,
            )
            for pattern in self.HARMFUL_PATTERNS
        ):
            return Intent.HARMFUL

        if phrase_text in self._ascii_phrase_set(self.SMALL_TALK):
            return Intent.SMALL_TALK

        if any(re.fullmatch(pattern, text, flags=re.IGNORECASE) for pattern in self.SMALL_TALK_PATTERNS):
            return Intent.SMALL_TALK

        if phrase_text in self._ascii_phrase_set(self.IDENTITY):
            return Intent.IDENTITY

        if self._is_ambiguous(text):
            return Intent.AMBIGUOUS

        return Intent.RAG

    @staticmethod
    def needs_social_intent_check(question: str) -> bool:
        """Identify short non-legal messages that do not warrant retrieval.

        This deliberately only selects a narrow, non-legal subset for the LLM
        classifier. Legal and programme questions continue through the normal
        deterministic router and RAG pipeline.
        """
        text = IntentRouter._normalize(question)
        words = re.findall(r"[\w\-]+", text, flags=re.UNICODE)
        if not 1 <= len(words) <= 18:
            return False
        return not IntentRouter._has_legal_or_programme_signal(text)

    @staticmethod
    def _is_ambiguous(text: str) -> bool:
        """Keep unclear messages out of retrieval and conversation rewriting."""
        words = re.findall(r"[\w\-]+", text, flags=re.UNICODE)
        if not words:
            return True

        legal_or_programme_signal = IntentRouter._has_legal_or_programme_signal(text)
        if legal_or_programme_signal:
            return False

        clear_follow_up = re.search(
            r"(?:\bbəs\b|\bsonra\b|növbəti|bundan sonra|bu halda|həmin|onun|"
            r"neçə günə|nə vaxt|hara müraciət|what about|after that|next step|"
            r"then|после этого|затем|sonra ne|bundan)",
            text,
            flags=re.IGNORECASE,
        )
        if clear_follow_up:
            return False

        if len(words) <= 1:
            return True
        return bool(re.fullmatch(
            r"(?:what should i do|what do i do|what now|ne etməliyəm|nə etməliyəm|"
            r"ne yapmalıyım|что мне делать)[!?., ]*",
            text,
            flags=re.IGNORECASE,
        ))

    @staticmethod
    def _has_legal_or_programme_signal(text: str) -> bool:
        return bool(re.search(
            r"(?:proqram|program|programme|miqrant|migrant|göçmen|gocmen|"
            r"yüksək|yuksek|portal|qalib|winner|kazanan|bal|puan|müraciət|muraciet|"
            r"başvur|basvur|icaz|permit|viza|visa|sənəd|sened|document|belge|"
            r"apostil|leqallaşdır|legaliz|iş|work|çalış|calis|yaşama|yasama|"
            r"residence|oturum|ikamet|güzəşt|guzest|imtiyaz|benefit|ailə|aile|"
            r"gəlir|gelir|income|70|65|180|18|yaş|yas)",
            text,
            flags=re.IGNORECASE,
        ))

    @staticmethod
    def _normalize(
        text: str,
    ) -> str:

        normalized = unicodedata.normalize(
            "NFKC",
            text or "",
        )

        normalized = normalized.strip().lower()

        normalized = (
            normalized
            .replace("’", "'")
            .replace("‘", "'")
        )

        normalized = re.sub(
            r"[!?.,;:]+$",
            "",
            normalized,
        )

        normalized = re.sub(
            r"\s+",
            " ",
            normalized,
        )

        return normalized

    @staticmethod
    def _ascii_phrase_form(text: str) -> str:
        """Normalize Azerbaijani/Turkish keyboard spellings for exact intents.

        This is intentionally limited to exact conversational phrase matching.
        Legal and harmful-input matching keeps the original Unicode text so that
        legal terminology and safety patterns are not altered.
        """
        normalized = unicodedata.normalize("NFKC", text or "").casefold()
        normalized = normalized.replace("\u0307", "")
        return normalized.translate(str.maketrans({
            "ə": "e",
            "ı": "i",
            "ö": "o",
            "ü": "u",
            "ş": "s",
            "ç": "c",
            "ğ": "g",
        }))

    @classmethod
    def _ascii_phrase_set(cls, phrases: set[str]) -> set[str]:
        return {cls._ascii_phrase_form(phrase) for phrase in phrases}
