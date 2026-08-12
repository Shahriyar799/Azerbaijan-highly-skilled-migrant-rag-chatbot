import logging
from dataclasses import dataclass, field

from app.intent.intent_router import Intent, IntentRouter
from app.orchestrator.intent_classifier import IntentClassifier
from app.orchestrator.language_classifier import LanguageClassifier
from app.language.language_detector import LanguageDetector
from app.responses.response_library import ResponseLibrary
from app.security.input_guard import InputGuard
from app.security.request_validator import RequestValidator
from app.services.chat_service import ChatService


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AssistantResult:
    answer: str
    sources: list[dict] = field(default_factory=list)
    rejection: dict | None = None


class AssistantOrchestrator:

    def __init__(
        self,
        chat_service: ChatService,
        language_detector: LanguageDetector,
        intent_router: IntentRouter,
        input_guard: InputGuard,
        intent_classifier: IntentClassifier | None = None,
        language_classifier: LanguageClassifier | None = None,
    ):
        self.chat_service = chat_service
        self.language_detector = language_detector
        self.intent_router = intent_router
        self.input_guard = input_guard
        self.intent_classifier = intent_classifier
        self.language_classifier = language_classifier

        self.request_validator = RequestValidator()

    async def handle(
        self,
        question: str,
        session_id: str = "anonymous",
        request_id: str | None = None,
    ) -> str:
        return (await self.handle_result(question, session_id, request_id)).answer

    async def handle_result(
        self,
        question: str,
        session_id: str = "anonymous",
        request_id: str | None = None,
    ) -> AssistantResult:

        language = self.language_detector.detect(question)
        memory = getattr(self.chat_service, "memory", None)
        if self.language_detector.is_ambiguous(question):
            previous_language = memory.get_language(session_id) if memory else None
            if previous_language:
                language = previous_language
            elif self.language_classifier is not None:
                try:
                    language = await self.language_classifier.classify(question) or language
                except Exception:
                    logger.warning("Ambiguous language classification failed; using deterministic fallback.")
        if memory:
            memory.set_language(session_id, language)

        validation = self.request_validator.validate(
            question,
        )

        if not validation.allowed:

            logger.info("Request rejected request_id=%s component=request_validator rule=%s", request_id, validation.rule_id)

            return AssistantResult(
                answer=ResponseLibrary.security(language),
                rejection={"component": "request_validator", "rule_id": validation.rule_id, "request_id": request_id},
            )

        rejection = self.input_guard.inspect(question)
        if rejection:
            logger.info("Request rejected request_id=%s component=%s rule=%s category=%s preview=%r", request_id, rejection.component, rejection.rule_id, rejection.category, rejection.preview)
            return AssistantResult(answer=ResponseLibrary.security(language), rejection={
                "component": rejection.component, "rule_id": rejection.rule_id,
                "category": rejection.category, "preview": rejection.preview, "request_id": request_id,
            })

        intent = await self.intent_router.classify(
            question,
        )

        # A bounded classifier handles natural-language courtesy messages the
        # deterministic list cannot enumerate. It is intentionally called only
        # for short, non-legal messages, never as part of legal retrieval.
        if (
            intent == Intent.RAG
            and self.intent_classifier is not None
            and self.intent_router.needs_social_intent_check(question)
        ):
            try:
                classified = await self.intent_classifier.classify(question)
                intent = {
                    "MIGRATION": Intent.RAG,
                    "UNSAFE": Intent.HARMFUL,
                }.get(
                    classified.intent,
                    Intent(classified.intent)
                    if classified.intent in Intent._value2member_map_
                    else Intent.RAG,
                )
            except Exception:
                logger.warning("Social intent classification failed; asking for clarification instead of retrieving.")
                intent = Intent.AMBIGUOUS

        logger.info(
            "Detected intent=%s language=%s",
            intent.value,
            language,
        )

        if intent == Intent.GREETING:
            return AssistantResult(ResponseLibrary.greeting(language))

        if intent == Intent.THANKS:
            return AssistantResult(ResponseLibrary.thanks(language))

        if intent == Intent.GOODBYE:
            return AssistantResult(ResponseLibrary.goodbye(language))

        if intent == Intent.SMALL_TALK:
            return AssistantResult(ResponseLibrary.small_talk(language))

        if intent == Intent.AMBIGUOUS:
            return AssistantResult(ResponseLibrary.clarification(language))

        if intent == Intent.IDENTITY:
            return AssistantResult(ResponseLibrary.identity(language))

        if intent == Intent.HARMFUL:
            return AssistantResult(ResponseLibrary.harmful(language))

        try:
            result = await self.chat_service.ask_with_sources(
                question=question,
                language=language,
                session_id=session_id,
            )

        except Exception:
            logger.exception(
                "Assistant request failed."
            )

            return AssistantResult(ResponseLibrary.service_unavailable(language))

        if not result.answer:
            fallback = (
                ResponseLibrary.no_information_with_contact(language)
                if self.chat_service.is_program_related(question)
                else ResponseLibrary.no_information(language)
            )
            return AssistantResult(fallback)

        return AssistantResult(result.answer, result.sources)
