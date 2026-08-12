import logging
import re

from app.llm.llm_service import LLMService


logger = logging.getLogger(__name__)


class ContextualQueryRewriter:

    def __init__(
        self,
        llm: LLMService,
    ):
        self.llm = llm

    async def rewrite(
        self,
        question: str,
        history: str,
    ) -> str:

        question = (
            question or ""
        ).strip()

        history = (
            history or ""
        ).strip()

        if not question:
            return ""

        if not history or not self._needs_context(question):
            return question

        if not self._is_correction(question):
            previous_questions = re.findall(r"(?m)^User:\s*(.+)$", history)
            if previous_questions:
                return f"{previous_questions[-1]} {question}".strip()

        prompt = f"""
You rewrite user messages into standalone search questions for an
Azerbaijan migration-law retrieval system.

Return ONLY the rewritten question.
Do not answer it.
Do not add explanations.
Do not use quotation marks.
Do not use Markdown.

============================================================
IMPORTANT CONVERSATION RULES
============================================================

1. Use conversation history only when it is required to understand
   the current message.

2. If the current message corrects the previous answer, combine:
   - the previous user's question;
   - the user's correction;
   into one corrected standalone search question.

3. A correction is not automatically a new topic.

4. Preserve the user's intended language.

5. Azerbaijani written with an ASCII keyboard is still Azerbaijani.
   You may restore proper Azerbaijani characters.

6. Never translate an Azerbaijani correction into English.

7. Preserve Turkish, English and Russian questions in their original
   language. Translation into Azerbaijani is performed by the retrieval
   query processor after this step.

============================================================
LEGAL TERMINOLOGY
============================================================

Keep these concepts separate:

- "müvəqqəti olma"
  means temporary stay;

- "müvəqqəti olma müddətinin uzadılması"
  means extension of temporary stay;

- "müvəqqəti yaşamaq üçün icazə"
  means temporary residence permit;

- "daimi yaşamaq üçün icazə"
  means permanent residence permit.

Never replace one of these concepts with another.

"Highly skilled migrant" corresponds to:
"yüksəkixtisaslı miqrant".

Turkish "yüksek nitelikli göçmen" and Russian
"высококвалифицированный мигрант" refer to the same programme concept.

============================================================
EXAMPLE
============================================================

History:
User: Müvəqqəti yaşamaq üçün icazə ilə daimi yaşamaq üçün icazənin
fərqi nədir?
Assistant: [incorrect answer about temporary stay]

Current message:
Düz deyil, bu müvəqqəti olma müddətinin uzadılmasına aiddir.

Correct rewrite:
Müvəqqəti yaşamaq üçün icazə ilə daimi yaşamaq üçün icazənin fərqi
nədir və müvəqqəti olma müddətinin uzadılması bu anlayışlardan necə
fərqlənir?

============================================================
CONVERSATION HISTORY
============================================================

{history[-6000:]}

============================================================
CURRENT USER MESSAGE
============================================================

{question}

============================================================
STANDALONE SEARCH QUESTION
============================================================
"""

        try:
            rewritten = await self.llm.generate(
                prompt
            )

        except Exception:
            logger.exception(
                "Contextual query rewriting failed."
            )

            return question

        rewritten = (
            rewritten or ""
        ).strip()

        rewritten = re.sub(
            r"^```(?:text)?\s*",
            "",
            rewritten,
            flags=re.IGNORECASE,
        )

        rewritten = re.sub(
            r"\s*```$",
            "",
            rewritten,
        )

        rewritten = rewritten.strip(
            " \n\t\"'"
        )

        if not rewritten:
            return question

        if len(rewritten) > 1000:
            logger.warning(
                "Rewritten query was unexpectedly long. "
                "Using the original question."
            )

            return question

        return rewritten

    @staticmethod
    def _needs_context(question: str) -> bool:
        """Use prior turns only for an explicit follow-up or correction."""
        normalized = question.casefold().strip()
        if ContextualQueryRewriter._is_correction(normalized):
            return True
        follow_up = re.search(
            r"(?:\bbəs\b|\bsonra\b|növbəti|bundan sonra|bu halda|həmin|onun|"
            r"neçə günə|nə vaxt|hara müraciət|what about|after that|next step|"
            r"what should i do next|then|после этого|затем|sonra ne)",
            normalized,
            flags=re.IGNORECASE,
        )
        if not follow_up:
            return False
        explicit_topic = re.search(r"\b(miqrasiya|məcəllə|icaz|viza|qeydiyyat|qohum|tələb|təhsil|miqrant|yaşa|bank|əmanət|pul|manat|investisiya|residence|permit|visa|migration|student|bank|deposit|родствен|виза|миграц|göçmen|başvuru|oturma|ikamet|çalışma|belge|puan)\w*", normalized)
        has_explicit_subject = bool(re.search(r"\b(atam|anam|ata|ana|valideyn|father|mother|parent|ailə üzvü|family member)\b", normalized))
        return not bool(explicit_topic) and not has_explicit_subject

    @staticmethod
    def _is_correction(question: str) -> bool:
        return bool(re.search(r"\b(düz deyil|səhvdir|yanlışdır|what about|not correct|это не|неверно|doğru değil|yanlış)\b", question.casefold()))
