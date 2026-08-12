import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import AsyncOpenAI
import httpx

from app.core.tls import create_verified_ssl_context


logger = logging.getLogger(__name__)


# ============================================================
# Environment
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(
    PROJECT_ROOT / ".env"
)


# ============================================================
# LLM service
# ============================================================

class LLMService:

    def __init__(self) -> None:

        self.ssl_context = create_verified_ssl_context()

        # ----------------------------------------------------
        # Configuration
        # ----------------------------------------------------

        self.google_api_key = (
            os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or ""
        )

        self.openai_api_key = (
            os.getenv("OPENAI_API_KEY")
            or ""
        )

        self.gemini_model = os.getenv(
            "GEMINI_MODEL",
            "gemini-2.5-flash",
        )

        self.openai_model = os.getenv(
            "OPENAI_MODEL",
            "gpt-5.6-luna",
        )

        self.max_output_tokens = int(
            os.getenv(
                "LLM_MAX_OUTPUT_TOKENS",
                "2500",
            )
        )

        # Responses API output budgets include hidden reasoning tokens.
        # This grounded chat flow benefits from producing visible text quickly.
        configured_reasoning_effort = os.getenv(
            "OPENAI_REASONING_EFFORT",
            "",
        ).strip().lower()
        self.openai_reasoning_effort = (
            configured_reasoning_effort
            or self._default_openai_reasoning_effort(self.openai_model)
        )
        self.openai_text_verbosity = os.getenv(
            "OPENAI_TEXT_VERBOSITY",
            "low",
        ).strip().lower()

        # When the daily free quota is exhausted, do not try
        # Gemini again for every pipeline step.
        self.daily_quota_cooldown_seconds = int(
            os.getenv(
                "GEMINI_DAILY_QUOTA_COOLDOWN_SECONDS",
                "43200",
            )
        )

        # Normal temporary rate limit.
        self.rate_limit_cooldown_seconds = int(
            os.getenv(
                "GEMINI_RATE_LIMIT_COOLDOWN_SECONDS",
                "60",
            )
        )

        # Temporary Gemini server failure.
        self.transient_cooldown_seconds = int(
            os.getenv(
                "GEMINI_TRANSIENT_COOLDOWN_SECONDS",
                "30",
            )
        )

        # Invalid key or forbidden access.
        self.authentication_cooldown_seconds = int(
            os.getenv(
                "GEMINI_AUTH_COOLDOWN_SECONDS",
                "43200",
            )
        )

        self._gemini_blocked_until = 0.0
        self._gemini_block_reason: str | None = None

        # ----------------------------------------------------
        # Gemini client
        # ----------------------------------------------------

        self.gemini_client: genai.Client | None = None

        if self.google_api_key:

            try:
                # One total Gemini attempt.
                # This prevents the SDK from waiting through
                # several retries when the daily quota is gone.
                http_options = types.HttpOptions(
                    timeout=60000,
                    client_args={"verify": self.ssl_context},
                    async_client_args={"verify": self.ssl_context, "ssl": self.ssl_context},
                    retry_options=types.HttpRetryOptions(
                        attempts=1,
                    ),
                )

            except (AttributeError, TypeError):

                # Compatibility with an older google-genai
                # version that may not expose retry_options.
                http_options = types.HttpOptions(
                    timeout=60000,
                    client_args={"verify": self.ssl_context},
                    async_client_args={"verify": self.ssl_context, "ssl": self.ssl_context},
                )

                logger.warning(
                    "The installed google-genai version does not "
                    "support custom retry settings."
                )

            self.gemini_client = genai.Client(
                api_key=self.google_api_key,
                http_options=http_options,
            )

        else:
            logger.warning(
                "GOOGLE_API_KEY or GEMINI_API_KEY is not configured."
            )

        # ----------------------------------------------------
        # OpenAI primary client
        # ----------------------------------------------------

        self.openai_client: AsyncOpenAI | None = None

        if self.openai_api_key:

            self.openai_client = AsyncOpenAI(
                api_key=self.openai_api_key,
                timeout=90.0,
                max_retries=2,
                http_client=httpx.AsyncClient(verify=self.ssl_context, timeout=90.0),
            )

        else:
            logger.warning(
                "OPENAI_API_KEY is not configured. "
                "OpenAI primary provider is unavailable."
            )

    # ========================================================
    # Public generation method
    # ========================================================

    async def generate(
        self,
        prompt: str,
    ) -> str:

        prompt = (prompt or "").strip()

        if not prompt:
            raise ValueError(
                "LLM prompt cannot be empty."
            )

        provider_errors: list[str] = []

        # ----------------------------------------------------
        # Primary provider: OpenAI
        # ----------------------------------------------------

        if self.openai_client is not None:

            try:
                answer = await self._generate_with_openai(
                    prompt
                )

                logger.info(
                    "LLM provider: OpenAI (%s)",
                    self.openai_model,
                )

                return answer

            except Exception as error:

                safe_error = self._safe_openai_error(error)

                provider_errors.append(
                    f"OpenAI: {safe_error}"
                )

                logger.error(
                    "OpenAI primary failed. %s",
                    safe_error,
                )

        # ----------------------------------------------------
        # Fallback provider: Gemini
        # ----------------------------------------------------

        if self._can_use_gemini():

            try:
                logger.info(
                    "Switching to Gemini fallback model: %s",
                    self.gemini_model,
                )

                answer = await self._generate_with_gemini(
                    prompt
                )

                logger.info(
                    "LLM provider: Gemini (%s)",
                    self.gemini_model,
                )

                return answer

            except Exception as error:

                provider_errors.append(
                    f"Gemini: {type(error).__name__}: {error}"
                )

                self._handle_gemini_failure(
                    error
                )

        elif self.gemini_client is not None:

            remaining_seconds = max(
                0,
                int(
                    self._gemini_blocked_until
                    - time.monotonic()
                ),
            )

            logger.info(
                "Skipping Gemini fallback for %d more seconds. Reason: %s",
                remaining_seconds,
                self._gemini_block_reason,
            )

        # ----------------------------------------------------
        # No provider succeeded
        # ----------------------------------------------------

        if not provider_errors:
            provider_errors.append(
                "No LLM provider is configured."
            )

        raise RuntimeError(
            "All configured LLM providers failed. "
            + " | ".join(provider_errors)
        )

    async def generate_with_openai_model(
        self,
        prompt: str,
        model: str,
        max_output_tokens: int = 32,
    ) -> str:
        """Run a small, OpenAI-only task without changing the chat model.

        This is used for bounded classification, where silently switching to a
        different provider would make routing behaviour inconsistent.
        """
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("LLM prompt cannot be empty.")
        if not model or not model.strip():
            raise ValueError("OpenAI model cannot be empty.")
        answer = await self._generate_with_openai(
            prompt,
            model=model.strip(),
            max_output_tokens=max_output_tokens,
            reasoning_effort="none",
            text_verbosity="low",
        )
        logger.info("LLM provider: OpenAI (%s) for bounded classification", model)
        return answer

    # ========================================================
    # Gemini
    # ========================================================

    async def _generate_with_gemini(
        self,
        prompt: str,
    ) -> str:

        if self.gemini_client is None:
            raise RuntimeError(
                "Gemini client is not configured."
            )

        response = await self.gemini_client.aio.models.generate_content(
            model=self.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=self.max_output_tokens,
            ),
        )

        answer = (
            response.text.strip()
            if response.text
            else ""
        )

        if not answer:
            raise RuntimeError(
                "Gemini returned an empty response."
            )

        return answer

    # ========================================================
    # OpenAI
    # ========================================================

    async def _generate_with_openai(
        self,
        prompt: str,
        model: str | None = None,
        max_output_tokens: int | None = None,
        reasoning_effort: str | None = None,
        text_verbosity: str | None = None,
    ) -> str:

        if self.openai_client is None:
            raise RuntimeError(
                "OpenAI client is not configured."
            )

        selected_model = model or self.openai_model
        selected_max_output_tokens = max_output_tokens or self.max_output_tokens
        selected_reasoning_effort = (
            self.openai_reasoning_effort
            if reasoning_effort is None
            else reasoning_effort
        )
        selected_text_verbosity = (
            self.openai_text_verbosity
            if text_verbosity is None
            else text_verbosity
        )

        # Current OpenAI Responses API.
        if hasattr(
            self.openai_client,
            "responses",
        ):

            request_options = {
                "model": selected_model,
                "input": prompt,
                "max_output_tokens": selected_max_output_tokens,
            }

            if self._is_gpt5_family(selected_model):
                if selected_reasoning_effort:
                    request_options["reasoning"] = {
                        "effort": selected_reasoning_effort,
                    }
                if selected_text_verbosity:
                    request_options["text"] = {
                        "verbosity": selected_text_verbosity,
                    }

            response = await self.openai_client.responses.create(
                **request_options,
            )

            self._raise_for_incomplete_openai_response(response)

            response_error = getattr(response, "error", None)
            if response_error:
                error_code = getattr(response_error, "code", "unknown")
                raise RuntimeError(
                    f"OpenAI response failed (code={error_code})."
                )

            response_status = getattr(response, "status", None)
            if response_status and response_status != "completed":
                raise RuntimeError(
                    f"OpenAI response ended with status={response_status}."
                )

            answer = (
                response.output_text.strip()
                if response.output_text
                else ""
            )

        else:
            # Compatibility with an older OpenAI Python package.
            response = (
                await self.openai_client.chat.completions.create(
                    model=selected_model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    max_tokens=selected_max_output_tokens,
                    temperature=0.2,
                )
            )

            content = response.choices[0].message.content

            answer = (
                content.strip()
                if content
                else ""
            )

        if not answer:
            raise RuntimeError(
                "OpenAI completed without visible text output."
            )

        return answer

    @staticmethod
    def _is_gpt5_family(model: str) -> bool:
        return (model or "").strip().lower().startswith("gpt-5")

    @staticmethod
    def _default_openai_reasoning_effort(model: str) -> str:
        """Select a safe default while leaving non-GPT-5 models unchanged."""
        normalized = (model or "").strip().lower()
        original_gpt5_family = (
            normalized == "gpt-5"
            or normalized.startswith("gpt-5-20")
            or normalized.startswith("gpt-5-mini")
            or normalized.startswith("gpt-5-nano")
        )
        if original_gpt5_family:
            return "minimal"
        if normalized.startswith("gpt-5") and "pro" not in normalized:
            return "low"
        return ""

    def _raise_for_incomplete_openai_response(self, response) -> None:
        if getattr(response, "status", None) != "incomplete":
            return

        details = getattr(response, "incomplete_details", None)
        reason = getattr(details, "reason", None) or "unknown"
        usage = getattr(response, "usage", None)
        output_details = getattr(usage, "output_tokens_details", None)
        output_tokens = getattr(usage, "output_tokens", None)
        reasoning_tokens = getattr(output_details, "reasoning_tokens", None)

        logger.warning(
            "OpenAI response incomplete. model=%s reason=%s "
            "max_output_tokens=%d output_tokens=%s reasoning_tokens=%s",
            self.openai_model,
            reason,
            self.max_output_tokens,
            output_tokens,
            reasoning_tokens,
        )

        if reason == "max_output_tokens":
            raise RuntimeError(
                "OpenAI exhausted max_output_tokens before completing visible "
                f"output (limit={self.max_output_tokens}, "
                f"reasoning_effort={self.openai_reasoning_effort or 'default'}, "
                f"reasoning_tokens={reasoning_tokens})."
            )

        raise RuntimeError(
            f"OpenAI response was incomplete (reason={reason})."
        )

    @staticmethod
    def _safe_openai_error(error: Exception) -> str:
        """Return operational diagnostics without provider messages or keys."""
        if isinstance(error, RuntimeError):
            return f"RuntimeError: {error}"

        status_code = getattr(error, "status_code", None)
        error_code = getattr(error, "code", None)
        if not error_code:
            body = getattr(error, "body", None)
            if isinstance(body, dict):
                error_code = body.get("code")

        diagnostics = [type(error).__name__]
        if status_code is not None:
            diagnostics.append(f"status={status_code}")
        if error_code:
            diagnostics.append(f"code={error_code}")
        return " ".join(diagnostics)

    # ========================================================
    # Gemini circuit breaker
    # ========================================================

    def _can_use_gemini(self) -> bool:

        if self.gemini_client is None:
            return False

        return (
            time.monotonic()
            >= self._gemini_blocked_until
        )

    def _handle_gemini_failure(
        self,
        error: Exception,
    ) -> None:

        error_text = str(error)
        normalized_error = error_text.upper()

        # Free-tier daily request quota.
        if self._is_daily_quota_error(
            normalized_error
        ):

            self._block_gemini(
                seconds=self.daily_quota_cooldown_seconds,
                reason="daily Gemini quota exhausted",
            )

            logger.warning(
                "Gemini daily quota is exhausted. "
                "Gemini fallback is disabled for %d seconds.",
                self.daily_quota_cooldown_seconds,
            )

            return

        # Temporary per-minute or token rate limit.
        if (
            "429" in normalized_error
            or "RESOURCE_EXHAUSTED" in normalized_error
        ):

            self._block_gemini(
                seconds=self.rate_limit_cooldown_seconds,
                reason="temporary Gemini rate limit",
            )

            logger.warning(
                "Gemini rate limit reached. "
                "Gemini is disabled for %d seconds.",
                self.rate_limit_cooldown_seconds,
            )

            return

        # Authentication or permission problem.
        if (
            "401" in normalized_error
            or "403" in normalized_error
            or "API_KEY_INVALID" in normalized_error
            or "PERMISSION_DENIED" in normalized_error
        ):

            self._block_gemini(
                seconds=self.authentication_cooldown_seconds,
                reason="Gemini authentication failure",
            )

            logger.warning(
                "Gemini authentication failed. "
                "Check GOOGLE_API_KEY or GEMINI_API_KEY."
            )

            return

        # Temporary service failure.
        if (
            "503" in normalized_error
            or "UNAVAILABLE" in normalized_error
            or "TIMEOUT" in normalized_error
            or "TIMED OUT" in normalized_error
        ):

            self._block_gemini(
                seconds=self.transient_cooldown_seconds,
                reason="temporary Gemini service failure",
            )

            logger.warning(
                "Gemini is temporarily unavailable. "
                "Gemini is disabled for %d seconds.",
                self.transient_cooldown_seconds,
            )

            return

        # Other Gemini errors are not automatically blocked.
        logger.warning(
            "Gemini request failed: %s: %s",
            type(error).__name__,
            error,
        )

    @staticmethod
    def _is_daily_quota_error(
        normalized_error: str,
    ) -> bool:

        daily_quota_markers = (
            "GENERATEREQUESTSPERDAYPERPROJECTPERMODEL",
            "GENERATE_CONTENT_FREE_TIER_REQUESTS",
            "REQUESTS PER DAY",
            "REQUESTS_PER_DAY",
        )

        return any(
            marker in normalized_error
            for marker in daily_quota_markers
        )

    def _block_gemini(
        self,
        seconds: int,
        reason: str,
    ) -> None:

        self._gemini_blocked_until = (
            time.monotonic()
            + max(seconds, 1)
        )

        self._gemini_block_reason = reason
