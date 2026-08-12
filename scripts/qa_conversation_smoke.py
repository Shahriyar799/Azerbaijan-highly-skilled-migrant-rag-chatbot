"""Offline smoke for the demonstrated Azerbaijani QA conversation."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.dependencies import get_assistant

QUESTIONS = (
    "salam",
    "mən tələbəyəmsə yaşama icazəsi ala bilərəm?",
    "mənim bankda 500000 pulum varsa nə edə bilərəm?",
    "necə yüksəkixtisaslı miqrant ola bilərəm?",
    "hara müraciət edim?",
    "müvəqqəti və daimi yaşama arasında nə fərq var?",
    "Miqrasiya Məcəlləsi nəyi tənzimləyir?",
    "müvəqqəti yaşama icazəsi almaq üçün hansı şərtlər var?",
    "əgər mənim atam yüksəkixtisaslı miqrantdır və müvəqqəti yaşama icazəsi var, onun əsasında müvəqqəti yaşama icazəsi ala bilərəm?",
)


async def main() -> None:
    assistant = get_assistant()
    for question in QUESTIONS:
        result = await assistant.handle_result(question, session_id="offline-qa-session", request_id="offline-qa")
        print(f"\nUSER: {question}\nASSISTANT: {result.answer}")


if __name__ == "__main__":
    asyncio.run(main())
