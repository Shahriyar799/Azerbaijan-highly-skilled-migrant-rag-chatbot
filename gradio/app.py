import os
from pathlib import Path
from typing import Any

import gradio as gr
import requests
from dotenv import load_dotenv


# ============================================================
# Environment
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


API_URL = os.getenv(
    "CHAT_API_URL",
    "http://127.0.0.1:5050/chat/",
)

API_KEY = (
    os.getenv("API_KEY")
    or os.getenv("CHAT_API_KEY")
    or ""
)
REQUEST_TIMEOUT_SECONDS = int(os.getenv("CHAT_REQUEST_TIMEOUT_SECONDS", "90"))
GRADIO_SERVER_NAME = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
GRADIO_SERVER_PORT = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
GRADIO_SHARE = os.getenv("GRADIO_SHARE", "false").lower() == "true"


# ============================================================
# Chat request
# ============================================================

def send_message(
    message: str,
    history: list[dict[str, Any]] | None,
    session_id: str | None,
) -> tuple[str, list[dict[str, Any]], str | None]:

    message = (message or "").strip()
    updated_history = list(history or [])

    if not message:
        return "", updated_history, session_id

    if len(message) < 2:
        updated_history.extend(
            [{"role": "assistant", "content": "Please enter at least two characters."}]
        )
        return "", updated_history, session_id

    # Gradio 6 requires OpenAI-style message dictionaries.
    updated_history.append(
        {
            "role": "user",
            "content": message,
        }
    )

    try:
        response = requests.post(
            API_URL,
            headers={
                "X-API-Key": API_KEY,
            },
            json={
                "question": message,
                "session_id": session_id,
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )

        response.raise_for_status()

        response_data = response.json()

        answer = response_data.get("answer")
        session_id = response_data.get("session_id") or session_id

        if not answer:
            answer = "The server returned an empty response."

    except requests.Timeout:
        answer = (
            "The request took too long. "
            "Please try again."
        )

    except requests.ConnectionError:
        answer = (
            "Could not connect to the FastAPI server. "
            "Make sure Uvicorn is running on port 5050."
        )

    except requests.HTTPError as error:
        status_code = (
            error.response.status_code
            if error.response is not None
            else "unknown"
        )

        try:
            error_data = error.response.json()
            detail = error_data.get(
                "detail",
                str(error),
            )
        except Exception:
            detail = str(error)

        answer = (
            f"API error {status_code}: {detail}"
        )

    except requests.RequestException as error:
        answer = (
            "Could not send the request. "
            f"Error: {error}"
        )

    except ValueError:
        answer = (
            "The FastAPI server returned invalid JSON."
        )

    updated_history.append(
        {
            "role": "assistant",
            "content": str(answer),
        }
    )

    return "", updated_history, session_id


def clear_conversation() -> tuple[str, list[dict[str, Any]], None]:
    return "", [], None


# ============================================================
# Styling
# ============================================================

CUSTOM_CSS = """
#application-container {
    max-width: 1000px;
    margin: 0 auto;
}

#chatbot {
    min-height: 58vh;
}

#message-input textarea {
    min-height: 52px !important;
    font-size: 16px !important;
}

#send-button {
    min-height: 52px;
    font-size: 17px;
    font-weight: 600;
}

#clear-button {
    margin-top: 8px;
}

@media (max-width: 600px) {
    #chatbot {
        min-height: 52vh;
    }

    #message-input textarea {
        min-height: 60px !important;
        font-size: 17px !important;
    }

    #send-button {
        width: 100% !important;
        min-height: 58px;
        font-size: 18px;
    }
}
"""


# ============================================================
# Interface
# ============================================================

with gr.Blocks(
    title="Highly Skilled Migrant Programm Assistant",
    css=CUSTOM_CSS,
) as demo:

    with gr.Column(
        elem_id="application-container"
    ):

        gr.Markdown(
            """
# Azerbaijan Highly Skilled Migrant Programm Assistant

Ask a question about the Highly Skilled Migrant Programme,
its criteria, application procedure, documents, or benefits.
"""
        )

        # Gradio 6:
        # Do not use type="messages".
        # Messages format is already the default and required format.
        chatbot = gr.Chatbot(
            elem_id="chatbot",
            height=400,
            placeholder="Ask your question.",
        )
        session_state = gr.State(value=None)

        with gr.Row():

            message_input = gr.Textbox(
                placeholder="Type your question...",
                label=None,
                lines=2,
                max_lines=5,
                scale=8,
                elem_id="message-input",
            )

            send_button = gr.Button(
                "Send",
                variant="primary",
                scale=1,
                min_width=110,
                elem_id="send-button",
            )

        clear_button = gr.Button(
            "Clear conversation",
            elem_id="clear-button",
        )

        # Send button for phone and desktop.
        send_button.click(
            fn=send_message,
            inputs=[
                message_input,
                chatbot,
                session_state,
            ],
            outputs=[
                message_input,
                chatbot,
                session_state,
            ],
        )

        # Enter submission for desktop.
        message_input.submit(
            fn=send_message,
            inputs=[
                message_input,
                chatbot,
                session_state,
            ],
            outputs=[
                message_input,
                chatbot,
                session_state,
            ],
        )

        clear_button.click(
            fn=clear_conversation,
            inputs=[],
            outputs=[
                message_input,
                chatbot,
                session_state,
            ],
            queue=False,
        )


# ============================================================
# Start Gradio
# ============================================================

if __name__ == "__main__":

    print(f"Gradio version: {gr.__version__}")
    print(f"FastAPI endpoint: {API_URL}")

    demo.queue().launch(
        server_name=GRADIO_SERVER_NAME,
        server_port=GRADIO_SERVER_PORT,
        show_error=True,
        share=GRADIO_SHARE,
    )
