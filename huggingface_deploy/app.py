from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import gradio as gr
from loguru import logger

# Configure loguru to write structured JSON logs to spaces_app.log
LOG_PATH = os.path.join(os.path.dirname(__file__), "spaces_app.log")
logger.remove()
logger.add(
    LOG_PATH,
    serialize=True,
    enqueue=True,
    backtrace=True,
    diagnose=True,
)


def tail_log_file(path: str, max_lines: int = 200) -> str:
    """
    Return the last `max_lines` lines of the log file as a single string.
    Safe to call even if the file does not yet exist.
    """
    if not os.path.exists(path):
        return "(no logs yet)"

    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception as exc:  # noqa: BLE001
        return f"(error reading logs: {exc})"

    tail = lines[-max_lines:]
    return "".join(tail)


def format_history_markdown(history: List[Dict[str, str]]) -> str:
    """
    Render the chat history as Markdown (no chat bubbles).
    """
    if not history:
        return "_No conversation yet. Start by sending a message._"

    parts: List[str] = []
    for turn in history:
        user_text = turn.get("user", "")
        assistant_text = turn.get("assistant", "")
        parts.append(f"**User**:\n\n{user_text}\n\n**Assistant**:\n\n{assistant_text}\n\n---")
    return "\n".join(parts)


def load_runner():
    """
    Import and return the generic run_agent(user_input: str) function.
    The underlying repository must provide project/main_agent.py with run_agent.
    """
    try:
        from project.main_agent import run_agent  # type: ignore
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to import run_agent from project.main_agent")

        def run_agent(user_input: str) -> str:  # type: ignore[no-redef]
            return (
                "Error: Could not import run_agent from project.main_agent. "
                "Ensure your repository provides project/main_agent.py with a "
                "run_agent(user_input: str) function."
            )

    return run_agent


RUN_AGENT = load_runner()


def chat_handler(
    user_input: str,
    history: List[Dict[str, str]] | None,
) -> tuple[str, List[Dict[str, str]], str, str]:
    """
    Core Gradio handler:
    - Updates session history (stored in gr.State)
    - Calls run_agent(user_input)
    - Returns updated Markdown history, state, cleared input, and log tail.
    """
    if history is None:
        history = []

    user_input = user_input or ""
    if not user_input.strip():
        markdown = format_history_markdown(history)
        logs_text = tail_log_file(LOG_PATH)
        return markdown, history, "", logs_text

    logger.info(
        "incoming_message",
        extra={
            "event": "incoming_message",
            "user_input": user_input,
        },
    )

    # Append user turn placeholder
    history.append({"user": user_input, "assistant": ""})

    try:
        response = RUN_AGENT(user_input)
    except Exception as exc:  # noqa: BLE001
        logger.exception(
            "run_agent_error",
            extra={
                "event": "run_agent_error",
                "user_input": user_input,
            },
        )
        response = (
            "An error occurred inside run_agent. "
            "Check the logs panel for more details."
        )

    # Normalize response to string
    if not isinstance(response, str):
        try:
            response = json.dumps(response, ensure_ascii=False, indent=2)
        except Exception:  # noqa: BLE001
            response = str(response)

    history[-1]["assistant"] = response

    logger.info(
        "outgoing_message",
        extra={
            "event": "outgoing_message",
            "user_input": user_input,
            "response_preview": response[:500],
        },
    )

    markdown = format_history_markdown(history)
    logs_text = tail_log_file(LOG_PATH)

    # Return: chat markdown, updated history state, cleared input, logs panel text
    return markdown, history, "", logs_text


with gr.Blocks(title="Multi-Agent Chat – Hugging Face Space") as demo:
    gr.Markdown(
        """
        # Multi-Agent Chat

        This interface connects to a generic `run_agent(user_input: str)` function
        from `project.main_agent`.

        - Enter a message below and press **Send**.
        - Conversation history is kept in session state.
        - Logs are recorded as structured JSON to `spaces_app.log`.
        """
    )

    with gr.Row():
        with gr.Column(scale=3):
            chat_display = gr.Markdown(
                value="_No conversation yet. Start by sending a message._",
                label="Conversation",
            )
        with gr.Column(scale=1):
            with gr.Accordion("Logs (live view)", open=False):
                logs_view = gr.Textbox(
                    value="(no logs yet)",
                    label="spaces_app.log (tail)",
                    lines=20,
                    max_lines=40,
                )

    state = gr.State([])  # List[Dict[str, str]] chat history

    with gr.Row():
        user_input = gr.Textbox(
            label="Your message",
            placeholder="Type your message and press Send...",
            lines=2,
        )
        send_button = gr.Button("Send", variant="primary")

    # Wire interactions
    send_button.click(
        fn=chat_handler,
        inputs=[user_input, state],
        outputs=[chat_display, state, user_input, logs_view],
    )
    user_input.submit(
        fn=chat_handler,
        inputs=[user_input, state],
        outputs=[chat_display, state, user_input, logs_view],
    )


demo.launch(server_name="0.0.0.0", server_port=7860)

