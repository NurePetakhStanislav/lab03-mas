"""Запуск Workflow для обробки повідомлень про міські проблеми."""

import argparse
import asyncio
import json
import os
from datetime import datetime
from pathlib import Path

from google.adk.runners import InMemoryRunner
from google.genai import types

from app.agent import build_workflow

from dotenv import load_dotenv

load_dotenv()


APP_NAME = "city_problem_team"
USER_ID = "cli_user"

# Автори детермінованих вузлів, які не є LLM-агентами.
NON_LLM_AUTHORS = {
    "intake",
    "format_check",
    "gate",
    "publish",
    "reject",
    "analysis_join",
    APP_NAME,
    "user",
}


def get_event_text(event):
    """Отримує текст із події Workflow."""
    content = getattr(event, "content", None)

    if content is None:
        return ""

    parts = getattr(content, "parts", []) or []
    return "\n".join(
        part.text for part in parts
        if getattr(part, "text", None)
    )


async def run_once(model: str, request: str) -> dict:
    """Запускає Workflow та збирає результат і трасування."""

    workflow = build_workflow(model)
    runner = InMemoryRunner(
        agent=workflow,
        app_name=APP_NAME,
    )

    session = await runner.session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
    )

    message = types.Content(
        role="user",
        parts=[types.Part(text=request)],
    )

    trace = []

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session.id,
        new_message=message,
    ):
        author = getattr(event, "author", "unknown")
        actions = getattr(event, "actions", None)

        state_delta = (
            getattr(actions, "state_delta", None)
            if actions is not None
            else None
        )

        trace.append({
            "timestamp": getattr(event, "timestamp", None),
            "author": author,
            "event_id": getattr(event, "id", None),
            "branch": getattr(event, "branch", None),
            "text": get_event_text(event),
            "state_delta": state_delta,
        })

    final_session = await runner.session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session.id,
    )

    # Кількість подій від LLM-агентів.
    llm_calls = sum(
        1 for item in trace
        if item["author"] not in NON_LLM_AUTHORS
        and item["text"]
    )

    return {
        "request": request,
        "model": model,
        "llm_calls": llm_calls,
        "final_state": dict(final_session.state),
        "trace": trace,
    }


async def main():
    parser = argparse.ArgumentParser(
        description="Запуск Workflow для міських проблем."
    )
    parser.add_argument(
        "--model",
        default=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        help="Назва моделі Gemini.",
    )

    args = parser.parse_args()

    request = input("Введіть повідомлення про міську проблему: ")

    result = await run_once(args.model, request)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("runs") / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    result_file = output_dir / "result.json"
    trace_file = output_dir / "trace.json"

    result_file.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    trace_file.write_text(
        json.dumps(result["trace"], ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    print("\n=== Результат Workflow ===")
    print(json.dumps(
        result["final_state"],
        ensure_ascii=False,
        indent=2,
        default=str,
    ))
    print(f"\nКількість викликів LLM: {result['llm_calls']}")
    print(f"Результат: {result_file}")
    print(f"Трасування: {trace_file}")


if __name__ == "__main__":
    asyncio.run(main())
