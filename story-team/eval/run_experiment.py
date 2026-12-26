"""Експеримент: команда агентів проти одного універсального агента."""

import argparse
import asyncio
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from google.adk.models import Gemini
from google.adk.runners import InMemoryRunner
from google.genai import types

from app.agent import build_workflow
from app.baseline import build_baseline_agent
from app.nodes import format_issues, to_dict


HERE = Path(__file__).parent
APP_NAME = "city_problem_experiment"
USER_ID = "experiment_user"

AGENT_NAMES = {"analyst", "classifier", "reviewer", "baseline"}


def json_safe(value):
    """Перетворює результати моделей на дані для JSON."""

    if hasattr(value, "model_dump"):
        return json_safe(value.model_dump())

    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    return value


async def run_agent(agent, request: str, system: str) -> dict:
    """Запускає одну систему та збирає її результат."""

    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)

    session = await runner.session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
    )

    message = types.Content(
        role="user",
        parts=[types.Part(text=request)],
    )

    llm_calls = 0

    # Лічильники використання токенів
    prompt_tokens = 0
    candidates_tokens = 0
    thoughts_tokens = 0
    tool_use_prompt_tokens = 0
    total_tokens = 0
    usage_events = 0

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session.id,
        new_message=message,
    ):
        author = getattr(event, "author", "")
        content = getattr(event, "content", None)
        parts = getattr(content, "parts", []) if content else []

        has_text = any(
            getattr(part, "text", None) for part in parts
        )

        is_partial = getattr(event, "partial", False)

        if author in AGENT_NAMES and has_text and not is_partial:
            llm_calls += 1

        # Отримуємо статистику токенів із події ADK
        usage = getattr(event, "usage_metadata", None)

        if usage is not None:
            usage_events += 1

            prompt_tokens += getattr(
                usage, "prompt_token_count", 0
            ) or 0

            candidates_tokens += getattr(
                usage, "candidates_token_count", 0
            ) or 0

            thoughts_tokens += getattr(
                usage, "thoughts_token_count", 0
            ) or 0

            tool_use_prompt_tokens += getattr(
                usage, "tool_use_prompt_token_count", 0
            ) or 0

            total_tokens += getattr(
                usage, "total_token_count", 0
            ) or 0

    final_session = await runner.session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session.id,
    )

    state = dict(final_session.state)

    if system == "solo":
        state = to_dict(state.get("baseline_result"))

    return {
        "state": json_safe(state),
        "llm_calls": llm_calls,
        "prompt_tokens": prompt_tokens,
        "candidates_tokens": candidates_tokens,
        "thoughts_tokens": thoughts_tokens,
        "tool_use_prompt_tokens": tool_use_prompt_tokens,
        "total_tokens": total_tokens,
        "usage_events": usage_events,
    }


def metrics(
    state: dict,
    llm_calls: int,
    seconds: float,
    token_usage: dict,
) -> dict:
    """Обчислює показники результату."""

    description = to_dict(state.get("problem_description"))
    category = to_dict(state.get("problem_category"))
    review = to_dict(state.get("review_verdict"))

    issues = format_issues(state)

    return {
        "format_issues": len(issues),
        "description_present": bool(description),
        "category_present": bool(category),
        "review_present": bool(review),
        "approved": review.get("approved"),
        "missing_info": len(description.get("missing_info", [])),
        "evidence": len(description.get("evidence", [])),
        "llm_calls": llm_calls,
        "prompt_tokens": token_usage.get("prompt_tokens", 0),
        "candidates_tokens": token_usage.get("candidates_tokens", 0),
        "thoughts_tokens": token_usage.get("thoughts_tokens", 0),
        "tool_use_prompt_tokens": token_usage.get("tool_use_prompt_tokens", 0),
        "total_tokens": token_usage.get("total_tokens", 0),
        "usage_events": token_usage.get("usage_events", 0),
        "seconds": round(seconds, 2),
        "drafts": state.get("drafts"),
        "stop_reason": state.get("stop_reason", ""),
    }


def save_results(rows: list[dict], details: list[dict]) -> None:
    """Зберігає таблицю показників та повні результати."""

    csv_file = HERE / "results_tokens.csv"
    json_file = HERE / "results_tokens.json"

    if rows:
        with csv_file.open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=rows[0].keys(),
            )
            writer.writeheader()
            writer.writerows(rows)

    json_file.write_text(
        json.dumps(details, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


async def experiment(model, requests: list[dict], limit: int | None, start: int):
    """Порівнює команду агентів та базову лінію."""

    csv_file = HERE / "results_tokens.csv"
    json_file = HERE / "results_tokens.json"

    if start == 1:
        rows = []
        details = []
    else:
        rows = []
        details = []

        if csv_file.exists():
            with csv_file.open(
                "r", newline="", encoding="utf-8-sig"
            ) as file:
                rows = list(csv.DictReader(file))

        if json_file.exists():
            details = json.loads(
                json_file.read_text(encoding="utf-8")
            )

    print(f"Завантажено попередніх результатів: {len(rows)}")

    selected_requests = requests[start - 1:]

    if limit is not None:
        selected_requests = selected_requests[:limit]

    for item in selected_requests:
        for system in ("team", "solo"):
            print(f"\nЗапуск {item['id']} — {system}")

            if system == "team":
                agent = build_workflow(model)
            else:
                agent = build_baseline_agent(model)

            run_start = time.perf_counter()

            result = await run_agent(
                agent,
                item["request"],
                system,
            )

            elapsed = time.perf_counter() - run_start
            state = result["state"]

            row = {
                "id": item["id"],
                "system": system,
                **metrics(state, result["llm_calls"], elapsed, result),
            }

            rows.append(row)

            details.append({
                "id": item["id"],
                "system": system,
                "request": item["request"],
                "metrics": row,
                "result": state,
            })

            save_results(rows, details)

            print(json.dumps(row, ensure_ascii=False, indent=2))

            await asyncio.sleep(2)

    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Порівняння командної та одноагентної систем."
    )

    parser.add_argument(
        "--model",
        default=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        help="Назва моделі Gemini.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Максимальна кількість повідомлень для експерименту.",
    )

    parser.add_argument(
        "--start",
        type=int,
        default=1,
        help="Номер повідомлення, з якого починати (нумерація з 1).",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit має бути не менше 1.")

    if args.start < 1:
        parser.error("--start має бути не менше 1.")

    requests_file = HERE / "requests.json"

    requests = json.loads(
        requests_file.read_text(encoding="utf-8")
    )

    if not requests:
        raise ValueError("Список тестових повідомлень порожній.")

    model = Gemini(
        model=args.model,
        retry_options=types.HttpRetryOptions(attempts=3),
    )

    rows = asyncio.run(
        experiment(model, requests, args.limit, args.start)
    )

    print("\n=== Експеримент завершено ===")
    print(f"Виконано запусків: {len(rows)}")
    print(f"Таблиця: {HERE / 'results.csv'}")
    print(f"Повні результати: {HERE / 'results.json'}")


if __name__ == "__main__":
    main()
