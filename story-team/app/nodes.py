"""Детерміновані вузли для обробки повідомлень про міські проблеми."""

from google.adk import Context, Event


MAX_DRAFTS = 3
MIN_REQUEST_CHARS = 15
MAX_REQUEST_CHARS = 2000

ALLOWED_CATEGORIES = {
    "lighting",
    "roads",
    "waste",
    "water_supply",
    "other",
}


def as_text(node_input) -> str:
    """Перетворює вхідні дані на звичайний текст."""

    if hasattr(node_input, "parts"):
        return "".join(
            part.text or "" for part in node_input.parts or []
        )

    return str(node_input or "")


def to_dict(value) -> dict:
    """Перетворює результат агента на словник."""

    if hasattr(value, "model_dump"):
        return value.model_dump()

    if isinstance(value, dict):
        return value

    return {}


def intake(ctx: Context, node_input) -> Event:
    """Перевіряє вхідний запит і готує початковий стан."""

    request = as_text(node_input).strip()

    ctx.state["drafts"] = 0
    ctx.state["analyst_feedback"] = ""
    ctx.state["classifier_feedback"] = ""
    ctx.state["format_issues"] = []
    ctx.state["problem_description"] = None
    ctx.state["problem_category"] = None
    ctx.state["review_verdict"] = None

    if len(request) < MIN_REQUEST_CHARS:
        return Event(
            route="reject",
            output="Повідомлення надто коротке. Опишіть міську проблему детальніше."
        )

    if len(request) > MAX_REQUEST_CHARS:
        return Event(
            route="reject",
            output=f"Повідомлення перевищує {MAX_REQUEST_CHARS} символів."
        )

    ctx.state["request"] = request

    return Event(route="ok", output=request)


def format_issues(state: dict) -> list[str]:
    """Перевіряє формат результатів аналітика та класифікатора."""

    issues = []

    description = to_dict(state.get("problem_description"))
    category = to_dict(state.get("problem_category"))

    # Перевірка результату аналітика
    if not description:
        issues.append("Відсутній результат аналітика.")
    else:
        if not str(description.get("description", "")).strip():
            issues.append("Не заповнено опис проблеми.")

        if not str(description.get("location", "")).strip():
            issues.append("Не заповнено місце проблеми.")

        for field in ("evidence", "missing_info"):
            value = description.get(field)

            if not isinstance(value, list):
                issues.append(f"Поле {field} має бути списком.")
            elif len(value) > 5:
                issues.append(f"Поле {field} містить більше 5 пунктів.")

    # Перевірка результату класифікатора
    if not category:
        issues.append("Відсутній результат класифікатора.")
    else:
        if category.get("category") not in ALLOWED_CATEGORIES:
            issues.append("Вказано недопустиму категорію проблеми.")

        confidence = category.get("confidence")

        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not 0 <= confidence <= 1
        ):
            issues.append("Оцінка впевненості має бути числом від 0 до 1.")

        if not str(category.get("reason", "")).strip():
            issues.append("Не вказано причину вибору категорії.")

    return issues


def format_check(ctx: Context, node_input) -> Event:
    """Перевіряє результати агентів і контролює повторне опрацювання."""

    ctx.state["drafts"] = ctx.state.get("drafts", 0) + 1
    ctx.state["review_verdict"] = None

    issues = format_issues(ctx.state)
    ctx.state["format_issues"] = issues

    if issues:
        if ctx.state["drafts"] >= MAX_DRAFTS:
            ctx.state["stop_reason"] = "format_error"
            return Event(route="reject", output=issues)

        feedback = "Виправ такі помилки: " + " ".join(issues)

        ctx.state["analyst_feedback"] = feedback
        ctx.state["classifier_feedback"] = feedback
        return Event(route="fix", output=issues)

    ctx.state["analyst_feedback"] = ""
    ctx.state["classifier_feedback"] = ""
    return Event(route="ok", output=node_input)


def gate(ctx: Context, node_input) -> Event:
    """Визначає подальший маршрут за результатом рецензента."""

    verdict = to_dict(node_input)

    if verdict.get("approved") is True:
        ctx.state["stop_reason"] = "approved"
        return Event(route="publish", output=verdict)

    if ctx.state.get("drafts", 0) >= MAX_DRAFTS:
        ctx.state["stop_reason"] = "max_drafts"
        return Event(route="publish", output=verdict)

    issues = verdict.get("issues") or []
    general_feedback = "; ".join(issues)

    ctx.state["analyst_feedback"] = (
        verdict.get("analyst_feedback") or general_feedback
    )
    ctx.state["classifier_feedback"] = (
        verdict.get("classifier_feedback") or general_feedback
    )

    return Event(route="revise", output=verdict)


def render_report(state: dict) -> str:
    """Формує підсумковий звіт про міську проблему."""

    description = to_dict(state.get("problem_description"))
    category = to_dict(state.get("problem_category"))
    verdict = to_dict(state.get("review_verdict"))

    lines = [
        "# Звіт про міську проблему",
        "",
        f"**Опис:** {description.get('description', 'Не сформовано')}",
        f"**Місце:** {description.get('location', 'Не зазначено')}",
        "",
        "## Підтверджені факти",
    ]

    lines.extend(
        f"- {item}" for item in description.get("evidence", [])
    )

    lines += ["", "## Відсутня інформація"]

    lines.extend(
        f"- {item}" for item in description.get("missing_info", [])
    )

    lines += [
        "",
        "## Класифікація",
        f"**Категорія:** {category.get('category', 'Не визначено')}",
        f"**Впевненість:** {category.get('confidence', '—')}",
        f"**Причина:** {category.get('reason', 'Не зазначено')}",
        "",
        "## Результат перевірки",
        f"**Схвалено:** {'Так' if verdict.get('approved') is True else 'Ні'}",
        f"**Кількість ітерацій:** {state.get('drafts', 0)}",
        f"**Причина завершення:** {state.get('stop_reason', 'Не зазначено')}",
    ]

    review_issues = verdict.get("issues") or []
    format_problems = state.get("format_issues") or []

    if review_issues:
        lines += ["", "### Зауваження рецензента"]
        lines.extend(f"- {item}" for item in review_issues)

    if format_problems:
        lines += ["", "### Порушення формату"]
        lines.extend(f"- {item}" for item in format_problems)

    return "\n".join(lines)


def publish(ctx: Context, node_input) -> Event:
    """Формує та повертає підсумковий звіт."""

    report = render_report(ctx.state.to_dict())

    ctx.state["report"] = report

    return Event(message=report, output=report)


def reject(ctx: Context, node_input) -> Event:
    """Повідомляє про відхилення вхідного запиту."""

    return Event(
        message=f"Запит відхилено: {node_input}",
        output=None
    )
