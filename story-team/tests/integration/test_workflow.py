"""Інтеграційні тести графа Workflow."""

import asyncio

from google.adk.apps import App
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from app.agent import build_workflow
from tests.fixtures import (
    REQUEST,
    GOOD_DESCRIPTION,
    GOOD_CATEGORY,
    APPROVE,
    REJECT,
)
from tests.scripted import ScriptedLlm

async def run_workflow(model: ScriptedLlm, request: str = REQUEST):
    """Запускає тестовий Workflow і повертає події та кінцевий стан."""

    session_service = InMemorySessionService()

    app = App(
        root_agent=build_workflow(model),
        name="test_app",
    )

    runner = Runner(
        app=app,
        session_service=session_service,
    )

    session = await session_service.create_session(
        app_name="test_app",
        user_id="test_user",
    )

    events = []

    async for event in runner.run_async(
        user_id="test_user",
        session_id=session.id,
        new_message=types.Content(
            role="user",
            parts=[types.Part(text=request)],
        ),
    ):
        events.append(event)

    final_session = await session_service.get_session(
        app_name="test_app",
        user_id="test_user",
        session_id=session.id,
    )

    return events, final_session.state

def test_workflow_revision_loop():
    model = ScriptedLlm(
        model="scripted",
        script={
            "Ти — аналітик повідомлень": [GOOD_DESCRIPTION],
            "Ти — класифікатор повідомлень": [GOOD_CATEGORY],
            "Ти — перевіряльник результатів": [REJECT, APPROVE],
        },
        calls=[],
    )

    events, state = asyncio.run(run_workflow(model))

    assert state["stop_reason"] == "approved"
    assert state["drafts"] == 2

    assert model.calls.count("Ти — перевіряльник результатів") == 2
    assert model.calls.count("Ти — аналітик повідомлень") == 2
    assert model.calls.count("Ти — класифікатор повідомлень") == 2

def test_workflow_max_drafts():
    model = ScriptedLlm(
        model="scripted",
        script={
            "Ти — аналітик повідомлень": [GOOD_DESCRIPTION],
            "Ти — класифікатор повідомлень": [GOOD_CATEGORY],
            "Ти — перевіряльник результатів": [REJECT],
        },
        calls=[],
    )

    events, state = asyncio.run(run_workflow(model))

    assert state["stop_reason"] == "max_drafts"
    assert state["drafts"] == 3
    assert model.calls.count("Ти — перевіряльник результатів") == 3

def test_workflow_invalid_format():
    invalid_description = {
        **GOOD_DESCRIPTION,
        "evidence": [
            "Факт 1",
            "Факт 2",
            "Факт 3",
            "Факт 4",
            "Факт 5",
            "Факт 6",
        ],
    }

    model = ScriptedLlm(
        model="scripted",
        script={
            "Ти — аналітик повідомлень": [
                invalid_description,
                GOOD_DESCRIPTION,
            ],
            "Ти — класифікатор повідомлень": [GOOD_CATEGORY],
            "Ти — перевіряльник результатів": [APPROVE],
        },
        calls=[],
    )

    events, state = asyncio.run(run_workflow(model))

    assert state["stop_reason"] == "approved"
    assert state["drafts"] == 2
    assert state["format_issues"] == []

    assert model.calls.count("Ти — аналітик повідомлень") == 2
    assert model.calls.count("Ти — класифікатор повідомлень") == 2
    assert model.calls.count("Ти — перевіряльник результатів") == 1

def test_workflow_invalid_request():
    model = ScriptedLlm(
        model="scripted",
        script={},
        calls=[],
    )

    events, state = asyncio.run(
        run_workflow(model, request="Привіт")
    )

    assert model.calls == []
    assert any(
        "Запит відхилено" in (event.content.parts[0].text or "")
        for event in events
        if event.content and event.content.parts
    )

def test_workflow_happy_path():
    model = ScriptedLlm(
        model="scripted",
        script={
            "Ти — аналітик повідомлень": [GOOD_DESCRIPTION],
            "Ти — класифікатор повідомлень": [GOOD_CATEGORY],
            "Ти — перевіряльник результатів": [APPROVE],
        },
        calls=[],
    )

    events, state = asyncio.run(run_workflow(model))

    assert state["stop_reason"] == "approved"
    assert state["drafts"] == 1

    assert model.calls.count("Ти — аналітик повідомлень") == 1
    assert model.calls.count("Ти — класифікатор повідомлень") == 1
    assert model.calls.count("Ти — перевіряльник результатів") == 1
