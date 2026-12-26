"""Граф Workflow для обробки повідомлень про міські проблеми."""

import os

from google.adk import Workflow
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.models.base_llm import BaseLlm
from google.adk.workflow import JoinNode, START
from google.genai import types

from .agents import build_agents
from .nodes import format_check, gate, intake, publish, reject


MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def build_workflow(model: BaseLlm | str) -> Workflow:
    """Створює граф взаємодії LLM-агентів і детермінованих вузлів."""

    agents = build_agents(model)

    analysis_join = JoinNode(name="analysis_join")

    return Workflow(
        name="city_problem_team",
        max_concurrency=2,
        edges=[
            # Початок і перевірка вхідного повідомлення
            (START, intake),
            (
                intake,
                {
                    "ok": (agents["analyst"], agents["classifier"]),
                    "reject": reject,
                },
            ),

            # Очікування результатів обох агентів
            (agents["analyst"], analysis_join),
            (agents["classifier"], analysis_join),

            # Перевірка структури результатів
            (analysis_join, format_check),
            (
                format_check,
                {
                    "ok": agents["reviewer"],
                    "fix": (agents["analyst"], agents["classifier"]),
                    "publish": publish,
                    "reject": reject,
                },
            ),

            # Перевірка результатів рецензентом
            (agents["reviewer"], gate),
            (
                gate,
                {
                    "revise": (agents["analyst"], agents["classifier"]),
                    "publish": publish,
                    "reject": reject,
                },
            ),
        ],
    )


root_agent = build_workflow(
    Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    )
)

app = App(root_agent=root_agent, name="app")
