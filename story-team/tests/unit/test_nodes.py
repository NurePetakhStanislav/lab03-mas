"""Модульні тести детермінованих вузлів."""

from app.nodes import format_issues, render_report
from tests.fixtures import (
    GOOD_DESCRIPTION,
    GOOD_CATEGORY,
    APPROVE,
)


def test_format_issues_accepts_valid_results():
    state = {
        "problem_description": GOOD_DESCRIPTION,
        "problem_category": GOOD_CATEGORY,
    }

    assert format_issues(state) == []


def test_format_issues_detects_invalid_category():
    state = {
        "problem_description": GOOD_DESCRIPTION,
        "problem_category": {
            **GOOD_CATEGORY,
            "category": "electricity",
        },
    }

    issues = format_issues(state)

    assert "Вказано недопустиму категорію проблеми." in issues


def test_format_issues_detects_invalid_confidence():
    state = {
        "problem_description": GOOD_DESCRIPTION,
        "problem_category": {
            **GOOD_CATEGORY,
            "confidence": 1.5,
        },
    }

    issues = format_issues(state)

    assert "Оцінка впевненості має бути числом від 0 до 1." in issues


def test_render_report_contains_problem_data():
    state = {
        "problem_description": GOOD_DESCRIPTION,
        "problem_category": GOOD_CATEGORY,
        "review_verdict": APPROVE,
        "drafts": 1,
        "stop_reason": "approved",
    }

    report = render_report(state)

    assert "Звіт про міську проблему" in report
    assert GOOD_DESCRIPTION["description"] in report
    assert GOOD_DESCRIPTION["location"] in report
    assert GOOD_CATEGORY["category"] in report
    assert "Схвалено:** Так" in report
    assert "Кількість ітерацій:** 1" in report
