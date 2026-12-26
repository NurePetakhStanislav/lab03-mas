"""Контракти даних між агентами: кожен агент повертає JSON за схемою."""

from typing import Literal

from pydantic import BaseModel, Field


class ProblemDescription(BaseModel):
    description: str = Field(description="Короткий опис міської проблеми")
    location: str = Field(description="Місце проблеми")
    evidence: list[str] = Field(description="Факти з повідомлення")
    missing_info: list[str] = Field(description="Відсутня інформація")


class ProblemCategory(BaseModel):
    category: Literal["lighting", "roads", "waste", "water_supply", "other"]
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(description="Причина вибору категорії")


class ReviewVerdict(BaseModel):
    approved: bool
    issues: list[str] = Field(description="Виявлені проблеми")
    analyst_feedback: str = Field(description="Зауваження для аналітика")
    classifier_feedback: str = Field(description="Зауваження для класифікатора")

class WorkflowResult(BaseModel):
    problem_description: ProblemDescription
    problem_category: ProblemCategory
    review_verdict: ReviewVerdict
