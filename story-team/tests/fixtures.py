"""Тестові дані для мультиагентної системи."""

REQUEST = "На вулиці Шевченка не працює вуличне освітлення."

GOOD_DESCRIPTION = {
    "description": "Не працює вуличне освітлення на вулиці Шевченка.",
    "location": "вулиця Шевченка",
    "evidence": ["Не працює вуличне освітлення"],
    "missing_info": ["Номер будинку"],
}

GOOD_CATEGORY = {
    "category": "lighting",
    "confidence": 0.95,
    "reason": "Повідомлення стосується несправного освітлення.",
}

APPROVE = {
    "approved": True,
    "issues": [],
    "analyst_feedback": "",
    "classifier_feedback": "",
}

REJECT = {
    "approved": False,
    "issues": ["Категорія не відповідає повідомленню."],
    "analyst_feedback": "",
    "classifier_feedback": "Перевір правильність категорії.",
}
