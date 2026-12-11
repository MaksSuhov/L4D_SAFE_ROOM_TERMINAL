from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from app.evaluation.domain import (
    EXPECTED_BEHAVIOURS,
    EXPECTS_ANSWER,
    SOURCE_TIERS,
    TIER_OFFICIAL,
    EvalCase,
)
from app.exceptions import EvaluationError


def load_cases(path: Path) -> list[EvalCase]:
    """Прочитать датасет целиком"""
    if not path.exists():
        raise EvaluationError(f"Dataset not found: {path}")

    records: list[Mapping[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as error:
                raise EvaluationError(f"{path}:{number}: invalid JSON: {error}") from error
            if not isinstance(parsed, dict):
                raise EvaluationError(f"{path}:{number}: expected a JSON object")
            records.append(parsed)

    return [
        build_case(record, where=f"{path}:{number}")
        for number, record in enumerate(records, start=1)
    ]


def build_case(record: Mapping[str, Any], *, where: str) -> EvalCase:
    """Собрать кейс из записи, внятно объяснив, что именно не так.

    Кейс без эталона обязан быть кейсом на отказ, и наоборот: иначе либо
    корректность молча не измеряется там, где её ждут, либо отказ оценивается
    сверкой с эталоном, которого не бывает. Противоречие лучше поймать при
    чтении датасета, чем увидеть прочерк в отчёте через сорок вопросов.
    """
    question = str(record.get("question", "")).strip()
    if not question:
        raise EvaluationError(f"{where}: 'question' must not be empty")

    character_id = record.get("character_id")
    if not isinstance(character_id, int) or isinstance(character_id, bool) or character_id <= 0:
        raise EvaluationError(f"{where}: 'character_id' must be a positive integer")

    expects = str(record.get("expects", EXPECTS_ANSWER)).strip().lower()
    if expects not in EXPECTED_BEHAVIOURS:
        allowed = ", ".join(sorted(EXPECTED_BEHAVIOURS))
        raise EvaluationError(f"{where}: 'expects' must be one of: {allowed}")

    tier = str(record.get("tier", TIER_OFFICIAL)).strip().lower()
    if tier not in SOURCE_TIERS:
        allowed = ", ".join(sorted(SOURCE_TIERS))
        raise EvaluationError(f"{where}: 'tier' must be one of: {allowed}")

    reference = str(record.get("reference_answer", "")).strip()
    expected_articles = _as_text_tuple(
        record.get("expected_articles"), where, "expected_articles"
    )
    required_facts = _as_text_tuple(record.get("required_facts"), where, "required_facts")

    if expects == EXPECTS_ANSWER and not reference:
        raise EvaluationError(f"{where}: an answer case must carry a reference answer")
    if expects != EXPECTS_ANSWER and reference:
        raise EvaluationError(f"{where}: a refusal case must not carry a reference answer")
    if expects != EXPECTS_ANSWER and expected_articles:
        raise EvaluationError(f"{where}: a refusal case must not expect archive articles")

    return EvalCase(
        question=question,
        character_id=character_id,
        reference_answer=reference,
        expected_articles=expected_articles,
        required_facts=required_facts,
        expects=expects,
        tier=tier,
        tags=_as_text_tuple(record.get("tags"), where, "tags"),
    )


def _as_text_tuple(value: object, where: str, field: str) -> tuple[str, ...]:
    """Превратить необязательный список строк в кортеж строк"""
    if value is None:
        return ()
    if isinstance(value, str) or not isinstance(value, Iterable):
        raise EvaluationError(f"{where}: '{field}' must be a list of strings")
    return tuple(str(item).strip() for item in value if str(item).strip())
