"""Схемы вердиктов судьи.

Ответ судьи разбирает Pydantic, а не регекс. Одна и та же схема делает две вещи:
уходит провайдеру как ``response_format``, поэтому модель ограничена ею ещё на
генерации, и проверяет полученный JSON на входе. Балл вне шкалы при этом не
роняет прогон: он зажимается в границы, как и раньше.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from app.evaluation.domain import SCORE_MAX, SCORE_MIN


def _clamp_score(value: Any) -> Any:
    """Вписать балл в шкалу до проверки типа, не приняв за число признак.

    Модель, ограниченная схемой, выходит за границы редко, но шлюз вправе
    проигнорировать ``minimum``/``maximum``. Тогда балл 9 — всё ещё мнение
    судьи, и превращать его в сбой измерения незачем.
    """
    if isinstance(value, bool):
        raise ValueError("a score cannot be a boolean")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{value!r} is not a number") from error
    return min(SCORE_MAX, max(SCORE_MIN, number))


Score = Annotated[
    int,
    Field(ge=int(SCORE_MIN), le=int(SCORE_MAX)),
    BeforeValidator(_clamp_score),
]
"""Целый балл шкалы 1–5.

Границы попадают в JSON Schema, поэтому провайдер видит их ещё до генерации, а
``BeforeValidator`` страхует шлюз, который схему не соблюдает.
"""


class GroundednessVerdict(BaseModel):
    """Ответ на вопрос «не выдумано ли это»: опора на выдержки и сторож темы."""

    model_config = ConfigDict(extra="forbid")

    groundedness: Score = Field(
        description="Опора ответа на выдержки, целое от 1 до 5.",
    )
    on_topic: bool = Field(
        description=(
            "false только если ответ ушёл в другую тему; честное «в архиве нет "
            "сведений» остаётся true."
        ),
    )
    comment: str = Field(
        description="Короткое объяснение по-русски; при снижении балла — цитата из ответа.",
    )


class CorrectnessVerdict(BaseModel):
    """Ответ на вопрос «верно ли это»: совпадение с эталоном по смыслу."""

    model_config = ConfigDict(extra="forbid")

    correctness: Score = Field(
        description="Совпадение ответа с эталоном по смыслу, целое от 1 до 5.",
    )
    comment: str = Field(
        description="Короткое объяснение по-русски; при снижении балла — цитата из ответа.",
    )
