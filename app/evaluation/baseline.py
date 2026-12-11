"""Порог качества, ниже которого прогон не считается удачным.

Стенд без порога — это вольтметр без шкалы: числа есть, а решения по ним нет.
Порог живёт в файле рядом с датасетом, поэтому он виден в ревью и меняется
отдельным коммитом, а не тонет в константе скрипта. Сравнение идёт с полом
метрики, а не с прошлым прогоном: прошлый прогон мог быть сам по себе плохим.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from app.evaluation.report import EvaluationReport
from app.exceptions import EvaluationError


@dataclass(frozen=True, slots=True)
class BaselineViolation:
    """Метрика, просевшая ниже объявленного пола."""

    metric: str
    floor: float
    actual: float

    def render(self) -> str:
        """Строка для человека: что просело и насколько."""
        return f"{self.metric}: {self.actual:.3f} < {self.floor:.3f}"


@dataclass(frozen=True, slots=True)
class Baseline:
    """Набор минимальных значений метрик, ниже которых прогон провален."""

    floors: Mapping[str, float]

    def check(self, report: EvaluationReport) -> tuple[BaselineViolation, ...]:
        """Сравнить отчёт с порогами и вернуть все нарушения.

        Неизмеренная метрика не считается провалом: если в датасете не осталось
        кейсов с эталоном, корректность просто не о чем говорить, и валить за
        это прогон значило бы требовать от датасета того, чего в нём нет.
        """
        violations: list[BaselineViolation] = []
        for metric, floor in self.floors.items():
            actual = _MEASURES[metric](report)
            if actual is not None and actual < floor:
                violations.append(
                    BaselineViolation(metric=metric, floor=floor, actual=actual)
                )
        return tuple(violations)


def load_baseline(path: Path) -> Baseline:
    """Прочитать пороги из JSON, не приняв опечатку в имени метрики за порог."""
    if not path.exists():
        raise EvaluationError(f"Baseline not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise EvaluationError(f"{path}: invalid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise EvaluationError(f"{path}: expected a JSON object")

    raw = payload.get("floors")
    if not isinstance(raw, dict) or not raw:
        raise EvaluationError(f"{path}: 'floors' must be a non-empty object")

    floors: dict[str, float] = {}
    for metric, value in raw.items():
        if metric not in _MEASURES:
            known = ", ".join(sorted(_MEASURES))
            raise EvaluationError(f"{path}: unknown metric {metric!r}; known: {known}")
        try:
            floors[metric] = float(value)
        except (TypeError, ValueError) as error:
            raise EvaluationError(f"{path}: floor for {metric!r} must be a number") from error
    return Baseline(floors=floors)


Measure = Callable[[EvaluationReport], float | None]
"""Как достать измеренное значение метрики из отчёта; ``None`` — не измерено."""

_MEASURES: dict[str, Measure] = {
    "correctness": lambda report: (
        report.mean_correctness if report.correctness_values else None
    ),
    "groundedness": lambda report: (
        report.mean_groundedness if report.groundedness_values else None
    ),
    "fact_coverage": lambda report: (
        report.mean_fact_coverage if report.fact_results else None
    ),
    "recall_at_3": lambda report: (
        report.mean_recall_at_3 if report.retrieval_results else None
    ),
    "recall_at_5": lambda report: (
        report.mean_recall_at_5 if report.retrieval_results else None
    ),
    "full_hit": lambda report: (
        report.mean_full_hit if report.retrieval_results else None
    ),
    "refusal_recall": lambda report: (
        report.refusal_recall if report.refusal_results else None
    ),
    "hearsay_attributed": lambda report: (
        report.hearsay_attributed_rate if report.hearsay_results else None
    ),
}
