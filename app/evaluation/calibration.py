"""Калибровка судьи на вручную размеченных ответах.

Судья без калибровки — это мнение модели в форме числа. Файл калибровки хранит
ответы, которым человек уже выставил баллы; повторный прогон судьи по ним
показывает систематическую ошибку и разброс, а не только «числа выросли».
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.evaluation.domain import SCORE_MAX, SCORE_MIN, JudgeScore
from app.evaluation.interfaces import JudgeProtocol
from app.exceptions import EvaluationError


@dataclass(frozen=True, slots=True)
class CalibrationCase:
    """Один ответ вместе с человеческими баллами.

    Балл может отсутствовать: ответ вне архива не с чем сверять по эталону,
    и человек размечает у него только опору на выдержки.
    """

    question: str
    answer: str
    context: str = ""
    reference: str = ""
    human_correctness: float | None = None
    human_groundedness: float | None = None

    @property
    def labelled(self) -> bool:
        """Правда ли, что размечен хотя бы один показатель."""
        return self.human_correctness is not None or self.human_groundedness is not None


@dataclass(frozen=True, slots=True)
class CalibrationRow:
    """Один ответ: что поставил человек и что поставил судья."""

    case: CalibrationCase
    score: JudgeScore

    @property
    def correctness_gap(self) -> float | None:
        """Расхождение по корректности; ``None``, если одной из оценок нет."""
        human = self.case.human_correctness
        judged = self.score.correctness
        if human is None or judged is None:
            return None
        return judged - human

    @property
    def groundedness_gap(self) -> float | None:
        """Расхождение по опоре на архив; ``None``, если одной из оценок нет."""
        human = self.case.human_groundedness
        judged = self.score.groundedness
        if human is None or judged is None:
            return None
        return judged - human

    @property
    def worst_gap(self) -> float:
        """Наибольшее расхождение строки — для порядка показа проблемных мест."""
        gaps = [
            abs(gap)
            for gap in (self.correctness_gap, self.groundedness_gap)
            if gap is not None
        ]
        return max(gaps, default=0.0)


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Сводка расхождений судьи с человеком."""

    rows: tuple[CalibrationRow, ...]

    @property
    def correctness_errors(self) -> tuple[float, ...]:
        """Абсолютные расхождения по корректности."""
        return _errors(row.correctness_gap for row in self.rows)

    @property
    def groundedness_errors(self) -> tuple[float, ...]:
        """Абсолютные расхождения по опоре на архив."""
        return _errors(row.groundedness_gap for row in self.rows)

    @property
    def mean_absolute_error_correctness(self) -> float | None:
        """Средняя абсолютная ошибка по корректности."""
        return _mae(self.correctness_errors)

    @property
    def mean_absolute_error_groundedness(self) -> float | None:
        """Средняя абсолютная ошибка по опоре на архив."""
        return _mae(self.groundedness_errors)

    @property
    def within_one_correctness(self) -> float | None:
        """Доля случаев, где судья ошибся по корректности не больше чем на балл."""
        return _within_one(self.correctness_errors)

    @property
    def within_one_groundedness(self) -> float | None:
        """Доля случаев, где по опоре судья ошибся не больше чем на балл."""
        return _within_one(self.groundedness_errors)

    def exceeded(self, max_mae: float) -> tuple[str, ...]:
        """Назвать критерии, чья средняя ошибка больше допустимой."""
        checked = (
            ("correctness", self.mean_absolute_error_correctness),
            ("groundedness", self.mean_absolute_error_groundedness),
        )
        return tuple(
            name for name, value in checked if value is not None and value > max_mae
        )

    def render_text(self) -> str:
        """Отчёт для человека: ошибки по критериям и худшие расхождения."""
        correctness = _criterion(
            self.mean_absolute_error_correctness, self.within_one_correctness
        )
        groundedness = _criterion(
            self.mean_absolute_error_groundedness, self.within_one_groundedness
        )
        lines = [
            "",
            f"Калибровка судьи: {len(self.rows)} случай(ев), "
            f"корректность размечена у {len(self.correctness_errors)}, "
            f"опора — у {len(self.groundedness_errors)}",
            "",
            f"  Корректность  : {correctness}",
            f"  Опора на архив: {groundedness}",
        ]
        worst = [row for row in self.rows if row.worst_gap >= 1.0]
        worst.sort(key=lambda row: row.worst_gap, reverse=True)
        if worst:
            lines.extend(["", "Наибольшие расхождения"])
            for row in worst[:5]:
                lines.append(f"  {_shorten(row.case.question)}  {_gaps(row)}")
                if row.score.groundedness_comment:
                    lines.append(f"      опора: {row.score.groundedness_comment}")
                if row.score.correctness_comment:
                    lines.append(f"      корр.: {row.score.correctness_comment}")
        lines.append("")
        return "\n".join(lines)


async def run_calibration(
    cases: Sequence[CalibrationCase],
    judge: JudgeProtocol,
) -> CalibrationReport:
    """Прогнать судью по размеченным ответам без генерации и без поиска."""
    rows: list[CalibrationRow] = []
    for case in cases:
        score = await judge.evaluate(
            question=case.question,
            answer=case.answer,
            reference=case.reference,
            context=case.context,
        )
        rows.append(CalibrationRow(case=case, score=score))
    return CalibrationReport(rows=tuple(rows))


def load_calibration(path: Path) -> list[CalibrationCase]:
    """Прочитать файл калибровки: JSONL, по одному размеченному ответу на строку."""
    if not path.exists():
        raise EvaluationError(f"Calibration dataset not found: {path}")

    cases: list[CalibrationCase] = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            cases.append(_parse_case(stripped, where=f"{path}:{number}"))
    if not cases:
        raise EvaluationError(f"Calibration dataset is empty: {path}")
    return cases


def _parse_case(line: str, *, where: str) -> CalibrationCase:
    """Разобрать одну строку файла калибровки."""
    try:
        record: Mapping[str, Any] = json.loads(line)
    except json.JSONDecodeError as error:
        raise EvaluationError(f"{where}: invalid JSON: {error}") from error
    if not isinstance(record, dict):
        raise EvaluationError(f"{where}: expected a JSON object")

    question = str(record.get("question", "")).strip()
    answer = str(record.get("answer", "")).strip()
    if not question or not answer:
        raise EvaluationError(f"{where}: 'question' and 'answer' must not be empty")

    case = CalibrationCase(
        question=question,
        answer=answer,
        context=str(record.get("context", "")).strip(),
        reference=str(record.get("reference", "")).strip(),
        human_correctness=_as_label(record.get("human_correctness"), where, "human_correctness"),
        human_groundedness=_as_label(
            record.get("human_groundedness"), where, "human_groundedness"
        ),
    )
    if not case.labelled:
        raise EvaluationError(f"{where}: at least one human label is required")
    return case


def _as_label(value: object, where: str, field: str) -> float | None:
    """Принять человеческий балл в границах шкалы или разъяснить, почему нет."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise EvaluationError(f"{where}: '{field}' must be a number")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise EvaluationError(f"{where}: '{field}' must be a number") from error
    if not SCORE_MIN <= number <= SCORE_MAX:
        raise EvaluationError(f"{where}: '{field}' must be within {SCORE_MIN}–{SCORE_MAX}")
    return number


def _errors(gaps: Iterable[float | None]) -> tuple[float, ...]:
    """Абсолютные расхождения по имеющимся парам оценок."""
    return tuple(abs(gap) for gap in gaps if gap is not None)


def _mae(errors: Sequence[float]) -> float | None:
    """Средняя абсолютная ошибка; ``None``, если пар нет."""
    return sum(errors) / len(errors) if errors else None


def _within_one(errors: Sequence[float]) -> float | None:
    """Доля расхождений не больше одного балла."""
    return sum(1 for error in errors if error <= 1.0) / len(errors) if errors else None


def _criterion(mae: float | None, within_one: float | None) -> str:
    """Строка критерия; пустой критерий показывается прочерком."""
    if mae is None or within_one is None:
        return "—"
    return f"MAE {mae:.2f}, в пределах ±1 — {within_one:.0%}"


def _gaps(row: CalibrationRow) -> str:
    """Показать пары «человек / судья» по обоим критериям."""
    parts: list[str] = []
    if row.case.human_correctness is not None and row.score.correctness is not None:
        parts.append(
            f"корр. человек {row.case.human_correctness:.0f} / судья "
            f"{row.score.correctness:.0f}"
        )
    if row.case.human_groundedness is not None and row.score.groundedness is not None:
        parts.append(
            f"опора человек {row.case.human_groundedness:.0f} / судья "
            f"{row.score.groundedness:.0f}"
        )
    return "; ".join(parts)


def _shorten(text: str) -> str:
    """Обрезать вопрос до ширины строки отчёта."""
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= 46 else collapsed[:45] + "…"
