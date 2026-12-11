"""Тесты калибровки судьи: сравнение с человеческими баллами без вызовов модели."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.evaluation import (
    CalibrationCase,
    CalibrationReport,
    CalibrationRow,
    JudgeScore,
    load_calibration,
    run_calibration,
)
from app.exceptions import EvaluationError


def build_row(
    *,
    human_correctness: float | None = 5.0,
    human_groundedness: float | None = 5.0,
    correctness: float | None = 5.0,
    groundedness: float | None = 5.0,
) -> CalibrationRow:
    """Собрать пару «человек — судья» без обращения к модели."""
    case = CalibrationCase(
        question="Вопрос",
        answer="Ответ.",
        human_correctness=human_correctness,
        human_groundedness=human_groundedness,
    )
    return CalibrationRow(
        case=case,
        score=JudgeScore(correctness=correctness, groundedness=groundedness),
    )


class QueueJudge:
    """Судья, отдающий заранее заданные баллы по очереди."""

    def __init__(self, scores: list[JudgeScore]) -> None:
        self._scores = list(scores)
        self.calls: list[dict[str, str]] = []

    async def evaluate(
        self,
        *,
        question: str,
        answer: str,
        reference: str = "",
        context: str = "",
    ) -> JudgeScore:
        self.calls.append(
            {"question": question, "answer": answer, "reference": reference, "context": context}
        )
        return self._scores.pop(0)


class TestCalibrationReport:
    def test_measures_the_mean_absolute_error(self) -> None:
        report = CalibrationReport(
            (
                build_row(human_correctness=5, correctness=4, human_groundedness=5, groundedness=5),
                build_row(human_correctness=4, correctness=5, human_groundedness=4, groundedness=3),
            )
        )

        assert report.mean_absolute_error_correctness == 1.0
        assert report.mean_absolute_error_groundedness == pytest.approx(0.5)
        assert report.within_one_correctness == 1.0
        assert report.within_one_groundedness == 1.0

    def test_skips_criteria_without_a_human_label(self) -> None:
        report = CalibrationReport((build_row(human_correctness=None, correctness=None),))

        assert report.mean_absolute_error_correctness is None
        assert report.mean_absolute_error_groundedness == 0.0

    def test_skips_a_criterion_the_judge_did_not_score(self) -> None:
        """Проверить, что прочерк судьи не считается расхождением с человеком."""
        report = CalibrationReport((build_row(groundedness=None),))

        assert report.mean_absolute_error_groundedness is None
        assert report.within_one_groundedness is None

    def test_names_the_criteria_over_the_threshold(self) -> None:
        report = CalibrationReport(
            (
                build_row(human_correctness=5, correctness=3, human_groundedness=5, groundedness=5),
            )
        )

        assert report.exceeded(0.5) == ("correctness",)
        assert report.exceeded(2.0) == ()

    def test_renders_the_worst_gaps(self) -> None:
        report = CalibrationReport(
            (build_row(human_correctness=5, correctness=2, human_groundedness=5, groundedness=5),)
        )

        text = report.render_text()

        assert "MAE 3.00" in text
        assert "Наибольшие расхождения" in text


class TestRunCalibration:
    async def test_runs_the_judge_over_labelled_answers(self) -> None:
        cases = [
            CalibrationCase(
                question="Танк?",
                answer="Мутант.",
                reference="Эталон.",
                context="Выдержка.",
                human_correctness=5,
                human_groundedness=4,
            )
        ]
        judge = QueueJudge([JudgeScore(correctness=4.0, groundedness=4.0)])

        report = await run_calibration(cases, judge)

        assert len(report.rows) == 1
        assert report.rows[0].correctness_gap == -1.0
        assert judge.calls[0]["reference"] == "Эталон."
        assert judge.calls[0]["context"] == "Выдержка."


class TestLoadCalibration:
    def test_reads_labelled_rows_and_skips_comments(self, tmp_path: Path) -> None:
        path = tmp_path / "calibration.jsonl"
        path.write_text(
            "# note\n"
            '{"question": "Танк?", "answer": "Мутант.", "human_groundedness": 4}\n',
            encoding="utf-8",
        )

        cases = load_calibration(path)

        assert len(cases) == 1
        assert cases[0].human_groundedness == 4.0
        assert cases[0].human_correctness is None

    def test_requires_at_least_one_label(self, tmp_path: Path) -> None:
        path = tmp_path / "calibration.jsonl"
        path.write_text(
            '{"question": "Танк?", "answer": "Мутант."}\n', encoding="utf-8"
        )

        with pytest.raises(EvaluationError, match="human label"):
            load_calibration(path)

    def test_rejects_a_label_outside_the_scale(self, tmp_path: Path) -> None:
        path = tmp_path / "calibration.jsonl"
        path.write_text(
            '{"question": "Танк?", "answer": "Мутант.", "human_correctness": 7}\n',
            encoding="utf-8",
        )

        with pytest.raises(EvaluationError, match="within"):
            load_calibration(path)

    def test_rejects_an_empty_answer(self, tmp_path: Path) -> None:
        path = tmp_path / "calibration.jsonl"
        path.write_text(
            '{"question": "Танк?", "answer": "  ", "human_groundedness": 4}\n',
            encoding="utf-8",
        )

        with pytest.raises(EvaluationError, match="must not be empty"):
            load_calibration(path)
