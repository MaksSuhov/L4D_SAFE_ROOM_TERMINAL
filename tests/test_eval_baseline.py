"""Тесты порогов стенда: прогон ниже пола обязан падать."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.evaluation import (
    Baseline,
    EvalCase,
    EvaluationReport,
    FactCoverage,
    JudgeScore,
    RetrievalScore,
    Timing,
    load_baseline,
)
from app.evaluation.domain import CaseResult
from app.exceptions import EvaluationError


def build_result(
    *,
    correctness: float | None = 5.0,
    groundedness: float | None = 4.0,
    tags: tuple[str, ...] = ("a",),
    expected: tuple[str, ...] = ("Танк",),
    required: tuple[str, ...] = ("Танк",),
    found: tuple[str, ...] = ("Танк",),
    refused: bool = False,
    expects: str = "answer",
    judge_error: str | None = None,
) -> CaseResult:
    """Собрать измеренный кейс, не трогая ни модели, ни поиска."""
    case = EvalCase(
        question="Вопрос",
        character_id=1,
        reference_answer="Эталон." if expects == "answer" else "",
        expected_articles=expected,
        required_facts=required,
        expects=expects,
        tags=tags,
    )
    return CaseResult(
        case=case,
        answer="Ответ.",
        timing=Timing(time_to_first_token=0.0, total=0.0),
        judge=JudgeScore(correctness=correctness, groundedness=groundedness, on_topic=True),
        facts=FactCoverage(required=required, found=found),
        retrieval=RetrievalScore(
            expected=expected, recall_at_3=1.0, recall_at_5=1.0, full_hit=1.0
        ),
        refused=refused,
        judge_error=judge_error,
    )


class TestBaselineCheck:
    def test_a_report_above_the_floors_passes(self) -> None:
        baseline = Baseline(floors={"correctness": 4.0, "groundedness": 4.0})
        report = EvaluationReport((build_result(),))

        assert baseline.check(report) == ()

    def test_a_floored_metric_names_the_failure(self) -> None:
        baseline = Baseline(floors={"correctness": 4.5})
        report = EvaluationReport((build_result(correctness=3.0),))

        violations = baseline.check(report)

        assert len(violations) == 1
        assert violations[0].metric == "correctness"
        assert violations[0].actual == 3.0
        assert "3.000 < 4.500" in violations[0].render()

    def test_an_unmeasured_metric_is_not_a_failure(self) -> None:
        """Проверить, что пустой датасет не валит прогон за неимением чисел."""
        baseline = Baseline(floors={"correctness": 4.0})

        assert baseline.check(EvaluationReport(())) == ()

    def test_a_judge_failure_is_not_a_floor_failure(self) -> None:
        """Проверить, что прочерк судьи не выдаётся за низкий балл ответа."""
        baseline = Baseline(floors={"groundedness": 4.0})
        report = EvaluationReport(
            (build_result(groundedness=None, judge_error="Judge reply was cut off"),)
        )

        assert baseline.check(report) == ()

    def test_facts_and_refusals_are_measured_too(self) -> None:
        baseline = Baseline(floors={"fact_coverage": 1.0, "refusal_recall": 1.0})
        report = EvaluationReport(
            (
                build_result(found=("Танк",)),
                build_result(
                    expects="refusal",
                    correctness=None,
                    expected=(),
                    required=(),
                    tags=("out_of_corpus",),
                    refused=False,
                ),
            )
        )

        violations = baseline.check(report)

        assert {violation.metric for violation in violations} == {"refusal_recall"}


class TestBaselineLoading:
    def test_reads_floors_from_json(self, tmp_path: Path) -> None:
        path = tmp_path / "baseline.json"
        path.write_text('{"floors": {"correctness": 3.5}}', encoding="utf-8")

        baseline = load_baseline(path)

        assert baseline.floors == {"correctness": 3.5}

    def test_a_missing_file_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(EvaluationError, match="not found"):
            load_baseline(tmp_path / "absent.json")

    def test_an_unknown_metric_is_an_error(self, tmp_path: Path) -> None:
        """Проверить, что опечатка в имени метрики не выключает порог молча."""
        path = tmp_path / "baseline.json"
        path.write_text('{"floors": {"accuracy": 3.0}}', encoding="utf-8")

        with pytest.raises(EvaluationError, match="unknown metric"):
            load_baseline(path)

    def test_a_non_numeric_floor_is_an_error(self, tmp_path: Path) -> None:
        path = tmp_path / "baseline.json"
        path.write_text('{"floors": {"correctness": "высоко"}}', encoding="utf-8")

        with pytest.raises(EvaluationError, match="must be a number"):
            load_baseline(path)

    def test_empty_floors_are_an_error(self, tmp_path: Path) -> None:
        path = tmp_path / "baseline.json"
        path.write_text('{"floors": {}}', encoding="utf-8")

        with pytest.raises(EvaluationError, match="non-empty"):
            load_baseline(path)
