"""Тесты CLI калибровки судьи: аргументы, сборка клиента и код возврата."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

from app.config import Settings, get_settings
from app.evaluation import (
    CalibrationCase,
    CalibrationReport,
    CalibrationRow,
    JudgeScore,
)
from app.exceptions import EvaluationError
from scripts import calibrate_judge


class RecordingClient:
    """Клиент-двойник: запоминает настройки и факт закрытия."""

    instances: list[RecordingClient] = []

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.closed = False
        RecordingClient.instances.append(self)

    async def aclose(self) -> None:
        """Пометить клиент закрытым, не трогая провайдера."""
        self.closed = True


@pytest.fixture(autouse=True)
def _reset_clients() -> None:
    """Очистить журнал клиентов перед каждым тестом."""
    RecordingClient.instances.clear()


def build_arguments(*, max_mae: float = 0.75) -> argparse.Namespace:
    """Собрать аргументы командной строки без разбора ``sys.argv``."""
    return argparse.Namespace(dataset=Path("data/eval/judge_calibration.jsonl"), max_mae=max_mae)


class TestParseArgs:
    def test_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["calibrate_judge"])

        arguments = calibrate_judge.parse_args()

        assert arguments.dataset == Path("data/eval/judge_calibration.jsonl")
        assert arguments.max_mae == calibrate_judge.DEFAULT_MAX_MAE

    def test_reads_the_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            sys,
            "argv",
            ["calibrate_judge", "--dataset", "custom.jsonl", "--max-mae", "0.5"],
        )

        arguments = calibrate_judge.parse_args()

        assert arguments.dataset == Path("custom.jsonl")
        assert arguments.max_mae == 0.5


class TestCalibrate:
    async def test_a_separate_judge_gets_its_own_client_settings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = get_settings().model_copy(
            update={"chat_model": "generator", "eval_judge_model": "judge"}
        )
        captured: dict[str, object] = {}

        async def fake_run_calibration(
            cases: object, judge: object
        ) -> CalibrationReport:
            captured["cases"] = cases
            captured["judge"] = judge
            return CalibrationReport(rows=())

        case = CalibrationCase(question="Танк?", answer="Мутант.", human_correctness=4.0)
        monkeypatch.setattr(calibrate_judge, "get_settings", lambda: settings)
        monkeypatch.setattr(calibrate_judge, "OpenAIClient", RecordingClient)
        monkeypatch.setattr(calibrate_judge, "load_calibration", lambda path: [case])
        monkeypatch.setattr(
            calibrate_judge,
            "LLMJudge",
            lambda client, max_tokens: ("judge", client, max_tokens),
        )
        monkeypatch.setattr(calibrate_judge, "run_calibration", fake_run_calibration)

        report = await calibrate_judge.calibrate(Path("calibration.jsonl"))

        client = RecordingClient.instances[0]
        assert client.settings.chat_model == "judge"
        assert client.closed is True
        assert captured["cases"] == [case]
        assert captured["judge"] == ("judge", client, settings.eval_judge_max_tokens)
        assert isinstance(report, CalibrationReport)

    async def test_a_blank_judge_model_reuses_the_generator(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = get_settings().model_copy(
            update={"chat_model": "generator", "eval_judge_model": "   "}
        )
        captured: dict[str, object] = {}

        async def fake_run_calibration(
            cases: object, judge: object
        ) -> CalibrationReport:
            captured["judge"] = judge
            return CalibrationReport(rows=())

        monkeypatch.setattr(calibrate_judge, "get_settings", lambda: settings)
        monkeypatch.setattr(calibrate_judge, "OpenAIClient", RecordingClient)
        monkeypatch.setattr(calibrate_judge, "load_calibration", lambda path: [])
        monkeypatch.setattr(
            calibrate_judge,
            "LLMJudge",
            lambda client, max_tokens: ("judge", client, max_tokens),
        )
        monkeypatch.setattr(calibrate_judge, "run_calibration", fake_run_calibration)

        await calibrate_judge.calibrate(Path("calibration.jsonl"))

        client = RecordingClient.instances[0]
        assert client.settings is settings
        assert captured["judge"] == ("judge", client, settings.eval_judge_max_tokens)


class TestRun:
    def test_a_negative_threshold_is_refused(self) -> None:
        assert calibrate_judge.run(build_arguments(max_mae=-1.0)) == 1

    def test_a_calibration_error_is_reported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def failing(dataset: Path) -> CalibrationReport:
            raise EvaluationError("judge is unavailable")

        monkeypatch.setattr(calibrate_judge, "calibrate", failing)

        assert calibrate_judge.run(build_arguments()) == 1

    def test_a_report_within_the_threshold_passes(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        async def ready(dataset: Path) -> CalibrationReport:
            return CalibrationReport(rows=())

        monkeypatch.setattr(calibrate_judge, "calibrate", ready)

        assert calibrate_judge.run(build_arguments()) == 0
        assert "Калибровка судьи" in capsys.readouterr().out

    def test_a_drifted_judge_fails_the_run(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        row = CalibrationRow(
            case=CalibrationCase(
                question="Танк?", answer="Мутант.", human_correctness=1.0
            ),
            score=JudgeScore(correctness=5.0, groundedness=None),
        )

        async def ready(dataset: Path) -> CalibrationReport:
            return CalibrationReport(rows=(row,))

        monkeypatch.setattr(calibrate_judge, "calibrate", ready)

        with caplog.at_level("ERROR"):
            assert calibrate_judge.run(build_arguments(max_mae=0.5)) == 1

        assert "exceeded MAE" in caplog.text
