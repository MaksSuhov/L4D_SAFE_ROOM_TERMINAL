"""Тесты CLI стенда оценки: сборка зависимостей, отчёт и код возврата."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

from app.config import Settings, get_settings
from app.evaluation import EvaluationReport, load_baseline
from app.exceptions import EvaluationError
from scripts import evaluate as evaluate_script


class RecordingClient:
    """Клиент-двойник: запоминает настройки и факт закрытия."""

    instances: list[RecordingClient] = []

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.closed = False
        RecordingClient.instances.append(self)

    async def aclose(self) -> None:
        """Пометить клиент закрытым."""
        self.closed = True


class FakeVectorStore:
    """Хранилище-двойник: только закрытие, к которому привязан ``finally``."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.closed = False

    async def close(self) -> None:
        """Пометить хранилище закрытым."""
        self.closed = True


class RecordingTracer:
    """Трейсер-двойник: запоминает, что его слили и погасили."""

    def __init__(self) -> None:
        self.flushed = False
        self.shut_down = False

    def flush(self) -> None:
        """Запомнить очистку буфера."""
        self.flushed = True

    def shutdown(self) -> None:
        """Запомнить остановку."""
        self.shut_down = True


class RecordingService:
    """Служба оценки-двойник: возвращает заранее заданный отчёт."""

    calls: list[object] = []

    def __init__(self, evaluator: object) -> None:
        self.evaluator = evaluator
        RecordingService.calls.append(evaluator)

    async def run(self, cases: object) -> EvaluationReport:
        """Вернуть отчёт, не гоняя ни одного кейса."""
        return EvaluationReport(())


@pytest.fixture(autouse=True)
def _reset_doubles() -> None:
    """Очистить журналы двойников перед каждым тестом."""
    RecordingClient.instances.clear()
    RecordingService.calls.clear()


class TestParseArgs:
    def test_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["evaluate"])

        arguments = evaluate_script.parse_args()

        assert arguments.dataset == Path("data/eval/questions.jsonl")
        assert arguments.output == Path("data/eval/report.json")
        assert arguments.limit == 0
        assert arguments.baseline is None

    def test_reads_the_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "evaluate",
                "--dataset",
                "cases.jsonl",
                "--output",
                "out.json",
                "--limit",
                "5",
                "--baseline",
                "baseline.json",
            ],
        )

        arguments = evaluate_script.parse_args()

        assert arguments.dataset == Path("cases.jsonl")
        assert arguments.output == Path("out.json")
        assert arguments.limit == 5
        assert arguments.baseline == Path("baseline.json")


def patch_successful_run(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> RecordingTracer:
    """Подменить весь пайплайн, оставив только порядок сборки и очистки."""
    tracer = RecordingTracer()
    monkeypatch.setattr(evaluate_script, "get_settings", lambda: settings)
    monkeypatch.setattr(evaluate_script, "OpenAIClient", RecordingClient)
    monkeypatch.setattr(evaluate_script, "VectorStore", FakeVectorStore)
    monkeypatch.setattr(evaluate_script, "build_tracer", lambda settings: tracer)
    monkeypatch.setattr(evaluate_script, "build_character_repository", lambda store: "chars")
    monkeypatch.setattr(
        evaluate_script,
        "build_lore_chunk_repository",
        lambda store, sparse, settings: "lore",
    )
    monkeypatch.setattr(evaluate_script, "build_sparse_encoder", lambda settings: "sparse")
    monkeypatch.setattr(evaluate_script, "ArchivePromptBuilder", lambda: "prompt")
    monkeypatch.setattr(
        evaluate_script,
        "build_rag_service",
        lambda *args: "rag",
    )
    monkeypatch.setattr(
        evaluate_script,
        "build_query_expander",
        lambda client, settings, tracer: "expander",
    )
    monkeypatch.setattr(evaluate_script, "CaseEvaluator", lambda **kwargs: "evaluator")
    monkeypatch.setattr(evaluate_script, "EvaluationService", RecordingService)
    return tracer


class TestEvaluate:
    async def test_a_separate_judge_gets_its_own_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = get_settings().model_copy(
            update={"chat_model": "generator", "eval_judge_model": "judge"}
        )
        tracer = patch_successful_run(monkeypatch, settings)
        monkeypatch.setattr(evaluate_script, "load_cases", lambda path: ["case"])

        report, config = await evaluate_script.evaluate(
            dataset=Path("cases.jsonl"), limit=0
        )

        assert report.count == 0
        assert config["model"] == "generator"
        assert config["judge_model"] == "judge"
        assert tracer.flushed is True
        assert tracer.shut_down is True
        assert len(RecordingClient.instances) == 2
        assert all(client.closed for client in RecordingClient.instances)
        assert RecordingClient.instances[1].settings.chat_model == "judge"

    async def test_the_generator_can_judge_itself(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        settings = get_settings().model_copy(
            update={"chat_model": "generator", "eval_judge_model": ""}
        )
        patch_successful_run(monkeypatch, settings)
        monkeypatch.setattr(evaluate_script, "load_cases", lambda path: ["case"])

        with caplog.at_level("WARNING"):
            await evaluate_script.evaluate(dataset=Path("cases.jsonl"), limit=0)

        assert len(RecordingClient.instances) == 1
        assert "judge is the generator's own model" in caplog.text

    async def test_the_limit_cuts_the_dataset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = get_settings().model_copy(
            update={"chat_model": "generator", "eval_judge_model": "judge"}
        )
        patch_successful_run(monkeypatch, settings)
        monkeypatch.setattr(evaluate_script, "load_cases", lambda path: ["a", "b", "c"])

        report, config = await evaluate_script.evaluate(
            dataset=Path("cases.jsonl"), limit=2
        )

        assert report.count == 0
        assert config["limit"] == 2

    async def test_an_empty_dataset_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        patch_successful_run(monkeypatch, get_settings())
        monkeypatch.setattr(evaluate_script, "load_cases", lambda path: [])

        with pytest.raises(EvaluationError, match="Dataset is empty"):
            await evaluate_script.evaluate(dataset=Path("cases.jsonl"), limit=0)


class TestWriteReport:
    def test_it_creates_the_directory_and_writes_the_config(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "nested" / "report.json"

        evaluate_script.write_report(
            path, EvaluationReport(()), {"model": "generator", "limit": 0}
        )

        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["config"] == {"model": "generator", "limit": 0}
        assert payload["summary"]["count"] == 0


class TestRun:
    def build_arguments(self, tmp_path: Path) -> argparse.Namespace:
        """Собрать аргументы, указывающие на временные файлы."""
        return argparse.Namespace(
            dataset=tmp_path / "cases.jsonl",
            output=tmp_path / "report.json",
            limit=0,
            baseline=None,
        )

    def test_a_broken_baseline_stops_before_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing(path: Path) -> object:
            raise EvaluationError("Baseline not found")

        monkeypatch.setattr(evaluate_script, "load_baseline", failing)
        arguments = self.build_arguments(tmp_path)
        arguments.baseline = tmp_path / "baseline.json"

        assert evaluate_script.run(arguments) == 1

    def test_an_evaluation_error_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def failing(*, dataset: Path, limit: int) -> object:
            raise EvaluationError("provider is down")

        monkeypatch.setattr(evaluate_script, "evaluate", failing)

        assert evaluate_script.run(self.build_arguments(tmp_path)) == 1

    def test_a_clean_run_writes_the_report_and_passes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        async def ready(*, dataset: Path, limit: int) -> tuple[EvaluationReport, dict[str, object]]:
            return EvaluationReport(()), {"model": "generator"}

        monkeypatch.setattr(evaluate_script, "evaluate", ready)

        assert evaluate_script.run(self.build_arguments(tmp_path)) == 0
        assert (tmp_path / "report.json").is_file()
        assert capsys.readouterr().out.strip()

    def test_a_failed_case_breaks_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def ready(*, dataset: Path, limit: int) -> tuple[EvaluationReport, dict[str, object]]:
            return EvaluationReport((), failures=()), {"model": "generator"}

        monkeypatch.setattr(evaluate_script, "evaluate", ready)
        monkeypatch.setattr(
            EvaluationReport,
            "failed_count",
            property(lambda self: 1),
        )

        assert evaluate_script.run(self.build_arguments(tmp_path)) == 1

    def test_a_judge_failure_breaks_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def ready(*, dataset: Path, limit: int) -> tuple[EvaluationReport, dict[str, object]]:
            return EvaluationReport(()), {"model": "generator"}

        monkeypatch.setattr(evaluate_script, "evaluate", ready)
        monkeypatch.setattr(
            EvaluationReport,
            "judge_failed_count",
            property(lambda self: 1),
        )

        assert evaluate_script.run(self.build_arguments(tmp_path)) == 1

    def test_a_baseline_violation_breaks_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def ready(*, dataset: Path, limit: int) -> tuple[EvaluationReport, dict[str, object]]:
            return EvaluationReport(()), {"model": "generator"}

        class Violation:
            def render(self) -> str:
                return "correctness: 3.000 < 4.000"

        class StubBaseline:
            def check(self, report: EvaluationReport) -> tuple[Violation, ...]:
                return (Violation(),)

        monkeypatch.setattr(evaluate_script, "evaluate", ready)
        monkeypatch.setattr(evaluate_script, "load_baseline", lambda path: StubBaseline())
        arguments = self.build_arguments(tmp_path)
        arguments.baseline = tmp_path / "baseline.json"

        assert evaluate_script.run(arguments) == 1

    def test_the_baseline_file_is_read_first(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "baseline.json"
        path.write_text('{"floors": {"correctness": 3.0}}', encoding="utf-8")
        monkeypatch.setattr(evaluate_script, "load_baseline", load_baseline)
        arguments = self.build_arguments(tmp_path)
        arguments.baseline = path

        async def failing(*, dataset: Path, limit: int) -> object:
            raise EvaluationError("stop after loading")

        monkeypatch.setattr(evaluate_script, "evaluate", failing)

        assert evaluate_script.run(arguments) == 1
