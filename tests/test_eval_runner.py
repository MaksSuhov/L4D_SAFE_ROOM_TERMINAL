"""Тесты прогона оценки, целиком работающие на заглушках.

Весь прогон проверяется без базы, провайдера и сети: репозиторий в памяти
питает настоящий ``RAGService``, заглушка модели стримит ответ, заглушка судьи
возвращает фиксированные баллы, а поддельные часы делают замеры точными.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from app.evaluation import CaseEvaluator, EvalCase, EvaluationService
from app.evaluation.dataset import build_case, load_cases
from app.evaluation.domain import CaseResult, JudgeScore
from app.evaluation.interfaces import JudgeProtocol
from app.evaluation.latency import measure_stream
from app.exceptions import AIServiceError, EvaluationError
from app.interfaces import RetrievedChunk
from app.services import ArchivePromptBuilder, RAGService
from app.taxonomy import SourceType
from tests.fakes import (
    FakeAIClient,
    FakeClock,
    InMemoryCharacterRepository,
    InMemoryLoreChunkRepository,
    build_character,
    build_chunk,
)

VERDICT = JudgeScore(
    correctness=5.0,
    groundedness=4.0,
    on_topic=True,
    correctness_comment="по делу",
)

CASE = EvalCase(
    question="Кто такой Танк?",
    character_id=5,
    reference_answer="Танк швыряет камни.",
    expected_articles=("Танк",),
    required_facts=("Танк", "камни"),
    tags=("infected",),
)


class StubJudge:
    """Судья, возвращающий один и тот же вердикт для каждого кейса и записывающий вызовы."""

    def __init__(self, verdict: JudgeScore = VERDICT) -> None:
        self._verdict = verdict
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
        return self._verdict


class FailingJudge:
    """Судья, ответ которого оборвался: вердикта нет, а ответ кейса есть."""

    def __init__(self, error: Exception | None = None) -> None:
        self._error = error or EvaluationError("Judge reply was cut off")
        self.calls: list[str] = []

    async def evaluate(
        self,
        *,
        question: str,
        answer: str,
        reference: str = "",
        context: str = "",
    ) -> JudgeScore:
        self.calls.append(question)
        raise self._error


def build_evaluator(
    *,
    judge: JudgeProtocol,
    fragments: list[str] | None = None,
    sequences: list[list[str]] | None = None,
    errors: list[Exception] | None = None,
    clock: FakeClock | None = None,
    attempts: int = 1,
    temperature: float | None = None,
) -> tuple[CaseEvaluator, FakeAIClient]:
    """Собрать настоящий конвейер RAG на заглушках и обернуть его в оценщик."""
    model = FakeAIClient(
        stream_fragments=fragments if fragments is not None else ["ответ"],
        stream_sequences=sequences,
        stream_errors=errors,
    )
    rag_service = RAGService(
        InMemoryCharacterRepository(
            [build_character(character_id=5, name="Билл", system_prompt="Ты — Билл.")]
        ),
        InMemoryLoreChunkRepository(
            [
                RetrievedChunk(
                    chunk=build_chunk(
                        chunk_id=10,
                        content="Танк швыряет камни.",
                        source_type=SourceType.OFFICIAL,
                        title="Танк › Базовые стратегии",
                    ),
                    similarity=0.9,
                )
            ]
        ),
        ArchivePromptBuilder(),
        model,
    )
    evaluator = CaseEvaluator(
        context_builder=rag_service,
        model=model,
        judge=judge,
        clock=clock or FakeClock(),
        attempts=attempts,
        temperature=temperature,
    )
    return evaluator, model


async def empty_stream() -> AsyncIterator[str]:
    """Асинхронный итератор, не порождающий ничего."""
    fragments: list[str] = []
    for fragment in fragments:
        yield fragment


class TestCaseEvaluator:
    async def test_measures_the_time_to_the_first_token(self) -> None:
        evaluator, _ = build_evaluator(
            fragments=["Танк ", "— ", "мутант."],
            judge=StubJudge(),
            clock=FakeClock(start=0.0, step=1.0),
        )

        result = await evaluator.evaluate(CASE)

        assert result.answer == "Танк — мутант."
        assert result.timing.time_to_first_token == 1.0
        assert result.timing.total == 2.0

    async def test_measures_the_key_facts_the_answer_kept(self) -> None:
        evaluator, _ = build_evaluator(
            fragments=["Танк швыряет камни и медленно разворачивается."],
            judge=StubJudge(),
        )

        result = await evaluator.evaluate(CASE)

        assert result.facts.found == ("Танк", "камни")
        assert result.facts.ratio == 1.0

    async def test_names_the_key_facts_the_answer_lost(self) -> None:
        evaluator, _ = build_evaluator(fragments=["Танк — здоровяк."], judge=StubJudge())

        result = await evaluator.evaluate(CASE)

        assert result.facts.missing == ("камни",)
        assert result.facts.ratio == pytest.approx(0.5)

    async def test_scores_the_retrieved_sources_by_article(self) -> None:
        evaluator, _ = build_evaluator(fragments=["ответ"], judge=StubJudge())

        result = await evaluator.evaluate(CASE)

        assert result.retrieval.recall_at_3 == 1.0
        assert result.retrieval.recall_at_5 == 1.0
        assert result.retrieval.full_hit == 1.0

    async def test_detects_a_refusal(self) -> None:
        evaluator, _ = build_evaluator(
            fragments=["В архиве об этом ничего нет."],
            judge=StubJudge(),
        )

        result = await evaluator.evaluate(CASE)

        assert result.refused is True

    async def test_passes_the_pinned_temperature_to_generation(self) -> None:
        evaluator, model = build_evaluator(fragments=["ответ"], judge=StubJudge(),
                                           temperature=0.0)

        await evaluator.evaluate(CASE)

        assert model.stream_temperatures == [0.0]

    async def test_the_pipeline_really_ran_before_generation(self) -> None:
        evaluator, model = build_evaluator(fragments=["ответ"], judge=StubJudge())

        await evaluator.evaluate(CASE)

        context = str(model.generation_calls[0]["context"])
        assert "official_lore" in context
        assert "Танк швыряет камни." in context

    async def test_the_judge_receives_the_generated_answer(self) -> None:
        judge = StubJudge()
        evaluator, _ = build_evaluator(fragments=["Танк — мутант."], judge=judge)

        await evaluator.evaluate(CASE)

        assert judge.calls[0]["question"] == "Кто такой Танк?"
        assert judge.calls[0]["answer"] == "Танк — мутант."
        assert judge.calls[0]["reference"] == "Танк швыряет камни."
        assert "Танк швыряет камни." in judge.calls[0]["context"]

    async def test_a_judge_failure_does_not_erase_the_answer(self) -> None:
        """Проверить, что обрыв судейского JSON не выбрасывает кейс из отчёта.

        Ответ получен, факты и поиск по нему посчитаны. Сбой измерительного
        прибора не должен уносить исправные измерения вместе с собой.
        """
        evaluator, _ = build_evaluator(fragments=["Танк швыряет камни."], judge=FailingJudge())

        result = await evaluator.evaluate(CASE)

        assert result.answer == "Танк швыряет камни."
        assert result.judge.correctness is None
        assert result.judge.groundedness is None
        assert result.judge.on_topic is None
        assert result.facts.ratio == 1.0
        assert result.retrieval.full_hit == 1.0
        assert result.judge_error == "Judge reply was cut off"

    async def test_a_judge_transport_failure_is_isolated_too(self) -> None:
        evaluator, _ = build_evaluator(
            fragments=["Танк швыряет камни."],
            judge=FailingJudge(AIServiceError("judge request failed")),
        )

        result = await evaluator.evaluate(CASE)

        assert result.judge.groundedness is None
        assert result.judge_error == "judge request failed"

    async def test_retries_an_empty_answer(self) -> None:
        """Проверить, что пустая выдача провайдера не принимается за ответ."""
        evaluator, _ = build_evaluator(
            sequences=[[], ["Танк — мутант."]],
            judge=StubJudge(),
            attempts=2,
        )

        result = await evaluator.evaluate(CASE)

        assert result.answer == "Танк — мутант."

    async def test_retries_an_attempt_that_failed(self) -> None:
        evaluator, _ = build_evaluator(
            fragments=["Танк — мутант."],
            errors=[AIServiceError("stream returned no content")],
            judge=StubJudge(),
            attempts=2,
        )

        result = await evaluator.evaluate(CASE)

        assert result.answer == "Танк — мутант."

    async def test_gives_up_after_the_attempts_run_out(self) -> None:
        evaluator, _ = build_evaluator(sequences=[[], []], judge=StubJudge(), attempts=2)

        with pytest.raises(EvaluationError, match="no answer"):
            await evaluator.evaluate(CASE)


class TestEvaluationService:
    async def test_reports_progress_for_every_case(self) -> None:
        evaluator, _ = build_evaluator(fragments=["ответ"], judge=StubJudge())
        seen: list[str] = []

        def remember(result: CaseResult) -> None:
            seen.append(result.answer)

        report = await EvaluationService(evaluator).run([CASE, CASE], on_result=remember)

        assert seen == ["ответ", "ответ"]
        assert report.count == 2

    async def test_average_of_the_judge_scores(self) -> None:
        evaluator, _ = build_evaluator(fragments=["Танк — мутант."], judge=StubJudge())

        report = await EvaluationService(evaluator).run([CASE])

        assert report.mean_correctness == 5.0
        assert report.mean_groundedness == 4.0
        assert report.off_topic_count == 0

    async def test_an_empty_run_reports_zeroes(self) -> None:
        evaluator, _ = build_evaluator(fragments=["ответ"], judge=StubJudge())

        report = await EvaluationService(evaluator).run([])

        assert report.count == 0
        assert report.mean_correctness == 0.0
        assert report.mean_total_time == 0.0
        summary = report.to_dict()["summary"]
        assert isinstance(summary, dict)
        assert summary["judge"]["correctness"] is None

    async def test_a_case_without_an_answer_becomes_a_failure(self) -> None:
        """Проверить, что сбойный кейс попадает в отчёт, а не выпадает из него."""
        evaluator, _ = build_evaluator(sequences=[[], []], judge=StubJudge(), attempts=2)

        report = await EvaluationService(evaluator).run([CASE])

        assert report.count == 0
        assert report.failed_count == 1
        assert report.failures[0].case.question == "Кто такой Танк?"

    async def test_a_judge_failure_is_not_a_case_failure(self) -> None:
        """Проверить, что сбой судьи считается отдельно от сбоя генерации."""
        evaluator, _ = build_evaluator(fragments=["Танк швыряет камни."], judge=FailingJudge())

        report = await EvaluationService(evaluator).run([CASE])

        assert report.count == 1
        assert report.failed_count == 0
        assert report.judge_failed_count == 1
        assert report.off_topic_count == 0

    async def test_the_judge_is_never_asked_about_an_empty_answer(self) -> None:
        judge = StubJudge()
        evaluator, _ = build_evaluator(sequences=[[]], judge=judge, attempts=1)

        report = await EvaluationService(evaluator).run([CASE])

        assert report.failed_count == 1
        assert judge.calls == []


class TestEvaluationReport:
    async def test_serialises_to_a_summary_and_per_case_rows(self) -> None:
        evaluator, _ = build_evaluator(
            fragments=["Танк швыряет камни."],
            judge=StubJudge(),
            clock=FakeClock(start=0.0, step=1.0),
        )
        report = await EvaluationService(evaluator).run([CASE])

        payload = report.to_dict()

        summary = payload["summary"]
        cases = payload["cases"]
        assert isinstance(summary, dict)
        assert isinstance(cases, list)
        assert summary["count"] == 1
        assert summary["failed"] == 0
        judge = summary["judge"]
        assert isinstance(judge, dict)
        assert judge["correctness"] == 5.0
        assert judge["groundedness"] == 4.0
        assert summary["facts"] == {"coverage": 1.0, "scored": 1}
        assert summary["retrieval"] == {
            "recall_at_3": 1.0,
            "recall_at_5": 1.0,
            "full_hit": 1.0,
            "scored": 1,
        }
        assert summary["timing"] == {"time_to_first_token": 1.0, "total": 2.0}
        assert len(cases) == 1
        row = cases[0]
        assert isinstance(row, dict)
        assert row["judge"]["correctness"] == 5.0
        assert row["facts"]["found"] == ["Танк", "камни"]
        assert row["refused"] is False
        assert payload["failures"] == []

    async def test_groups_the_means_by_tag(self) -> None:
        evaluator, _ = build_evaluator(fragments=["Танк швыряет камни."], judge=StubJudge())
        other = EvalCase(
            question="Второй вопрос",
            character_id=5,
            reference_answer="Эталон.",
            tags=("tactics",),
        )

        report = await EvaluationService(evaluator).run([CASE, other])

        summary = report.to_dict()["summary"]
        assert isinstance(summary, dict)
        by_tag = summary["by_tag"]
        assert isinstance(by_tag, dict)
        assert by_tag["infected"]["count"] == 1
        assert by_tag["tactics"]["count"] == 1
        assert by_tag["infected"]["correctness"] == 5.0
        assert by_tag["tactics"]["fact_coverage"] is None

    async def test_shows_the_measurement_noise(self) -> None:
        """Проверить, что отчёт называет, насколько среднему можно верить."""
        evaluator, _ = build_evaluator(fragments=["Танк швыряет камни."], judge=StubJudge())

        report = await EvaluationService(evaluator).run([CASE, CASE])

        summary = report.to_dict()["summary"]
        assert isinstance(summary, dict)
        judge = summary["judge"]
        assert isinstance(judge, dict)
        assert judge["groundedness_ci95"] == 0.0

    async def test_renders_a_readable_text_report(self) -> None:
        evaluator, _ = build_evaluator(fragments=["Танк швыряет камни."], judge=StubJudge())
        report = await EvaluationService(evaluator).run([CASE])

        text = report.render_text()

        assert "Корректность по эталону" in text
        assert "Опора на архив" in text
        assert "Recall@3" in text
        assert "До первого токена" in text
        assert "Кто такой Танк?" in text

    async def test_lists_failures_apart_from_the_means(self) -> None:
        evaluator, _ = build_evaluator(sequences=[[]], judge=StubJudge(), attempts=1)
        report = await EvaluationService(evaluator).run([CASE])

        text = report.render_text()

        assert "Сбои" in text
        assert "Кто такой Танк?" in text

    async def test_lists_judge_failures_apart_from_the_means(self) -> None:
        """Проверить, что прочерк судьи виден и в JSON, и в тексте отчёта."""
        evaluator, _ = build_evaluator(fragments=["Танк швыряет камни."], judge=FailingJudge())
        report = await EvaluationService(evaluator).run([CASE])

        payload = report.to_dict()
        summary = payload["summary"]
        assert isinstance(summary, dict)
        judge = summary["judge"]
        assert isinstance(judge, dict)
        assert judge["judge_failed"] == 1
        assert judge["groundedness"] is None
        assert judge["groundedness_scored"] == 0
        cases = payload["cases"]
        assert isinstance(cases, list)
        row = cases[0]
        assert isinstance(row, dict)
        assert row["judge_error"] == "Judge reply was cut off"

        text = report.render_text()
        assert "Без вердикта судьи" in text
        assert "Judge reply was cut off" in text


class TestMeasureStream:
    async def test_an_empty_stream_times_the_wait_for_nothing(self) -> None:
        """Проверить, что замер честно меряет пустоту; ошибкой её делает транспорт."""
        answer, timing = await measure_stream(empty_stream(), FakeClock(start=0.0, step=1.0))

        assert answer == ""
        assert timing.time_to_first_token == timing.total


class TestLoadCases:
    def test_reads_and_skips_comments(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text(
            "# a note\n"
            '{"question": "Танк?", "character_id": 5, "reference_answer": "Эталон.", '
            '"expected_articles": ["Танк"], "required_facts": ["Танк"]}\n'
            "\n",
            encoding="utf-8",
        )

        cases = load_cases(path)

        assert len(cases) == 1
        assert cases[0].expected_articles == ("Танк",)
        assert cases[0].required_facts == ("Танк",)
        assert cases[0].expects == "answer"

    def test_reads_a_refusal_case_without_a_reference(self) -> None:
        case = build_case(
            {"question": "Что такое Left 4 Dead 3?", "character_id": 5, "expects": "refusal"},
            where="test",
        )

        assert case.expects_refusal is True
        assert case.reference_answer == ""

    def test_rejects_an_answer_case_without_a_reference(self) -> None:
        with pytest.raises(EvaluationError, match="must carry a reference"):
            build_case({"question": "Танк?", "character_id": 5}, where="test")

    def test_rejects_a_refusal_case_with_a_reference(self) -> None:
        with pytest.raises(EvaluationError, match="must not carry a reference"):
            build_case(
                {
                    "question": "Танк?",
                    "character_id": 5,
                    "expects": "refusal",
                    "reference_answer": "Эталон.",
                },
                where="test",
            )

    def test_rejects_an_unknown_expectation(self) -> None:
        with pytest.raises(EvaluationError, match="'expects'"):
            build_case(
                {"question": "Танк?", "character_id": 5, "expects": "maybe"},
                where="test",
            )

    def test_rejects_an_unknown_tier(self) -> None:
        with pytest.raises(EvaluationError, match="'tier'"):
            build_case(
                {
                    "question": "Танк?",
                    "character_id": 5,
                    "reference_answer": "Эталон.",
                    "tier": "rumour",
                },
                where="test",
            )
