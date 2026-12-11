"""Точка входа: прогнать датасет через терминал и оценить ответы.

Запуск из корня проекта (нужны поднятый Qdrant, наполненный архив и AI_API_KEY)::

    make eval
    make eval-gate                       # плюс проверка порогов из baseline.json
    .venv/bin/python -m scripts.evaluate --dataset data/eval/questions.jsonl --limit 5

Скрипт собирает те же зависимости, что и HTTP-слой (``build_rag_service``), поэтому
оценивается ровно тот пайплайн, который отвечает игрокам, а не его копия.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from app.config import Settings, get_settings
from app.dependencies import (
    build_character_repository,
    build_lore_chunk_repository,
    build_query_expander,
    build_rag_service,
    build_sparse_encoder,
)
from app.evaluation import (
    Baseline,
    CaseEvaluator,
    EvaluationReport,
    EvaluationService,
    LLMJudge,
    load_baseline,
    load_cases,
)
from app.exceptions import AIServiceError, EvaluationError
from app.services import ArchivePromptBuilder, OpenAIClient, build_tracer
from app.vector import VectorStore

logger = logging.getLogger("l4d.eval")


def parse_args() -> argparse.Namespace:
    """Разобрать аргументы командной строки."""
    parser = argparse.ArgumentParser(description="Оценить терминал с помощью LLM-судьи.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/eval/questions.jsonl"),
        help="датасет с вопросами (JSONL, по объекту на строку)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval/report.json"),
        help="куда записать отчёт в JSON",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="оценить только первые N кейсов; 0 — все",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="файл с порогами метрик; прогон ниже порога завершается ненулевым кодом",
    )
    return parser.parse_args()


async def evaluate(*, dataset: Path, limit: int) -> tuple[EvaluationReport, dict[str, object]]:
    """Прогнать датасет через реальный пайплайн и вернуть отчёт с настройками прогона."""
    settings: Settings = get_settings()

    cases = load_cases(dataset)
    if limit > 0:
        cases = cases[:limit]
    if not cases:
        raise EvaluationError(f"Dataset is empty: {dataset}")

    client = OpenAIClient(settings)
    judge_model = settings.eval_judge_model.strip() or settings.chat_model
    judge_client = client
    if judge_model != settings.chat_model:
        # Отдельный клиент, а не отдельная настройка внутри одного: судья обязан
        # уметь быть моделью другого семейства, а генератор — остаться прежним.
        judge_client = OpenAIClient(settings.model_copy(update={"chat_model": judge_model}))
    else:
        logger.warning(
            "The judge is the generator's own model (%s): scores are biased towards "
            "its own answers. Set EVAL_JUDGE_MODEL to a model of another family.",
            judge_model,
        )

    vector_store = VectorStore(settings)
    tracer = build_tracer(settings)
    try:
        rag_service = build_rag_service(
            build_character_repository(vector_store),
            build_lore_chunk_repository(vector_store, build_sparse_encoder(settings), settings),
            ArchivePromptBuilder(),
            client,
            tracer,
            settings,
            build_query_expander(client, settings, tracer),
        )
        evaluator = CaseEvaluator(
            context_builder=rag_service,
            model=client,
            judge=LLMJudge(judge_client, max_tokens=settings.eval_judge_max_tokens),
            attempts=settings.eval_attempts,
            temperature=settings.eval_temperature,
        )
        report = await EvaluationService(evaluator).run(cases)
    finally:
        # The process exits as soon as this returns, so the tracer has to be drained
        # here: batching would otherwise drop the whole run on the floor.
        tracer.flush()
        tracer.shutdown()
        await vector_store.close()
        if judge_client is not client:
            await judge_client.aclose()
        await client.aclose()

    config: dict[str, object] = {
        "dataset": str(dataset),
        "model": settings.chat_model,
        "judge_model": judge_model,
        "judge_max_tokens": settings.eval_judge_max_tokens,
        "embedding_model": settings.embedding_model,
        "temperature": settings.eval_temperature,
        "attempts": settings.eval_attempts,
        "limit": limit,
    }
    return report, config


def write_report(path: Path, report: EvaluationReport, config: dict[str, object]) -> None:
    """Записать отчёт в JSON-файл, создав каталог при необходимости.

    Настройки прогона кладутся рядом с числами: без них отчёт невозможно
    сравнить с прошлым — непонятно, отвечала та же модель и с той же температурой
    или числа успели разъехаться из-за конфигурации.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"config": config, **report.to_dict()}
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run(arguments: argparse.Namespace) -> int:
    """Синхронная обёртка: прогнать, напечатать отчёт, записать JSON, сверить порог."""
    baseline: Baseline | None = None
    try:
        if arguments.baseline is not None:
            # Порог читается до прогона: испорченный файл должен остановить стенд,
            # а не выясниться после сорока оплаченных вопросов.
            baseline = load_baseline(arguments.baseline)
        report, config = asyncio.run(
            evaluate(dataset=arguments.dataset, limit=arguments.limit)
        )
    except (EvaluationError, AIServiceError) as error:
        logger.error("Evaluation failed: %s", error)
        return 1

    print(report.render_text())
    if arguments.output is not None:
        write_report(arguments.output, report, config)
        logger.info("Report written to %s", arguments.output)

    # Отчёт пишется всегда, а код возврата говорит всю правду сразу: кейс без
    # ответа, кейс без вердикта судьи и просевшая метрика — разные причины, но
    # ни одна из них не должна пройти как успешный прогон. Сбой судьи не отменяет
    # детерминированные метрики, поэтому пороги проверяются и при нём: иначе
    # прогон скрыл бы и то, что судья не ответил, и то, что поиск просел.
    problems: list[str] = []
    if report.failed_count:
        problems.append(f"{report.failed_count} case(s) produced no answer")
    if report.judge_failed_count:
        problems.append(f"{report.judge_failed_count} case(s) got no judge verdict")
    if baseline is not None:
        problems.extend(violation.render() for violation in baseline.check(report))
    for problem in problems:
        logger.error("%s", problem)
    if problems:
        return 1
    if baseline is not None:
        logger.info("Baseline gate passed")
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    sys.exit(run(parse_args()))
