"""Проверить, насколько судья согласен с человеком на размеченных ответах.

Запуск из корня проекта (нужен AI_API_KEY)::

    make eval-calibrate
    .venv/bin/python -m scripts.calibrate_judge --max-mae 0.75

Скрипт не генерирует ответы и не ходит в архив: он читает готовые пары
«ответ — человеческий балл» и прогоняет по ним одного судью. Это дешевле
полного стенда и показывает именно то, чего стенд не видит, — систематическую
ошибку судьи.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from app.config import Settings, get_settings
from app.evaluation import CalibrationReport, LLMJudge, load_calibration, run_calibration
from app.exceptions import AIServiceError, EvaluationError
from app.services import OpenAIClient

logger = logging.getLogger("l4d.eval")

DEFAULT_MAX_MAE: float = 0.75
"""Допустимая средняя ошибка судьи в баллах: три четверти балла по шкале 1–5."""


def parse_args() -> argparse.Namespace:
    """Разобрать аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description="Сверить LLM-судью с вручную размеченными ответами."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/eval/judge_calibration.jsonl"),
        help="размеченные ответы (JSONL, по объекту на строку)",
    )
    parser.add_argument(
        "--max-mae",
        type=float,
        default=DEFAULT_MAX_MAE,
        help=f"допустимая средняя абсолютная ошибка в баллах (по умолчанию {DEFAULT_MAX_MAE})",
    )
    return parser.parse_args()


async def calibrate(dataset: Path) -> CalibrationReport:
    """Прогнать судью по файлу калибровки отдельным клиентом."""
    settings: Settings = get_settings()
    judge_model = settings.eval_judge_model.strip() or settings.chat_model
    judge_settings = settings
    if judge_model != settings.chat_model:
        judge_settings = settings.model_copy(update={"chat_model": judge_model})

    client = OpenAIClient(judge_settings)
    try:
        return await run_calibration(
            load_calibration(dataset),
            LLMJudge(client, max_tokens=settings.eval_judge_max_tokens),
        )
    finally:
        await client.aclose()


def run(arguments: argparse.Namespace) -> int:
    """Синхронная обёртка: прогнать калибровку, напечатать отчёт, сверить порог."""
    if arguments.max_mae < 0:
        logger.error("--max-mae must not be negative")
        return 1
    try:
        report = asyncio.run(calibrate(dataset=arguments.dataset))
    except (EvaluationError, AIServiceError) as error:
        logger.error("Calibration failed: %s", error)
        return 1

    print(report.render_text())

    exceeded = report.exceeded(arguments.max_mae)
    if exceeded:
        logger.error(
            "Judge calibration exceeded MAE %.2f for: %s",
            arguments.max_mae,
            ", ".join(exceeded),
        )
        return 1
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    sys.exit(run(parse_args()))
