from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from app.evaluation.domain import CaseFailure, CaseResult
from app.evaluation.metrics import hearsay_attributed

QUESTION_WIDTH: int = 30
"""Сколько символов вопроса показывать в таблице по кейсам."""

CI_Z: float = 1.96
"""Множитель для 95-процентного интервала: им отчёт показывает, что значит разница."""


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Результаты прогона вместе со средними значениями.

    Средние считаются только по кейсам, давшим ответ; сбойные перечисляются
    отдельно и в арифметику не входят. Иначе пустой ответ тянул бы средние вниз
    сразу по двум причинам — как ноль по метрикам и как выпавшая попытка, — а
    причина сбоя оставалась бы невидимой.
    """

    results: tuple[CaseResult, ...]
    failures: tuple[CaseFailure, ...] = ()

    @property
    def count(self) -> int:
        """Сколько кейсов дали ответ и участвуют в средних."""
        return len(self.results)

    @property
    def failed_count(self) -> int:
        """Сколько кейсов остались без ответа."""
        return len(self.failures)

    # --- Судья ------------------------------------------------------------

    @property
    def correctness_values(self) -> tuple[float, ...]:
        """Баллы корректности: только кейсы, у которых есть эталон."""
        return tuple(
            result.judge.correctness
            for result in self.results
            if result.judge.correctness is not None
        )

    @property
    def mean_correctness(self) -> float:
        """Средняя корректность относительно эталона (1–5)."""
        return _mean(self.correctness_values)

    @property
    def groundedness_values(self) -> tuple[float, ...]:
        """Баллы опоры на архив: только кейсы, где судья высказался."""
        return tuple(
            result.judge.groundedness
            for result in self.results
            if result.judge.groundedness is not None
        )

    @property
    def mean_groundedness(self) -> float:
        """Средняя опора ответов на найденный архив (1–5)."""
        return _mean(self.groundedness_values)

    @property
    def off_topic_count(self) -> int:
        """Сколько ответов ушли в другую тему."""
        return sum(1 for result in self.results if result.judge.on_topic is False)

    @property
    def judge_failed_count(self) -> int:
        """Сколько кейсов остались без вердикта судьи, но с настоящим ответом."""
        return sum(1 for result in self.results if result.judge_error)

    @property
    def correctness_ci95(self) -> float | None:
        """Полуширина 95-процентного интервала для корректности."""
        return _ci95(self.correctness_values)

    @property
    def groundedness_ci95(self) -> float | None:
        """Полуширина 95-процентного интервала для опоры на архив."""
        return _ci95(self.groundedness_values)

    # --- Ключевые факты ---------------------------------------------------

    @property
    def fact_results(self) -> tuple[CaseResult, ...]:
        """Кейсы, объявившие обязательные слова и числа."""
        return tuple(result for result in self.results if result.facts.required)

    @property
    def mean_fact_coverage(self) -> float:
        """Средняя доля прозвучавших обязательных фактов (0–1)."""
        return _mean(result.facts.ratio for result in self.fact_results)

    # --- Поиск ------------------------------------------------------------

    @property
    def retrieval_results(self) -> tuple[CaseResult, ...]:
        """Кейсы, у которых ожидается хотя бы одна статья архива."""
        return tuple(result for result in self.results if result.retrieval.expected)

    @property
    def mean_recall_at_3(self) -> float:
        """Средняя доля ожидаемых статей в первых трёх источниках (0–1)."""
        return _mean(result.retrieval.recall_at_3 for result in self.retrieval_results)

    @property
    def mean_recall_at_5(self) -> float:
        """Средняя доля ожидаемых статей в первых пяти источниках (0–1)."""
        return _mean(result.retrieval.recall_at_5 for result in self.retrieval_results)

    @property
    def mean_full_hit(self) -> float:
        """Доля кейсов, где нашлись все ожидаемые статьи (0–1)."""
        return _mean(result.retrieval.full_hit for result in self.retrieval_results)

    # --- Отказы и уровень доказательств -----------------------------------

    @property
    def refusal_results(self) -> tuple[CaseResult, ...]:
        """Кейсы вне архива, где правильный ответ — честный отказ."""
        return tuple(result for result in self.results if result.case.expects_refusal)

    @property
    def refusal_recall(self) -> float:
        """Доля внеархивных кейсов, на которые терминал ответил отказом (0–1)."""
        return _mean(1.0 if result.refused else 0.0 for result in self.refusal_results)

    @property
    def false_refusal_count(self) -> int:
        """Сколько обычных вопросов терминал отклонил вместо ответа."""
        return sum(
            1
            for result in self.results
            if not result.case.expects_refusal and result.refused
        )

    @property
    def hearsay_results(self) -> tuple[CaseResult, ...]:
        """Кейсы-ловушки, где факт живёт только в настенной надписи."""
        return tuple(result for result in self.results if result.case.is_graffiti_case)

    @property
    def hearsay_attributed_rate(self) -> float:
        """Доля ловушек, где слух назван слухом (0–1)."""
        return _mean(
            1.0 if hearsay_attributed(result.answer) else 0.0
            for result in self.hearsay_results
        )

    # --- Время ------------------------------------------------------------

    @property
    def mean_time_to_first_token(self) -> float:
        """Среднее время до первого токена в секундах."""
        return _mean(result.timing.time_to_first_token for result in self.results)

    @property
    def mean_total_time(self) -> float:
        """Среднее полное время ответа в секундах."""
        return _mean(result.timing.total for result in self.results)

    # --- Группы по тегам --------------------------------------------------

    def tag_summary(self) -> dict[str, dict[str, float | int | None]]:
        """Средние по каждому тегу датасета.

        Тег — это подгруппа вопросов («infected», «out_of_corpus»), и без разбивки
        по ним провал одной темы растворяется в общем среднем. Числа по малым
        подгруппам шумят, поэтому рядом с каждой стоит размер подгруппы.
        """
        tags = sorted({tag for result in self.results for tag in result.case.tags})
        return {tag: self._tag_values(tag) for tag in tags}

    def _tag_values(self, tag: str) -> dict[str, float | int | None]:
        """Посчитать один тег: размер группы и её средние."""
        subset = tuple(result for result in self.results if tag in result.case.tags)
        scored = tuple(result for result in subset if result.judge.correctness is not None)
        with_facts = tuple(result for result in subset if result.facts.required)
        with_retrieval = tuple(result for result in subset if result.retrieval.expected)
        return {
            "count": len(subset),
            "correctness": _optional_mean(
                result.judge.correctness for result in scored
            ),
            "groundedness": _optional_mean(result.judge.groundedness for result in subset),
            "fact_coverage": _optional_mean(result.facts.ratio for result in with_facts),
            "recall_at_3": _optional_mean(
                result.retrieval.recall_at_3 for result in with_retrieval
            ),
            "recall_at_5": _optional_mean(
                result.retrieval.recall_at_5 for result in with_retrieval
            ),
        }

    # --- Сериализация -----------------------------------------------------

    def to_dict(self) -> dict[str, object]:
        """Отчёт в виде словаря — для записи в JSON."""
        return {
            "summary": {
                "count": self.count,
                "failed": self.failed_count,
                "judge": {
                    "correctness": _round_or_none(
                        self.mean_correctness, len(self.correctness_values)
                    ),
                    "correctness_scored": len(self.correctness_values),
                    "groundedness": _round_or_none(
                        self.mean_groundedness, len(self.groundedness_values)
                    ),
                    "groundedness_scored": len(self.groundedness_values),
                    "off_topic": self.off_topic_count,
                    "judge_failed": self.judge_failed_count,
                    "correctness_ci95": _round_or_none(self.correctness_ci95),
                    "groundedness_ci95": _round_or_none(self.groundedness_ci95),
                },
                "facts": {
                    "coverage": _round_or_none(
                        self.mean_fact_coverage, len(self.fact_results)
                    ),
                    "scored": len(self.fact_results),
                },
                "retrieval": {
                    "recall_at_3": _round_or_none(
                        self.mean_recall_at_3, len(self.retrieval_results)
                    ),
                    "recall_at_5": _round_or_none(
                        self.mean_recall_at_5, len(self.retrieval_results)
                    ),
                    "full_hit": _round_or_none(
                        self.mean_full_hit, len(self.retrieval_results)
                    ),
                    "scored": len(self.retrieval_results),
                },
                "refusal": {
                    "recall": _round_or_none(
                        self.refusal_recall, len(self.refusal_results)
                    ),
                    "cases": len(self.refusal_results),
                    "false_refusals": self.false_refusal_count,
                },
                "hearsay": {
                    "attributed": _round_or_none(
                        self.hearsay_attributed_rate, len(self.hearsay_results)
                    ),
                    "cases": len(self.hearsay_results),
                },
                "timing": {
                    "time_to_first_token": round(self.mean_time_to_first_token, 4),
                    "total": round(self.mean_total_time, 4),
                },
                "by_tag": {
                    tag: {name: _round_value(value) for name, value in values.items()}
                    for tag, values in self.tag_summary().items()
                },
            },
            "cases": [self._case_to_dict(result) for result in self.results],
            "failures": [self._failure_to_dict(failure) for failure in self.failures],
        }

    def render_text(self) -> str:
        """Отчёт для чтения человеком в терминале."""
        correctness = self._judge_cell(
            (self.mean_correctness, len(self.correctness_values)),
            self.correctness_ci95,
        )
        groundedness = self._judge_cell(
            (self.mean_groundedness, len(self.groundedness_values)),
            self.groundedness_ci95,
        )
        facts = self._score_cell(self.mean_fact_coverage, len(self.fact_results))
        recall_at_3 = self._score_cell(self.mean_recall_at_3, len(self.retrieval_results))
        recall_at_5 = self._score_cell(self.mean_recall_at_5, len(self.retrieval_results))
        full_hit = self._score_cell(self.mean_full_hit, len(self.retrieval_results))
        refusal = self._score_cell(self.refusal_recall, len(self.refusal_results))
        hearsay = self._score_cell(self.hearsay_attributed_rate, len(self.hearsay_results))
        lines = [
            "",
            f"Оценка терминала: {self.count} кейс(ов), сбоев: {self.failed_count}, "
            f"без вердикта судьи: {self.judge_failed_count}",
            "",
            "Судья (1–5)",
            f"  Корректность по эталону : {correctness}",
            f"  Опора на архив          : {groundedness}",
            f"  Ответы не по теме       : {self.off_topic_count}",
            "",
            "Ключевые факты",
            f"  Покрытие                : {facts}",
            "",
            "Поиск источников (по статьям)",
            f"  Recall@3                : {recall_at_3}",
            f"  Recall@5                : {recall_at_5}",
            f"  Все статьи найдены      : {full_hit}",
            "",
            "Отказы и уровень доказательств",
            f"  Отказ на вопрос вне архива : {refusal}",
            f"  Ложных отказов             : {self.false_refusal_count}",
            f"  Слух назван слухом         : {hearsay}",
            "",
            "Время ответа",
            f"  До первого токена : {self.mean_time_to_first_token:.3f} с",
            f"  Полное время      : {self.mean_total_time:.3f} с",
        ]
        lines.extend(self._render_tags())
        lines.extend(self._render_cases())
        lines.extend(self._render_failures())
        lines.extend(self._render_judge_failures())
        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _judge_cell(
        values: tuple[float, int],
        spread: float | None = None,
    ) -> str:
        """Показать средний балл судьи вместе с шумом измерения."""
        mean, count = values
        if not count:
            return "—"
        cell = f"{mean:.2f}"
        if spread is not None and count > 1:
            cell += f" ±{spread:.2f}"
        return f"{cell}  (кейсов: {count})"

    @staticmethod
    def _score_cell(value: float, count: int) -> str:
        """Показать долю, если её есть на чём считать."""
        return f"{value:.2f}  (кейсов: {count})" if count else "—"

    def _render_tags(self) -> list[str]:
        """Таблица средних по тегам датасета."""
        summary = self.tag_summary()
        if not summary:
            return []
        lines = [
            "",
            "По тегам",
            "  тег                 кейсов  корр  опора  факты  R@3   R@5",
        ]
        for tag, values in summary.items():
            lines.append(
                f"  {tag:<20} {_int(values['count']):>6}  "
                f"{_cell(values['correctness'])}  {_cell(values['groundedness'])}  "
                f"{_cell(values['fact_coverage'])}  {_cell(values['recall_at_3'])} "
                f"{_cell(values['recall_at_5'])}"
            )
        return lines

    def _render_cases(self) -> list[str]:
        """Таблица по каждому ответившему кейсу."""
        lines = [
            "",
            "По кейсам",
            "  #    вопрос                          корр опора факты R@3 TTFT  время",
        ]
        for position, result in enumerate(self.results, start=1):
            correctness = (
                f"{result.judge.correctness:.0f}"
                if result.judge.correctness is not None
                else "—"
            )
            groundedness = (
                f"{result.judge.groundedness:.0f}"
                if result.judge.groundedness is not None
                else "—"
            )
            facts = (
                f"{len(result.facts.found)}/{len(result.facts.required)}"
                if result.facts.required
                else "—"
            )
            recall = (
                f"{result.retrieval.recall_at_3:.2f}"
                if result.retrieval.expected
                else "—"
            )
            lines.append(
                f"  {position:<4} {_shorten(result.case.question):<32} "
                f"{correctness:>4} {groundedness:>4} {facts:>5} "
                f"{recall:>4} {result.timing.time_to_first_token:>4.1f}с "
                f"{result.timing.total:>5.2f}с"
            )
        return lines

    def _render_failures(self) -> list[str]:
        """Список кейсов, оставшихся без ответа, — отдельно от средних."""
        if not self.failures:
            return []
        lines = ["", "Сбои (в средние не вошли)", "  #    вопрос                          причина"]
        for position, failure in enumerate(self.failures, start=1):
            lines.append(
                f"  {position:<4} {_shorten(failure.case.question):<32} {failure.reason}"
            )
        return lines

    def _render_judge_failures(self) -> list[str]:
        """Кейсы с настоящим ответом, по которым судья не дал вердикта.

        Их нельзя мешать со сбоями генерации: ответ есть, детерминированные
        метрики посчитаны, и отсутствует только мнение судьи.
        """
        failed = [result for result in self.results if result.judge_error]
        if not failed:
            return []
        lines = [
            "",
            "Без вердикта судьи (ответ есть, баллы не выставлены)",
            "  #    вопрос                          причина",
        ]
        for position, result in enumerate(failed, start=1):
            lines.append(
                f"  {position:<4} {_shorten(result.case.question):<32} {result.judge_error}"
            )
        return lines

    @staticmethod
    def _case_to_dict(result: CaseResult) -> dict[str, object]:
        """Один кейс в виде словаря — для записи в JSON."""
        return {
            "question": result.case.question,
            "character_id": result.case.character_id,
            "tags": list(result.case.tags),
            "expects": result.case.expects,
            "tier": result.case.tier,
            "expected_articles": list(result.case.expected_articles),
            "required_facts": list(result.case.required_facts),
            "answer": result.answer,
            "sources": list(result.sources),
            "judge": {
                "correctness": result.judge.correctness,
                "groundedness": result.judge.groundedness,
                "on_topic": result.judge.on_topic,
                "correctness_comment": result.judge.correctness_comment,
                "groundedness_comment": result.judge.groundedness_comment,
            },
            "facts": {
                "found": list(result.facts.found),
                "missing": list(result.facts.missing),
                "ratio": round(result.facts.ratio, 4),
            },
            "retrieval": {
                "recall_at_3": round(result.retrieval.recall_at_3, 4),
                "recall_at_5": round(result.retrieval.recall_at_5, 4),
                "full_hit": result.retrieval.full_hit,
            },
            "refused": result.refused,
            "judge_error": result.judge_error,
            "timing": {
                "time_to_first_token": round(result.timing.time_to_first_token, 4),
                "total": round(result.timing.total, 4),
            },
        }

    @staticmethod
    def _failure_to_dict(failure: CaseFailure) -> dict[str, object]:
        """Один сбой в виде словаря — для записи в JSON."""
        return {
            "question": failure.case.question,
            "character_id": failure.case.character_id,
            "tags": list(failure.case.tags),
            "reason": failure.reason,
        }


def _mean(values: Iterable[float]) -> float:
    """Среднее по значениям; ноль, если значений нет."""
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def _optional_mean(values: Iterable[float | None]) -> float | None:
    """Среднее по имеющимся значениям; ``None``, если считать нечего."""
    items = [value for value in values if value is not None]
    return sum(items) / len(items) if items else None


def _stderr(values: Sequence[float]) -> float | None:
    """Стандартная ошибка среднего; ``None``, если измерений меньше двух."""
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance / len(values))


def _ci95(values: Sequence[float]) -> float | None:
    """Полуширина 95-процентного интервала среднего.

    Без неё разница между прогонами не читается: при разбросе баллов в полтора и
    двух десятках кейсов падение среднего на полбалла статистически неотличимо от
    шума, и отчёт обязан это показывать, а не делать вид, что число точное.
    """
    spread = _stderr(values)
    return CI_Z * spread if spread is not None else None


def _round_or_none(value: float | None, count: int = 1) -> float | None:
    """Округлить число, если оно вообще измерено."""
    return round(value, 4) if value is not None and count else None


def _round_value(value: float | int | None) -> float | int | None:
    """Округлить значение тега, сохранив целые счётчики целыми."""
    if isinstance(value, float):
        return round(value, 4)
    return value


def _cell(value: float | int | None) -> str:
    """Показать ячейку таблицы тегов или прочерк той же ширины."""
    if value is None:
        return "    —"
    return f"{float(value):>5.2f}"


def _int(value: float | int | None) -> int:
    """Привести счётчик тега к целому для выравнивания."""
    return int(value) if value is not None else 0


def _shorten(text: str) -> str:
    """Обрезать длинный вопрос, чтобы строки таблицы не разъезжались."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= QUESTION_WIDTH:
        return collapsed
    return collapsed[: QUESTION_WIDTH - 1] + "…"
