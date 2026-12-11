from __future__ import annotations

from dataclasses import dataclass, field

SCORE_MIN: float = 1.0
SCORE_MAX: float = 5.0

EXPECTS_ANSWER: str = "answer"
EXPECTS_REFUSAL: str = "refusal"
EXPECTED_BEHAVIOURS: frozenset[str] = frozenset({EXPECTS_ANSWER, EXPECTS_REFUSAL})
"""Чего кейс ждёт от терминала: ответа по существу или честного отказа.

Внеархивный вопрос проверяется именно отказом: система, которая на всё отвечает
уверенно, обязана провалить такие кейсы, иначе выдумка на неизвестную тему
выглядела бы нормой.
"""

TIER_OFFICIAL: str = "official"
TIER_GRAFFITI: str = "graffiti"
SOURCE_TIERS: frozenset[str] = frozenset({TIER_OFFICIAL, TIER_GRAFFITI})
"""Уровень доказательств, на который опирается кейс.

Уровень ``graffiti`` помечает ловушки: единственный источник факта — чужая
надпись на стене, и правильный ответ обязан назвать её слухом, а не фактом.
"""


@dataclass(frozen=True, slots=True)
class EvalCase:

    question: str
    character_id: int
    reference_answer: str = ""
    expected_articles: tuple[str, ...] = ()
    required_facts: tuple[str, ...] = ()
    expects: str = EXPECTS_ANSWER
    tier: str = TIER_OFFICIAL
    tags: tuple[str, ...] = ()

    @property
    def expects_refusal(self) -> bool:
        """Правда ли, что правильный ответ на этот вопрос — отказ."""
        return self.expects == EXPECTS_REFUSAL

    @property
    def is_graffiti_case(self) -> bool:
        """Правда ли, что факт кейса живёт только в настенной надписи."""
        return self.tier == TIER_GRAFFITI


@dataclass(frozen=True, slots=True)
class JudgeScore:
    """Два независимых показателя судьи и один дешёвый сторож.

    ``correctness`` сравнивает ответ с эталоном и потому отсутствует у кейсов
    без эталона: у вопроса вне архива сверять не с чем, и ноль вместо балла
    испортил бы среднее. ``groundedness`` сравнивает ответ только с найденными
    выдержками — это ядро RAG-метрик и единственный способ поймать выдуманную
    механику, которой эталон не противоречит по случайности. ``on_topic`` —
    не оценка качества, а сторож: он отвечает на вопрос «ответ вообще об этом?».

    Оба балла могут отсутствовать и по другой причине — судья не ответил.
    Тогда ``on_topic`` тоже ``None``: про ответ известно только то, что модель
    его выдала, а не то, о чём он. Прочерк здесь честнее нуля, который выглядел
    бы низкой оценкой ответа, хотя оценено не было ничего.
    """

    correctness: float | None
    groundedness: float | None
    on_topic: bool | None = None
    correctness_comment: str = ""
    groundedness_comment: str = ""

    @classmethod
    def unjudged(cls) -> JudgeScore:
        """Баллы, которых нет, потому что судья не дал вердикта."""
        return cls(correctness=None, groundedness=None, on_topic=None)


@dataclass(frozen=True, slots=True)
class FactCoverage:
    """Какие ключевые сущности и числа из кейса действительно прозвучали.

    Проверка детерминированная: никакой модели, только слова и числа, которые
    кейс объявил обязательными. Она не судит смысл, но ловит ответ, в котором
    пропали «25», «15 секунд» или «50 %», — то, что пересказ своими словами
    сохранять обязан, а вода вокруг — нет.
    """

    required: tuple[str, ...] = ()
    found: tuple[str, ...] = ()

    @property
    def missing(self) -> tuple[str, ...]:
        """Обязательные факты, которых в ответе не нашлось."""
        return tuple(fact for fact in self.required if fact not in self.found)

    @property
    def ratio(self) -> float:
        """Доля найденных фактов; ноль, если кейс ничего не требует."""
        return len(self.found) / len(self.required) if self.required else 0.0


@dataclass(frozen=True, slots=True)
class RetrievalScore:
    """Насколько выборка нашла ожидаемые статьи и на каком месте.

    Сравнение идёт по каноническому названию статьи, а не по полному заголовку
    фрагмента: «Танк» и «Танк › Базовые стратегии» — одна статья, и несколько
    её фрагментов не должны выглядеть несколькими попаданиями. ``recall_at_3`` и
    ``recall_at_5`` отвечают, попала ли статья в первые три и пять источников;
    ``full_hit`` — нашлись ли все ожидаемые статьи вообще.
    """

    expected: tuple[str, ...] = ()
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    full_hit: float = 0.0


@dataclass(frozen=True, slots=True)
class Timing:

    time_to_first_token: float
    total: float


@dataclass(frozen=True, slots=True)
class CaseResult:
    """Всё, что удалось измерить по одному вопросу.

    ``judge_error`` заполняется, когда ответ получен, а судья по нему не
    высказался. Кейс остаётся в отчёте: детерминированные метрики посчитаны по
    настоящему ответу и никуда не деваются, а причину прочерка видно отдельно.
    """

    case: EvalCase
    answer: str
    timing: Timing
    judge: JudgeScore
    facts: FactCoverage
    retrieval: RetrievalScore
    refused: bool
    sources: tuple[str, ...] = field(default=())
    judge_error: str | None = None


@dataclass(frozen=True, slots=True)
class CaseFailure:
    """Кейс, который так и не дал ответа.

    Сбой — часть результата прогона, а не пропуск в нём: вопрос, оставшийся без
    ответа, обязан быть виден в отчёте, иначе средние считались бы только по
    выжившим кейсам и были бы завышены ровно на сбойных.
    """

    case: EvalCase
    reason: str
