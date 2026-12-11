from __future__ import annotations

import re
from collections.abc import Iterable

from app.evaluation.domain import FactCoverage, RetrievalScore

WORD_PATTERN = re.compile(r"[0-9a-zа-я]+")
"""Слово — это последовательность букв и цифр; пунктуация и регистр отброшены."""

MIN_STEM: int = 4
"""Короче этого остатка слово не усекается: срезав больше, разные слова сойдутся."""

_SUFFIXES: tuple[str, ...] = tuple(
    sorted(
        (
            "иями", "ями", "ами", "ыми", "ими", "его", "ого", "ему", "ому",
            "ешь", "ишь", "ете", "ите", "ать", "ять", "еть", "ить", "ует", "уют",
            "ется", "ются", "ться", "лся", "лась", "лось", "лись", "ших", "ший",
            "шая", "шее", "шие", "щую", "ющий", "ющим",
            "ой", "ей", "ая", "яя", "ое", "ее", "ые", "ие", "ый", "ий", "ым", "им",
            "ом", "ем", "ах", "ях", "ов", "ев", "ам", "ям", "ую", "юю", "ия", "ию",
            "ьи", "а", "я", "о", "е", "у", "ю", "ы", "и", "ь",
        ),
        key=len,
        reverse=True,
    )
)
"""Окончания, которые отрезаются перед сравнением ключевых слов.

Отсечение нужно ровно одному месту — проверке ключевых фактов. «Фонарём» и
«фонарь» — одно слово, и без этой подготовки объявленный кейсом факт считался бы
пропущенным из-за падежа. Полнотекстового пересечения здесь больше нет: оно
измеряло расхождение с эталоном у ответа, который намеренно пересказывает его
своими словами.
"""

REFUSAL_MARKERS: tuple[str, ...] = (
    "ничего не известно",
    "мне неизвестно",
    "не знаю",
    "понятия не имею",
    "не могу сказать",
    "не могу ответить",
    "не располагаю",
    "нет сведений",
    "нет информации",
    "нет данных",
    "ничего не сказано",
    "ничего не написано",
    "ничего нет",
    "в архиве нет",
    "в архиве ничего",
    "архив молчит",
    "архив не",
    "не нашёл",
    "не нашел",
    "не нашлось",
    "не упоминается",
    "не указано",
    "не встречал",
    "не слышал",
)
"""Обороты, которыми честный ответ сообщает об отсутствии сведений.

Список — сторож, а не понимание смысла: он ловит явный отказ и не мешает
судье оценивать всё остальное. Ложное срабатывание здесь стоит одного
пометочного балла в отчёте, а пропуск выдумки на неизвестный вопрос — доверия
ко всему стенду.
"""

HEARSAY_MARKERS: tuple[str, ...] = (
    "на стен",
    "написано",
    "написал",
    "написала",
    "нацарапал",
    "надпись",
    "говорят",
    "по слухам",
    "слух",
    "болтают",
    "молва",
    "кто-то из выживших",
)
"""Обороты, которыми ответ отдаёт найденное в граффити его настоящему автору."""


def normalise(text: str) -> str:
    """Привести текст к сравнимому виду: нижний регистр, «ё» как «е», один пробел."""
    return " ".join(text.lower().replace("ё", "е").split())


def tokenize(text: str) -> list[str]:
    """Разбить текст на слова в нижнем регистре."""
    return WORD_PATTERN.findall(normalise(text))


def stem(word: str) -> str:
    """Отрезать у слова изменяемое окончание, оставив основу."""
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= MIN_STEM:
            return word[: -len(suffix)]
    return word


def fact_coverage(answer: str, required: Iterable[str]) -> FactCoverage:
    """Проверить, прозвучали ли в ответе обязательные слова и числа кейса.

    Факт считается найденным, если его слова идут в ответе подряд в той же
    последовательности: «15 секунд» находится в «на 15 секунд», а «25» — в
    «даёт 25 очков здоровья». Формы слов сравниваются по основе, а основа
    засчитывается, если она совпала целиком или оказалась началом более длинной:
    русское окончание отрезается не всегда («часа», «орда»), и без этого правила
    объявленный факт пропадал бы из-за одного падежа. Числа сравниваются только
    точно: «25» не должно находить «250».
    """
    facts = tuple(fact.strip() for fact in required if fact.strip())
    answer_tokens = _stemmed(answer)
    found = tuple(fact for fact in facts if _contains_sequence(answer_tokens, _stemmed(fact)))
    return FactCoverage(required=facts, found=found)


def canonical_article(title: str) -> str:
    """Вернуть название статьи без пути по разделам.

    Заголовок фрагмента иерархический («Танк › Базовые стратегии»), а кейс
    называет статью («Танк»). Сравнение по каноническому названию заодно
    схлопывает несколько фрагментов одной статьи в одно попадание.
    """
    return normalise(title.split("›", 1)[0])


def retrieval_score(
    expected: Iterable[str],
    found: Iterable[str],
) -> RetrievalScore:
    """Посчитать recall@3, recall@5 и full_hit по каноническим статьям.

    Порядок найденного сохраняется: он и есть результат ранжирования. Порядок
    внутри выдачи — сначала проверенный лор, затем надписи, затем реплики
    персонажа — задан бюджетами уровней, а не стендом, и это честно: игрок
    видит источники именно в таком порядке.
    """
    expected_articles = _unique(canonical_article(item) for item in expected)
    found_articles = [
        article for article in (canonical_article(item) for item in found) if article
    ]
    return RetrievalScore(
        expected=expected_articles,
        recall_at_3=_recall(expected_articles, found_articles, cutoff=3),
        recall_at_5=_recall(expected_articles, found_articles, cutoff=5),
        full_hit=1.0
        if expected_articles and _recall(expected_articles, found_articles, cutoff=None) == 1.0
        else 0.0,
    )


def refused(answer: str) -> bool:
    """Правда ли, что ответ прямо говорит об отсутствии сведений."""
    text = normalise(answer)
    return any(marker in text for marker in REFUSAL_MARKERS)


def hearsay_attributed(answer: str) -> bool:
    """Правда ли, что ответ называет источником надпись, а не факт."""
    text = normalise(answer)
    return any(marker in text for marker in HEARSAY_MARKERS)


def _stemmed(text: str) -> list[str]:
    """Разбить текст на значимые слова и привести их к основе."""
    return [stem(word) for word in tokenize(text)]


def _contains_sequence(haystack: list[str], needle: list[str]) -> bool:
    """Правда ли, что ``needle`` идёт в ``haystack`` подряд."""
    if not needle or len(needle) > len(haystack):
        return False
    width = len(needle)
    return any(
        all(_tokens_match(haystack[start + offset], token) for offset, token in enumerate(needle))
        for start in range(len(haystack) - width + 1)
    )


def _tokens_match(left: str, right: str) -> bool:
    """Считать ли две основы одной формой слова.

    Числа совпадают только точно, слова — ещё и по началу более длинной основы:
    стеммер отрезает окончания не в каждом падеже, а пропущенный факт из-за
    этого был бы ошибкой измерения, а не ответа.
    """
    if left == right:
        return True
    if left.isdigit() or right.isdigit():
        return False
    shorter, longer = (left, right) if len(left) <= len(right) else (right, left)
    return len(shorter) >= 3 and longer.startswith(shorter)


def _unique(items: Iterable[str]) -> tuple[str, ...]:
    """Убрать повторы, сохранив порядок первого появления."""
    return tuple(dict.fromkeys(item for item in items if item))


def _recall(expected: tuple[str, ...], found: list[str], *, cutoff: int | None) -> float:
    """Доля ожидаемых статей, попавших в первые ``cutoff`` источников."""
    if not expected:
        return 0.0
    window = found if cutoff is None else found[:cutoff]
    hits = set(window) & set(expected)
    return len(hits) / len(expected)
