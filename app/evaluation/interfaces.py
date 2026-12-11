from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Protocol, TypeVar

from pydantic import BaseModel

from app.evaluation.domain import JudgeScore
from app.interfaces import PreparedChat

ModelT = TypeVar("ModelT", bound=BaseModel)


class ClockProtocol(Protocol):

    def now(self) -> float:
        """Вернуть текущее время."""
        ...


class CompletionProtocol(Protocol):
    """Один текстовый ответ модели на одну инструкцию."""

    async def complete(
        self,
        system_prompt: str,
        user_message: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        """Ответить на ``user_message`` согласно ``system_prompt``.

        ``max_tokens`` задаёт потолок ответа на один вызов. Судье нужен короткий
        JSON, но рассуждающая модель тратит бюджет на размышления, и общий
        потолок чата обрезает его посреди объекта. ``None`` — потолок клиента.
        """
        ...

    async def complete_structured(
        self,
        system_prompt: str,
        user_message: str,
        schema: type[ModelT],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> ModelT:
        """Ответить на ``user_message`` объектом, проверенным по ``schema``.

        Схема уходит провайдеру вместе с запросом, поэтому ответ приходит уже
        той формы, которую объявил вызывающий. Разбор и проверку делает порт,
        а не каждый потребитель: регекс, вырезающий объект из прозы, перестаёт
        быть частью оценки.
        """
        ...


class StreamingChatProtocol(Protocol):
    """Генерация ответа в образе персонажа, отдаваемая по кускам."""

    model_name: str

    def stream_response(
        self,
        system_prompt: str,
        context: str,
        user_message: str,
        few_shot_examples: Sequence[Mapping[str, str]] | None = None,
        *,
        temperature: float | None = None,
    ) -> AsyncIterator[str]:
        """Отдавать ответ по фрагментам по мере их появления.

        ``temperature`` переопределяет настройку на один вызов: стенд закрепляет
        её, чтобы прогоны были сравнимы.
        """
        ...


class ContextBuilderProtocol(Protocol):
    """Поиск по архиву: вопрос превращается в готовый контекст и источники."""

    async def build_chat_context(self, character_id: int, user_message: str) -> PreparedChat:
        """Собрать контекст одного хода разговора."""
        ...


class JudgeProtocol(Protocol):
    """Оценка одного ответа: опора на архив и корректность относительно эталона."""

    async def evaluate(
        self,
        *,
        question: str,
        answer: str,
        reference: str = "",
        context: str = "",
    ) -> JudgeScore:
        """Оценить ``answer`` и вернуть баллы с объяснениями."""
        ...
