"""Тесты адаптеров трейсинга: сборка по настройкам и мост к Langfuse."""

from __future__ import annotations

from typing import Any

import pytest

from app.config import get_settings
from app.services import tracing


class FakeObservation:
    """Наблюдение Langfuse-двойника: запоминает разметку."""

    def __init__(self) -> None:
        self.updates: list[dict[str, Any]] = []

    def update(self, **fields: Any) -> None:
        """Запомнить переданные поля."""
        self.updates.append(fields)


class FakeManager:
    """Контекстный менеджер наблюдения: отдаёт наблюдение только на входе."""

    def __init__(self, observation: FakeObservation) -> None:
        self.observation = observation
        self.entered = False
        self.exited_with: tuple[object, object, object] | None = None

    def __enter__(self) -> FakeObservation:
        """Пометить вход и вернуть наблюдение."""
        self.entered = True
        return self.observation

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: object,
    ) -> None:
        """Пометить выход."""
        self.exited_with = (exc_type, exc_value, traceback)


class FakeLangfuse:
    """Клиент Langfuse-двойник: запоминает аргументы и вызовы управления."""

    instances: list[FakeLangfuse] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.observation = FakeObservation()
        self.manager = FakeManager(self.observation)
        self.started: tuple[str, str] | None = None
        self.flushed = False
        self.shut_down = False
        FakeLangfuse.instances.append(self)

    def start_as_current_observation(
        self, *, name: str, as_type: str
    ) -> FakeManager:
        """Вернуть контекст наблюдения и запомнить его имя и тип."""
        self.started = (name, as_type)
        return self.manager

    def flush(self) -> None:
        """Пометить отправку буфера."""
        self.flushed = True

    def shutdown(self) -> None:
        """Пометить остановку клиента."""
        self.shut_down = True


@pytest.fixture(autouse=True)
def _reset_clients() -> None:
    """Очистить журнал клиентов перед каждым тестом."""
    FakeLangfuse.instances.clear()


class TestBuildTracer:
    def test_keys_and_the_switch_must_both_agree(self) -> None:
        settings = get_settings().model_copy(
            update={
                "langfuse_enabled": False,
                "langfuse_public_key": "pk",
                "langfuse_secret_key": "sk",
            }
        )

        assert isinstance(tracing.build_tracer(settings), tracing.NoOpTracer)

    def test_missing_keys_keep_the_tracer_off(self) -> None:
        settings = get_settings().model_copy(
            update={
                "langfuse_enabled": True,
                "langfuse_public_key": "",
                "langfuse_secret_key": "sk",
            }
        )

        assert isinstance(tracing.build_tracer(settings), tracing.NoOpTracer)

    def test_configured_keys_build_the_langfuse_adapter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(tracing, "Langfuse", FakeLangfuse)
        settings = get_settings().model_copy(
            update={
                "langfuse_enabled": True,
                "langfuse_public_key": "pk",
                "langfuse_secret_key": "sk",
                "langfuse_base_url": "https://langfuse.test",
            }
        )

        tracer = tracing.build_tracer(settings)

        assert isinstance(tracer, tracing.LangfuseTracer)
        assert FakeLangfuse.instances[0].kwargs == {
            "public_key": "pk",
            "secret_key": "sk",
            "base_url": "https://langfuse.test",
        }


class TestNullTracer:
    def test_it_accepts_annotations_and_work(self) -> None:
        tracer = tracing.NoOpTracer()

        with tracer.span("probe", as_type="retriever") as span:
            span.annotate(input="q", output="a", metadata={"k": 1})

        tracer.flush()
        tracer.shutdown()


class TestLangfuseSpan:
    def test_annotation_waits_for_the_observation(self) -> None:
        observation = FakeObservation()
        manager = FakeManager(observation)
        span = tracing._LangfuseSpan(manager)  # noqa: SLF001 - unit under test

        span.annotate(input="before")
        with span:
            span.annotate(input="question", output="answer", metadata={"k": 1})
            span.annotate()
        span.annotate(output="after")

        assert observation.updates == [
            {"input": "question", "output": "answer", "metadata": {"k": 1}},
            {"output": "after"},
        ]

    def test_it_forwards_the_exception_to_the_manager(self) -> None:
        manager = FakeManager(FakeObservation())
        span = tracing._LangfuseSpan(manager)  # noqa: SLF001 - unit under test

        with pytest.raises(RuntimeError, match="boom"), span:
            raise RuntimeError("boom")

        assert manager.exited_with is not None
        assert manager.exited_with[0] is RuntimeError


class TestLangfuseTracer:
    def test_span_flushes_and_shuts_the_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(tracing, "Langfuse", FakeLangfuse)
        settings = get_settings().model_copy(
            update={
                "langfuse_enabled": True,
                "langfuse_public_key": "pk",
                "langfuse_secret_key": "sk",
            }
        )
        tracer = tracing.LangfuseTracer(settings)
        client = FakeLangfuse.instances[0]

        with tracer.span("chat", as_type="generation") as span:
            span.annotate(output="answer")
        tracer.flush()
        tracer.shutdown()

        assert client.started == ("chat", "generation")
        assert client.observation.updates == [{"output": "answer"}]
        assert client.flushed is True
        assert client.shut_down is True
