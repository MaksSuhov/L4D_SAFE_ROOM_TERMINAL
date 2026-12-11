"""Тесты энкодера BM25: ленивая загрузка модели и форма разреженного вектора."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.vector import bm25


@dataclass
class FakeEmbedding:
    """Разреженный вектор в форме, которую отдаёт fastembed."""

    indices: list[int]
    values: list[float]


class FakeModel:
    """Модель-двойник: запоминает параметры загрузки и тексты вызова."""

    instances: list[FakeModel] = []

    def __init__(self, *, model_name: str, language: str) -> None:
        self.model_name = model_name
        self.language = language
        self.calls: list[tuple[list[str], int]] = []
        FakeModel.instances.append(self)

    def embed(self, texts: list[str], *, batch_size: int) -> list[FakeEmbedding]:
        """Вернуть по одному вектору на текст, сохранив порядок."""
        self.calls.append((list(texts), batch_size))
        return [
            FakeEmbedding(indices=[index + 1], values=[float(index) + 0.5])
            for index, _ in enumerate(texts)
        ]


@pytest.fixture(autouse=True)
def _reset_models() -> None:
    """Очистить журнал моделей перед каждым тестом."""
    FakeModel.instances.clear()


def build_encoder(monkeypatch: pytest.MonkeyPatch) -> bm25.Bm25Encoder:
    """Собрать энкодер на модели-двойнике."""
    monkeypatch.setattr(bm25, "SparseTextEmbedding", FakeModel)
    return bm25.Bm25Encoder("Qdrant/bm25", language="russian", batch_size=8)


class TestEncoding:
    async def test_an_empty_batch_needs_no_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        encoder = build_encoder(monkeypatch)

        assert await encoder.encode_documents([]) == []
        assert FakeModel.instances == []

    async def test_documents_keep_their_order_and_types(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        encoder = build_encoder(monkeypatch)

        vectors = await encoder.encode_documents(["Танк", "Ведьма"])

        assert [vector.indices for vector in vectors] == [[1], [2]]
        assert [vector.values for vector in vectors] == [[0.5], [1.5]]
        assert all(isinstance(component, int) for vector in vectors for component in vector.indices)
        assert all(isinstance(value, float) for vector in vectors for value in vector.values)

    async def test_a_query_is_encoded_through_the_same_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        encoder = build_encoder(monkeypatch)

        vector = await encoder.encode_query("Танк")

        assert vector.indices == [1]
        assert len(FakeModel.instances) == 1

    async def test_the_model_is_loaded_once_and_with_the_given_language(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        encoder = build_encoder(monkeypatch)

        await encoder.encode_documents(["Танк"])
        await encoder.encode_documents(["Ведьма"])

        (model,) = FakeModel.instances
        assert model.model_name == "Qdrant/bm25"
        assert model.language == "russian"
        assert [batch_size for _, batch_size in model.calls] == [8, 8]

    async def test_the_model_is_lazy_until_the_first_text(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        build_encoder(monkeypatch)

        assert FakeModel.instances == []
