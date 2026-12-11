"""Тесты сборщика корпуса: порядок шагов, дедупликация и отчёт."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from app.exceptions import ApplicationError
from app.ingestion import (
    CorpusBuildReport,
    CorpusSnapshot,
    CorpusTranslator,
    ParserKind,
    TranslationOutcome,
    WikiCorpusBuilder,
    WikiSource,
)
from app.schemas import LoreChunkCreate
from app.taxonomy import LoreTopic, SourceType
from tests.fakes import build_document


class FakeWikiClient:
    """Клиент вики: отдаёт заранее объявленные страницы и запоминает запросы."""

    def __init__(self, pages: Mapping[str, str]) -> None:
        self.pages = dict(pages)
        self.fetches: list[tuple[list[str], bool]] = []
        self.closed = False

    async def fetch_pages(
        self, pages: Sequence[str], *, refresh: bool = False
    ) -> dict[str, str]:
        """Вернуть только существующие страницы, сохранив порядок запроса."""
        self.fetches.append((list(pages), refresh))
        return {page: self.pages[page] for page in pages if page in self.pages}

    def page_url(self, page: str) -> str:
        """Вернуть происхождение записи в том же виде, что и настоящий клиент."""
        return f"https://wiki.test/wiki/{page}"

    async def aclose(self) -> None:
        """Пометить клиент закрытым."""
        self.closed = True


class FakeParser:
    """Парсер, отдающий заранее объявленные записи для каждой страницы."""

    def __init__(self, documents: Mapping[str, Sequence[LoreChunkCreate]]) -> None:
        self.documents = documents
        self.urls: list[tuple[str, str]] = []

    def parse(
        self,
        source: WikiSource,
        wikitext: str,
        *,
        source_url: str,
    ) -> list[LoreChunkCreate]:
        """Вернуть записи страницы, добавив ей происхождение."""
        self.urls.append((source.page, source_url))
        return [
            document.model_copy(update={"source_url": source_url})
            for document in self.documents.get(source.page, ())
        ]


class FakeSnapshot:
    """Снимок-двойник: запоминает записанные документы."""

    def __init__(self) -> None:
        self.written: list[LoreChunkCreate] = []

    def write(self, documents: Sequence[LoreChunkCreate]) -> None:
        """Сохранить документы в памяти."""
        self.written = list(documents)


class FakeTranslator:
    """Переводчик-двойник: добавляет метку к каждой записи."""

    def __init__(self) -> None:
        self.calls = 0

    async def translate(
        self, documents: Sequence[LoreChunkCreate]
    ) -> TranslationOutcome:
        """Переписать каждую запись, сообщив, что переведено всё."""
        self.calls += 1
        translated = [
            document.model_copy(update={"content": f"[ru] {document.content}"})
            for document in documents
        ]
        return TranslationOutcome(
            documents=translated, translated=len(translated), unchanged=0
        )


def build_sources() -> tuple[WikiSource, ...]:
    """Две страницы одного уровня и отсутствующая третья."""
    return (
        WikiSource("A", LoreTopic.INFECTED, ParserKind.ARTICLE),
        WikiSource("B", LoreTopic.WEAPONS, ParserKind.ARTICLE),
        WikiSource("C", LoreTopic.CAMPAIGNS, ParserKind.ARTICLE),
    )


def build_parser() -> FakeParser:
    """Записи с повтором: один и тот же текст приходит дважды и из двух страниц."""
    tank = build_document(content="Танк", topic=LoreTopic.INFECTED)
    return FakeParser(
        {
            "A": (tank, tank, build_document(content="Ведьма", topic=LoreTopic.INFECTED)),
            "B": (tank, build_document(content="Дробовик", topic=LoreTopic.WEAPONS)),
        }
    )


class TestBuild:
    async def test_fetches_parses_and_writes_the_snapshot(self) -> None:
        client = FakeWikiClient({"A": "markup-a", "B": "markup-b"})
        snapshot = FakeSnapshot()
        builder = WikiCorpusBuilder(
            client,  # type: ignore[arg-type]
            {ParserKind.ARTICLE: build_parser()},
            snapshot,  # type: ignore[arg-type]
            sources=build_sources(),
        )

        report = await builder.build(refresh=True)

        assert report.pages == 2
        assert report.documents == 3
        assert report.duplicates == 2
        assert report.by_source_type == {"official": 3}
        assert report.by_topic == {"infected": 2, "weapons": 1}
        assert [document.content for document in snapshot.written] == [
            "Танк",
            "Ведьма",
            "Дробовик",
        ]
        assert client.fetches == [(["A"], True), (["B"], True), (["C"], True)]

    async def test_a_missing_page_is_skipped(self) -> None:
        client = FakeWikiClient({"A": "markup-a"})
        parser = build_parser()
        builder = WikiCorpusBuilder(
            client,  # type: ignore[arg-type]
            {ParserKind.ARTICLE: parser},
            FakeSnapshot(),  # type: ignore[arg-type]
            sources=build_sources(),
        )

        report = await builder.build()

        assert report.pages == 1
        assert [page for page, _ in parser.urls] == ["A"]
        assert client.fetches[0][1] is False

    async def test_the_translator_rewrites_the_written_documents(self) -> None:
        client = FakeWikiClient({"A": "markup-a"})
        translator = FakeTranslator()
        snapshot = FakeSnapshot()
        builder = WikiCorpusBuilder(
            client,  # type: ignore[arg-type]
            {ParserKind.ARTICLE: build_parser()},
            snapshot,  # type: ignore[arg-type]
            translator=translator,  # type: ignore[arg-type]
            sources=build_sources(),
        )

        report = await builder.build(translate=True)

        assert translator.calls == 1
        assert report.translated == 2
        assert [document.content for document in snapshot.written] == [
            "[ru] Танк",
            "[ru] Ведьма",
        ]

    async def test_translate_without_a_translator_changes_nothing(self) -> None:
        client = FakeWikiClient({"A": "markup-a"})
        snapshot = FakeSnapshot()
        builder = WikiCorpusBuilder(
            client,  # type: ignore[arg-type]
            {ParserKind.ARTICLE: build_parser()},
            snapshot,  # type: ignore[arg-type]
            sources=build_sources(),
        )

        report = await builder.build(translate=True)

        assert report.translated == 0
        assert snapshot.written[0].content == "Танк"


class TestRealSnapshot:
    async def test_the_report_matches_the_committed_snapshot(self, tmp_path: Path) -> None:
        client = FakeWikiClient({"A": "markup-a"})
        builder = WikiCorpusBuilder(
            client,  # type: ignore[arg-type]
            {ParserKind.ARTICLE: build_parser()},
            CorpusSnapshot(tmp_path / "lore.jsonl"),
            sources=build_sources(),
        )

        report = await builder.build()

        restored = CorpusSnapshot(tmp_path / "lore.jsonl").read()
        assert report.documents == len(restored) == 2


class TestTranslationFailure:
    async def test_a_translator_error_leaves_the_snapshot_untouched(self) -> None:
        class FailingTranslator(CorpusTranslator):
            async def translate(
                self, documents: Sequence[LoreChunkCreate]
            ) -> TranslationOutcome:
                raise ApplicationError("provider is down")

        snapshot = FakeSnapshot()
        builder = WikiCorpusBuilder(
            FakeWikiClient({"A": "markup-a"}),  # type: ignore[arg-type]
            {ParserKind.ARTICLE: build_parser()},
            snapshot,  # type: ignore[arg-type]
            translator=FailingTranslator(object(), target_language="ru"),  # type: ignore[arg-type]
            sources=build_sources(),
        )

        with pytest.raises(ApplicationError, match="provider is down"):
            await builder.build(translate=True)

        assert snapshot.written == []


def test_report_defaults_are_empty() -> None:
    """Свежий отчёт не притворяется, что что-то собрал."""
    report = CorpusBuildReport()

    assert report.pages == 0
    assert report.by_topic == {}
    assert SourceType.OFFICIAL.value == "official"
