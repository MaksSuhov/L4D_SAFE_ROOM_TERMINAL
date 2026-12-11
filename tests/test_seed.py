"""Тесты скрипта наполнения: сборка, наполнение и CLI-обвязка."""

from __future__ import annotations

import asyncio
import runpy
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

import seed
from app.config import Settings, get_settings
from app.exceptions import ApplicationError
from app.ingestion import (
    ArticleParser,
    GraffitiParser,
    ParserKind,
    QuotesParser,
    SubtitlesParser,
)
from app.schemas import LoreChunkCreate
from tests.fakes import build_document


class FakeVectorStore:
    """Хранилище-двойник: запоминает пересоздание и закрытие."""

    instances: list[FakeVectorStore] = []

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = object()
        self.lore_collection = "lore_chunks"
        self.character_collection = "characters"
        self.recreates: list[bool] = []
        self.closed = False
        FakeVectorStore.instances.append(self)

    async def ensure_collections(self, *, recreate: bool = False) -> None:
        """Запомнить, пересоздавались ли коллекции."""
        self.recreates.append(recreate)

    async def close(self) -> None:
        """Пометить хранилище закрытым."""
        self.closed = True


class FakeCharacterRepository:
    """Репозиторий образов-двойник: запоминает сохранения."""

    def __init__(self, *, created: bool = True) -> None:
        self.created = created
        self.saved: list[object] = []

    async def save(self, character: object) -> bool:
        """Запомнить образ и вернуть объявленное «создан/обновлён»."""
        self.saved.append(character)
        return self.created


class FakeLoreAdmin:
    """Администратор архива-двойник: запоминает очистки."""

    def __init__(self) -> None:
        self.delete_calls = 0

    async def delete_all(self) -> int:
        """Посчитать очистку и вернуть число удалённых записей."""
        self.delete_calls += 1
        return 3


class FakeIngestion:
    """Индексатор-двойник: запоминает переданный корпус."""

    def __init__(self) -> None:
        self.documents: list[LoreChunkCreate] | None = None

    async def ingest(self, documents: Sequence[LoreChunkCreate]) -> SimpleNamespace:
        """Запомнить корпус и вернуть отчёт в форме службы."""
        self.documents = list(documents)
        return SimpleNamespace(stored=len(self.documents), skipped=0, by_source_type={})


class FakeAIClient:
    """AI-клиент-двойник: только закрытие, нужное ``finally``."""

    instances: list[FakeAIClient] = []

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.closed = False
        FakeAIClient.instances.append(self)

    async def aclose(self) -> None:
        """Пометить клиент закрытым."""
        self.closed = True


class FakeWikiClient:
    """Клиент вики-двойник: запоминает закрытие."""

    instances: list[FakeWikiClient] = []

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.closed = False
        FakeWikiClient.instances.append(self)

    async def aclose(self) -> None:
        """Пометить клиент закрытым."""
        self.closed = True


class RecordingBuilder:
    """Сборщик корпуса-двойник: запоминает зависимости и вызов ``build``."""

    def __init__(
        self,
        client: object,
        parsers: object,
        snapshot: object,
        *,
        translator: object = None,
    ) -> None:
        self.client = client
        self.parsers = parsers
        self.snapshot = snapshot
        self.translator = translator
        self.builds: list[tuple[bool, bool]] = []

    async def build(self, *, refresh: bool = False, translate: bool = False) -> None:
        """Запомнить запрошенный режим сборки."""
        self.builds.append((refresh, translate))


class FakeSnapshot:
    """Снимок-двойник: отдаёт заранее объявленные документы."""

    documents: list[LoreChunkCreate] = []
    instances: list[FakeSnapshot] = []

    def __init__(self, path: Path) -> None:
        self.path = path
        self.written: list[LoreChunkCreate] = []
        FakeSnapshot.instances.append(self)

    def read(self) -> list[LoreChunkCreate]:
        """Вернуть объявленные документы."""
        return list(FakeSnapshot.documents)

    def summarise(self) -> dict[str, int]:
        """Вернуть сводку по уровням."""
        return {"official": len(FakeSnapshot.documents)}

    def write(self, documents: Sequence[LoreChunkCreate]) -> None:
        """Запомнить запись снимка."""
        self.written = list(documents)


class FakeSeeder:
    """Наполнитель-двойник: запоминает параметры запуска."""

    instances: list[FakeSeeder] = []

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.runs: list[dict[str, object]] = []
        FakeSeeder.instances.append(self)

    async def run(
        self,
        *,
        reset: bool = False,
        reingest: bool = False,
        documents: Sequence[LoreChunkCreate] = (),
    ) -> None:
        """Запомнить параметры наполнения."""
        self.runs.append(
            {"reset": reset, "reingest": reingest, "documents": list(documents)}
        )


@pytest.fixture(autouse=True)
def _reset_doubles() -> None:
    """Очистить журналы двойников перед каждым тестом."""
    FakeVectorStore.instances.clear()
    FakeAIClient.instances.clear()
    FakeWikiClient.instances.clear()
    FakeSnapshot.documents = []
    FakeSnapshot.instances.clear()
    FakeSeeder.instances.clear()


class TestTerminalSeeder:
    async def test_reset_reingest_and_documents_reach_their_collaborators(self) -> None:
        store = FakeVectorStore(get_settings())
        characters = FakeCharacterRepository()
        lore = FakeLoreAdmin()
        ingestion = FakeIngestion()
        seeder = seed.TerminalSeeder(
            store,  # type: ignore[arg-type]
            characters,  # type: ignore[arg-type]
            lore,  # type: ignore[arg-type]
            ingestion,  # type: ignore[arg-type]
        )
        documents = [build_document(content="Танк")]

        await seeder.run(reset=True, reingest=True, documents=documents)

        assert store.recreates == [True]
        assert len(characters.saved) == len(seed.CHARACTER_SEEDS)
        assert lore.delete_calls == 1
        assert ingestion.documents == documents

    async def test_an_empty_corpus_skips_both_wiping_and_ingestion(self) -> None:
        lore = FakeLoreAdmin()
        ingestion = FakeIngestion()
        seeder = seed.TerminalSeeder(
            FakeVectorStore(get_settings()),  # type: ignore[arg-type]
            FakeCharacterRepository(),  # type: ignore[arg-type]
            lore,  # type: ignore[arg-type]
            ingestion,  # type: ignore[arg-type]
        )

        await seeder.run(reingest=True, documents=[])

        assert lore.delete_calls == 0
        assert ingestion.documents is None

    async def test_without_reingest_the_archive_is_kept(self) -> None:
        lore = FakeLoreAdmin()
        ingestion = FakeIngestion()
        seeder = seed.TerminalSeeder(
            FakeVectorStore(get_settings()),  # type: ignore[arg-type]
            FakeCharacterRepository(),  # type: ignore[arg-type]
            lore,  # type: ignore[arg-type]
            ingestion,  # type: ignore[arg-type]
        )

        await seeder.run(documents=[build_document(content="Танк")])

        assert lore.delete_calls == 0
        assert ingestion.documents is not None


class TestBuildParsers:
    def test_every_markup_family_gets_its_parser(self) -> None:
        parsers = seed.build_parsers()

        assert set(parsers) == set(ParserKind)
        assert isinstance(parsers[ParserKind.ARTICLE], ArticleParser)
        assert isinstance(parsers[ParserKind.GRAFFITI], GraffitiParser)
        assert isinstance(parsers[ParserKind.QUOTES], QuotesParser)
        assert isinstance(parsers[ParserKind.SUBTITLES], SubtitlesParser)


class TestRefreshCorpus:
    async def test_translation_without_a_provider_is_refused(self) -> None:
        with pytest.raises(ApplicationError, match="AI provider"):
            await seed.refresh_corpus(get_settings(), None, translate=True)

    async def test_it_builds_a_translator_when_asked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = get_settings()
        captured: dict[str, object] = {}

        class Translator:
            def __init__(self, client: object, *, target_language: str) -> None:
                captured["translator"] = (client, target_language)

        monkeypatch.setattr(seed, "MediaWikiClient", FakeWikiClient)
        monkeypatch.setattr(seed, "build_parsers", lambda: {"parsers": True})
        monkeypatch.setattr(seed, "CorpusSnapshot", lambda path: ("snapshot", path))
        monkeypatch.setattr(seed, "CorpusTranslator", Translator)
        monkeypatch.setattr(seed, "WikiCorpusBuilder", RecordingBuilder)

        client = object()
        await seed.refresh_corpus(settings, client, translate=True)  # type: ignore[arg-type]

        assert captured["translator"] == (client, settings.corpus_language)
        assert FakeWikiClient.instances[0].closed is True

    async def test_without_translation_there_is_no_translator(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, object] = {}

        class Builder:
            def __init__(self, *args: object, translator: object = None) -> None:
                captured["translator"] = translator

            async def build(self, *, refresh: bool = False, translate: bool = False) -> None:
                captured["build"] = (refresh, translate)

        monkeypatch.setattr(seed, "MediaWikiClient", FakeWikiClient)
        monkeypatch.setattr(seed, "build_parsers", lambda: {})
        monkeypatch.setattr(seed, "CorpusSnapshot", lambda path: object())
        monkeypatch.setattr(seed, "WikiCorpusBuilder", Builder)

        await seed.refresh_corpus(get_settings(), None, translate=False)

        assert captured["translator"] is None
        assert captured["build"] == (True, False)
        assert FakeWikiClient.instances[0].closed is True


class TestMain:
    async def test_corpus_only_refreshes_without_a_provider(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[object, bool]] = []

        async def fake_refresh(
            settings: Settings, ai_client: object, *, translate: bool
        ) -> None:
            calls.append((ai_client, translate))

        monkeypatch.setattr(seed, "get_settings", get_settings)
        monkeypatch.setattr(seed, "OpenAIClient", FakeAIClient)
        monkeypatch.setattr(seed, "refresh_corpus", fake_refresh)
        monkeypatch.setattr(seed, "CorpusSnapshot", FakeSnapshot)
        FakeSnapshot.documents = [build_document(content="Танк")]

        await seed.main(refresh=True, corpus_only=True)

        assert calls == [(None, False)]
        assert FakeAIClient.instances == []
        assert FakeVectorStore.instances == []

    async def test_corpus_only_translation_needs_and_closes_a_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[object, bool]] = []

        async def fake_refresh(
            settings: Settings, ai_client: object, *, translate: bool
        ) -> None:
            calls.append((ai_client, translate))

        monkeypatch.setattr(seed, "get_settings", get_settings)
        monkeypatch.setattr(seed, "OpenAIClient", FakeAIClient)
        monkeypatch.setattr(seed, "refresh_corpus", fake_refresh)
        monkeypatch.setattr(seed, "CorpusSnapshot", FakeSnapshot)

        await seed.main(refresh=True, corpus_only=True, translate=True)

        client = FakeAIClient.instances[0]
        assert calls == [(client, True)]
        assert client.closed is True

    async def test_a_full_run_seeds_the_store(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        refreshes: list[bool] = []
        documents = [build_document(content="Танк")]

        async def fake_refresh(
            settings: Settings, ai_client: object, *, translate: bool
        ) -> None:
            refreshes.append(translate)

        monkeypatch.setattr(seed, "get_settings", get_settings)
        monkeypatch.setattr(seed, "OpenAIClient", FakeAIClient)
        monkeypatch.setattr(seed, "refresh_corpus", fake_refresh)
        monkeypatch.setattr(seed, "CorpusSnapshot", FakeSnapshot)
        monkeypatch.setattr(seed, "VectorStore", FakeVectorStore)
        monkeypatch.setattr(seed, "QdrantLoreChunkRepository", lambda *args, **kwargs: "lore")
        monkeypatch.setattr(
            seed,
            "QdrantCharacterRepository",
            lambda *args, **kwargs: "characters",
        )
        monkeypatch.setattr(seed, "build_sparse_encoder", lambda settings: "sparse")
        monkeypatch.setattr(seed, "LoreIngestionService", lambda *args: "ingestion")
        monkeypatch.setattr(seed, "TerminalSeeder", FakeSeeder)
        FakeSnapshot.documents = documents

        await seed.main(reset=True, reingest=True, refresh=True)

        seeder = FakeSeeder.instances[0]
        assert refreshes == [False]
        assert seeder.runs == [
            {"reset": True, "reingest": True, "documents": documents}
        ]
        assert FakeVectorStore.instances[0].closed is True
        assert FakeAIClient.instances[0].closed is True


class TestParseArgs:
    def test_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["seed.py"])

        arguments = seed.parse_args()

        assert arguments.reset is False
        assert arguments.refresh is False
        assert arguments.translate is False
        assert arguments.reingest is False
        assert arguments.corpus_only is False

    def test_reads_every_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            sys,
            "argv",
            ["seed.py", "--reset", "--refresh", "--translate", "--reingest", "--corpus-only"],
        )

        arguments = seed.parse_args()

        assert arguments.reset is True
        assert arguments.refresh is True
        assert arguments.translate is True
        assert arguments.reingest is True
        assert arguments.corpus_only is True


class TestModuleEntryPoint:
    def test_running_the_file_dispatches_to_main(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, object] = {}

        def fake_run(coroutine: object) -> None:
            captured["coroutine"] = coroutine
            coroutine.close()  # type: ignore[attr-defined]

        monkeypatch.setattr(asyncio, "run", fake_run)
        monkeypatch.setattr(
            sys,
            "argv",
            ["seed.py", "--reset", "--reingest", "--refresh", "--translate", "--corpus-only"],
        )

        runpy.run_path(str(Path(seed.__file__)), run_name="__main__")

        assert "coroutine" in captured
