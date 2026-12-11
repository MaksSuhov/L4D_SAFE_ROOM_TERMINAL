"""Тесты переноса архива из CSV: разбор, нарезка пачек и заливка."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from app.config import get_settings
from app.exceptions import ApplicationError
from app.schemas import EmbeddedLoreChunk
from scripts import import_lore_csv

FIELDS = (
    "content",
    "content_hash",
    "source_type",
    "topic",
    "title",
    "character_name",
    "source_url",
    "embedding",
)


def write_export(path: Path, rows: Sequence[dict[str, str]]) -> Path:
    """Записать выгрузку в формате, который читает ``read_records``."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def build_row(*, digest: str = "a" * 64, embedding: Sequence[float] = (0.1, 0.2)) -> dict[str, str]:
    """Собрать одну строку выгрузки с настраиваемым эмбеддингом."""
    return {
        "content": "NO CURE",
        "content_hash": digest,
        "source_type": "graffiti",
        "topic": "graffiti",
        "title": "Safe room",
        "character_name": "  Эллис  ",
        "source_url": "https://example.test/wiki",
        "embedding": json.dumps(list(embedding)),
    }


class RecordingRepository:
    """Репозиторий-двойник: записывает пачки, которые ему передали."""

    batches: list[list[EmbeddedLoreChunk]] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs

    async def create_chunks(self, records: Sequence[EmbeddedLoreChunk]) -> Sequence[object]:
        """Запомнить пачку и сделать вид, что записал её."""
        RecordingRepository.batches.append(list(records))
        return list(records)


class FakeVectorStore:
    """Хранилище-двойник: создаёт коллекции и закрывается без сети."""

    instances: list[FakeVectorStore] = []

    def __init__(self, settings: object) -> None:
        self.settings = settings
        self.client = object()
        self.lore_collection = "lore_chunks"
        self.closed = False
        self.ensured = False
        FakeVectorStore.instances.append(self)

    async def ensure_collections(self) -> None:
        """Пометить коллекции готовыми."""
        self.ensured = True

    async def close(self) -> None:
        """Пометить хранилище закрытым."""
        self.closed = True


@pytest.fixture(autouse=True)
def _reset_doubles() -> None:
    """Очистить журналы двойников перед каждым тестом."""
    RecordingRepository.batches.clear()
    FakeVectorStore.instances.clear()


class TestParseArgs:
    def test_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["import_lore_csv"])

        arguments = import_lore_csv.parse_args()

        assert arguments.csv == import_lore_csv.DEFAULT_CSV
        assert arguments.batch_size == import_lore_csv.DEFAULT_BATCH_SIZE

    def test_reads_the_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            sys, "argv", ["import_lore_csv", "--csv", "export.csv", "--batch-size", "8"]
        )

        arguments = import_lore_csv.parse_args()

        assert arguments.csv == Path("export.csv")
        assert arguments.batch_size == 8


class TestReadRecords:
    def test_turns_a_row_into_a_chunk(self, tmp_path: Path) -> None:
        path = write_export(tmp_path / "export.csv", [build_row()])

        (record,) = import_lore_csv.read_records(path, dimensions=2)

        assert record.content == "NO CURE"
        assert record.source_type.value == "graffiti"
        assert record.topic.value == "graffiti"
        assert record.character_name == "Эллис"
        assert record.source_url == "https://example.test/wiki"
        assert record.embedding == [0.1, 0.2]

    def test_a_blank_character_is_stored_as_absent(self, tmp_path: Path) -> None:
        row = build_row()
        row["character_name"] = "   "
        path = write_export(tmp_path / "export.csv", [row])

        (record,) = import_lore_csv.read_records(path, dimensions=2)

        assert record.character_name is None

    def test_a_missing_source_url_becomes_an_empty_string(self, tmp_path: Path) -> None:
        row = build_row()
        row["source_url"] = ""
        path = write_export(tmp_path / "export.csv", [row])

        (record,) = import_lore_csv.read_records(path, dimensions=2)

        assert record.source_url == ""

    def test_a_dimension_mismatch_names_the_model_setting(self, tmp_path: Path) -> None:
        path = write_export(tmp_path / "export.csv", [build_row(embedding=(0.1, 0.2, 0.3))])

        with pytest.raises(ApplicationError, match="EMBEDDING_MODEL"):
            list(import_lore_csv.read_records(path, dimensions=2))


class TestBatches:
    def test_splits_the_stream_into_full_and_trailing_batches(self) -> None:
        records = [build_chunk(index) for index in range(5)]

        sizes = [len(batch) for batch in import_lore_csv.batches(records, size=2)]

        assert sizes == [2, 2, 1]

    def test_an_empty_stream_yields_nothing(self) -> None:
        assert list(import_lore_csv.batches([], size=2)) == []


class TestImportRecords:
    async def test_writes_every_batch_and_returns_the_total(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = write_export(tmp_path / "export.csv", [build_row() for _ in range(3)])
        settings = get_settings().model_copy(update={"embedding_dimensions": 2})
        monkeypatch.setattr(import_lore_csv, "VectorStore", FakeVectorStore)
        monkeypatch.setattr(import_lore_csv, "QdrantLoreChunkRepository", RecordingRepository)
        monkeypatch.setattr(import_lore_csv, "build_sparse_encoder", lambda settings: object())

        total = await import_lore_csv.import_records(settings, path, batch_size=2)

        store = FakeVectorStore.instances[0]
        assert total == 3
        assert store.ensured is True
        assert store.closed is True
        assert [len(batch) for batch in RecordingRepository.batches] == [2, 1]


class TestMain:
    def test_a_missing_export_stops_with_a_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            import_lore_csv,
            "parse_args",
            lambda: argparse.Namespace(csv=Path("absent.csv"), batch_size=2),
        )

        with pytest.raises(SystemExit, match="CSV not found"):
            import_lore_csv.main()

    def test_reports_how_many_records_were_written(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        path = tmp_path / "export.csv"
        path.write_text("", encoding="utf-8")
        settings = get_settings()

        async def fake_import(
            settings: object, csv_path: Path, batch_size: int
        ) -> int:
            return 7

        monkeypatch.setattr(
            import_lore_csv,
            "parse_args",
            lambda: argparse.Namespace(csv=path, batch_size=2),
        )
        monkeypatch.setattr(import_lore_csv, "get_settings", lambda: settings)
        monkeypatch.setattr(import_lore_csv, "import_records", fake_import)

        import_lore_csv.main()

        assert f"Imported 7 record(s) into {settings.lore_collection}" in capsys.readouterr().out


def build_chunk(index: int) -> EmbeddedLoreChunk:
    """Создать запись корпуса с уникальным хешем для проверки пачек."""
    return EmbeddedLoreChunk(
        content=f"record {index}",
        source_type="graffiti",
        topic="graffiti",
        title="Safe room",
        content_hash=f"{index:064x}",
        embedding=[0.1, 0.2],
    )
