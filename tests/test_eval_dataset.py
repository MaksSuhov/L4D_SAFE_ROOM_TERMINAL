"""Тесты чтения датасета стенда: точные причины отказа на каждой строке."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.evaluation import build_case, load_cases
from app.exceptions import EvaluationError


class TestLoadCases:
    def test_a_missing_file_is_named(self, tmp_path: Path) -> None:
        with pytest.raises(EvaluationError, match="Dataset not found"):
            load_cases(tmp_path / "absent.jsonl")

    def test_invalid_json_names_the_line(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text('{"question": "Танк?"\n', encoding="utf-8")

        with pytest.raises(EvaluationError, match=":1: invalid JSON"):
            load_cases(path)

    def test_a_non_object_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text('["Танк?"]\n', encoding="utf-8")

        with pytest.raises(EvaluationError, match="expected a JSON object"):
            load_cases(path)

    def test_a_dataset_of_comments_and_blanks_is_empty(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text("# только заметка\n\n", encoding="utf-8")

        assert load_cases(path) == []


class TestBuildCase:
    def test_an_empty_question_is_rejected(self) -> None:
        with pytest.raises(EvaluationError, match="'question'"):
            build_case({"question": "   ", "character_id": 1}, where="test")

    @pytest.mark.parametrize("character_id", [None, 0, -1, "1", True])
    def test_a_bad_character_id_is_rejected(self, character_id: object) -> None:
        with pytest.raises(EvaluationError, match="'character_id'"):
            build_case(
                {"question": "Танк?", "character_id": character_id},
                where="test",
            )

    def test_a_refusal_must_not_expect_articles(self) -> None:
        with pytest.raises(EvaluationError, match="must not expect archive articles"):
            build_case(
                {
                    "question": "Что такое Left 4 Dead 3?",
                    "character_id": 1,
                    "expects": "refusal",
                    "expected_articles": ["Танк"],
                },
                where="test",
            )

    def test_a_text_field_must_be_a_list(self) -> None:
        with pytest.raises(EvaluationError, match="'tags' must be a list"):
            build_case(
                {
                    "question": "Танк?",
                    "character_id": 1,
                    "reference_answer": "Эталон.",
                    "tags": "tank",
                },
                where="test",
            )

    def test_a_number_is_not_a_list(self) -> None:
        with pytest.raises(EvaluationError, match="'tags' must be a list"):
            build_case(
                {
                    "question": "Танк?",
                    "character_id": 1,
                    "reference_answer": "Эталон.",
                    "tags": 5,
                },
                where="test",
            )

    def test_blank_entries_are_dropped_from_the_lists(self) -> None:
        case = build_case(
            {
                "question": "Танк?",
                "character_id": 1,
                "reference_answer": "Эталон.",
                "expected_articles": [" Танк ", "  ", ""],
                "required_facts": ["4000", " "],
                "tags": ["boss", ""],
            },
            where="test",
        )

        assert case.expected_articles == ("Танк",)
        assert case.required_facts == ("4000",)
        assert case.tags == ("boss",)
