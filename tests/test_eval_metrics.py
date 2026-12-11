"""Тесты чистых метрик: ни модели, ни базы, ни сети."""

from __future__ import annotations

import pytest

from app.evaluation.metrics import (
    canonical_article,
    fact_coverage,
    hearsay_attributed,
    refused,
    retrieval_score,
    stem,
    tokenize,
)


class TestTokenize:
    def test_lowercases_and_drops_punctuation(self) -> None:
        assert tokenize("Ведьма, ушла! 42.") == ["ведьма", "ушла", "42"]

    def test_keeps_cyrillic_and_latin(self) -> None:
        assert tokenize("Tank — Танк") == ["tank", "танк"]

    def test_folds_yo_into_ye(self) -> None:
        """Проверить, что «ё» и «е» — одна буква для сравнения."""
        assert tokenize("Фонарём") == ["фонарем"]

    def test_blank_text_has_no_tokens(self) -> None:
        assert tokenize("   ...   ") == []


class TestStem:
    def test_inflected_forms_share_a_stem(self) -> None:
        assert stem("танка") == stem("танку") == stem("танк")

    def test_a_short_word_is_left_alone(self) -> None:
        """Проверить, что короткое слово не усекается до пустоты."""
        assert stem("яд") == "яд"


class TestFactCoverage:
    def test_all_required_facts_found(self) -> None:
        coverage = fact_coverage("Танк швыряет камни.", ["Танк", "камни"])

        assert coverage.ratio == 1.0
        assert coverage.missing == ()

    def test_a_missing_fact_is_named(self) -> None:
        coverage = fact_coverage("Адреналин даёт 25 очков.", ["25", "15 секунд"])

        assert coverage.ratio == pytest.approx(0.5)
        assert coverage.missing == ("15 секунд",)

    def test_a_multiword_fact_matches_inside_a_sentence(self) -> None:
        """Проверить, что «15 секунд» находится в «на 15 секунд»."""
        coverage = fact_coverage("Адреналин ускоряет на 15 секунд.", ["15 секунд"])

        assert coverage.found == ("15 секунд",)

    def test_word_order_matters_for_a_multiword_fact(self) -> None:
        coverage = fact_coverage("Секунд 15 ускорения.", ["15 секунд"])

        assert coverage.found == ()

    def test_inflected_forms_still_match(self) -> None:
        """Проверить, что падеж не превращает найденный факт в пропущенный."""
        coverage = fact_coverage("Выпил аптечку и здоровье вернулось.", ["аптечк", "здоров"])

        assert coverage.ratio == 1.0

    def test_a_stem_that_kept_its_ending_still_matches(self) -> None:
        """Проверить, что «часа» находит факт «час», хотя стеммер его не урезал."""
        assert fact_coverage("Ускорение на два с половиной часа.", ["час"]).ratio == 1.0

    def test_a_number_is_matched_exactly(self) -> None:
        """Проверить, что «25» не находит «250»."""
        assert fact_coverage("Даёт 250 очков.", ["25"]).ratio == 0.0

    def test_no_required_facts_measure_nothing(self) -> None:
        coverage = fact_coverage("Любой ответ.", [])

        assert coverage.required == ()
        assert coverage.ratio == 0.0


class TestCanonicalArticle:
    def test_a_section_path_is_dropped(self) -> None:
        assert canonical_article("Танк › Базовые стратегии") == "танк"

    def test_a_bare_title_is_normalised(self) -> None:
        assert canonical_article("Уровни сложности") == "уровни сложности"


class TestRetrievalScore:
    def test_a_section_title_counts_as_the_article(self) -> None:
        score = retrieval_score(["Танк"], ["Танк › Базовые стратегии"])

        assert score.recall_at_3 == 1.0
        assert score.recall_at_5 == 1.0
        assert score.full_hit == 1.0

    def test_canonical_names_are_compared_exactly(self) -> None:
        """Проверить, что «Танк» не считается найденным по статье «Танкист»."""
        score = retrieval_score(["Танк"], ["Танкист › Обзор"])

        assert score.recall_at_3 == 0.0
        assert score.full_hit == 0.0

    def test_recall_at_five_sees_what_recall_at_three_does_not(self) -> None:
        found = [
            "Курильщик › Обзор",
            "Охотник › Обзор",
            "Толстяк › Обзор",
            "Громила › Обзор",
            "Танк › Обзор",
        ]

        score = retrieval_score(["Танк"], found)

        assert score.recall_at_3 == 0.0
        assert score.recall_at_5 == 1.0
        assert score.full_hit == 1.0

    def test_two_expected_articles_split_the_recall(self) -> None:
        score = retrieval_score(
            ["Громила", "Танк"],
            ["Громила › Обзор", "Курильщик › Обзор"],
        )

        assert score.recall_at_3 == pytest.approx(0.5)
        assert score.full_hit == 0.0

    def test_repeated_fragments_count_as_one_article(self) -> None:
        score = retrieval_score(
            ["Танк"],
            ["Танк › Разное", "Танк › Базовые стратегии"],
        )

        assert score.recall_at_3 == 1.0
        assert score.full_hit == 1.0

    def test_no_expected_articles_measure_nothing(self) -> None:
        score = retrieval_score([], ["Танк › Обзор"])

        assert score.recall_at_3 == 0.0
        assert score.recall_at_5 == 0.0
        assert score.full_hit == 0.0


class TestRefusal:
    def test_an_explicit_absence_is_a_refusal(self) -> None:
        assert refused("В архиве об этом ничего нет.") is True

    def test_colloquial_refusal_counts(self) -> None:
        assert refused("Понятия не имею, о чём ты.") is True

    def test_a_normal_answer_is_not_a_refusal(self) -> None:
        assert refused("Танк швыряет камни и медленно разворачивается.") is False


class TestHearsay:
    def test_a_wall_inscription_is_named(self) -> None:
        assert hearsay_attributed("На стене в парке кто-то написал про танка.") is True

    def test_rumour_wording_counts(self) -> None:
        assert hearsay_attributed("По слухам, военные поймали танка.") is True

    def test_a_plain_claim_is_not_attributed(self) -> None:
        assert hearsay_attributed("АЧС поймали живого танка.") is False
