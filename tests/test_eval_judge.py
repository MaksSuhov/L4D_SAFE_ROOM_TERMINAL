"""Тесты LLM-судьи, работающие против заглушки модели дополнений."""

from __future__ import annotations

import pytest

from app.evaluation.judge import (
    CORRECTNESS_SYSTEM_PROMPT,
    GROUNDEDNESS_SYSTEM_PROMPT,
    LLMJudge,
)
from app.evaluation.verdicts import CorrectnessVerdict, GroundednessVerdict
from app.exceptions import AIServiceError
from tests.fakes import FakeAIClient

GROUNDEDNESS_REPLY = '{"groundedness": 4, "on_topic": true, "comment": "по делу"}'
CORRECTNESS_REPLY = '{"correctness": 5, "comment": "по делу"}'


def judge_with(
    groundedness: str = GROUNDEDNESS_REPLY,
    correctness: str = CORRECTNESS_REPLY,
) -> tuple[LLMJudge, FakeAIClient]:
    """Собрать судью, модель которого отвечает заданными вердиктами по порядку."""
    model = FakeAIClient(completions=[groundedness, correctness])
    return LLMJudge(model), model


class TestJudge:
    async def test_parses_both_criteria(self) -> None:
        judge, _ = judge_with()

        score = await judge.evaluate(
            question="Кто такой Танк?",
            answer="Танк — мутант.",
            reference="Танк — особый заражённый.",
            context="Танк — особый заражённый.",
        )

        assert (score.correctness, score.groundedness, score.on_topic) == (5.0, 4.0, True)
        assert score.correctness_comment == "по делу"
        assert score.groundedness_comment == "по делу"

    async def test_each_call_names_its_verdict_schema(self) -> None:
        """Проверить, что схема уходит в порт, а не остаётся в разборе на месте.

        Именно схема делает ответ ограниченным на генерации; если судья просит
        свободный текст, провайдер вправе вернуть прозу, и её снова пришлось бы
        вырезать регексом.
        """
        judge, model = judge_with()

        await judge.evaluate(question="q", answer="a", reference="r", context="c")

        assert [call["schema"] for call in model.completion_calls] == [
            GroundednessVerdict,
            CorrectnessVerdict,
        ]

    async def test_clamps_scores_into_the_scale(self) -> None:
        """Проверить зажим на случай шлюза, который схему не соблюдает."""
        judge, _ = judge_with(
            groundedness='{"groundedness": 9, "on_topic": true, "comment": "ok"}',
            correctness='{"correctness": 0, "comment": "ok"}',
        )

        score = await judge.evaluate(question="q", answer="a", reference="r", context="c")

        assert score.groundedness == 5.0
        assert score.correctness == 1.0

    async def test_asks_both_calls_for_determinism(self) -> None:
        judge, model = judge_with()

        await judge.evaluate(question="q", answer="a", reference="r", context="c")

        assert [call["temperature"] for call in model.completion_calls] == [0.0, 0.0]

    async def test_uses_its_own_reply_budget(self) -> None:
        """Проверить, что судья просит свой потолок ответа, а не потолок чата.

        Рассуждающая модель тратит бюджет на размышления; общий потолок чата
        обрывает JSON посреди объекта, и обрыв выглядит как сбой кейса.
        """
        model = FakeAIClient(completions=[GROUNDEDNESS_REPLY, CORRECTNESS_REPLY])
        judge = LLMJudge(model, max_tokens=1500)

        await judge.evaluate(question="q", answer="a", reference="r", context="c")

        assert [call["max_tokens"] for call in model.completion_calls] == [1500, 1500]

    async def test_without_its_own_budget_falls_back_to_the_client(self) -> None:
        judge, model = judge_with()

        await judge.evaluate(question="q", answer="a", reference="r", context="c")

        assert [call["max_tokens"] for call in model.completion_calls] == [None, None]

    async def test_groundedness_sees_the_context_and_not_the_reference(self) -> None:
        """Проверить, что опора считается только по выдержкам.

        Эталон в этом запросе — утечка: судья начал бы сверять ответ не с тем,
        на чём он построен, и выдумка прошла бы там, где эталон молчит.
        """
        judge, model = judge_with()

        await judge.evaluate(
            question="Кто такой Танк?",
            answer="Мутант.",
            reference="ЭТАЛОННЫЙ ОТВЕТ",
            context="ВЫДЕРЖКА ИЗ АРХИВА",
        )

        request = str(model.completion_calls[0]["user_message"])
        assert model.completion_calls[0]["system_prompt"] == GROUNDEDNESS_SYSTEM_PROMPT
        assert "ВЫДЕРЖКА ИЗ АРХИВА" in request
        assert "ЭТАЛОННЫЙ ОТВЕТ" not in request

    async def test_correctness_sees_the_reference_and_not_the_context(self) -> None:
        judge, model = judge_with()

        await judge.evaluate(
            question="Кто такой Танк?",
            answer="Мутант.",
            reference="ЭТАЛОННЫЙ ОТВЕТ",
            context="ВЫДЕРЖКА ИЗ АРХИВА",
        )

        request = str(model.completion_calls[1]["user_message"])
        assert model.completion_calls[1]["system_prompt"] == CORRECTNESS_SYSTEM_PROMPT
        assert "ЭТАЛОННЫЙ ОТВЕТ" in request
        assert "ВЫДЕРЖКА ИЗ АРХИВА" not in request

    async def test_the_answer_is_placed_last_in_both_requests(self) -> None:
        """Проверить, что оцениваемый ответ идёт последним, а не первым.

        Слабая модель оценивает то, что лежит рядом с вопросом; когда ответ шёл
        первым, она нередко оценивала справку вместо него.
        """
        judge, model = judge_with()

        await judge.evaluate(
            question="q",
            answer="ОТВЕТ ТЕРМИНАЛА",
            reference="эталон",
            context="контекст",
        )

        for call in model.completion_calls:
            request = str(call["user_message"])
            assert request.rindex("ОТВЕТ ТЕРМИНАЛА") > request.rindex("Вопрос игрока")

    async def test_without_a_reference_correctness_is_not_measured(self) -> None:
        """Проверить, что у вопроса вне архива нет выдуманного балла сверки."""
        judge, model = judge_with()

        score = await judge.evaluate(question="q", answer="a", context="")

        assert score.correctness is None
        assert score.groundedness == 4.0
        assert len(model.completion_calls) == 1

    async def test_an_empty_answer_is_not_sent_to_the_model(self) -> None:
        """Проверить, что судья не спрашивает модель про пустой ответ.

        Спрошенная, она оценила бы справку рядом и выдала высокие баллы ни за что.
        """
        judge, model = judge_with(
            groundedness='{"groundedness": 5, "on_topic": true, "comment": "ok"}',
            correctness='{"correctness": 5, "comment": "ok"}',
        )

        score = await judge.evaluate(question="q", answer="", reference="эталон")

        assert (score.correctness, score.groundedness, score.on_topic) == (1.0, 1.0, False)
        assert model.completion_calls == []

    async def test_an_answer_without_any_words_is_not_sent_to_the_model(self) -> None:
        """Проверить, что ответ из одних знаков препинания — тоже пустой."""
        judge, model = judge_with()

        score = await judge.evaluate(question="q", answer="  ...  ", reference="эталон")

        assert score.correctness == 1.0
        assert model.completion_calls == []

    async def test_a_reply_without_json_is_rejected(self) -> None:
        """Проверить, что свободный текст без объекта — сбой, а не молчаливый прочерк."""
        judge, _ = judge_with(groundedness="Не могу оценить.")

        with pytest.raises(AIServiceError, match="GroundednessVerdict"):
            await judge.evaluate(question="q", answer="a", reference="r", context="c")

    async def test_a_reply_cut_off_mid_object_is_rejected(self) -> None:
        """Проверить живой случай: модель упёрлась в потолок токенов.

        Обрезанный объект не проходит схему, и это сбой судьи, а не провал
        ответа, поэтому его ловит стенд, а не разбор JSON.
        """
        judge, _ = judge_with(groundedness='{"groundedness": 4, "on_topic": true, "com')

        with pytest.raises(AIServiceError, match="GroundednessVerdict"):
            await judge.evaluate(question="q", answer="a", reference="r", context="c")

    async def test_prose_around_the_object_is_rejected(self) -> None:
        """Проверить, что окружённый прозой объект больше не вырезается.

        Схема обязывает провайдера вернуть чистый JSON; шлюз, который её
        проигнорировал, должен упасть громко, а не пройти через догадку о
        границах объекта.
        """
        judge, _ = judge_with(
            groundedness='Разбор:\n{"groundedness": 4, "on_topic": false}\nГотово.'
        )

        with pytest.raises(AIServiceError, match="GroundednessVerdict"):
            await judge.evaluate(question="q", answer="a", reference="r", context="c")

    async def test_a_non_numeric_score_is_rejected(self) -> None:
        judge, _ = judge_with(
            groundedness='{"groundedness": "хорошо", "on_topic": true, "comment": "ok"}'
        )

        with pytest.raises(AIServiceError, match="not a number"):
            await judge.evaluate(question="q", answer="a", context="c")

    async def test_a_missing_correctness_is_rejected(self) -> None:
        judge, _ = judge_with(correctness='{"comment": "ok"}')

        with pytest.raises(AIServiceError, match="correctness"):
            await judge.evaluate(question="q", answer="a", reference="r", context="c")

    async def test_a_string_false_is_read_as_false(self) -> None:
        """Проверить, что «false» не превращается в истину через ``bool``.

        Схема обычно даёт настоящий признак, но если шлюз вернул строку,
        Pydantic разбирает её по значению, а не по непустоте.
        """
        judge, _ = judge_with(
            groundedness='{"groundedness": 4, "on_topic": "false", "comment": "ok"}'
        )

        score = await judge.evaluate(question="q", answer="a", context="c")

        assert score.on_topic is False

    async def test_a_non_boolean_topic_flag_is_rejected(self) -> None:
        judge, _ = judge_with(
            groundedness='{"groundedness": 4, "on_topic": "может быть", "comment": "ok"}'
        )

        with pytest.raises(AIServiceError, match="on_topic"):
            await judge.evaluate(question="q", answer="a", context="c")
