"""Тесты адаптера провайдера: батчинг, порядок, запасной путь перевода.

Адаптер общается с :class:`~tests.provider_server.ProviderServer`, локальной
заглушкой, говорящей на сетевом формате OpenAI, поэтому тела запросов
проверяются по-настоящему, без сети и ключа API.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings
from app.exceptions import AIServiceError
from app.services import OpenAIClient
from tests.provider_server import ProviderServer


class Verdict(BaseModel):
    """Схема для проверки структурного вывода в тестах адаптера."""

    model_config = ConfigDict(extra="forbid")

    score: int = Field(ge=1, le=5)
    note: str


def build_client(server: ProviderServer, **overrides: Any) -> OpenAIClient:
    """Направить адаптер на заглушку, переопределив настройки, важные для теста."""
    settings = Settings(
        ai_api_key="sk-test",
        ai_base_url=server.base_url,
        embedding_dimensions=overrides.pop("embedding_dimensions", 3),
        ingestion_batch_size=overrides.pop("ingestion_batch_size", 2),
        translation_batch_size=overrides.pop("translation_batch_size", 2),
        chat_max_tokens=overrides.pop("chat_max_tokens", 32),
        **overrides,
    )
    return OpenAIClient(settings)


class TestEmbeddings:
    async def test_splits_the_work_into_batches(self) -> None:
        with ProviderServer() as server:
            client = build_client(server)

            vectors = await client.get_embeddings(["a", "b", "c", "d", "e"])

            assert len(vectors) == 5
            batch_sizes = [
                len(request["payload"]["input"]) for request in server.embedding_requests()
            ]
            assert batch_sizes == [2, 2, 1]
            await client.aclose()

    async def test_restores_the_requested_order(self) -> None:
        """Проверить, что запрошенный порядок восстанавливается, хотя API может ответить
        не по порядку и сбрасывает индекс на каждом батче.
        """
        with ProviderServer() as server:
            client = build_client(server)

            vectors = await client.get_embeddings(["a", "b", "c"])

            assert [vector[0] for vector in vectors] == [97.0, 98.0, 99.0]
            await client.aclose()

    async def test_single_text_still_goes_through_the_batch_path(self) -> None:
        with ProviderServer() as server:
            client = build_client(server)

            vector = await client.get_embedding("hello")

            assert vector[0] == float(ord("h"))
            assert len(server.embedding_requests()) == 1
            await client.aclose()

    async def test_no_texts_means_no_request(self) -> None:
        with ProviderServer() as server:
            client = build_client(server)

            assert await client.get_embeddings([]) == []
            assert server.embedding_requests() == []
            await client.aclose()

    async def test_a_short_batch_is_rejected(self) -> None:
        """Проверить, что нехватка векторов громко падает, а не сдвигает корпус."""
        with ProviderServer(drop_last_embedding=True) as server:
            client = build_client(server)

            with pytest.raises(AIServiceError, match="for a batch of"):
                await client.get_embeddings(["a", "b"])
            await client.aclose()

    async def test_a_surprise_vector_width_is_rejected(self) -> None:
        with ProviderServer(embedding_dimensions=7) as server:
            client = build_client(server, embedding_dimensions=3)

            with pytest.raises(AIServiceError, match="dimensions"):
                await client.get_embedding("hello")
            await client.aclose()


class TestTranslation:
    async def test_translates_every_batch(self) -> None:
        with ProviderServer(chat_replies=['["один", "два"]', '["три"]']) as server:
            client = build_client(server)

            translations = await client.translate_texts(["one", "two", "three"])

            assert translations == ["один", "два", "три"]
            assert len(server.chat_requests()) == 2
            await client.aclose()

    async def test_translation_is_deterministic(self) -> None:
        with ProviderServer(chat_replies=['["один"]']) as server:
            client = build_client(server)

            await client.translate_texts(["one"])

            assert server.chat_requests()[0]["payload"]["temperature"] == 0.0
            await client.aclose()

    async def test_tolerates_prose_around_the_json_array(self) -> None:
        with ProviderServer(chat_replies=['Вот перевод:\n["один"]\nГотово.']) as server:
            client = build_client(server)

            assert await client.translate_texts(["one"]) == ["один"]
            await client.aclose()

    async def test_a_malformed_batch_falls_back_to_single_texts(self) -> None:
        """Проверить, что корпус не теряется, если один батч вернулся испорченным."""
        with ProviderServer(chat_replies=['["один"]', '["один"]', '["два"]']) as server:
            client = build_client(server)

            assert await client.translate_texts(["one", "two"]) == ["один", "два"]
            await client.aclose()

    async def test_a_failed_text_keeps_its_original_wording(self) -> None:
        with ProviderServer(chat_replies=["not json at all", "not json either"]) as server:
            client = build_client(server)

            assert await client.translate_texts(["one", "two"]) == ["one", "two"]
            await client.aclose()

    async def test_no_texts_means_no_request(self) -> None:
        with ProviderServer() as server:
            client = build_client(server)

            assert await client.translate_texts([]) == []
            assert server.chat_requests() == []
            await client.aclose()


class TestStreaming:
    async def test_collects_the_fragments_of_a_stream(self) -> None:
        with ProviderServer(stream_replies=["Танк — мутант"]) as server:
            client = build_client(server)

            fragments = [fragment async for fragment in client.stream_response("s", "c", "q")]

            assert "".join(fragments) == "Танк — мутант"
            await client.aclose()

    async def test_a_stream_without_content_is_an_error(self) -> None:
        """Проверить, что пустой поток падает, а не выдаёт пустой ответ.

        Так провайдер отвечает при сбое; молча принять это за ответ значило бы
        отдать игроку пустоту и записать её в стенд как настоящий ответ.
        """
        with ProviderServer(stream_replies=[""]) as server:
            client = build_client(server)

            with pytest.raises(AIServiceError, match="no content"):
                async for _ in client.stream_response("s", "c", "q"):
                    pass
            await client.aclose()

    async def test_the_temperature_override_reaches_the_provider(self) -> None:
        with ProviderServer(stream_replies=["ок"]) as server:
            client = build_client(server)

            async for _ in client.stream_response("s", "c", "q", temperature=0.0):
                pass

            assert server.chat_requests()[-1]["payload"]["temperature"] == 0.0
            await client.aclose()


class TestStructuredCompletion:
    async def test_sends_the_schema_as_a_strict_response_format(self) -> None:
        """Проверить, что схема уходит провайдеру, а не только проверяет ответ.

        ``strict`` требует обязательных полей и запрета лишних — поэтому схема
        и ограничивает генерацию, вместо того чтобы ловить прозу после неё.
        """
        with ProviderServer(chat_replies=['{"score": 4, "note": "ок"}']) as server:
            client = build_client(server)

            verdict = await client.complete_structured("s", "q", Verdict)

            assert verdict == Verdict(score=4, note="ок")
            response_format = server.chat_requests()[-1]["payload"]["response_format"]
            assert response_format["type"] == "json_schema"
            assert response_format["json_schema"]["name"] == "Verdict"
            assert response_format["json_schema"]["strict"] is True
            schema = response_format["json_schema"]["schema"]
            assert schema["properties"]["score"]["minimum"] == 1
            assert schema["properties"]["score"]["maximum"] == 5
            assert schema["additionalProperties"] is False
            await client.aclose()

    async def test_a_reply_that_breaks_the_schema_is_an_error(self) -> None:
        """Проверить, что шлюз, проигнорировавший схему, не проходит молча."""
        with ProviderServer(chat_replies=['{"score": "нет", "note": "ок"}']) as server:
            client = build_client(server)

            with pytest.raises(AIServiceError, match="Verdict"):
                await client.complete_structured("s", "q", Verdict)
            await client.aclose()

    async def test_prose_around_the_object_is_an_error(self) -> None:
        """Проверить, что вырезать объект из прозы больше некому и не нужно."""
        with ProviderServer(chat_replies=['Вот разбор:\n{"score": 4, "note": "ок"}']) as server:
            client = build_client(server)

            with pytest.raises(AIServiceError, match="Verdict"):
                await client.complete_structured("s", "q", Verdict)
            await client.aclose()

    async def test_a_structured_call_can_raise_its_own_budget(self) -> None:
        with ProviderServer(chat_replies=['{"score": 4, "note": "ок"}']) as server:
            client = build_client(server)

            await client.complete_structured("s", "q", Verdict, max_tokens=1500)

            assert server.chat_requests()[-1]["payload"]["max_tokens"] == 1500
            await client.aclose()

    async def test_an_empty_message_is_an_error(self) -> None:
        with ProviderServer(chat_replies=[""]) as server:
            client = build_client(server)

            with pytest.raises(AIServiceError, match="empty message"):
                await client.complete_structured("s", "q", Verdict)
            await client.aclose()


class TestProviderQuirks:
    async def test_qwen_gets_the_thinking_switch(self) -> None:
        """Проверить, что Qwen получает переменную шаблона, отключающую рассуждения."""
        with ProviderServer(stream_replies=["ок"]) as server:
            client = build_client(server, chat_model="qwen/qwen3.7-flash")

            async for _ in client.stream_response("s", "c", "q"):
                pass

            payload = server.chat_requests()[-1]["payload"]
            assert payload["chat_template_kwargs"] == {"enable_thinking": False}
            await client.aclose()

    async def test_a_single_completion_can_raise_its_own_budget(self) -> None:
        """Проверить, что судья просит свой потолок, а не потолок чата."""
        with ProviderServer(chat_replies=['{"ok": true}']) as server:
            client = build_client(server)

            await client.complete("s", "q", max_tokens=1500)

            assert server.chat_requests()[-1]["payload"]["max_tokens"] == 1500
            await client.aclose()

    async def test_a_completion_without_an_override_keeps_the_chat_budget(self) -> None:
        with ProviderServer(chat_replies=['{"ok": true}']) as server:
            client = build_client(server)

            await client.complete("s", "q")

            assert server.chat_requests()[-1]["payload"]["max_tokens"] == 32
            await client.aclose()

    async def test_other_families_do_not_get_the_qwen_switch(self) -> None:
        """Проверить, что чужой модели не уходит поле, которого она не знает.

        Строгие OpenAI-совместимые шлюзы отвечают на него 400, поэтому судья из
        другого семейства должен обходиться без Qwen-переменной.
        """
        with ProviderServer(chat_replies=['{"ok": true}']) as server:
            client = build_client(server, chat_model="anthropic/claude-haiku-5.5")

            assert await client.complete("s", "q") == '{"ok": true}'
            assert "chat_template_kwargs" not in server.chat_requests()[-1]["payload"]
            await client.aclose()
