from types import SimpleNamespace

import pytest

from helpers.config import Settings
from stores.llm.LLMEnums import DocumentTypeEnum
from stores.llm.providers import CoHereProvider, OpenAIProvider
from stores.vectordb.providers import QdrantDBProvider


class Recorder:
    def __init__(self, response):
        self.response, self.calls = response, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


@pytest.fixture
def cohere():
    provider = CoHereProvider(api_key="test", default_input_max_characters=20)
    provider.set_embedding_model("m", 2)
    provider.set_generation_model("m")
    provider.client = SimpleNamespace(
        embed=Recorder(SimpleNamespace(embeddings=SimpleNamespace(float=[[0.1, 0.2]]))),
        chat=Recorder(SimpleNamespace(text="ok")),
    )
    return provider


@pytest.mark.parametrize("kind,expected", [
    (DocumentTypeEnum.QUERY, "search_query"), (DocumentTypeEnum.DOCUMENT, "search_document"),
])
def test_cohere_embeds_questions_as_questions(cohere, kind, expected):
    cohere.embed_text("text", document_type=kind.value)
    assert cohere.client.embed.calls[0]["input_type"] == expected


def test_cohere_prompt_keeps_the_question_at_its_end(cohere):
    cohere.generate_text("documents " * 20 + "QUESTION", chat_history=[cohere.construct_prompt("s", "SYSTEM")])
    call = cohere.client.chat.calls[0]
    assert call["message"].endswith("QUESTION")
    assert call["chat_history"] == [{"role": "SYSTEM", "message": "s"}]


def test_openai_does_not_leak_history_between_calls():
    provider = OpenAIProvider(api_key="test")
    provider.set_generation_model("m")
    create = Recorder(SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]))
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    provider.generate_text("first", temperature=0)
    provider.generate_text("second")

    assert [m["content"] for m in create.calls[1]["messages"]] == ["second"]
    assert create.calls[0]["temperature"] == 0


def test_empty_setting_falls_back_to_the_default(monkeypatch):
    for name in ("USERNAME", "PASSWORD", "HOST", "MAIN_DATABASE"):
        monkeypatch.setenv(f"POSTGRES_{name}", "x")
    monkeypatch.setenv("POSTGRES_PORT", "1")
    monkeypatch.setenv("VECTOR_DB_PGVEC_INDEX_THRESHOLD", "")
    assert Settings(_env_file=None).VECTOR_DB_PGVEC_INDEX_THRESHOLD == 100


async def test_qdrant_stores_searches_replaces_and_deletes(tmp_path):
    db = QdrantDBProvider(db_client=str(tmp_path), distance_method="cosine")
    await db.connect()
    assert await db.create_collection("c", 3)
    assert not await db.create_collection("c", 3)

    for _ in range(2):  # the second round must replace, not duplicate
        assert await db.insert_many("c", ["a", "b"], [[1, 0, 0], [0, 1, 0]],
                                    [{"page": 1}, {"page": 2}], [10, 11])
    assert (await db.get_collection_info("c"))["record_count"] == 2

    found = await db.search_by_vector("c", [0, 1, 0.1], limit=1)
    assert (found[0].chunk_id, found[0].text, found[0].metadata) == (11, "b", {"page": 2})

    await db.delete_by_ids("c", [11])
    assert (await db.get_collection_info("c"))["record_count"] == 1
    await db.create_collection("c", 3, do_reset=True)
    assert (await db.get_collection_info("c"))["record_count"] == 0
    assert await db.search_by_vector("missing", [0, 1, 0], limit=1) == []
    await db.disconnect()
