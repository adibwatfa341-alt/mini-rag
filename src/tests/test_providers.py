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
        chat=Recorder(SimpleNamespace(text="ok", finish_reason="COMPLETE")),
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
    create = Recorder(SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="ok"))]))
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    provider.generate_text("first", temperature=0)
    provider.generate_text("second")

    assert [m["content"] for m in create.calls[1]["messages"]] == ["second"]
    assert create.calls[0]["temperature"] == 0


@pytest.mark.parametrize("content,answer", [
    ("<thought>[1] or [2]?</thought>Four books [1].", "Four books [1]."),
    ("<think>\nhm\n</think>\n\nFour [1].", "Four [1]."),
    ("<thought>cut off by the token lim", None),
    ("Use the <thought> tag [1].", "Use the <thought> tag [1]."),
    (None, None),
])
def test_openai_answer_has_no_thoughts(content, answer):
    provider = OpenAIProvider(api_key="test")
    provider.set_generation_model("m")
    create = Recorder(SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=content))]))
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert provider.generate_text("q") == (answer and (answer, False))


def test_an_answer_cut_by_the_token_limit_says_so(cohere):
    cohere.client.chat.response = SimpleNamespace(text="First, sec", finish_reason="MAX_TOKENS")
    assert cohere.generate_text("q") == ("First, sec", True)

    provider = OpenAIProvider(api_key="test", timeout=7)
    provider.set_generation_model("m")
    assert provider.client.timeout == 7
    create = Recorder(SimpleNamespace(choices=[
        SimpleNamespace(finish_reason="length", message=SimpleNamespace(content="First, sec"))]))
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert provider.generate_text("q") == ("First, sec", True)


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

    assert await db.get_existing_ids("c", [10, 11, 12]) == {10, 11}
    assert await db.get_existing_ids("missing", [10]) == set()

    found = await db.search_by_vector("c", [0, 1, 0.1], limit=1)
    assert (found[0].chunk_id, found[0].text, found[0].metadata) == (11, "b", {"page": 2})

    await db.delete_by_ids("c", [11])
    assert (await db.get_collection_info("c"))["record_count"] == 1
    await db.create_collection("c", 3, do_reset=True)
    assert (await db.get_collection_info("c"))["record_count"] == 0
    assert await db.search_by_vector("missing", [0, 1, 0], limit=1) == []
    await db.disconnect()


def test_local_model_reads_the_whole_text():
    """A fake model with a limit of 4 tokens, one token per word, that counts letters."""
    import numpy as np
    from tokenizers import Tokenizer, models as token_models, pre_tokenizers
    from stores.llm.providers import LocalEmbeddingProvider

    tokenizer = Tokenizer(token_models.WordLevel({"?": 0}, unk_token="?"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.enable_truncation(max_length=4)
    seen = []

    def embed(parts):
        seen.extend(parts)
        return [np.array([p.count("a"), p.count("z")]) / len(p.split()) for p in parts]

    provider = LocalEmbeddingProvider()
    provider.set_embedding_model("m", 2)
    provider._model = SimpleNamespace(embed=embed, model=SimpleNamespace(tokenizer=tokenizer))

    vectors = provider.embed_text(["a a a a z z", "a a"])
    assert seen == ["a a a a", "z z", "a a"]
    # The average (4/6, 2/6), brought to length 1 for the dot distance
    assert vectors[0] == pytest.approx([2 / 5 ** 0.5, 1 / 5 ** 0.5]) and vectors[1] == [1, 0]
