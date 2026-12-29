"""Which question gets which stored answer.

The cache served the nearest neighbour of a question above a similarity threshold, and
no threshold separates the right neighbour from the wrong one. "...over $500?" is nearer
to "...under $500?" than most rephrasings of one question are to each other, and to an
embedder that does not know Thai, different questions in it are one and the same. So
only the same text gets the answer.

Against Qdrant's own client in its in-memory mode: which entry a lookup finds is decided
there, and a double would only repeat what this file believes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson
import pytest
from qdrant_client import AsyncQdrantClient, models

from ragorc.cache import semantic
from ragorc.cache.semantic import SemanticCache, scope_key
from ragorc.core.models import Answer, Chunk, Document, Query, RetrievalResult, ScoredChunk
from ragorc.core.settings import Settings
from ragorc.generate.answer import AnswerGenerator
from ragorc.index.pipeline import IngestPipeline, IngestReport
from ragorc.pipeline.builder import RAGPipeline
from ragorc.server.app import RagService
from ragorc.server.schemas import DeleteRequest, PipelineName, QueryRequest, QueryResponse
from tests.fakes import BilledLLM, FakeVectorStore, StubEmbedder

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

QUESTION = "Who approves expenses over $500?"
ANSWER = {"text": "The CFO approves them."}


def _cache(client: Any = None, **kwargs: Any) -> SemanticCache:
    settings = Settings(cache={"semantic_ttl_s": 3600.0})
    return SemanticCache(
        client=client or AsyncQdrantClient(":memory:"), settings=settings, **kwargs
    )


async def _entries(cache: SemanticCache) -> int:
    return (await cache._client.count(cache.collection)).count


# ---------------------------------------------------------------------------
# The same question, and nothing like it
# ---------------------------------------------------------------------------
async def test_the_same_question_gets_the_stored_answer() -> None:
    cache = _cache()
    await cache.set(QUESTION, ANSWER, tenant_id="acme", scope="s")

    hit = await cache.get(QUESTION, tenant_id="acme", scope="s")

    assert hit is not None
    assert hit.answer == ANSWER
    assert cache.stats() == {"tier": "semantic", "hits": 1, "misses": 0, "hit_rate": 1.0}


@pytest.mark.parametrize(
    ("asked", "other"),
    [
        (QUESTION, "Who approves expenses under $500?"),
        ("Is the warehouse in Hanoi open?", "Is the warehouse in Hanoi open"),
        ("ร้านเปิดกี่โมง", "ร้านปิดกี่โมง"),
        ("退款需要多长时间", "谁批准超过五百美元的费用"),
    ],
)
async def test_another_question_does_not(asked: str, other: str) -> None:
    cache = _cache()
    await cache.set(asked, ANSWER)

    assert await cache.get(other) is None
    assert await cache.get(asked) is not None


async def test_a_question_is_the_same_only_for_the_same_tenant_and_scope() -> None:
    legal, hr = scope_key({"dept": "legal"}, 5), scope_key({"dept": "hr"}, 5)
    cache = _cache()
    await cache.set(QUESTION, ANSWER, tenant_id="acme", scope=legal)

    assert await cache.get(QUESTION, tenant_id="globex", scope=legal) is None
    assert await cache.get(QUESTION, tenant_id=None, scope=legal) is None
    assert await cache.get(QUESTION, tenant_id="acme", scope=hr) is None
    assert await cache.get(QUESTION, tenant_id="acme") is None
    assert await cache.get(QUESTION, tenant_id="acme", scope=legal) is not None


async def test_two_kinds_of_answers_do_not_meet_in_one_collection() -> None:
    """The HTTP service stores its response and the library its answer. Each found the
    other's: the library read a response as an answer without text, and called it
    grounded."""
    client = AsyncQdrantClient(":memory:")
    http, library = _cache(client, kind="http"), _cache(client, kind="library")
    await http.set(QUESTION, {"answer": "The CFO."}, tenant_id="acme", scope="s")

    assert await library.get(QUESTION, tenant_id="acme", scope="s") is None

    await library.set(QUESTION, {"text": "The CFO."}, tenant_id="acme", scope="s")

    for cache, stored in ((http, {"answer": "The CFO."}), (library, {"text": "The CFO."})):
        hit = await cache.get(QUESTION, tenant_id="acme", scope="s")
        assert hit is not None
        assert hit.answer == stored


async def test_correcting_a_document_removes_both_kinds() -> None:
    client = AsyncQdrantClient(":memory:")
    http, library = _cache(client, kind="http"), _cache(client, kind="library")
    for cache in (http, library):
        await cache.set(QUESTION, ANSWER, tenant_id="acme", document_ids=["policy", "faq"])
        await cache.set("What about lunch?", ANSWER, tenant_id="acme", document_ids=["lunch"])

    await library.invalidate(["policy"], tenant_id="acme")

    for cache in (http, library):
        assert await cache.get(QUESTION, tenant_id="acme") is None
        assert await cache.get("What about lunch?", tenant_id="acme") is not None


async def test_every_field_that_a_deletion_filters_by_has_an_index() -> None:
    """A server in strict mode refuses the deletion without one. The answers would be
    served all the same, corrected document or not."""
    cache = _cache()
    client = cache._client
    indexed: set[str] = set()
    filtered: set[str] = set()
    delete = client.delete

    async def index(*, field_name: str, **kwargs: Any) -> None:
        indexed.add(field_name)

    async def recorded(*, points_selector: Any, **kwargs: Any) -> Any:
        filtered.update(condition.key for condition in points_selector.filter.must)
        return await delete(points_selector=points_selector, **kwargs)

    client.create_payload_index, client.delete = index, recorded
    await cache.set(QUESTION, ANSWER, tenant_id="acme", document_ids=["policy"])
    await cache.invalidate(["policy"], tenant_id="acme")

    assert filtered == {"ts", "document_ids", "tenant_id"}
    assert indexed >= filtered


def test_a_caller_that_still_passes_an_embedder_is_told() -> None:
    """In the first position it would have been taken for something else."""
    with pytest.raises(TypeError):
        SemanticCache(StubEmbedder())  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Age
# ---------------------------------------------------------------------------
class _Clock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def time(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(semantic, "time", clock)
    return clock


async def test_an_expired_answer_is_not_served_and_then_deleted(clock: _Clock) -> None:
    """It was only skipped. Every question ever asked stayed in the collection, with
    whatever somebody had typed into it."""
    cache = _cache()
    await cache.set(QUESTION, ANSWER)
    clock.now += 3601

    assert await cache.get(QUESTION) is None
    assert await _entries(cache) == 1

    await cache.set("What about lunch?", ANSWER)

    assert await _entries(cache) == 1
    assert await cache.get("What about lunch?") is not None


async def test_the_deletion_does_not_run_with_every_answer(clock: _Clock) -> None:
    cache = _cache()
    await cache._ensure()
    deletions: list[float] = []
    delete = cache._client.delete

    async def counting(**kwargs: Any) -> Any:
        deletions.append(clock.now)
        return await delete(**kwargs)

    cache._client.delete = counting
    for minutes in range(0, 180, 10):
        clock.now = 1_800_000_000.0 + minutes * 60
        await cache.set(f"question {minutes}", ANSWER)

    assert len(deletions) == 3


async def test_an_answer_is_stored_even_if_the_deletion_fails() -> None:
    cache = _cache()
    await cache._ensure()

    async def failing(**kwargs: Any) -> Any:
        raise RuntimeError("no index for ts")

    cache._client.delete = failing
    await cache.set(QUESTION, ANSWER)

    assert await cache.get(QUESTION) is not None


async def test_a_collection_of_the_version_before_goes_on_working(clock: _Clock) -> None:
    """Its points have a vector and another id. They must not be served, because they
    answered whatever was near, and go when they are old enough."""
    client = AsyncQdrantClient(":memory:")
    cache = _cache(client)
    await client.create_collection(
        cache.collection,
        vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
    )
    old = {"question": QUESTION, "answer": '{"text": "wrong"}', "ts": clock.now}
    await client.upsert(
        cache.collection, points=[models.PointStruct(id=7, vector=[0.1] * 384, payload=old)]
    )

    assert await cache.get(QUESTION) is None

    clock.now += 3601
    await cache.set(QUESTION, ANSWER)

    hit = await cache.get(QUESTION)
    assert hit is not None
    assert hit.answer == ANSWER
    assert await _entries(cache) == 1


# ---------------------------------------------------------------------------
# The HTTP service over the library, on one collection
# ---------------------------------------------------------------------------
ASKED = "How long do refunds take?"


class _Corpus:
    name = "corpus"

    async def retrieve_detailed(self, query: Query, **kw: Any) -> RetrievalResult:
        chunk = Chunk(id="c1", content="refunds take 30 days", document_id="policy")
        return RetrievalResult(chunks=[ScoredChunk(chunk=chunk, score=1.0)])

    async def retrieve(self, query: Query, **kw: Any) -> list[ScoredChunk]:
        return (await self.retrieve_detailed(query, **kw)).chunks


class _Stack:
    """Both on fakes, except for the cache that they share."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, audit_log: Path) -> None:
        self.client = AsyncQdrantClient(":memory:")
        monkeypatch.setattr("ragorc.stores.qdrant.client.build_client", lambda s: self.client)
        self.audit_log = audit_log
        settings = Settings(
            llm={"api_key": "k"},
            embedding={"dense_dimension": 32},
            generation={"check_groundedness": False},
            security={
                "enforce_tenant_isolation": False,
                "enable_pii_redaction": True,
                "audit_log_path": str(audit_log),
            },
        )
        self.llm = BilledLLM(text="Refunds take 30 days [1].")
        self.library = RAGPipeline(
            settings=settings,
            llm=self.llm,
            dense_embedder=StubEmbedder(dimension=32),
            vector_store=FakeVectorStore(),
            retriever=_Corpus(),
            generator=AnswerGenerator(self.llm, settings),
        )
        self.service = RagService(settings)
        self.service.engine, self.service.orchestrated = self.library, True
        self.service.linear.ingest_pipeline = IngestPipeline(settings=settings)
        self.service._attach_semantic_cache()

    async def over_http(self, question: str = ASKED) -> QueryResponse:
        return await self.service.query(
            QueryRequest(question=question, top_k=5, pipeline=PipelineName.NAIVE)
        )

    async def from_the_library(self, question: str = ASKED) -> Answer:
        return await self.library.query(question, top_k=5, pipeline="naive")

    async def entries(self) -> list[dict[str, Any]]:
        points, _next = await self.client.scroll("ragorc_semantic_cache", limit=100)
        return [point.payload for point in points]

    def audited(self) -> list[dict[str, Any]]:
        return [orjson.loads(line) for line in self.audit_log.read_text().splitlines()]


@pytest.fixture
def stack(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Stack:
    return _Stack(monkeypatch, tmp_path / "audit.jsonl")


async def test_the_library_does_not_read_what_the_service_stored(stack: _Stack) -> None:
    """It took the response for its own answer: no text, and grounded."""
    await stack.over_http()

    answer = await stack.from_the_library()

    assert answer.text == "Refunds take 30 days [1]."
    assert answer.metadata["cache"] == {"tier": "semantic"}


async def test_a_stored_answer_goes_back_with_the_question_of_who_asks(stack: _Stack) -> None:
    await stack.over_http()
    calls = stack.llm.call_count

    response = await stack.over_http("How long  do\trefunds take?")

    assert stack.llm.call_count == calls
    assert response.cached
    assert response.answer == "Refunds take 30 days [1]."
    assert response.question == "How long  do\trefunds take?"
    assert response.metadata["cache"] == {"tier": "semantic"}


async def test_the_library_knows_a_question_by_its_cleaned_text_too(stack: _Stack) -> None:
    await stack.from_the_library()
    calls = stack.llm.call_count

    answer = await stack.from_the_library("How long  do\trefunds take?")

    assert stack.llm.call_count == calls
    assert answer.text == "Refunds take 30 days [1]."


async def test_a_stored_answer_is_not_billed_again(stack: _Stack) -> None:
    """The bill of the first run was stored with it, and counted with every hit."""
    first = await stack.over_http()
    again, answer = await stack.over_http(), await stack.from_the_library()

    assert first.usage.calls == first.metadata["cost"]["calls"] == 1
    assert again.usage.calls == again.metadata["cost"]["calls"] == 0
    assert answer.usage.calls == answer.metadata["cost"]["calls"] == 0


async def test_the_cache_does_not_keep_what_redaction_removed(stack: _Stack) -> None:
    question = "How long does the refund of ada@example.com take?"
    await stack.over_http(question)
    await stack.from_the_library(question)

    entries = await stack.entries()
    assert len(entries) == 2
    assert "ada@" not in str(entries)


async def test_a_deleted_document_takes_its_answers_along(stack: _Stack) -> None:
    """The entry of the service did not say what its answer was made of, so it was
    served for the rest of its hour."""
    await stack.over_http()

    await stack.service.delete(DeleteRequest(document_ids=["policy"]))

    assert await stack.entries() == []
    assert not (await stack.over_http()).cached


async def test_what_the_library_had_stored_is_not_stored_again(stack: _Stack) -> None:
    """As new, it would have outlived its hour, and nothing would have said that it was
    not computed."""
    await stack.from_the_library()
    before = len(stack.audited())

    response = await stack.over_http()

    assert response.cached
    assert len(await stack.entries()) == 1
    answers = [line for line in stack.audited()[before:] if line["action"] == "answer"]
    assert [line["cached"] for line in answers] == [True, True]


async def test_a_stored_answer_is_audited(stack: _Stack) -> None:
    """Only the question was. The answer went out without a line."""
    await stack.over_http()
    before = len(stack.audited())
    await stack.over_http()
    await stack.from_the_library()

    http_query, http_answer, query, answer = stack.audited()[before:]
    assert (http_query["action"], query["action"]) == ("query", "query")
    for line in (http_answer, answer):
        assert line["action"] == "answer"
        assert line["cached"] is True
        assert line["cost_usd"] == 0.0


async def test_the_service_without_the_library_forgets_too(stack: _Stack) -> None:
    """Its own ingest replaces documents, and did not know that there was a cache."""
    await stack.over_http()

    corrected = Document(id="policy", content="7 days", source="policy.md")
    await stack.service.linear.ingest_pipeline._purge([corrected], IngestReport())

    assert await stack.entries() == []
