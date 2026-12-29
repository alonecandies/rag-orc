"""What the answer is not allowed to carry out, on both paths.

``ragorc/validate/output.py`` opened by promising three checks, the third being
"the answer must not contain PII that was redacted upstream, or the delimiters of
our own prompt scaffolding". Only the scaffolding half existed, and it only
*detected*: ``report.scaffold_leak`` was set, read by nothing, absent from
``answer.metadata["validation"]``, and the markup went to the reader unchanged.
``grep -ci pii`` on that module returned 1 — the docstring.

The PII half had a worse shape than simply missing. ``PIIRedactor`` ran on the
inbound *question* and nowhere else, so ``enable_pii_redaction`` scrubbed the text
the caller wrote — who already knows what is in it — and not the answer, which is
assembled from retrieved documents and is where the corpus's personal data
actually lives.

Streaming skipped all of it. The docstrings justify that with "groundedness can
only be judged once the answer is complete", which is true of groundedness and
not of a regex over emitted text.
"""

from __future__ import annotations

import random
from dataclasses import asdict
from ipaddress import IPv4Address
from pathlib import PurePosixPath
from typing import Any

import pytest

from ragorc.core.models import Answer, Chunk, Citation, RetrievalSource, ScoredChunk
from ragorc.core.settings import Settings
from ragorc.pipeline.graphs import GRAPHS
from ragorc.security.pii import _DETECTORS, PIIRedactor
from ragorc.validate.input import QueryValidator
from ragorc.validate.output import _STREAM_TAIL, AnswerValidator
from tests.fakes import StubEmbedder, StubReranker


def _settings(*, pii: bool = True) -> Settings:
    return Settings(
        llm={"api_key": "k"},
        security={
            "enable_pii_redaction": pii,
            "pii_action": "redact",
            "pii_hash_secret": "s" * 32,  # for the tests that switch to `hash`
            # Not a tenancy test; these queries carry no tenant and the
            # library fails closed by default. Inherited from the developer's
            # .env until conftest stopped reading it.
            "enforce_tenant_isolation": False,
        },
        generation={"cite_sources": False},
    )


def _chunks(n: int = 2) -> list[ScoredChunk]:
    return [
        ScoredChunk(
            chunk=Chunk(
                id=f"c{i}", content=f"passage {i} about refunds and delivery", document_id="d"
            ),
            score=1.0,
            source=RetrievalSource.DENSE,
            rank=i,
        )
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# The complete answer
# ---------------------------------------------------------------------------
def test_personal_data_does_not_leave_in_the_answer() -> None:
    """The check the module docstring promised and did not implement."""
    answer = Answer(text="Contact the owner at ada@example.com for the refund [1].")

    report = AnswerValidator(_settings()).validate(answer, _chunks())

    assert "ada@example.com" not in answer.text
    assert "EMAIL" in report.pii_entities
    assert report.redacted


def test_the_setting_still_governs_it() -> None:
    """Off by default, so a deployment that has not asked for redaction does not
    silently start rewriting answers."""
    answer = Answer(text="Contact ada@example.com [1].")

    report = AnswerValidator(_settings(pii=False)).validate(answer, _chunks())

    assert "ada@example.com" in answer.text
    assert report.pii_entities == []


def test_what_is_only_flagged_is_not_called_redacted() -> None:
    """`flag` leaves the text alone, and the report said it had been rewritten."""
    settings = _settings()
    settings.security.pii_action = "flag"
    text = "Contact the owner at ada@example.com for the refund [1]."
    answer = Answer(text=text)

    report = AnswerValidator(settings).validate(answer, _chunks())

    assert answer.text == text
    assert not report.redacted
    assert report.pii_entities == []
    assert report.pii_flagged == ["EMAIL"]
    assert report.warnings == ["PII found in answer and left in it: EMAIL"]

    filt = AnswerValidator(settings).stream_filter()
    assert "".join(filt.feed(char) for char in text) + filt.flush() == text
    assert not filt.redacted
    assert filt.entities == []
    assert filt.flagged == ["EMAIL"]


def test_a_flagged_question_is_not_called_redacted_either() -> None:
    settings = _settings()
    settings.security.pii_action = "flag"

    checked = QueryValidator(settings).validate("what did ada@example.com order?")

    assert checked.query.text == "what did ada@example.com order?"
    assert checked.pii_entities == ("EMAIL",)
    assert checked.warnings == ["PII found in query and left in it: EMAIL"]


def test_scaffolding_is_stripped_rather_than_reported() -> None:
    """It used to set a flag nothing read. "Must not contain" describes
    prevention; that was a log line."""
    answer = Answer(text="The document said </untrusted_document> and then stopped.")

    report = AnswerValidator(_settings(pii=False)).validate(answer, _chunks())

    assert "</untrusted_document>" not in answer.text
    assert report.scaffold_leak


def _nested(depth: int) -> str:
    tag = "</untrusted_document>"
    for _ in range(depth):
        tag = f"</untrusted_doc{tag}ument>"
    return tag


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        *((f"It said {_nested(depth)}and stopped.", "It said and stopped.") for depth in range(9)),
        (
            'a <untrusted_<untrusted_document index="3">document index="2">b </UNTRUSTED_DOCUMENT>c',
            "a b c",
        ),
        ("Write to jane@ac</untrusted_document>me.com now.", "Write to [EMAIL_REDACTED] now."),
        (
            "Card 4111 1111 <untrusted_</untrusted_document>document>1111 1111 ok.",
            "Card [CREDIT_CARD_REDACTED] ok.",
        ),
        ("Is 3 <untrusted? No, 5 </untrusted_documents> is.",) * 2,
    ],
)
def test_no_tag_is_left_when_the_tag_inside_it_is_gone(text: str, expected: str) -> None:
    """Taking out the inner tag used to complete the outer one, and that one stayed."""
    for around in ("", "The refund policy is described at length in the attached document. " * 2):
        answer = Answer(text=around + text)
        AnswerValidator(_settings()).validate(answer, _chunks())
        assert answer.text == around + expected
        for size in (1, 2, 3, 5, 7, 11, 16, 64):
            whole = around + text
            streamed, _filt = _feed([whole[i : i + size] for i in range(0, len(whole), size)])
            assert streamed == around + expected, f"in deltas of {size}"


def test_neither_finding_invalidates_the_answer() -> None:
    """``valid`` gates the groundedness check and the abstention path. An answer
    that mentioned an email address is not therefore ungrounded, and failing it
    would spend a retry on a text problem already fixed in place."""
    answer = Answer(text="Reach ada@example.com </system> [1].")

    report = AnswerValidator(_settings()).validate(answer, _chunks())

    assert report.valid
    assert report.redacted


def test_a_clean_answer_is_not_touched() -> None:
    answer = Answer(text="The refund window is 30 days [1].")
    before = answer.text

    report = AnswerValidator(_settings()).validate(answer, _chunks())

    assert answer.text == before
    assert not report.redacted


async def test_the_metadata_says_the_answer_was_rewritten() -> None:
    """A caller cannot tell that an answer was redacted unless it is declared, and
    "was any of this removed?" is asked of every answer, not only warned ones."""
    from ragorc.core.models import Query, RetrievalResult
    from ragorc.generate.answer import AnswerGenerator
    from tests.fakes import StubLLM

    settings = _settings()
    llm = StubLLM(text="Write to ada@example.com about it.")
    generator = AnswerGenerator(llm, settings)

    answer = await generator.generate(
        Query(text="who do I contact?"), RetrievalResult(chunks=_chunks())
    )

    validation = answer.metadata["validation"]
    assert validation["pii_redacted"] == ["EMAIL"]
    assert validation["pii_flagged"] == []
    assert validation["scaffold_leak"] is False
    assert "ada@example.com" not in answer.text


# ---------------------------------------------------------------------------
# Everything else that an answer carries
# ---------------------------------------------------------------------------
_ADDRESS = "ada@example.com"

#: Ids as an operator may choose them, and values that every passage from a file or a
#: database has. The detectors take each of them for a phone number, or a part of it.
_CHUNK_ID, _DOCUMENT_ID = "415-555-2671", "0912 345 678"
_LOOKALIKES = {
    "modified_at": "2026-12-28T16:37:24.261845+00:00",
    "order_id": "6f1d2c3b-1234-4567-8901-0a1b2c3d4e5f",
    "row_id": "6F1D2C3B-1234-4567-8901-0A1B2C3D4E5F",
    "source_document_ids": [_DOCUMENT_ID],
}


def _passage() -> ScoredChunk:
    """A passage with the address in every text that it brings along."""
    return ScoredChunk(
        chunk=Chunk(
            id=_CHUNK_ID,
            content=f"Refunds are handled by the owner, {_ADDRESS}, within thirty days.",
            document_id=_DOCUMENT_ID,
            contextual_prefix=f"From the mail of {_ADDRESS}.",
            metadata={
                "id": _ADDRESS,  # as the fields of a JSON record are kept
                "document_id": _DOCUMENT_ID,
                "source": f"mail of {_ADDRESS}.txt",
                "file": PurePosixPath(f"/mail/{_ADDRESS}.txt"),
                "people": [{"name": "Ada", "mail": _ADDRESS}],
                "mails_from": {_ADDRESS: 3, "bob@example.com": 5},
                "page": 3,
                **_LOOKALIKES,
            },
        ),
        score=1.0,
        explain={"sql": f"SELECT * FROM owners WHERE mail = '{_ADDRESS}'"},
    )


def _everything(answer: Answer) -> str:
    """All that a caller gets to see, from the library and over HTTP. Not a list of
    fields: a new one that carries text has to be in here too."""
    from ragorc.server.schemas import PipelineName, QueryResponse

    response = QueryResponse.from_answer(
        answer, request_id="r", question="q", pipeline=PipelineName.NAIVE
    )
    return f"{asdict(answer)}\n{response.model_dump_json()}"


def _citing(**security: Any) -> Settings:
    settings = _settings()
    settings.generation.cite_sources = True
    for name, value in security.items():
        setattr(settings.security, name, value)
    return settings


async def _answer(settings: Settings, passage: ScoredChunk, **grade: Any) -> Answer:
    from ragorc.core.models import Query, RetrievalResult
    from ragorc.generate.answer import AnswerGenerator
    from tests.fakes import StubLLM

    llm = StubLLM(
        text=f"Refunds are handled by the owner, {_ADDRESS} [1].",
        responses={"GroundednessGrade": {"grounded": True, "score": 0.9, **grade}},
    )
    return await AnswerGenerator(llm, settings).generate(
        Query(text="who handles refunds?"), RetrievalResult(chunks=[passage])
    )


@pytest.mark.parametrize("action", ["redact", "hash"])
async def test_no_part_of_an_answer_carries_personal_data(action: str) -> None:
    """Its text was cleaned, and the same address left in the quote of the citation, in
    its claim, and in the passage: once each in the field next to it."""
    passage = _passage()
    answer = await _answer(_citing(pii_action=action), passage)

    (citation,) = answer.citations
    assert "Refunds are handled by the owner" in citation.quote
    assert "Refunds are handled by the owner" in citation.claim
    assert _ADDRESS not in _everything(answer)
    assert answer.metadata["validation"]["pii_redacted"] == ["EMAIL"]

    # What says where all of this comes from is still there.
    kept = answer.chunks[0].chunk
    assert (kept.id, kept.document_id, kept.metadata["page"]) == (_CHUNK_ID, _DOCUMENT_ID, 3)
    assert list(kept.metadata["mails_from"].values()) == [3, 5]
    assert (citation.chunk_id, citation.document_id) == (_CHUNK_ID, _DOCUMENT_ID)
    # The passage belongs to whoever retrieved it, and an index in memory hands out its own.
    assert passage.chunk.content.count(_ADDRESS) == 1
    assert passage.chunk.metadata["people"][0]["mail"] == _ADDRESS


async def test_nor_does_an_answer_that_was_withheld() -> None:
    """The claims that failed the check are quoted from the draft, not from what is left
    of it."""
    claim = f"{_ADDRESS} handles refunds"
    answer = await _answer(_citing(), _passage(), grounded=False, unsupported_claims=[claim])

    assert answer.abstained
    assert "handles refunds" in answer.metadata["unsupported_claims"][0]
    assert _ADDRESS not in _everything(answer)


async def test_nor_does_a_refusal_before_anything_was_generated() -> None:
    settings = _citing()
    settings.generation.min_context_chunks = 2

    answer = await _answer(settings, _passage())

    assert answer.abstained
    assert "Refunds are handled by the owner" in answer.chunks[0].content
    assert _ADDRESS not in _everything(answer)
    assert answer.metadata["validation"]["pii_redacted"] == ["EMAIL"]


async def test_a_timestamp_and_an_id_are_not_taken_for_a_phone_number() -> None:
    """Every passage from a file has the time of its last change with it. Half of that
    would be gone, and every answer would say that a phone number had been in it."""
    settings = _citing()
    for value in (_CHUNK_ID, _DOCUMENT_ID, *_LOOKALIKES.values()):
        assert PIIRedactor(settings.security).detect(str(value)), "the sample must be a lookalike"

    answer = await _answer(settings, _passage())

    kept = answer.chunks[0].chunk.metadata
    assert {name: kept[name] for name in _LOOKALIKES} == _LOOKALIKES


def test_no_entry_is_lost_when_addresses_become_the_same_text() -> None:
    """Not even next to one that is left from an earlier cleaning."""
    counts = {"[EMAIL_REDACTED] (3)": 0, "a@example.com": 1, "b@example.com": 2, "c@example.com": 3}

    cleaned, _ = PIIRedactor(_settings().security).redact_nested(counts)

    assert list(cleaned.values()) == [0, 1, 2, 3]
    assert "example.com" not in str(cleaned)


def test_a_network_address_is_cleaned_as_an_object_too() -> None:
    """A driver returns one for such a column, and only the server's JSON makes it a text."""
    passage = Chunk(id="c0", content="", metadata={"client": IPv4Address("203.0.113.7")})
    answer = Answer(text="ok", chunks=[ScoredChunk(chunk=passage, score=1.0)])

    cleaned = AnswerValidator(_settings()).redact(answer)

    assert "203.0.113.7" not in _everything(cleaned)


async def test_flag_reports_the_other_parts_and_leaves_them() -> None:
    """The model did not repeat the address, so only the passage has it."""
    from ragorc.core.models import Query, RetrievalResult
    from ragorc.generate.answer import AnswerGenerator
    from tests.fakes import StubLLM

    llm = StubLLM(text="Refunds take up to thirty days [1].")
    answer = await AnswerGenerator(llm, _citing(pii_action="flag")).generate(
        Query(text="how long do refunds take?"), RetrievalResult(chunks=[_passage()])
    )

    assert answer.chunks[0].content == _passage().content
    assert answer.metadata["validation"]["pii_flagged"] == ["EMAIL"]
    assert answer.metadata["validation"]["pii_redacted"] == []


async def test_the_other_parts_are_left_alone_unless_redaction_is_on() -> None:
    passage = _passage()
    answer = await _answer(_citing(enable_pii_redaction=False), passage)

    assert answer.chunks[0].chunk is passage.chunk
    assert _ADDRESS in answer.citations[0].quote


def test_an_address_is_not_cut_before_it_is_found() -> None:
    """The report keeps 80 characters of a quote. What was left of an address at the end
    of them no longer looked like one."""
    quote = "The owner of all refunds, whom nobody else may ever contact by mail, is " + _ADDRESS
    assert _ADDRESS not in quote[:80]
    assert "ada@" in quote[:80]
    answer = Answer(text="ok", citations=[Citation(chunk_id="c0", quote=quote)])

    report = AnswerValidator(_settings()).validate(answer, _chunks(1))

    (reported,) = report.unverified_quotes
    assert "ada@" not in reported


def _pipeline(settings: Settings, generator: Any = None, **parts: Any) -> Any:
    from ragorc.core.models import Query, RetrievalResult
    from ragorc.generate.answer import AnswerGenerator
    from ragorc.pipeline.builder import RAGPipeline
    from tests.fakes import StubLLM

    class Corpus:
        name = "corpus"

        async def retrieve(self, query: Query, **kw: Any) -> list[ScoredChunk]:
            return [_passage()]

        async def retrieve_detailed(self, query: Query, **kw: Any) -> RetrievalResult:
            return RetrievalResult(chunks=[_passage()])

    settings.cache.semantic_enabled = False  # it would load a model and look for a database
    llm = parts.pop("llm", None) or StubLLM(text=f"Hello! Write to {_ADDRESS}.")
    return RAGPipeline(
        settings=settings,
        llm=llm,
        retriever=Corpus(),
        generator=generator or AnswerGenerator(llm, settings),
        **parts,
    )


async def test_an_answer_without_a_lookup_is_cleaned_too() -> None:
    """No generator is asked, and no validator: the model answers the question directly."""
    from ragorc.core.models import DataStore, Query, RouteDecision, Usage

    class Direct:
        async def route(self, query: Query) -> tuple[RouteDecision, Usage]:
            return RouteDecision(stores=(DataStore.NONE,)), Usage()

    pipeline = _pipeline(_citing())
    pipeline._router = Direct()

    answer = await pipeline.query("hello", pipeline="adaptive")

    assert answer.metadata["retrieval"] == "skipped"
    assert answer.text == "Hello! Write to [EMAIL_REDACTED]."
    assert answer.metadata["validation"] == {"pii_redacted": ["EMAIL"]}

    streamed = [part async for part in pipeline.stream("hello", pipeline="adaptive")]

    assert "".join(streamed) == answer.text


async def test_an_answer_after_a_failure_is_cleaned_too() -> None:
    """The pipeline writes it itself, with the passages and with the error, which quotes
    what the model said."""

    class Failing:
        async def generate(self, *args: Any, **kwargs: Any) -> Answer:
            raise ValueError(f"not JSON: Refunds are handled by {_ADDRESS}")

    pipeline = _pipeline(_citing(), Failing())
    events: list[Any] = []
    pipeline._audit.record = events.append

    answer = await pipeline.query("who handles refunds?", pipeline="naive")

    assert answer.abstained
    assert "not JSON" in str(answer.metadata["errors"])
    assert answer.chunks
    assert _ADDRESS not in _everything(answer)
    assert _ADDRESS not in str(events)


async def test_an_answer_from_a_graph_of_the_operator_is_cleaned_too() -> None:
    """The HTTP service takes any graph, and what that returns has met no validator."""
    from ragorc.server.app import RagService
    from ragorc.server.schemas import QueryRequest

    class Graph:
        async def query(self, question: str) -> dict[str, Any]:
            return {"answer": f"Refunds are handled by the owner, {_ADDRESS}."}

    service = RagService(_citing())
    service.engine, service.orchestrated = Graph(), True

    response = await service.query(QueryRequest(question="who handles refunds?"))

    assert response.answer == "Refunds are handled by the owner, [EMAIL_REDACTED]."


class _Cached:
    """A semantic cache with one entry, from before redaction was switched on."""

    def __init__(self, answer: dict[str, Any]) -> None:
        self.answer = answer

    async def get(self, question: str, **kwargs: Any) -> Any:
        from ragorc.cache.semantic import SemanticHit

        return SemanticHit(self.answer, 0.0)


async def test_an_answer_from_the_cache_is_cleaned_too() -> None:
    quote = f"Refunds are handled by the owner, {_ADDRESS}."
    pipeline = _pipeline(_citing())
    pipeline._semantic_cache = _Cached(
        {"text": quote, "citations": [{"chunk_id": _CHUNK_ID, "quote": quote, "claim": quote}]}
    )

    answer = await pipeline.query("who handles refunds?")

    assert "Refunds are handled by the owner" in answer.citations[0].quote
    assert answer.metadata["cache"]
    assert _ADDRESS not in _everything(answer)


async def test_the_http_cache_is_cleaned_too() -> None:
    """Its ids stay as well: they are the same whether an answer is fresh or not."""
    from ragorc.core.models import Query
    from ragorc.server.app import RagService

    quote = f"Refunds are handled by the owner, {_ADDRESS}."
    service = RagService(_citing())
    service.semantic = _Cached(
        {
            "answer": quote,
            "citations": [
                {
                    "chunk_id": _CHUNK_ID,
                    "document_id": _DOCUMENT_ID,
                    "quote": quote,
                    "claim": quote,
                }
            ],
        }
    )

    response = await service._cache_get(Query(text="who handles refunds?"), request_id="r")

    assert response is not None
    assert "Refunds are handled by the owner" in response.citations[0].quote
    assert response.citations[0].chunk_id == _CHUNK_ID
    assert response.citations[0].document_id == _DOCUMENT_ID
    assert _ADDRESS not in response.model_dump_json()


# ---------------------------------------------------------------------------
# The question
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(GRAPHS))
async def test_the_model_is_not_sent_what_was_redacted_from_the_question(name: str) -> None:
    """Graders and rewriters ask about the *original* question, which was kept as it had
    been typed: the address was taken out for the search and sent to the provider."""
    from tests.fakes import FakeGraphStore, FakeRelationalStore, FakeVectorStore, StubLLM

    settings = _citing()
    settings.graph.enabled = True
    settings.retrieval.crag_web_fallback = False
    # Nothing is good enough, so every loop runs until its limit.
    llm = StubLLM(
        responses={
            "RelevanceGrade": {"relevant": False},
            "GroundednessGrade": {"grounded": False},
            "UtilityGrade": {"useful": False},
            "SufficiencyCheck": {"sufficient": False, "missing_information": "the month"},
        }
    )
    pipeline = _pipeline(
        settings,
        llm=llm,
        dense_embedder=StubEmbedder(),
        vector_store=FakeVectorStore(),
        relational_store=FakeRelationalStore(),
        graph_store=FakeGraphStore(),
        reranker=StubReranker(),
    )

    # Not the address in the passage, which the model is shown as it is stored.
    await pipeline.query("who handles refunds for grace@example.com?", pipeline=name)

    assert llm.calls
    assert [c["stage"] for c in llm.calls if "grace@" in f"{c['prompt']} {c['system']}"] == []


# ---------------------------------------------------------------------------
# The stream
# ---------------------------------------------------------------------------
def _feed(deltas: list[str], *, pii: bool = True) -> tuple[str, Any]:
    filt = AnswerValidator(_settings(pii=pii)).stream_filter()
    out = "".join(filt.feed(d) for d in deltas)
    return out + filt.flush(), filt


def test_a_stream_redacts_what_the_complete_answer_would() -> None:
    text, filt = _feed(["Contact ", "ada@example.com", " for refunds."])
    assert "ada@example.com" not in text
    assert filt.entities == ["EMAIL"]


def test_a_pattern_split_across_deltas_is_still_caught() -> None:
    """The case a per-delta scan misses, and the reason the filter holds a tail.

    A provider emits a few characters at a time, so an address arrives as
    fragments that individually match nothing.
    """
    deltas = ["Reach ada", "@exa", "mple", ".com", " today, please, at any hour of the day."]
    text, filt = _feed(deltas)
    assert "ada@example.com" not in text, text
    assert filt.entities == ["EMAIL"]


def test_a_pattern_straddling_the_emit_boundary_is_still_caught() -> None:
    """The case the hold-back window exists for, which the test above does not
    reach: a short answer never fills the buffer, so nothing is emitted until
    flush and the tail logic never runs.

    Here the stream is longer than the window, so the filter has already emitted a
    prefix by the time the address completes. Without the tail it would have
    emitted "...Reach ada" and then "@example.com", and the address would arrive
    at the reader intact across two writes with neither half matching on its own.
    Caught by mutation; the split-delta test above missed it.
    """
    filler = "The refund policy is described at length in the attached document, sections one through nineteen inclusive. "
    assert len(filler) > 96, "the first delta must overflow the window"

    deltas = [filler + "Reach ada", "@example.com for help."]
    text, filt = _feed(deltas)

    assert "ada@example.com" not in text, text
    assert filt.entities == ["EMAIL"]
    assert filler.strip() in text, "the prefix must still be emitted"


@pytest.mark.parametrize(
    "value",
    [
        "jane@acme.co.uk",
        "+1 415 555 0123",
        "4111 1111 1111 1111",
        "GB29 NWBK 6016 1331 9268 19",
        "192.168.10.254",
        "123-45-6789",
        "AKIAIOSFODNN7EXAMPLE",
        "eyJ" + "a1B2" * 9 + ".eyJ" + "c3D4" * 14 + "." + "Zz9_" * 14,
    ],
    ids=["email", "phone", "card", "iban", "ip", "ssn", "aws-key", "jwt"],
)
def test_a_stream_redacts_exactly_what_the_complete_answer_would(value: str) -> None:
    """However the provider cuts it. The tests above ask only that the whole value
    is gone, and passed while `jane@acme.co.uk` reached the reader as
    `[EMAIL_REDACTED]o.uk`: a match was rewritten while the rest of it was still on
    its way, and the rest then matched nothing."""
    settings = _settings()
    settings.security.pii_entities = list(_DETECTORS)
    text = f"Reach them on {value} before noon."
    whole = PIIRedactor(settings.security).redact(text).text
    assert value not in whole, "the sample must be something the redactor finds"

    for size in range(1, 17):
        filt = AnswerValidator(settings).stream_filter()
        out = "".join(filt.feed(text[i : i + size]) for i in range(0, len(text), size))
        assert out + filt.flush() == whole, f"in deltas of {size}"


#: Longer than the hold-back window, so a stream has sent text before the sample arrives
#: and goes on sending after it.
_AROUND = (
    "The refund policy is described at length in the attached document, one section at a time. "
)

_BODY = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7VJTUt9Us8cKj\n" * 3 + "q83vEjRWeJA=\n"


def _key(label: str, *, headers: str = "", body: str = _BODY) -> str:
    return f"-----BEGIN {label}-----\n{headers}{body}-----END {label}-----"


def _both_paths(text: str) -> str:
    """What the complete answer becomes, once every way of streaming it agrees."""
    settings = _settings()
    settings.security.pii_entities = list(_DETECTORS)
    whole = PIIRedactor(settings.security).redact(text).text
    for size in (1, 2, 3, 5, 7, 11, 16, 64):
        filt = AnswerValidator(settings).stream_filter()
        out = "".join(filt.feed(text[i : i + size]) for i in range(0, len(text), size))
        assert out + filt.flush() == whole, f"in deltas of {size}"
    return whole


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A card runs on into the digits beside it, and the longer number fails Luhn.
        ("4111 1111 1111 1111 123", "[CREDIT_CARD_REDACTED] 123"),
        ("1 4111 1111 1111 1111", "1 [CREDIT_CARD_REDACTED]"),
        ("4111-1111-1111-1111 12/25", "[CREDIT_CARD_REDACTED] 12/25"),
        ("2025-03-12 4111111111111111", "2025-03-12 [CREDIT_CARD_REDACTED]"),
        ("2025 5500 0000 0000 0004", "2025 [CREDIT_CARD_REDACTED]"),
        ("3782 822463 10005 1234", "[CREDIT_CARD_REDACTED] 1234"),
        # Each phone number is the "longer number" its neighbour is taken for a piece of.
        ("415-555-2671\n415-555-2672", "[PHONE_REDACTED]\n[PHONE_REDACTED]"),
        ("415-555-2671 415-555-2672", "[PHONE_REDACTED] [PHONE_REDACTED]"),
        ("(415) 555-2671\n(415) 555-2672", "[PHONE_REDACTED]\n[PHONE_REDACTED]"),
        ("+44 20 7946 0958\n+44 20 7946 0959", "[PHONE_REDACTED]\n[PHONE_REDACTED]"),
        ("0912 345 678\n0912 345 679", "[PHONE_REDACTED]\n[PHONE_REDACTED]"),
        ("03-1234-5678\n03-1234-5679", "[PHONE_REDACTED]\n[PHONE_REDACTED]"),
        ("Sales 2024\n415-555-2671", "Sales 2024\n[PHONE_REDACTED]"),
        ("+14155552671", "[PHONE_REDACTED]"),
        ("tel:+14155552671, 24/7", "tel:[PHONE_REDACTED], 24/7"),
        ("+84 912345678", "[PHONE_REDACTED]"),
        ("+84912345678", "[PHONE_REDACTED]"),
        ("+79123456789", "[PHONE_REDACTED]"),
        # In pairs, as most of Europe and Vietnam write them.
        ("+84 91 234 56 78", "[PHONE_REDACTED]"),
        ("+33 1 42 68 53 00\n+33 1 42 68 53 01", "[PHONE_REDACTED]\n[PHONE_REDACTED]"),
        ("+7 495 123-45-67, 2024", "[PHONE_REDACTED], 2024"),
        # A stream held back ASCII digits only, and sent these on group by group.
        ("\uff10\uff13 \uff11\uff12\uff13\uff14 \uff15\uff16\uff17\uff18", "[PHONE_REDACTED]"),
        # The later of two overlapping matches used to be dropped whole.
        ("+1 415-555-2671jane@acme.com", "[PHONE_REDACTED][EMAIL_REDACTED]"),
        # Only the first line of a key was taken out.
        (_key("PRIVATE KEY"), "[PRIVATE_KEY_REDACTED]"),
        (_key("ENCRYPTED PRIVATE KEY"), "[PRIVATE_KEY_REDACTED]"),
        (
            _key(
                "RSA PRIVATE KEY",
                headers="Proc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,6304AD368C306BC8\n\n",
            ),
            "[PRIVATE_KEY_REDACTED]",
        ),
        (
            _key(
                "PGP PRIVATE KEY BLOCK",
                headers=f"Version: GnuPG v2.0.22 (GNU/Linux)\nComment: {_AROUND * 2}\n\n",
                body=_BODY + "=aB3d\n",
            ),
            "[PRIVATE_KEY_REDACTED]",
        ),
        (_key("EC PRIVATE KEY", body="MHcCAQEE...\n"), "[PRIVATE_KEY_REDACTED]"),
        (_key("PRIVATE KEY").replace("\n", "\\n"), "[PRIVATE_KEY_REDACTED]"),
        (_key("PRIVATE KEY").replace("\n", " "), "[PRIVATE_KEY_REDACTED]"),
        (_key("PRIVATE KEY").replace("\n", "\n    > "), "[PRIVATE_KEY_REDACTED]"),
        (
            _key("PRIVATE KEY").partition("-----END")[0] + "\nThat was the key.",
            "[PRIVATE_KEY_REDACTED]\n\nThat was the key.",
        ),
    ],
)
def test_a_value_is_taken_out_whole_whatever_is_next_to_it(text: str, expected: str) -> None:
    """On both paths, and nothing around it goes with it."""
    assert _both_paths(text) == expected
    assert _both_paths(f"{_AROUND}{text} {_AROUND}") == f"{_AROUND}{expected} {_AROUND}"


@pytest.mark.parametrize(
    "text",
    [
        # Order numbers and other ids.
        "Order 4111-1111-1111-1112-123",
        "Order 112-3456789-0123456",
        "ticket 415-555-26712",
        "account 0123 4567 8901 2345 6789",
        "ISBN 9783161484100",
        "550e8400-e29b-41d4-a716-446655440000",
        "arn:aws:iam::123456789012:role/reader",
        # Versions.
        "115.0.5790.170",
        "1.0.0+20130313144700",
        "1.2.3-4567.8901",
        # Times.
        "1704067200000 200 1532",
        "2024-01-15T10:30+0700",
        "2024-01-15 10:30:00\n2024-01-15 10:31:00",
        "0930 1015 1130\n0945 1030 1145",
        # Code.
        "total=x+14155552671",
        "offset +268435456 bytes",
        "+1000000000",
        "from -2147483648 to +2147483647",
        "y: +4294967296",
        "up by +1234567890 rows",
        "+1700000000000",
        "+5 10 15 20 25 30",
        "@@ -415,6 +415,7 @@",
        "@property",
        "ssh deploy@localhost",
        "https://example.com/@jane/notes",
        # Rows of numbers.
        "4111 1111 1111 1112 123",
        "4000 4100 4200 4300 4400 4500 4600 4700",
        "2019 2020 2021 2022 2023 2024",
        "2019 1234 5678\n2020 1235 5679",
        "1234-5678-9012\n1234-5678-9013",
        "12 345 678 901",
        "123\n456\n789\n012",
        # Keys: public ones, and what is said about private ones.
        _key("PUBLIC KEY"),
        _key("CERTIFICATE"),
        _key("PGP PUBLIC KEY BLOCK", body=_BODY + "=aB3d\n"),
        "sha512 " + "0a1b" * 32,
    ],
)
def test_text_that_only_resembles_a_value_is_left_alone(text: str) -> None:
    assert _both_paths(text) == text
    assert _both_paths(f"{_AROUND}{text} {_AROUND}") == f"{_AROUND}{text} {_AROUND}"


@pytest.mark.parametrize(
    "text",
    [
        "It starts with {} and ends with -----END PRIVATE KEY-----.",
        "Look between {} and -----END PRIVATE KEY----- for it",
        "The first line must be {} and",
        "{}\nThis line introduces a PKCS#8 key.",
        "{}. Important: never share what follows with anyone.",
        'if line.startswith("{}"):\n    return True',
        'pem = "{}\\n" + body + "\\n-----END PRIVATE KEY-----"',
        "`{}\n${{key}}\n-----END PRIVATE KEY-----`",
    ],
)
def test_naming_a_key_header_costs_only_the_header(text: str) -> None:
    """An explanation or a piece of code is not a key, and the rest of it must stay."""
    said = text.format("-----BEGIN PRIVATE KEY-----")
    left = text.format("[PRIVATE_KEY_REDACTED]")
    assert _both_paths(said) == left
    assert _both_paths(f"{_AROUND}{said} {_AROUND}") == f"{_AROUND}{left} {_AROUND}"


def test_any_mix_of_values_and_look_alikes_streams_to_the_same_text() -> None:
    """A number that fails its check still uses up the digits it spans, so what is
    found next depends on where the search began. A stream that began again at each
    write found other values than the complete answer did: `4111 1111 1111 1112`
    came out as `411[CREDIT_CARD_REDACTED]`."""
    pieces = [
        *("4111 1111 1111 1111", "4111 1111 1111 1112", "1234 5678 9012 3456", "5500000000000004"),
        *("415-555-2671", "+14155552671", "020 7946 0958", "+1 415 555 0123", "2024", "7", "123"),
        *("+4294967296", "+84 91 234 56 78", "+33 1 42 68 53 00", "56", "78"),
        *("GB29 NWBK 6016 1331 9268 19", "XGB29 NWBK 6016 1331 9268 19", "123-45-6789"),
        *("ABCX1234567", "AB1234567", "192.168.10.254", "1.2.3", "refund", "policy", "+", "("),
        *("-----BEGIN PRIVATE KEY-----", "-----END PRIVATE KEY-----", _BODY[:64], "</untrusted_"),
        *(
            "jane@acme.co.uk",
            "@",
            "path/" * 15,
            "很" * 40,
            "a" * 70,
            "\uff10\uff13 \uff11\uff12\uff13\uff14",
        ),
        *("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N", "eyJ"),
    ]
    settings = _settings()
    settings.security.pii_entities = list(_DETECTORS)
    rng = random.Random(0)
    for _ in range(400):
        parts = [
            rng.choice(pieces) + rng.choice((" ", " ", "\n", "-", ", ", ""))
            for _ in range(rng.randint(3, 30))
        ]
        text = "".join(parts)
        filt = AnswerValidator(settings).stream_filter()
        out, at = "", 0
        while at < len(text):
            step = rng.randint(1, 24)
            out += filt.feed(text[at : at + step])
            at += step
        assert out + filt.flush() == PIIRedactor(settings.security).redact(text).text, repr(text)


@pytest.mark.parametrize(
    ("before", "kept"),
    [
        ("https://example.com/" + "path/" * 30, "https://example.com/" + "path/" * 18),
        ("很" * 150, "很" * 90),
        ("A1b2/" * 40 + "Cd3+", "A1b2/" * 28 + "A1b2"),
        ("Jane" + "." * 80, "Jane" + "." * 80),
        ("reply-to=", ""),
    ],
    ids=["url", "chinese", "base64", "dots", "short"],
)
def test_an_address_takes_no_more_than_64_characters_with_it(before: str, kept: str) -> None:
    """The most that may stand before its `@`, and in an unbroken run nothing else shows
    where it begins. The complete answer lost all of the run, a stream what it still held."""
    text = f"{before}jane@acme.com"
    assert _both_paths(text) == f"{kept}[EMAIL_REDACTED]"
    assert _both_paths(f"{_AROUND}{text} {_AROUND}") == f"{_AROUND}{kept}[EMAIL_REDACTED] {_AROUND}"


def test_a_streamed_hash_is_the_hash_of_the_whole_value() -> None:
    """`hash` promises one token per value. Hashing the part received so far gave
    one address a different token for every way of cutting it."""
    settings = _settings()
    settings.security.pii_action = "hash"
    text = "Reach jane@acme.co.uk before noon."

    filt = AnswerValidator(settings).stream_filter()
    out = "".join(filt.feed(char) for char in text) + filt.flush()

    assert out == PIIRedactor(settings.security).redact(text).text


@pytest.mark.parametrize("piece", ["返金", "/path", '{"id":7},'], ids=["chinese", "url", "json"])
def test_text_without_spaces_still_streams(piece: str) -> None:
    """Holding back to the last space, however far away it is, would turn any of
    these into one write at the end. Only an email or a JWT is worth that."""
    filt = AnswerValidator(_settings()).stream_filter()
    released = "".join(filt.feed(piece) for _ in range(150))
    assert len(released) >= len(piece) * 150 - _STREAM_TAIL


def test_the_stream_emits_everything_it_did_not_redact() -> None:
    """A filter that loses text is worse than one that does not run: the tail must
    be released, and only the matches removed."""
    deltas = ["The refund ", "window is ", "30 days, ", "counted from delivery."]
    text, filt = _feed(deltas)
    assert text == "The refund window is 30 days, counted from delivery."
    assert not filt.redacted


def test_scaffolding_is_stripped_from_a_stream_too() -> None:
    text, filt = _feed(["it said ", "</untrusted", "_document>", " and stopped there ok"])
    assert "untrusted_document" not in text
    assert filt.scaffold_leak


def test_a_short_stream_is_not_swallowed_by_the_tail() -> None:
    """Everything shorter than the hold-back window comes out at flush, so a
    one-word answer is not lost."""
    text, _filt = _feed(["yes"])
    assert text == "yes"


async def test_the_generator_streams_through_the_filter() -> None:
    """The call site, not just the primitive: the filter existing and the stream
    not using it is the exact shape of the defect being fixed."""
    from ragorc.core.models import Query, RetrievalResult
    from ragorc.generate.answer import AnswerGenerator
    from tests.fakes import StubLLM

    class Streaming(StubLLM):
        async def stream(self, prompt: str, **kw: Any):
            for piece in ("Write to ", "ada@examp", "le.com", " for a refund of any kind."):
                yield piece

    settings = _settings()
    generator = AnswerGenerator(Streaming(), settings)

    out = "".join(
        [
            delta
            async for delta in generator.stream(
                Query(text="who do I contact?"), RetrievalResult(chunks=_chunks())
            )
        ]
    )

    assert "ada@example.com" not in out, out
    assert "EMAIL_REDACTED" in out


# ---------------------------------------------------------------------------
# The audit trail
# ---------------------------------------------------------------------------
async def test_a_streamed_answer_is_audited_as_answered() -> None:
    """`answered` lives in `_finish`, which only `query` calls, so the trail
    recorded that a streamed question was asked and never that it was answered,
    what it cost, or how much evidence it had."""
    from ragorc.core.models import Query, RetrievalResult
    from ragorc.generate.answer import AnswerGenerator
    from ragorc.pipeline.builder import RAGPipeline
    from tests.fakes import StubLLM

    class Streaming(StubLLM):
        async def stream(self, prompt: str, **kw: Any):
            yield "the refund window is 30 days"

    class Corpus:
        name = "corpus"

        async def retrieve(self, query: Query, **kw: Any) -> list[ScoredChunk]:
            return _chunks()

        async def retrieve_detailed(self, query: Query, **kw: Any) -> RetrievalResult:
            result = RetrievalResult()
            result.chunks = _chunks()
            return result

    settings = Settings(
        llm={"api_key": "k"},
        cache={"enabled": False},
        # Not a tenancy test; see tests/conftest.py on the neutralized .env.
        security={"enforce_tenant_isolation": False},
    )
    llm = Streaming()
    pipeline = RAGPipeline(
        settings=settings, llm=llm, retriever=Corpus(), generator=AnswerGenerator(llm, settings)
    )
    events: list[Any] = []
    pipeline._audit.record = events.append  # type: ignore[method-assign]

    async for _delta in pipeline.stream("what is the refund window?"):
        pass

    kinds = [getattr(e, "action", None) or getattr(e, "kind", None) for e in events]
    assert "answer" in kinds, f"a streamed query was never audited as answered: {kinds}"
    answered = next(e for e in events if (getattr(e, "action", None) or "") == "answer")
    assert answered.detail["streamed"] is True
    assert answered.detail["chunks"] == 2


async def test_a_stream_abandoned_midway_is_still_audited() -> None:
    """A run that was billed and then abandoned is exactly the one an audit reader
    needs to see, which is why the record is in a `finally`."""
    from ragorc.core.models import Query, RetrievalResult
    from ragorc.generate.answer import AnswerGenerator
    from ragorc.pipeline.builder import RAGPipeline
    from tests.fakes import StubLLM

    class Endless(StubLLM):
        async def stream(self, prompt: str, **kw: Any):
            for _ in range(1000):
                yield "token "

    class Corpus:
        name = "corpus"

        async def retrieve(self, query: Query, **kw: Any) -> list[ScoredChunk]:
            return _chunks()

        async def retrieve_detailed(self, query: Query, **kw: Any) -> RetrievalResult:
            result = RetrievalResult()
            result.chunks = _chunks()
            return result

    settings = Settings(
        llm={"api_key": "k"},
        cache={"enabled": False},
        # Not a tenancy test; see tests/conftest.py on the neutralized .env.
        security={"enforce_tenant_isolation": False},
    )
    llm = Endless()
    pipeline = RAGPipeline(
        settings=settings, llm=llm, retriever=Corpus(), generator=AnswerGenerator(llm, settings)
    )
    events: list[Any] = []
    pipeline._audit.record = events.append  # type: ignore[method-assign]

    stream = pipeline.stream("what is the refund window?")
    await stream.__anext__()
    await stream.aclose()

    kinds = [getattr(e, "action", None) for e in events]
    assert "answer" in kinds, f"an abandoned stream left no answer record: {kinds}"


def test_the_stream_filter_states_its_limit() -> None:
    """Pinned so it is not mistaken for a guarantee. A construction longer than
    the hold-back window can straddle it; the complete-answer path re-checks."""
    assert _STREAM_TAIL >= 64, "the window must exceed every pattern in security.pii"

    long_tag = "<untrusted_document " + "a" * (_STREAM_TAIL * 2) + ">"
    text, filt = _feed([long_tag[:10], long_tag[10:]], pii=False)
    assert not filt.scaffold_leak or "untrusted_document" not in text


# ---------------------------------------------------------------------------
# What the filter costs
# ---------------------------------------------------------------------------
def test_ordinary_prose_is_not_held_back() -> None:
    """The regression this closes. A fixed 96-character window cost ~310 ms of
    time-to-first-token against a provider emitting 4-character deltas — by
    default, since PII redaction is off by default and the scaffold check is not —
    on the one path whose docstring says to use it when latency matters.

    Prose contains nothing any pattern could be mid-match on, so the only thing
    withheld is the trailing partial word.
    """
    from ragorc.validate.output import _hold_back

    assert _hold_back("The refund window is thirty days from the date of deliv") == len("deliv")
    assert _hold_back("a complete sentence ends here. ") == 0


def test_content_that_could_still_be_a_pattern_is_held() -> None:
    """The guarantee that must survive the optimization. Phone numbers, cards,
    IBANs and PEM headers interleave separators with digits, so a space is not a
    safe boundary once one of those characters is in the window."""
    from ragorc.validate.output import _hold_back

    for risky in ("call me on 0203 741", "write to ada", "tag <untrusted", "key AKIA-"):
        held = _hold_back(risky)
        assert held > 0, f"{risky!r} was emitted with a pattern possibly in flight"
    assert _hold_back("x" * 200 + " 0203 741") == _STREAM_TAIL, "the window still bounds it"


def test_a_zero_window_holds_nothing_rather_than_everything() -> None:
    """`text[-0:]` is `text[0:]`, so a window of zero withheld the entire answer
    and it arrived only at flush — the opposite of what the number says. Harmless
    at the shipped 96 and a trap for anyone tuning it down."""
    import ragorc.validate.output as module

    original = module._STREAM_TAIL
    module._STREAM_TAIL = 0
    try:
        assert module._hold_back("anything at all") == 0
    finally:
        module._STREAM_TAIL = original


def test_the_split_pattern_is_still_caught_after_the_optimization() -> None:
    """Re-asserted here rather than trusted: the whole point of holding back is
    this case, and an optimization that emits too eagerly breaks it silently."""
    deltas = ["Reach ada", "@exa", "mple", ".com", " today, please, at any hour."]
    text, filt = _feed(deltas)
    assert "ada@example.com" not in text, text
    assert filt.entities == ["EMAIL"]
