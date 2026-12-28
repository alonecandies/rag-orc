"""Who did it.

That is the question an audit log is read to answer, and only one line answered it:
the ``query`` line the service writes itself. A deletion was recorded with its tenant
and a count and ``principal: null``, though :meth:`RagService.delete` had just used the
principal to resolve that tenant. Answers and generated statements had the same hole.

These read the file, because that is what a reviewer gets.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import orjson
import pytest
import typer

import ragorc.cli as cli
from ragorc.construct.text_to_sql import TextToSQLConstructor
from ragorc.core.models import Chunk, Query, RetrievalResult, ScoredChunk
from ragorc.core.schemas import SQLQuery
from ragorc.core.settings import Settings
from ragorc.generate.answer import AnswerGenerator
from ragorc.pipeline.builder import RAGPipeline
from ragorc.security.audit import AuditEvent, AuditLog, acting_as
from ragorc.server.app import RagService
from ragorc.server.schemas import DeleteRequest, EvalItem, EvalRequest, PipelineName, QueryRequest
from tests.fakes import FakeRelationalStore, FakeVectorStore, StubLLM

CALLER = "key:3f9a1c"


class Corpus:
    name = "corpus"

    async def retrieve_detailed(self, query: Query, **kw: Any) -> RetrievalResult:
        chunk = Chunk(id="c1", content="refunds take 14 days", document_id="policy")
        return RetrievalResult(chunks=[ScoredChunk(chunk=chunk, score=1.0)])

    async def retrieve(self, query: Query, **kw: Any) -> list[ScoredChunk]:
        return (await self.retrieve_detailed(query, **kw)).chunks


class Audited:
    """A service on fakes, and what it wrote to the audit file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.settings = Settings(
            llm={"api_key": "k"},
            cache={"enabled": False},
            graph={"enabled": False},
            embedding={"dense_dimension": 32},
            security={"enforce_tenant_isolation": False, "audit_log_path": str(path)},
        )
        llm = StubLLM()
        self.service = RagService(self.settings)
        self.service.orchestrated = True
        self.service.engine = RAGPipeline(
            settings=self.settings,
            llm=llm,
            vector_store=FakeVectorStore(),
            retriever=Corpus(),
            generator=AnswerGenerator(llm, self.settings),
        )

    def who(self) -> dict[str, set[str | None]]:
        """The principals named, by action."""
        out: dict[str, set[str | None]] = {}
        for line in self.path.read_text().splitlines():
            record = orjson.loads(line)
            out.setdefault(record["action"], set()).add(record["principal"])
        return out


@pytest.fixture
def audited(tmp_path: Path) -> Audited:
    return Audited(tmp_path / "audit.jsonl")


async def test_a_deletion_names_who_asked_for_it(audited: Audited) -> None:
    await audited.service.delete(DeleteRequest(document_ids=["policy"]), principal=CALLER)
    assert audited.who() == {"delete": {CALLER}}


async def test_a_question_and_its_answer_name_who_asked(audited: Audited) -> None:
    """The pipeline underneath writes both lines as well, and does not know the caller."""
    question = QueryRequest(question="how long do refunds take?")
    await audited.service.query(question, principal=CALLER)
    assert audited.who() == {"query": {CALLER}, "answer": {CALLER}}


async def test_a_streamed_answer_names_who_asked(audited: Audited) -> None:
    question = QueryRequest(question="how long do refunds take?")
    async for _event in audited.service.stream(question, principal=CALLER):
        pass
    assert audited.who() == {"query": {CALLER}, "answer": {CALLER}}


async def test_an_abandoned_stream_names_who_abandoned_it(audited: Audited) -> None:
    """The client hangs up while a token is on its way out. Nobody iterates any more, so the
    event loop closes the generators, outside the task that was reading and all it had set."""
    question = QueryRequest(question="how long do refunds take?")
    streams = [audited.service.stream(question, principal=CALLER)]

    async def read_one_token() -> None:
        async for event, _data in streams[0]:
            if event == "token":
                return

    await asyncio.create_task(read_one_token())
    streams.clear()
    await asyncio.sleep(0.01)
    assert audited.who() == {"query": {CALLER}, "answer": {CALLER}}


async def test_a_stream_left_early_leaves_no_name_behind(audited: Audited) -> None:
    """A generator runs in the context of whoever reads it. What the reader does between two
    events, and after giving up on the stream, is not the caller's doing."""
    log = AuditLog(audited.settings)
    async for event, _data in audited.service.stream(
        QueryRequest(question="how long do refunds take?"), principal=CALLER
    ):
        log.record(AuditEvent("between"))
        if event == "token":
            break
    log.record(AuditEvent("afterwards"))
    await asyncio.sleep(0.01)
    assert audited.who() == {
        "query": {CALLER},
        "answer": {CALLER},
        "between": {None},
        "afterwards": {None},
    }


async def test_an_evaluation_names_who_started_it(audited: Audited) -> None:
    """It asks its questions through a function that runs long after the request came in."""
    request = EvalRequest(items=[EvalItem(question="how long do refunds take?")])
    ask = audited.service.answer_fn(PipelineName.AUTO, request, principal=CALLER)
    await ask(request.items[0].question)
    assert audited.who() == {"query": {CALLER}, "answer": {CALLER}}


async def test_a_generated_statement_names_who_it_was_written_for(audited: Audited) -> None:
    """Accepted and refused alike: the refused ones are what a review starts from."""
    query = Query(text="how many orders are there?")
    for sql in ("SELECT count(*) FROM orders", "DROP TABLE orders"):
        llm = StubLLM(responses={"SQLQuery": SQLQuery(sql=sql)})
        constructor = TextToSQLConstructor(llm, FakeRelationalStore(), settings=audited.settings)
        with acting_as(CALLER):
            try:
                await constructor.construct(query)
            except Exception as exc:  # noqa: BLE001 - the refusal is not under test
                assert "DROP" in sql, exc
    assert audited.who() == {"generated_sql": {CALLER}}


def test_a_deletion_from_the_command_line_says_so(
    audited: Audited, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As a question from there does."""

    @asynccontextmanager
    async def service(settings: Settings) -> AsyncIterator[RagService]:
        yield audited.service

    monkeypatch.setattr(cli, "_service", service)
    monkeypatch.setattr(cli, "install_uvloop", lambda: None)
    with pytest.raises(typer.Exit):  # there is no such document; the attempt still counts
        cli.delete(["policy"], tenant=None, collection=None, yes=True, as_json=True)
    assert audited.who() == {"delete": {"cli"}}


async def test_a_caller_is_not_remembered_after_their_request(audited: Audited) -> None:
    await audited.service.delete(DeleteRequest(document_ids=["policy"]), principal=CALLER)
    AuditLog(audited.settings).record(AuditEvent("unattended"))
    assert audited.who() == {"delete": {CALLER}, "unattended": {None}}
