"""What a dashboard would key on, and whether it is measuring the right thing.

Never audited. Three of the four settings that shape observability described
something the code did not do:

* `slow_query_ms` was compared against the *sum of the trace steps*. Steps nest, so
  a parent's time is counted again in each child, and concurrent legs are added
  rather than overlapped — a fast fan-out could exceed the threshold, and a
  genuinely slow query with tracing off measured zero and never fired.
* `/metrics` counted only the success path, so an outage read as *traffic
  stopped* — which is what a healthy quiet period looks like — and a streamed
  deployment reported nothing at all.
* `trace_enabled` is a *privacy* control (a step trace records what each stage did
  with the retrieved passages and is attached to every Answer). Five wirings
  honoured it and the LangChain adapter did not.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import textwrap
from pathlib import Path
from typing import Any

import orjson
import pytest

from ragorc.core.errors import ConstructionError, StructuredOutputError
from ragorc.core.models import Answer, Chunk, Query, RetrievalResult, ScoredChunk
from ragorc.core.settings import Settings
from ragorc.generate.answer import AnswerGenerator
from ragorc.pipeline.builder import RAGPipeline
from ragorc.server.app import RagService
from ragorc.server.schemas import PipelineName, QueryRequest
from tests.fakes import BilledLLM, FakeVectorStore


# ---------------------------------------------------------------------------
# slow_query_ms
# ---------------------------------------------------------------------------
def test_the_slow_threshold_measures_the_query() -> None:
    """Not the sum of its steps. Asserted over the AST, because the comment
    explaining the change necessarily mentions the thing it replaced."""
    from ragorc.pipeline.builder import RAGPipeline

    tree = ast.parse(textwrap.dedent(inspect.getsource(RAGPipeline._finish)))
    assigned = [
        ast.unparse(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "elapsed_ms" for t in node.targets)
    ]
    assert assigned, "no elapsed_ms is computed"
    expression = assigned[0]
    assert "current_trace" not in expression, f"still summing the trace: {expression}"
    assert "started" in expression, expression


def test_the_threshold_is_reached_with_tracing_off() -> None:
    """The step sum is empty when tracing is off, so the warning could not fire on
    the deployments most likely to want it."""
    from ragorc.pipeline.builder import RAGPipeline

    source = inspect.getsource(RAGPipeline._finish)
    assert "started" in inspect.signature(RAGPipeline._finish).parameters
    assert "slow_query_ms" in source


# ---------------------------------------------------------------------------
# /metrics
# ---------------------------------------------------------------------------
class _Counter:
    def __init__(self) -> None:
        self.counted: list[dict[str, Any]] = []

    def labels(self, **kw: Any) -> Any:
        self.counted.append(kw)
        return self

    def inc(self) -> None:
        pass


class _Hist:
    def __init__(self) -> None:
        self.values: list[float] = []

    def observe(self, value: float) -> None:
        self.values.append(value)


class _Metrics:
    def __init__(self) -> None:
        self.queries = _Counter()
        self.latency = _Hist()
        self.cost = _Hist()
        self.groundedness = _Hist()


@pytest.mark.parametrize("outcome", ["failed", "timeout", "cancelled"])
def test_a_query_that_produced_no_response_is_still_counted(outcome: str) -> None:
    """An outage that stops the counter is indistinguishable from a quiet night,
    and it is the opposite of what an alert should fire on."""
    from ragorc.server.app import PipelineName, _record_outcome

    metrics = _Metrics()
    _record_outcome(metrics, PipelineName.NAIVE, outcome, 0.25)

    assert metrics.queries.counted == [{"pipeline": "naive", "outcome": outcome}]
    assert metrics.latency.values == [0.25], "how long it took before failing is the signal"
    assert not metrics.cost.values, "there is no answer to attribute a cost to"
    assert not metrics.groundedness.values


def test_both_query_endpoints_record_an_outcome() -> None:
    """`/query/stream` reached no metric at all, so an SSE-only deployment
    reported zero traffic while serving every request."""
    from ragorc.server import app as app_module

    source = inspect.getsource(app_module.create_app)
    for handler, wanted in (("query(", {"failed", "timeout"}), ("query_stream(", {"failed"})):
        start = source.index(f"async def {handler}")
        body = source[start : start + 4000]
        # Per outcome, not "the call appears somewhere": removing just the failed
        # branch left the timeout branch and the weaker assertion passed, so a
        # crashing deployment still reported no traffic.
        for outcome in wanted:
            assert f'"{outcome}"' in body, f"{handler} does not record a {outcome} outcome"
        assert body.count("_record_outcome(") >= len(wanted), (
            f"{handler} has fewer recorders than terminal states"
        )


def test_the_stream_records_every_terminal_state() -> None:
    """Including a client hanging up: a deployment where most streams are
    abandoned is one an operator wants to see, and it is invisible in the
    answered count."""
    from ragorc.server import app as app_module

    source = inspect.getsource(app_module.create_app)
    start = source.index("async def query_stream(")
    body = source[start : start + 4000]
    for state in ('"cancelled"', '"failed"', '"streamed"'):
        assert state in body, f"the stream never reports {state}"
    assert "finally:" in body, "the outcome is not recorded on every path out"


# ---------------------------------------------------------------------------
# trace_enabled
# ---------------------------------------------------------------------------
def test_every_wiring_honours_trace_enabled() -> None:
    """A privacy control that five of six wirings respect is a privacy control an
    operator cannot rely on."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2] / "ragorc"
    callers = [
        path
        for path in sorted(root.rglob("*.py"))
        if "new_request_context(" in path.read_text() and path.name != "telemetry.py"
    ]
    assert len(callers) >= 4, f"the scan found too few callers: {[p.name for p in callers]}"

    for path in callers:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "new_request_context"
            ):
                continue
            names = {kw.arg for kw in node.keywords}
            assert "trace" in names, (
                f"{path.name}:{node.lineno} opens a context without honouring trace_enabled"
            )


# ---------------------------------------------------------------------------
# log_prompts
# ---------------------------------------------------------------------------
def _printed(value: ast.expr) -> list[str]:
    """What the value shows. A call only measures its arguments, or names a type."""
    if isinstance(value, ast.Call):
        return []
    parts = [child for child in ast.iter_child_nodes(value) if isinstance(child, ast.expr)]
    return [ast.unparse(value), *(text for part in parts for text in _printed(part))]


def test_no_log_line_repeats_a_question_or_an_answer() -> None:
    """``observability.log_prompts`` is off by default and stays off in prod, and twelve
    lines at INFO and above printed the text all the same. DEBUG may."""
    texts = {
        "question=question",
        "question=query.text",
        "query=query.text",
        "query=rewritten",
        "query=follow_up",
        "rewritten=rewritten",
        "follow_up=follow_up",
        "reasoning=route.reasoning",
        "entities=check.next_entities",
        "entities=names",
        "conflicts=conflicts",
    }
    root = Path(__file__).resolve().parents[2] / "ragorc"
    printed = []
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and ast.unparse(node.func.value) == "log"
                and node.func.attr != "debug"
            ):
                continue
            for keyword in node.keywords:
                if texts & {f"{keyword.arg}={text}" for text in _printed(keyword.value)}:
                    printed.append(f"{path.name}:{node.lineno} {keyword.arg}")
    assert printed == []


def test_an_error_does_not_repeat_a_question_or_an_answer() -> None:
    """Every handler logs the text of the error that it caught."""
    text = "is Ada ill?"
    refused = ConstructionError("not permitted", rule="write", question=text)
    invalid = StructuredOutputError("not valid", raw=text)

    assert str(refused) == "not permitted (rule='write')"
    assert str(invalid) == "not valid"
    assert refused.detail["question"] == invalid.detail["raw"] == text


# ---------------------------------------------------------------------------
# The bill over HTTP
# ---------------------------------------------------------------------------
class _Corpus:
    name = "corpus"

    async def retrieve_detailed(self, query: Query, **kw: Any) -> RetrievalResult:
        chunk = Chunk(id="c1", content="refunds take 30 days", document_id="policy")
        return RetrievalResult(chunks=[ScoredChunk(chunk=chunk, score=1.0)])


class _Graph:
    """An operator's own, which spends on the bill it finds open."""

    def __init__(self, llm: BilledLLM) -> None:
        self.llm = llm

    async def query(self, question: str) -> Answer:
        text, _usage = await self.llm.complete(question, stage="answer")
        return Answer(text=text)


@pytest.fixture
def service(tmp_path: Path) -> RagService:
    settings = Settings(
        llm={"api_key": "k"},
        cache={"enabled": False},
        retrieval={"rerank_enabled": False},
        security={
            "enforce_tenant_isolation": False,
            "audit_log_path": str(tmp_path / "audit.jsonl"),
        },
    )
    llm = BilledLLM(cost_per_call=0.01)
    service = RagService(settings)
    service.orchestrated = True
    service.engine = RAGPipeline(
        settings=settings,
        llm=llm,
        vector_store=FakeVectorStore(),
        retriever=_Corpus(),
        generator=AnswerGenerator(llm, settings),
    )
    return service


REQUEST = QueryRequest(question="how long do refunds take?", pipeline=PipelineName.NAIVE)


def _without_orchestration(service: RagService) -> None:
    """As after a start on which the orchestration layer did not build."""
    linear = service.linear
    linear.generator = service.engine.generator
    linear._retrievers[PipelineName.NAIVE] = _Corpus()
    service.engine, service.orchestrated = linear, False


def _audited_answers(service: RagService) -> list[dict[str, Any]]:
    path = service.settings.security.audit_log_path
    assert path is not None
    lines = map(orjson.loads, Path(path).read_text().splitlines())
    return [line for line in lines if line["action"] == "answer"]


def _audited_costs(service: RagService) -> list[float]:
    return [line["cost_usd"] for line in _audited_answers(service)]


async def test_the_service_reports_what_the_pipeline_spent(service: RagService) -> None:
    """The pipeline opens its own ledger inside the one of the service. That one stays
    empty, and every answer was reported as free. Both write an audit line, and only one
    of them may have the cost, or a sum over the log counts it twice."""
    response = await service.query(REQUEST)

    spent = response.usage.cost_usd
    assert spent > 0
    assert response.metadata["cost"]["total_cost_usd"] == spent
    assert response.metadata["cost"]["calls"] == response.usage.calls
    assert sum(_audited_costs(service)) == spent


@pytest.mark.parametrize("orchestrated", [True, False])
async def test_a_stream_ends_with_what_it_cost(service: RagService, orchestrated: bool) -> None:
    """The linear engine, which answers when the orchestration layer did not start, left
    a streamed question in the audit log without an answer and without its cost."""
    if not orchestrated:
        _without_orchestration(service)
    events = [event async for event in service.stream(REQUEST)]

    done = orjson.loads(dict(events)["done"])
    assert done["cost"]["total_cost_usd"] > 0
    assert _audited_costs(service) == [done["cost"]["total_cost_usd"]]


@pytest.mark.parametrize("orchestrated", [True, False])
async def test_a_stream_that_was_hung_up_on_ends_quietly(
    service: RagService, orchestrated: bool
) -> None:
    """Nobody reads it any more, so the event loop closes the generators, in a context
    that has never seen the request. Every one of them logged a traceback."""
    if not orchestrated:
        _without_orchestration(service)
    reported: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    streams = [service.stream(REQUEST, principal="someone")]

    async def read_one_token() -> None:
        async for event, _data in streams[0]:
            if event == "token":
                return

    await asyncio.create_task(read_one_token())
    streams.clear()
    await asyncio.sleep(0.01)

    assert reported == []
    (line,) = _audited_answers(service)
    assert (line["principal"], line["chunks"], line["streamed"]) == ("someone", 1, True)


async def test_a_graph_without_a_ledger_of_its_own_is_billed_too(service: RagService) -> None:
    service.engine = _Graph(BilledLLM(cost_per_call=0.01))

    response = await service.query(REQUEST)

    assert response.metadata["cost"]["total_cost_usd"] == 0.01
    assert _audited_costs(service) == [0.01]
