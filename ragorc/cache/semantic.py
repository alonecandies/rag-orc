"""Semantic answer cache.

The largest single cost lever in a production RAG service: a hit skips the **entire
pipeline** — no retrieval, no reranking, no synthesis — while a hit on one cached
model call saves that one call.

It is also the one tier that could answer a question nobody asked, so it serves an
answer only to the same question: the same text, once
:class:`~ragorc.validate.input.QueryValidator` has cleaned it, from the same tenant
and in the same scope. It used to serve the nearest neighbour above a similarity
threshold, and no threshold can tell the right neighbour from the wrong one: "over
$500?" against "under $500?" scores 0.9924 with the shipped embedder, above most
rephrasings of one question, and in a language the embedder does not know, different
questions can get the very same vector. The settings and the collection keep the
name they were given then.

Storage is a small Qdrant collection rather than a bespoke index: it is already a
dependency, every worker shares it, and it deletes by filter, which is what expiry
and :meth:`SemanticCache.invalidate` need. An entry is found by its id, so the
points carry no vector.

Staleness is the other danger, and TTL alone does not cover it
--------------------------------------------------------------
An answer is a statement about the index *at the moment it was computed*. This
module already refused to cache an abstention for that reason — "serving one
later hides content that has since been added" — and the same sentence is true
of a positive answer with the sign flipped: serving it later shows content that
has since been corrected or removed. Reproduced against a live stack: a policy
edited from "30 days" to "7 days" and re-ingested was still answered "30 days",
because the ingest purge does not reach here.

TTL bounds that window but cannot close it, and an operator who has just fixed a
document does not want to wait an hour. So each entry records the documents its
answer was built from, and :meth:`SemanticCache.invalidate` drops every entry
that cites one. Without that field there is nothing to invalidate *by*: the old
payload was question, answer, timestamp, tenant and scope, so the only available
removal was :meth:`clear`, which drops the collection for every tenant at once.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from typing import Any

import orjson
import structlog

from ragorc.core.errors import StoreUnavailable
from ragorc.core.ids import content_hash, stable_uuid
from ragorc.core.settings import Settings, get_settings

log = structlog.get_logger(__name__)

__all__ = ["SemanticCache", "SemanticHit"]


def scope_key(filters: Any | None = None, top_k: int | None = None, *, pipeline: Any = None) -> str:
    """A stable identity for the retrieval scope a question was answered under.

    Two requests with the same text are not the same request. `filters` narrows
    which passages are admissible and `top_k` changes how many are used, so an
    answer produced under one scope is not the answer to the same question asked
    under another — and filters are how a caller restricts themselves to a subset
    they are entitled to see. Keying only on text and tenant served the first
    caller's answer to the second.

    Sorted before hashing so key order in a filter dict cannot split the cache.
    """
    normalized = orjson.dumps(filters or {}, option=orjson.OPT_SORT_KEYS).decode()
    # The pipeline belongs here for the same reason the other two do: ``graphrag``
    # and ``naive`` answer the same question differently on purpose, which is the
    # whole reason a caller names one. Without it, whichever ran first answered
    # for both — so a benchmark comparing two pipelines measured one of them twice.
    # Optional, so callers with no pipeline concept keep their existing keys.
    selected = getattr(pipeline, "value", pipeline) or ""
    return content_hash("semscope", normalized, str(top_k or ""), str(selected), size=16)


class SemanticHit:
    __slots__ = ("answer", "stored_at")

    def __init__(self, answer: dict[str, Any], stored_at: float):
        self.answer = answer
        self.stored_at = stored_at


class SemanticCache:
    """Answered questions, looked up by their exact text.

    ``kind`` names the shape of the answers. The HTTP service and the library keep
    theirs in one collection and cannot read each other's.
    """

    def __init__(
        self,
        *,
        kind: str = "",
        client: Any = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.kind = kind
        self._client = client
        self.collection = self.settings.cache.semantic_collection
        self._ready = False
        self._init_lock = asyncio.Lock()
        self._expired_deleted_at = 0.0
        self.hits = 0
        self.misses = 0

    async def _ensure(self) -> Any:
        """Build the client and the collection, once, even under a cold fan-out.

        There are two awaits between the `_ready` check and the assignment, so two
        concurrent first requests both saw `_ready` false, both called
        `create_collection`, and the loser's write failed with
        `409 Collection already exists` — silently, since `set` degrades. Measured:
        two concurrent cold writes, one point stored.

        A lock rather than a `collection_exists` retry, because the race is the
        whole of the initialization and not just the create.
        """
        async with self._init_lock:
            return await self._ensure_locked()

    async def _ensure_locked(self) -> Any:
        if self._client is None:
            from ragorc.stores.qdrant.client import build_client

            self._client = build_client(self.settings.qdrant)
        if not self._ready:
            from qdrant_client.models import PayloadSchemaType

            from ragorc.stores.qdrant.collections import ensure_payload_indexes

            existing = await self._client.collection_exists(self.collection)
            if not existing:
                await self._client.create_collection(
                    collection_name=self.collection, vectors_config={}
                )
            # What the deletions filter by. A server in strict mode refuses that
            # without an index.
            await ensure_payload_indexes(
                self._client,
                self.settings,
                collection=self.collection,
                schema={
                    "document_ids": PayloadSchemaType.KEYWORD,
                    "tenant_id": PayloadSchemaType.KEYWORD,
                    "ts": PayloadSchemaType.FLOAT,
                },
            )
            self._ready = True
        return self._client

    def _identity(self, question: str, tenant_id: str | None, scope: str | None) -> dict[str, str]:
        """Everything that has to be the same. Hashed into the id of an entry, and
        stored in it to be compared once more."""
        return {
            "kind": self.kind,
            # Tenant scoping is not optional here: a cache keyed only by question
            # text would leak one tenant's answer to another.
            "tenant_id": tenant_id or "",
            "scope": scope or "",
            "question": question,
        }

    async def get(
        self, question: str, *, tenant_id: str | None = None, scope: str | None = None
    ) -> SemanticHit | None:
        cfg = self.settings.cache
        if not (cfg.enabled and cfg.semantic_enabled):
            return None
        identity = self._identity(question, tenant_id, scope)
        try:
            client = await self._ensure()
            points = await client.retrieve(
                collection_name=self.collection,
                ids=[stable_uuid(*identity.values())],
                with_payload=True,
            )
        except Exception as exc:  # noqa: BLE001 - a cache miss, never an outage
            log.warning("semantic_cache_get_failed", error=str(exc)[:200])
            return None

        payload = (points[0].payload if points else None) or {}
        stored_at = float(payload.get("ts", 0.0))
        expired = stored_at < time.time() - cfg.semantic_ttl_s
        if expired or not identity.items() <= payload.items():
            self.misses += 1
            return None
        self.hits += 1
        log.info("semantic_cache_hit")
        try:
            answer = orjson.loads(payload.get("answer") or b"{}")
        except orjson.JSONDecodeError:
            return None
        return SemanticHit(answer=answer, stored_at=stored_at)

    async def set(
        self,
        question: str,
        answer: dict[str, Any],
        *,
        tenant_id: str | None = None,
        scope: str | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> None:
        """Store one answer.

        ``document_ids`` is what makes the entry invalidatable — see
        :meth:`invalidate`. It is optional because a caller may not know the
        provenance, but an entry stored without it can only ever be removed by TTL
        or :meth:`clear`, so the pipeline always passes it.
        """
        cfg = self.settings.cache
        if not (cfg.enabled and cfg.semantic_enabled):
            return
        # Never cache an abstention. It is a statement about the index at one
        # moment, and serving it later hides content that has since been added.
        if answer.get("abstained"):
            return
        identity = self._identity(question, tenant_id, scope)
        now = time.time()
        try:
            client = await self._ensure()
            from qdrant_client import models

            await client.upsert(
                collection_name=self.collection,
                points=[
                    models.PointStruct(
                        id=stable_uuid(*identity.values()),
                        vector={},
                        payload={
                            **identity,
                            "answer": orjson.dumps(answer).decode(),
                            "ts": now,
                            # A list, matched with MatchAny on the way out. Stored
                            # even when empty is pointless, so it is omitted — an
                            # answer with no sources cites nothing to invalidate.
                            **({"document_ids": sorted(set(document_ids))} if document_ids else {}),
                        },
                    )
                ],
                wait=False,
            )
            if now - self._expired_deleted_at > cfg.semantic_ttl_s:
                self._expired_deleted_at = now
                expired = models.FieldCondition(
                    key="ts", range=models.Range(lt=now - cfg.semantic_ttl_s)
                )
                await client.delete(
                    collection_name=self.collection,
                    points_selector=models.FilterSelector(filter=models.Filter(must=[expired])),
                    wait=False,
                )
        except StoreUnavailable:
            return
        except Exception as exc:  # noqa: BLE001
            log.warning("semantic_cache_set_failed", error=str(exc)[:200])

    async def invalidate(self, document_ids: Sequence[str], *, tenant_id: str | None = None) -> int:
        """Drop every cached answer built from one of these documents.

        Called from the ingest purge, so that correcting a document takes effect on
        the next query rather than at the end of the TTL. Returns the number of
        documents the removal was requested for, not the number of points removed:
        Qdrant's filtered delete does not report a count, and inventing one by
        counting first would double the round trips to produce a number no caller
        uses.

        Entries stored before this field existed, or by a caller that passed no
        provenance, carry no ``document_ids`` and are not matched. They expire by
        TTL as they always did. That is the honest behaviour — a filtered delete
        cannot match a field that is absent — and it is why the ingest path passes
        provenance unconditionally.
        """
        ids = sorted({d for d in document_ids if d})
        if not ids or not (self.settings.cache.enabled and self.settings.cache.semantic_enabled):
            return 0
        try:
            client = await self._ensure()
            from qdrant_client import models

            conditions: list[Any] = [
                models.FieldCondition(key="document_ids", match=models.MatchAny(any=ids))
            ]
            if tenant_id:
                # Scoped for the same reason `get` is: without it one tenant's
                # re-ingest would evict another tenant's answers. Harmless to
                # correctness, but it is their cache hit rate being spent.
                conditions.append(
                    models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id))
                )
            await client.delete(
                collection_name=self.collection,
                points_selector=models.FilterSelector(filter=models.Filter(must=conditions)),
                wait=False,
            )
        except StoreUnavailable:
            return 0
        except Exception as exc:  # noqa: BLE001
            # Never fail an ingest because the answer cache could not be reached.
            # The cost of not invalidating is a stale answer for up to one TTL; the
            # cost of raising is a failed ingest, which is worse and is the thing
            # the operator was in the middle of fixing.
            log.warning(
                "semantic_cache_invalidate_failed", error=str(exc)[:200], documents=len(ids)
            )
            return 0
        log.info("semantic_cache_invalidated", documents=len(ids), tenant_id=tenant_id)
        return len(ids)

    async def clear(self) -> None:
        try:
            client = await self._ensure()
            await client.delete_collection(self.collection)
            self._ready = False
        except Exception as exc:  # noqa: BLE001
            log.warning("semantic_cache_clear_failed", error=str(exc)[:200])

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "tier": "semantic",
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total else 0.0,
        }
