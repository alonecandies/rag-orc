# ADR-0007: Three cache tiers, including a semantic one

**Status:** accepted · **Date:** 2026-08-19 · **Amended:** 2026-12-30, the semantic
tier no longer answers a question that is only similar

## Context

The same work recurs constantly in RAG, at several granularities: the same
document is graded for the same query, the same database schema summary is
embedded in every Text-to-SQL prompt, the same chunk is re-embedded on every
re-ingest, and — most valuably — users ask the same question again.

## Decision

Three tiers, checked cheapest-first with read-through promotion:

| Tier | Latency | Scope | Keyed by |
|---|---|---|---|
In-process TTL-LRU | ~200 ns | one worker | exact content hash |
Redis (optional) | ~200 µs | whole fleet | exact content hash |
Semantic (Qdrant) | ~2 ms | whole fleet | the exact question, with its tenant, filters, `top_k` and pipeline |

What gets cached, each behind its own switch: LLM completions and structured
outputs (`cache_llm`), embeddings (`cache_embeddings`), rerank scores
(`cache_rerank`) and DB schema introspection (`cache_schema`).

Retrieval results are **not** cached, and there is no switch for them. The
semantic tier caches the *answer* to a question, which skips retrieval along with
everything else; caching a result set on its own would key on a query whose
filters, tenant and top-k all change what is correct to return, for a saving the
answer cache already collects. This entry previously listed retrieval results as
cached, which was never true.

Three rules that keep it correct:

1. **Never cache a sample.** `temperature > 0` bypasses the cache entirely;
   memoizing a sampled generation defeats the reason for sampling.
2. **Only the same question gets a stored answer.** The semantic tier used to
   compare embeddings, so that the question could come in other words. But the
   order of similarity that an embedder provides is not the order this cache
   needs. On the shipped `BAAI/bge-small-en-v1.5`:

   | Pair | Similarity |
   |---|---|
   | five different questions in Thai, which it does not know | 1.0000, all of them |
   | the inversion below in a question of 30 words | 0.998 |
   | "...over $500?" / "...under $500?" | 0.9924 |
   | "what is X" / "explain X" | 0.9596 |

   A threshold that lets the last pair in lets in the others first. At 0.995 there
   were no paraphrases left to win, and of 12 pairs of long questions that differ in
   one word, 2 still got each other's answer. So the text has to be the same, once
   Unicode and whitespace are normalized.
3. **Content-hash keys, not identity keys.** Because chunk ids are derived from
   content (see `core/ids.py`), an unchanged document's chunks hash identically
   and a full re-ingest becomes a no-op instead of a full re-embed.

Redis failures degrade to a miss and are logged. A cache outage must never become
a service outage.

## Consequences

- The in-memory tier alone divides the effective hit rate by the worker count,
  so `cache.redis_url` should be set as soon as more than one process serves
  traffic.
- The semantic tier catches the question that is asked again, word for word: a
  retried request, a page that is loaded twice, a suggested question. The same
  question in another case or without its question mark is computed again.
- How often that happens cannot be quoted in the abstract, and this ADR should not
  have tried: the 20-40% / "largest cost lever" figure it carried was measured on
  nobody's traffic. Measure it on your own before budgeting for it.
- Cache statistics are first-class: `CostLedger.report()` includes
  `cache_hit_rate`, because a cost report without it is unreadable.
