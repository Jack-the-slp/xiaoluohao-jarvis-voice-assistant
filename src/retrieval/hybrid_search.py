"""混合检索引擎：FTS5 关键词 + LanceDB 向量双路召回 → RRF 融合 → 精排 → 回源校验。"""

from __future__ import annotations

import time
from typing import Any, Sequence

from src.common.observability import TraceContext
from src.retrieval.embedder import LocalEmbedder
from src.retrieval.fts_store import FTSStore
from src.retrieval.reranker import LocalReranker
from src.retrieval.vector_store import LocalVectorStore
from src.retrieval.verifier import SourceLineVerifier, VerifiedHit


def rrf_fuse(
    fts_hits: Sequence[dict[str, Any]],
    vec_hits: Sequence[dict[str, Any]],
    k: int = 60,
    top_n: int = 30,
) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}

    for rank, item in enumerate(fts_hits, start=1):
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        items[cid] = item

    for rank, item in enumerate(vec_hits, start=1):
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        items.setdefault(cid, item)

    ranked_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_n]
    fused = []
    for cid in ranked_ids:
        entry = dict(items[cid])
        entry["rrf_score"] = round(scores[cid], 6)
        fused.append(entry)
    return fused


class HybridSearchEngine:
    def __init__(
        self,
        embedder: LocalEmbedder,
        fts_store: FTSStore,
        vector_store: LocalVectorStore,
        reranker: LocalReranker,
        verifier: SourceLineVerifier,
    ) -> None:
        self.embedder = embedder
        self.fts_store = fts_store
        self.vector_store = vector_store
        self.reranker = reranker
        self.verifier = verifier

    def search(
        self,
        query: str,
        source_types: Sequence[str] | None = None,
        cutoff_time: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        speaker: str | None = None,
        tiers: Sequence[str] | None = None,
        top_n_candidates: int = 30,
        top_k_final: int = 8,
        trace: TraceContext | None = None,
    ) -> list[VerifiedHit]:
        t0 = time.perf_counter()
        fts_hits = self.fts_store.search(
            query=query,
            source_types=source_types,
            cutoff_time=cutoff_time,
            date_from=date_from,
            date_to=date_to,
            speaker=speaker,
            tiers=tiers,
            top_k=top_n_candidates,
        )
        q_vec = self.embedder.encode_query(query)
        vec_hits = self.vector_store.search(
            query_vec=q_vec,
            profile=self.embedder.vector_profile,
            source_types=source_types,
            cutoff_time=cutoff_time,
            date_from=date_from,
            date_to=date_to,
            speaker=speaker,
            tiers=tiers,
            top_k=top_n_candidates,
        )
        fused = rrf_fuse(fts_hits, vec_hits, top_n=top_n_candidates)
        if trace:
            trace.mark_stage("hybrid_recall", time.perf_counter() - t0)

        t1 = time.perf_counter()
        reranked = self.reranker.rerank(query=query, candidates=fused, top_k=top_k_final)
        if trace:
            trace.mark_stage("local_rerank", time.perf_counter() - t1)

        t2 = time.perf_counter()
        verified_hits: list[VerifiedHit] = []
        for cand in reranked:
            vh = self.verifier.verify_hit(
                cand, cutoff_time=cutoff_time, date_from=date_from, date_to=date_to, speaker=speaker,
            )
            if vh is not None:
                verified_hits.append(vh)
            elif trace:
                trace.add_audit("verify_failed", {
                    "chunk_id": cand.get("chunk_id"),
                    "source_path": cand.get("source_path"),
                })
        if trace:
            trace.mark_stage("source_verify", time.perf_counter() - t2)
            existing_ids = {c["chunk_id"] for c in trace.retrieved_chunks}
            for h in verified_hits:
                if h.chunk_id not in existing_ids:
                    trace.retrieved_chunks.append(
                        {
                            "chunk_id": h.chunk_id,
                            "citation": h.citation,
                            "rerank_score": h.rerank_score,
                        }
                    )
                    existing_ids.add(h.chunk_id)
                if h.citation not in trace.verified_citations:
                    trace.verified_citations.append(h.citation)

        return verified_hits
