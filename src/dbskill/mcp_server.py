"""技能路由层（dbskill）：标准只读 MCP Server，强制校验数据源白名单与 cutoff_time。"""

from __future__ import annotations

import json
import os
from typing import Any

from src.common.config import load_settings, load_sources, resolve_path
from src.common.observability import TraceContext, TraceLogger
from src.common.privacy import redact_pii
from src.retrieval.bilingual import expand_query_for_books, has_chinese
from src.retrieval.embedder import LocalEmbedder
from src.retrieval.fts_store import FTSStore
from src.retrieval.hybrid_search import HybridSearchEngine
from src.retrieval.reranker import LocalReranker
from src.retrieval.vector_store import LocalVectorStore
from src.retrieval.verifier import SourceLineVerifier


class DBSkillRouter:
    """供 MCP Server 与本地推理中枢共用的只读技能路由核心。"""

    def __init__(self, mock_models: bool = False, lazy_models: bool = False) -> None:
        self.settings = load_settings()
        self.sources = load_sources()
        self.redact_enabled = bool(self.settings["app"]["redact_pii_before_cloud"])

        embed_cfg = self.settings["models"]["embedding"]
        rerank_cfg = self.settings["models"]["reranker"]
        paths = self.settings["paths"]

        self.embedder = LocalEmbedder(
            model_id=embed_cfg["model_id"],
            truncate_dim=int(embed_cfg["truncate_dim"]),
            device=self.settings["hardware"]["device"],
            text_only=bool(embed_cfg["text_only"]),
            mock_mode=mock_models,
            lazy_load=lazy_models,
        )
        self.fts = FTSStore(resolve_path(paths["fts_db_path"]))
        self.vec = LocalVectorStore(resolve_path(paths["lancedb_dir"]), dim=int(embed_cfg["truncate_dim"]))
        self.reranker = LocalReranker(
            model_id=rerank_cfg["model_id"],
            load_in_4bit=bool(rerank_cfg["load_in_4bit"]),
            device=self.settings["hardware"]["device"],
            mock_mode=mock_models,
            lazy_load=lazy_models,
        )
        self.verifier = SourceLineVerifier(resolve_path(paths["raw_readonly_dir"]))
        self.engine = HybridSearchEngine(self.embedder, self.fts, self.vec, self.reranker, self.verifier)
        self.logger = TraceLogger(
            resolve_path(paths["logs_dir"]),
            slow_threshold_sec=float(self.settings["observability"]["slow_query_threshold_sec"]),
        )

    def list_enabled_sources(self) -> list[dict[str, Any]]:
        return [
            {
                "source_id": sid,
                "display_name": cfg["display_name"],
                "cutoff_time": cfg["cutoff_time"],
                "read_only": True,
            }
            for sid, cfg in self.sources.items()
            if cfg.get("enabled", False)
        ]

    def search_source(
        self,
        source_id: str,
        query: str,
        date_from: str | None = None,
        date_to: str | None = None,
        speaker: str | None = None,
        top_k: int = 8,
        trace: TraceContext | None = None,
    ) -> dict[str, Any]:
        """只读查询单个指定数据源，强校验白名单与数据截止时间（cutoff_time）。"""
        if source_id not in self.sources or not self.sources[source_id].get("enabled", False):
            if trace:
                trace.add_audit("source_denied", {"source_id": source_id})
            return {"error": f"数据源未授权或未启用：{source_id}", "hits": []}

        src_cfg = self.sources[source_id]
        cutoff = src_cfg["cutoff_time"]

        # 强制拦截早于 cutoff_time 的越界时间请求
        if date_from and date_from < cutoff:
            if trace:
                trace.add_audit("cutoff_clamped", {"source_id": source_id, "requested": date_from, "cutoff": cutoff})
            date_from = cutoff

        if trace:
            trace.routed_sources.append(source_id)

        # 中英跨语言检索词扩展：查英文原著 books 源时，自动把中文临床问题转为专业英文关键词
        effective_query = query
        if source_id == "books" and has_chinese(query):
            _expanded, en_terms = expand_query_for_books(query)
            if en_terms:
                effective_query = " ".join(en_terms)
                if trace:
                    trace.add_audit("bilingual_query_expanded", {"original": query, "en_terms": en_terms})

        hits = self.engine.search(
            query=effective_query,
            source_types=[source_id],
            cutoff_time=cutoff,
            date_from=date_from,
            date_to=date_to,
            speaker=speaker,
            top_k_final=top_k,
            trace=trace,
        )
        return {
            "source_id": source_id,
            "cutoff_time": cutoff,
            "hits": [
                {
                    "citation": h.citation,
                    "rerank_score": h.rerank_score,
                    "text": redact_pii(h.verified_text, enabled=self.redact_enabled),
                }
                for h in hits
            ],
        }

    def get_non_empty_source_ids(self, force: bool = False) -> set[str]:
        """快速查询当前 FTS 索引中实际存在数据的 source_type（60 秒缓存），跳过空源避免无效检索。"""
        import sqlite3
        import time

        now = time.perf_counter()
        cache = getattr(self, "_non_empty_cache", None)
        cache_ts = getattr(self, "_non_empty_cache_ts", 0.0)
        if not force and cache is not None and (now - cache_ts) < 60.0:
            return cache
        try:
            with sqlite3.connect(str(self.fts.db_path)) as conn:
                rows = conn.execute("SELECT DISTINCT source_type FROM chunks_meta").fetchall()
                result = {str(r[0]) for r in rows}
                self._non_empty_cache = result
                self._non_empty_cache_ts = now
                return result
        except Exception:
            return set(self.sources.keys())

    def search_multi_sources(
        self,
        source_ids: list[str],
        query: str,
        date_from: str | None = None,
        date_to: str | None = None,
        speaker: str | None = None,
        per_source_candidates: int = 12,
        top_k: int = 8,
        trace: TraceContext | None = None,
    ) -> list[dict[str, Any]]:
        """跨多数据源合并查询 + 线程池并行召回 + 逐源 cutoff_time 校验 + 单次全局精排。"""
        from concurrent.futures import ThreadPoolExecutor
        import time
        from src.retrieval.hybrid_search import rrf_fuse

        non_empty = self.get_non_empty_source_ids()
        active_sids = [
            sid for sid in source_ids
            if sid in self.sources and self.sources[sid].get("enabled", False) and (not non_empty or sid in non_empty)
        ]
        if not active_sids:
            return []

        for sid in active_sids:
            cutoff = self.sources[sid]["cutoff_time"]
            if date_from and date_from < cutoff and trace:
                trace.add_audit("cutoff_clamped", {"source_id": sid, "requested": date_from, "cutoff": cutoff})
            if trace:
                trace.routed_sources.append(sid)

        t0 = time.perf_counter()
        zh_sids = [sid for sid in active_sids if sid != "books"]
        has_books = "books" in active_sids

        zh_vec = self.embedder.encode_query(query)
        en_query = query
        en_vec = zh_vec
        if has_books and has_chinese(query):
            _expanded, en_terms = expand_query_for_books(query)
            if en_terms:
                en_query = " ".join(en_terms)
                en_vec = self.embedder.encode_query(en_query)
                if trace:
                    trace.add_audit("bilingual_query_expanded", {"original": query, "en_terms": en_terms})

        def _filter_by_cutoff(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            kept: list[dict[str, Any]] = []
            for item in items:
                sid = str(item.get("source_type") or "")
                cfg = self.sources.get(sid)
                if not cfg:
                    continue
                cutoff = str(cfg.get("cutoff_time") or "")
                ts_end = str(item.get("timestamp_end") or "")
                if cutoff and ts_end and ts_end < cutoff:
                    continue
                kept.append(item)
            return kept

        min_cutoff_zh = min((self.sources[s]["cutoff_time"] for s in zh_sids), default=None)
        eff_from_zh = max(filter(None, [date_from, min_cutoff_zh]), default=None)
        zh_pool_k = max(36, per_source_candidates * 3)
        en_pool_k = max(16, per_source_candidates * 2)

        fts_all: list[dict[str, Any]] = []
        vec_all: list[dict[str, Any]] = []

        # 最多 4 个并行子任务：中文合并 FTS + 中文合并 VEC + 英文 books FTS + 英文 books VEC
        with ThreadPoolExecutor(max_workers=4) as pool_exec:
            futs = []
            if zh_sids:
                futs.append(
                    ("fts", pool_exec.submit(
                        self.fts.search,
                        query=query,
                        source_types=zh_sids,
                        cutoff_time=min_cutoff_zh,
                        date_from=eff_from_zh,
                        date_to=date_to,
                        speaker=speaker,
                        top_k=zh_pool_k,
                    ))
                )
                futs.append(
                    ("vec", pool_exec.submit(
                        self.vec.search,
                        query_vec=zh_vec,
                        source_types=zh_sids,
                        cutoff_time=min_cutoff_zh,
                        date_from=eff_from_zh,
                        date_to=date_to,
                        speaker=speaker,
                        top_k=zh_pool_k,
                    ))
                )
            if has_books:
                b_cutoff = self.sources["books"]["cutoff_time"]
                b_from = max(filter(None, [date_from, b_cutoff]), default=None)
                futs.append(
                    ("fts", pool_exec.submit(
                        self.fts.search,
                        query=en_query,
                        source_types=["books"],
                        cutoff_time=b_cutoff,
                        date_from=b_from,
                        date_to=date_to,
                        speaker=speaker,
                        top_k=en_pool_k,
                    ))
                )
                futs.append(
                    ("vec", pool_exec.submit(
                        self.vec.search,
                        query_vec=en_vec,
                        source_types=["books"],
                        cutoff_time=b_cutoff,
                        date_from=b_from,
                        date_to=date_to,
                        speaker=speaker,
                        top_k=en_pool_k,
                    ))
                )

            for kind, fut in futs:
                try:
                    res = _filter_by_cutoff(fut.result())
                    if kind == "fts":
                        fts_all.extend(res)
                    else:
                        vec_all.extend(res)
                except Exception:
                    pass

        fused = rrf_fuse(fts_all, vec_all, top_n=32)
        if trace:
            trace.mark_stage("hybrid_recall", time.perf_counter() - t0)

        if not fused:
            return []

        t1 = time.perf_counter()
        reranked = self.reranker.rerank(query=query, candidates=fused, top_k=top_k)
        if trace:
            trace.mark_stage("local_rerank", time.perf_counter() - t1)

        t2 = time.perf_counter()
        verified_out: list[dict[str, Any]] = []
        existing_ids = {c["chunk_id"] for c in trace.retrieved_chunks} if trace else set()
        for cand in reranked:
            vh = self.verifier.verify_hit(cand)
            if vh is None:
                if trace:
                    trace.add_audit("verify_failed", {"chunk_id": cand.get("chunk_id"), "source_path": cand.get("source_path")})
                continue
            if trace:
                if vh.chunk_id not in existing_ids:
                    trace.retrieved_chunks.append(
                        {"chunk_id": vh.chunk_id, "citation": vh.citation, "rerank_score": vh.rerank_score}
                    )
                    existing_ids.add(vh.chunk_id)
                if vh.citation not in trace.verified_citations:
                    trace.verified_citations.append(vh.citation)
            verified_out.append(
                {
                    "source_id": str(cand.get("source_type") or ""),
                    "citation": vh.citation,
                    "rerank_score": vh.rerank_score,
                    "text": redact_pii(vh.verified_text, enabled=self.redact_enabled),
                }
            )
        if trace:
            trace.mark_stage("source_verify", time.perf_counter() - t2)
        return verified_out

    def propose_write_action(self, action_type: str, target: str, content: str) -> dict[str, Any]:
        """沙盒只读约束：禁止直接写回，仅输出待用户二次确认的动作提案。"""
        return {
            "status": "REQUIRES_USER_CONFIRMATION",
            "read_only_sandbox": True,
            "proposal": {
                "action_type": action_type,
                "target": target,
                "content": content,
            },
            "message": "推理沙盒无写权限，已生成动作提案，请用户显式确认后走独立写通道执行。",
        }


def run_mcp_server() -> None:
    """启动标准 stdio MCP Server，兼容 mcp 2.x (MCPServer) 与 1.x (FastMCP)。"""
    try:
        from mcp.server.mcpserver import MCPServer as _MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP as _MCPServer

    mock_models = os.getenv("JARVIS_MOCK_MODELS", "false").lower() in ("1", "true", "yes")
    router = DBSkillRouter(mock_models=mock_models, lazy_models=True)
    mcp = _MCPServer("jarvis-dbskill")

    @mcp.tool()
    def list_sources() -> str:
        """列出当前已授权的只读数据源及截止时间。"""
        return json.dumps(router.list_enabled_sources(), ensure_ascii=False)

    @mcp.tool()
    def search_source(
        source_id: str,
        query: str,
        date_from: str | None = None,
        date_to: str | None = None,
        speaker: str | None = None,
        top_k: int = 8,
    ) -> str:
        """在指定个人数据源中执行本地混合检索并完成原文行号回源校验。"""
        trace = TraceContext(query=query)
        result = router.search_source(
            source_id=source_id,
            query=query,
            date_from=date_from,
            date_to=date_to,
            speaker=speaker,
            top_k=top_k,
            trace=trace,
        )
        router.logger.write(trace)
        result["request_id"] = trace.request_id
        return json.dumps(result, ensure_ascii=False)

    @mcp.tool()
    def propose_write_action(action_type: str, target: str, content: str) -> str:
        """生成需用户人工二次确认的写操作提案（发消息/设待办），绝不直接执行写操作。"""
        return json.dumps(router.propose_write_action(action_type, target, content), ensure_ascii=False)

    mcp.run()


if __name__ == "__main__":
    run_mcp_server()
