"""SQLite FTS5 本地关键词全文检索引擎（零常驻内存，支持中文分词）。"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any, Sequence

from src.data_pipeline.chunker import Chunk

try:
    import jieba
except ImportError:  # pragma: no cover
    jieba = None


_STOPWORDS = frozenset(
    {
        "的", "了", "在", "是", "我", "你", "他", "她", "它", "们", "这", "那", "个", "些", "里", "中", "上", "下",
        "和", "与", "或", "及", "也", "都", "就", "还", "又", "很", "太", "真", "不", "没", "有", "把", "被",
        "给", "让", "对", "到", "从", "向", "按", "用", "以", "为", "而", "但", "却", "并", "着", "过", "啊",
        "呢", "吧", "吗", "呀", "哦", "嘛", "请", "帮", "帮我", "请问", "一下", "一点", "一些", "什么", "啥",
        "怎么", "如何", "为什么", "为何", "哪个", "哪些", "里面", "关于", "有关", "解释", "说说", "讲讲", "聊聊",
        "介绍", "说明", "总结", "展开", "详细", "简单", "简洁", "概要", "核心", "区别", "方法", "意思", "内容",
        "问题", "情况", "时候", "可以", "能", "会", "要", "想", "需要", "应该", "有没有", "能不能", "是不是",
        "the", "is", "are", "was", "were", "a", "an", "of", "in", "on", "to", "for", "with", "and", "or", "by",
        "how", "what", "why", "when", "where", "which", "please", "help", "me", "explain", "about",
    }
)


def tokenize_zh(text: str) -> str:
    """将中文切分为空格分隔的词元供 SQLite FTS5 索引。"""
    if jieba is not None:
        return " ".join(tok.strip() for tok in jieba.cut_for_search(text) if tok.strip())
    # 无 jieba 时的双字/英文降级分词
    tokens = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text)
    bigrams = [tokens[i] + tokens[i + 1] for i in range(len(tokens) - 1)]
    return " ".join(tokens + bigrams)


def extract_fts_query_tokens(query: str, max_tokens: int = 16) -> list[str]:
    """过滤口语停用词并优先保留 2 字以上专业术语，避免 FTS5 被闲聊词截断或污染。"""
    raw_tokens = [t.strip() for t in tokenize_zh(query).split() if t.strip()]
    filtered: list[str] = []
    seen: set[str] = set()
    for t in raw_tokens:
        clean = t.replace('"', "").strip()
        if not clean:
            continue
        low = clean.lower()
        if low in seen or low in _STOPWORDS:
            continue
        # 过滤纯标点符号
        if not re.search(r"[A-Za-z0-9\u4e00-\u9fff]", clean):
            continue
        seen.add(low)
        filtered.append(clean)

    # 若过滤后为空，退回原始非空词元确保不漏查
    if not filtered:
        for t in raw_tokens:
            clean = t.replace('"', "").strip()
            if clean and re.search(r"[A-Za-z0-9\u4e00-\u9fff]", clean) and clean.lower() not in seen:
                seen.add(clean.lower())
                filtered.append(clean)

    # 优先保留长专业术语（>=2 字符），再补单字
    filtered.sort(key=lambda s: (0 if len(s) >= 2 else 1, -len(s)))
    return filtered[:max_tokens]


class FTSStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA cache_size = -65536")
        conn.execute("PRAGMA temp_store = MEMORY")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS chunks_meta (
                    chunk_id TEXT PRIMARY KEY,
                    source_type TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    line_start INTEGER NOT NULL,
                    line_end INTEGER NOT NULL,
                    timestamp_start TEXT NOT NULL,
                    timestamp_end TEXT NOT NULL,
                    speakers TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    text TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    tokenized_text
                );
                """
            )

    def replace_all_chunks(self, chunks: Sequence[Chunk]) -> int:
        """全量重平衡时原子替换索引，彻底清除已删/改名源文件的过期 Chunk。"""
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks_fts")
            conn.execute("DELETE FROM chunks_meta")
            for c in chunks:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks_meta (
                        chunk_id, source_type, source_path, line_start, line_end,
                        timestamp_start, timestamp_end, speakers, tier, text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c.chunk_id, c.source_type, c.source_path, c.line_start, c.line_end,
                        c.timestamp_start, c.timestamp_end, c.speakers, c.tier, c.text,
                    ),
                )
                conn.execute(
                    "INSERT INTO chunks_fts (chunk_id, tokenized_text) VALUES (?, ?)",
                    (c.chunk_id, tokenize_zh(c.text)),
                )
        return len(chunks)

    def upsert_chunks(self, chunks: Sequence[Chunk]) -> int:
        with self._connect() as conn:
            for c in chunks:
                conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (c.chunk_id,))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks_meta (
                        chunk_id, source_type, source_path, line_start, line_end,
                        timestamp_start, timestamp_end, speakers, tier, text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c.chunk_id, c.source_type, c.source_path, c.line_start, c.line_end,
                        c.timestamp_start, c.timestamp_end, c.speakers, c.tier, c.text,
                    ),
                )
                conn.execute(
                    "INSERT INTO chunks_fts (chunk_id, tokenized_text) VALUES (?, ?)",
                    (c.chunk_id, tokenize_zh(c.text)),
                )
        return len(chunks)

    def search(
        self,
        query: str,
        source_types: Sequence[str] | None = None,
        cutoff_time: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        speaker: str | None = None,
        tiers: Sequence[str] | None = None,
        top_k: int = 30,
    ) -> list[dict[str, Any]]:
        tokens = extract_fts_query_tokens(query, max_tokens=16)
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens)

        base_where: list[str] = []
        base_params: list[Any] = []
        if source_types:
            placeholders = ",".join("?" for _ in source_types)
            base_where.append(f"m.source_type IN ({placeholders})")
            base_params.extend(source_types)
        if cutoff_time:
            base_where.append("m.timestamp_end >= ?")
            base_params.append(cutoff_time)
        if date_from:
            base_where.append("m.timestamp_end >= ?")
            base_params.append(date_from)
        if date_to:
            base_where.append("m.timestamp_start <= ?")
            base_params.append(date_to)
        if speaker:
            base_where.append("m.speakers LIKE ?")
            base_params.append(f"%{speaker}%")
        if tiers:
            placeholders = ",".join("?" for _ in tiers)
            base_where.append(f"m.tier IN ({placeholders})")
            base_params.extend(tiers)

        where_sql = f"WHERE {' AND '.join(base_where)}" if base_where else ""
        sql = f"""
            WITH fts_top AS (
                SELECT chunk_id, rank AS bm25_score
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY rank
                LIMIT ?
            )
            SELECT m.*, f.bm25_score
            FROM fts_top f
            JOIN chunks_meta m ON m.chunk_id = f.chunk_id
            {where_sql}
            ORDER BY f.bm25_score ASC
            LIMIT ?
        """

        first_limit = max(240, top_k * 10)
        with self._connect() as conn:
            rows = conn.execute(sql, [fts_query, first_limit, *base_params, top_k]).fetchall()
            # 窄过滤（如极小源或按发言人筛选）首轮未凑够时自动放宽一次，绝不漏查
            if len(rows) < top_k and base_where and first_limit < 1200:
                rows = conn.execute(sql, [fts_query, 1200, *base_params, top_k]).fetchall()
            return [dict(r) for r in rows]
