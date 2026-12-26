"""冷热温三层分层与固定前缀热上下文快照生成（最大化 Gemini 4 Neon 隐式缓存命中）。"""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Sequence

from src.data_pipeline.chunker import Chunk
from src.data_pipeline.cleaner import CleanRecord

TZ_SHANGHAI = timezone(timedelta(hours=8))


def classify_tier(
    iso_timestamp: str,
    now: datetime | None = None,
    hot_days: int = 2,
    warm_days: int = 30,
) -> str:
    ref = now or datetime.now(TZ_SHANGHAI)
    dt = datetime.fromisoformat(iso_timestamp)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=TZ_SHANGHAI)
    age_days = (ref - dt).total_seconds() / 86400.0
    if age_days <= hot_days:
        return "hot"
    if age_days <= warm_days:
        return "warm"
    return "cold"


def apply_tiering(
    chunks: Sequence[Chunk],
    now: datetime | None = None,
    hot_days: int = 2,
    warm_days: int = 30,
) -> tuple[list[Chunk], list[Chunk]]:
    """返回 (hot_chunks, indexable_warm_cold_chunks)。"""
    hot_chunks: list[Chunk] = []
    index_chunks: list[Chunk] = []
    for c in chunks:
        c.tier = classify_tier(c.timestamp_end, now=now, hot_days=hot_days, warm_days=warm_days)
        if c.tier == "hot":
            hot_chunks.append(c)
        else:
            index_chunks.append(c)
    return hot_chunks, index_chunks


def build_hot_context_snapshot(
    records: Sequence[CleanRecord],
    output_path: Path,
    now: datetime | None = None,
    hot_days: int = 2,
    max_chars: int = 70000,
) -> tuple[str, int]:
    """按严格时间升序生成近 2 天热上下文快照，固定前缀顺序以稳定触发隐式缓存。"""
    ref = now or datetime.now(TZ_SHANGHAI)
    hot_recs = [
        r for r in records
        if classify_tier(r.timestamp, now=ref, hot_days=hot_days) == "hot"
    ]
    hot_recs.sort(key=lambda r: (r.epoch_sec, r.source_path, r.line_no))

    lines: list[str] = [
        f"# 近 {hot_days} 天热上下文快照（生成时间：{ref.strftime('%Y-%m-%d %H:%M %Z')}）",
        "# 说明：以下记录按时间升序固定排列，供推理层直接命中，无需查询历史向量库。",
    ]
    used_chars = sum(len(x) for x in lines)
    included = 0
    for r in hot_recs:
        entry = f"[{r.timestamp}] ({r.source_path}:{r.line_no}) {r.speaker}: {r.text}"
        if used_chars + len(entry) + 1 > max_chars:
            break
        lines.append(entry)
        used_chars += len(entry) + 1
        included += 1

    content = "\n".join(lines) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return content, included
