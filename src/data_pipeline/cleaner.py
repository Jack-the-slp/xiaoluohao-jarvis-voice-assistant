"""数据清洗、标准化打标与 5 分钟时间窗口去重。"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Iterable

TZ_SHANGHAI = timezone(timedelta(hours=8))

# 过滤系统消息、撤回、纯表情占位
_NOISE_PATTERNS = [
    re.compile(r"^\s*$"),
    re.compile(r"撤回了一条消息"),
    re.compile(r"^(\[[^\]]+\]\s*)+$"),          # 纯 [微笑][捂脸] 等表情占位
    re.compile(r"^你已添加了.*现在可以开始聊天了"),
    re.compile(r"^系统消息[:：]"),
]


@dataclass
class CleanRecord:
    timestamp: str           # ISO 8601 (Asia/Shanghai)
    epoch_sec: float
    speaker: str
    source_type: str
    source_path: str         # 相对 raw_readonly 的规范路径
    line_no: int             # 原始文件 1-indexed 行号
    text: str
    content_hash: str


def normalize_timestamp(raw_ts: str) -> tuple[str, float]:
    dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=TZ_SHANGHAI)
    else:
        dt = dt.astimezone(TZ_SHANGHAI)
    return dt.isoformat(), dt.timestamp()


def is_noise(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return True
    return any(p.search(s) for p in _NOISE_PATTERNS)


def text_fingerprint(text: str) -> str:
    normalized = re.sub(r"\s+", "", text).lower()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]


def load_and_clean_jsonl(
    file_path: Path,
    raw_root: Path,
    source_type: str,
) -> list[CleanRecord]:
    """读取原始 JSONL 文件，过滤噪声并严格保留 1-indexed 原始行号。"""
    rel_path = file_path.relative_to(raw_root).as_posix()
    records: list[CleanRecord] = []
    with file_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            item = json.loads(raw)
            text = str(item.get("text", "")).strip()
            if is_noise(text):
                continue
            iso_ts, epoch = normalize_timestamp(str(item["timestamp"]))
            speaker = str(item.get("speaker") or "unknown").strip() or "unknown"
            records.append(
                CleanRecord(
                    timestamp=iso_ts,
                    epoch_sec=epoch,
                    speaker=speaker,
                    source_type=source_type,
                    source_path=rel_path,
                    line_no=idx,
                    text=text,
                    content_hash=text_fingerprint(text),
                )
            )
    return records


def deduplicate_records(
    records: Iterable[CleanRecord],
    window_minutes: int = 5,
) -> list[CleanRecord]:
    """按时间窗口去重：相同文本指纹在窗口内保留时间最新且出处更完整者。"""
    window_sec = window_minutes * 60
    sorted_recs = sorted(records, key=lambda r: r.epoch_sec)
    kept: list[CleanRecord] = []
    last_seen: dict[str, int] = {}

    for rec in sorted_recs:
        key = rec.content_hash
        if key in last_seen:
            prev_idx = last_seen[key]
            prev = kept[prev_idx]
            if abs(rec.epoch_sec - prev.epoch_sec) <= window_sec:
                # 保留时间更新、或出处路径更完整的记录
                if rec.epoch_sec >= prev.epoch_sec and len(rec.source_path) >= len(prev.source_path):
                    kept[prev_idx] = rec
                continue
        last_seen[key] = len(kept)
        kept.append(rec)

    return kept
