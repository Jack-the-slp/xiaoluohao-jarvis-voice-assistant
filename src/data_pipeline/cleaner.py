"""数据清洗、标准化打标与 5 分钟时间窗口去重（具备单行毒丸容错保护）。"""

from __future__ import annotations

import hashlib
from itertools import islice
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


def normalize_timestamp(raw_ts: str, fallback_dt: datetime | None = None) -> tuple[str, float]:
    """将 ISO / 斜杠日期 / Unix 时间戳统一为东八区 ISO 字符串，异常时支持 fallback_dt 兜底。"""
    s = (raw_ts or "").strip()
    dt: datetime | None = None

    if s:
        # 1) 10位秒或13位毫秒时间戳
        if re.fullmatch(r"\d{10}(?:\.\d+)?", s):
            try:
                dt = datetime.fromtimestamp(float(s), TZ_SHANGHAI)
            except (ValueError, OSError, OverflowError):
                dt = None
        elif re.fullmatch(r"\d{13}", s):
            try:
                dt = datetime.fromtimestamp(int(s) / 1000.0, TZ_SHANGHAI)
            except (ValueError, OSError, OverflowError):
                dt = None

        # 2) 标准 ISO 8601
        if dt is None:
            try:
                parsed = datetime.fromisoformat(s.replace("Z", "+00:00"))
                dt = parsed.replace(tzinfo=TZ_SHANGHAI) if parsed.tzinfo is None else parsed.astimezone(TZ_SHANGHAI)
            except ValueError:
                dt = None

        # 3) 常见中文/斜杠/非补零日期格式
        if dt is None:
            norm = (
                s.replace("年", "-")
                .replace("月", "-")
                .replace("日", "")
                .replace("/", "-")
                .replace("T", " ")
                .strip()
            )
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
                try:
                    dt = datetime.strptime(norm, fmt).replace(tzinfo=TZ_SHANGHAI)
                    break
                except ValueError:
                    continue

    if dt is None:
        if fallback_dt is not None:
            dt = fallback_dt if fallback_dt.tzinfo else fallback_dt.replace(tzinfo=TZ_SHANGHAI)
        else:
            raise ValueError(f"无法解析时间戳：{raw_ts!r}")

    return dt.isoformat(), dt.timestamp()


def is_noise(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return True
    return any(p.search(s) for p in _NOISE_PATTERNS)


def text_fingerprint(text: str) -> str:
    normalized = re.sub(r"\s+", "", text).lower()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]


def _read_lines_resilient(file_path: Path, start: int, end: int | None) -> list[str]:
    # 回源只读取目标行范围，编码和行号与入库保持一致。
    for enc, errors in (("utf-8-sig", "strict"), ("gb18030", "strict"), ("utf-8", "replace")):
        try:
            with file_path.open("r", encoding=enc, errors=errors) as stream:
                return list(islice(stream, start - 1, end))
        except UnicodeDecodeError:
            continue
    return []


def load_and_clean_jsonl(
    file_path: Path,
    raw_root: Path,
    source_type: str,
    *, line_start: int = 1, line_end: int | None = None,
) -> list[CleanRecord]:
    """读取原始 JSONL 文件，过滤噪声并严格保留 1-indexed 原始行号；单行损坏自动跳过不崩全库。"""
    rel_path = file_path.relative_to(raw_root).as_posix()
    records: list[CleanRecord] = []
    try:
        fallback_dt = datetime.fromtimestamp(file_path.stat().st_mtime, TZ_SHANGHAI)
        lines = _read_lines_resilient(file_path, line_start, line_end)
    except OSError as exc:
        print(f"[Cleaner Warning] 跳过无法读取的文件 {rel_path}: {exc}")
        return []

    for idx, line in enumerate(lines, start=line_start):
        raw = line.strip()
        if not raw:
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if is_noise(text):
            continue
        raw_ts = str(item.get("timestamp") or "").strip()
        iso_ts, epoch = normalize_timestamp(raw_ts, fallback_dt=fallback_dt)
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
    last_seen: dict[tuple[str, str], int] = {}

    for rec in sorted_recs:
        key = (rec.source_type, rec.content_hash)
        if key in last_seen:
            prev_idx = last_seen[key]
            prev = kept[prev_idx]
            if abs(rec.epoch_sec - prev.epoch_sec) <= window_sec:
                if rec.epoch_sec >= prev.epoch_sec and len(rec.source_path) >= len(prev.source_path):
                    kept[prev_idx] = rec
                continue
        last_seen[key] = len(kept)
        kept.append(rec)

    return kept
