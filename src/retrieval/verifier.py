"""独立回源校验器：直接读取原始只读文件指定行号区间，防止幻觉与行号漂移。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.data_pipeline.cleaner import load_and_clean_jsonl


@dataclass
class VerifiedHit:
    chunk_id: str
    source_type: str
    source_path: str
    line_start: int
    line_end: int
    citation: str
    rerank_score: float
    verified_text: str
    verified: bool


class SourceLineVerifier:
    def __init__(self, raw_readonly_dir: Path) -> None:
        self.raw_readonly_dir = raw_readonly_dir.resolve()

    def verify_hit(
        self, candidate: dict[str, Any], *, cutoff_time: str | None = None,
        date_from: str | None = None, date_to: str | None = None, speaker: str | None = None,
    ) -> VerifiedHit | None:
        rel_path = str(candidate.get("source_path") or "")
        if not rel_path:
            return None
        line_start = int(candidate["line_start"])
        line_end = int(candidate["line_end"])

        try:
            target = (self.raw_readonly_dir / rel_path).resolve()
        except Exception:
            return None
        # 路径穿越防护：必须严格落在 raw_readonly 目录内（防同级目录前缀绕过）
        if not target.is_relative_to(self.raw_readonly_dir) or not target.is_file():
            return None

        if line_start < 1 or line_end < line_start:
            return None
        # 索引过滤只能判断整块是否重叠，最终证据必须逐行核对，包括旧索引。
        records = load_and_clean_jsonl(
            target, self.raw_readonly_dir, candidate["source_type"],
            line_start=line_start, line_end=line_end,
        )
        lower = max(cutoff_time or "", date_from or "")
        chunk_text = candidate.get("text", "")
        matches = [
            r for r in records
            if r.timestamp >= lower and (not date_to or r.timestamp <= date_to)
            and (not speaker or r.speaker == speaker.strip())
            and f"[{r.timestamp}] {r.speaker}: {r.text}" in chunk_text
        ]
        if not matches:
            return None

        # 跳过中间被排除的行，避免把不相关的发言也标为出处。
        ranges: list[tuple[int, int]] = []
        for rec in matches:
            if ranges and ranges[-1][1] + 1 == rec.line_no:
                ranges[-1] = (ranges[-1][0], rec.line_no)
            else:
                ranges.append((rec.line_no, rec.line_no))
        citation = rel_path + ":" + ",".join(
            str(a) if a == b else f"{a}-{b}" for a, b in ranges
        )
        line_start, line_end = matches[0].line_no, matches[-1].line_no
        deduped_verified = list(dict.fromkeys(r.text for r in matches))
        return VerifiedHit(
            chunk_id=candidate["chunk_id"],
            source_type=candidate["source_type"],
            source_path=rel_path,
            line_start=line_start,
            line_end=line_end,
            citation=citation,
            rerank_score=float(candidate.get("rerank_score", 0.0)),
            verified_text="\n".join(deduped_verified),
            verified=True,
        )
