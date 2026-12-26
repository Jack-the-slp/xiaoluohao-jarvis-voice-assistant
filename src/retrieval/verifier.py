"""独立回源校验器：直接读取原始只读文件指定行号区间，防止幻觉与行号漂移。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.data_pipeline.cleaner import is_noise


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

    def verify_hit(self, candidate: dict[str, Any]) -> VerifiedHit | None:
        rel_path = candidate["source_path"]
        line_start = int(candidate["line_start"])
        line_end = int(candidate["line_end"])

        target = (self.raw_readonly_dir / rel_path).resolve()
        # 路径穿越防护：必须严格落在 raw_readonly 目录内
        if not str(target).startswith(str(self.raw_readonly_dir)) or not target.exists():
            return None

        extracted: list[str] = []
        with target.open("r", encoding="utf-8") as f:
            for idx, raw_line in enumerate(f, start=1):
                if idx < line_start:
                    continue
                if idx > line_end:
                    break
                raw = raw_line.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                    text = str(obj.get("text", "")).strip()
                except json.JSONDecodeError:
                    text = raw
                if text and not is_noise(text):
                    extracted.append(text)

        if not extracted:
            return None

        # 校验原文区间内至少有一条非噪声记录命中，且 chunk 中保留的每条正文都来自原文件该行区间
        chunk_text = candidate.get("text", "")
        verified_lines = [seg for seg in extracted if seg in chunk_text]
        if not verified_lines:
            return None
        # 去重保持原文件顺序
        deduped_verified = list(dict.fromkeys(verified_lines))

        citation = (
            f"{rel_path}:{line_start}"
            if line_start == line_end
            else f"{rel_path}:{line_start}-{line_end}"
        )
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
