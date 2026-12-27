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

        extracted: list[str] = []
        try:
            with target.open("r", encoding="utf-8", errors="replace") as f:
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
                        text = str(obj.get("text", "")).strip() if isinstance(obj, dict) else raw
                    except json.JSONDecodeError:
                        text = raw
                    if text and not is_noise(text):
                        extracted.append(text)
        except OSError:
            return None

        if not extracted:
            return None

        chunk_text = candidate.get("text", "")
        verified_lines = [seg for seg in extracted if seg in chunk_text]
        if not verified_lines:
            return None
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
