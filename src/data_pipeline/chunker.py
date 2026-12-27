"""按精准档（200-500字）/紧凑档（1000-1400字）切分 Chunk，并锁定源文件起止行号。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

from src.data_pipeline.cleaner import CleanRecord


@dataclass
class Chunk:
    chunk_id: str
    source_type: str
    source_path: str
    line_start: int
    line_end: int
    timestamp_start: str
    timestamp_end: str
    speakers: str
    text: str
    tier: str = "warm"

    @property
    def citation(self) -> str:
        if self.line_start == self.line_end:
            return f"{self.source_path}:{self.line_start}"
        return f"{self.source_path}:{self.line_start}-{self.line_end}"


def build_chunks(
    records: Sequence[CleanRecord],
    max_chars: int = 500,
    overlap_records: int = 1,
) -> list[Chunk]:
    """按同一源文件将清洗后的记录聚合为语义 chunk，保留精确起止行号。"""
    by_file: dict[str, list[CleanRecord]] = {}
    for rec in records:
        by_file.setdefault(rec.source_path, []).append(rec)

    chunks: list[Chunk] = []
    for source_path, file_recs in by_file.items():
        file_recs.sort(key=lambda r: r.line_no)
        i = 0
        n = len(file_recs)
        while i < n:
            buf: list[CleanRecord] = []
            char_count = 0
            j = i
            while j < n:
                r = file_recs[j]
                line_text = f"[{r.timestamp}] {r.speaker}: {r.text}"
                if buf and (char_count + len(line_text) > max_chars):
                    break
                buf.append(r)
                char_count += len(line_text) + 1
                j += 1

            combined = "\n".join(f"[{r.timestamp}] {r.speaker}: {r.text}" for r in buf)
            speakers = ",".join(sorted({r.speaker for r in buf}))
            raw_id = f"{source_path}:{buf[0].line_no}-{buf[-1].line_no}"
            chunk_id = hashlib.md5(raw_id.encode("utf-8")).hexdigest()[:16]

            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    source_type=buf[0].source_type,
                    source_path=source_path,
                    line_start=buf[0].line_no,
                    line_end=buf[-1].line_no,
                    timestamp_start=min(buf, key=lambda r: r.epoch_sec).timestamp,
                    timestamp_end=max(buf, key=lambda r: r.epoch_sec).timestamp,
                    speakers=speakers,
                    text=combined,
                )
            )
            if j >= n:
                break
            step = max(1, len(buf) - overlap_records)
            i += step

    return chunks
