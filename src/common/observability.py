"""全链路可观测追踪：request_id 串联、分阶段耗时打点与日志回放。"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

TZ_SHANGHAI = timezone(timedelta(hours=8))


@dataclass
class TraceContext:
    request_id: str = field(default_factory=lambda: f"req_{uuid.uuid4().hex[:12]}")
    started_at: float = field(default_factory=time.perf_counter)
    query: str = ""
    stages: dict[str, float] = field(default_factory=dict)
    routed_sources: list[str] = field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    verified_citations: list[str] = field(default_factory=list)
    audit_events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"
    error: str | None = None

    def mark_stage(self, name: str, elapsed_sec: float) -> None:
        self.stages[name] = round(elapsed_sec, 4)

    def add_audit(self, event: str, detail: dict[str, Any]) -> None:
        self.audit_events.append({
            "ts": datetime.now(TZ_SHANGHAI).isoformat(),
            "event": event,
            "detail": detail,
        })

    def to_record(self, slow_threshold_sec: float = 15.0) -> dict[str, Any]:
        total = round(time.perf_counter() - self.started_at, 4)
        return {
            "request_id": self.request_id,
            "timestamp": datetime.now(TZ_SHANGHAI).isoformat(),
            "query": self.query,
            "total_latency_sec": total,
            "is_slow_query": total > slow_threshold_sec,
            "stages_sec": self.stages,
            "routed_sources": self.routed_sources,
            "retrieved_chunks": self.retrieved_chunks,
            "verified_citations": self.verified_citations,
            "audit_events": self.audit_events,
            "status": self.status,
            "error": self.error,
        }


class TraceLogger:
    def __init__(self, logs_dir: Path, slow_threshold_sec: float = 15.0) -> None:
        self.logs_dir = logs_dir
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.slow_threshold_sec = slow_threshold_sec

    def _log_file(self) -> Path:
        day = datetime.now(TZ_SHANGHAI).strftime("%Y-%m-%d")
        return self.logs_dir / f"jarvis_trace_{day}.jsonl"

    def write(self, trace: TraceContext) -> Path:
        path = self._log_file()
        record = trace.to_record(self.slow_threshold_sec)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return path

    def replay(self, request_id: str) -> dict[str, Any] | None:
        """按 request_id 反向回放全链路日志。"""
        for log_file in sorted(self.logs_dir.glob("jarvis_trace_*.jsonl"), reverse=True):
            with log_file.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("request_id") == request_id:
                        return rec
        return None
