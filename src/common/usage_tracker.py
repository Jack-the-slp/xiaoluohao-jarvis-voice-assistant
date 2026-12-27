"""Gemini API 本地每日用量追踪器（按太平洋时间 PT 午夜自动翻日，对齐 AI Studio 免费层重置口径）。"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.common.config import PROJECT_ROOT

TZ_SHANGHAI = timezone(timedelta(hours=8))
# AI Studio RPD 按太平洋时间（PT）午夜重置；冬季 PST = UTC-8（北京时间 16:00），夏季 PDT = UTC-7（北京时间 15:00）
TZ_PACIFIC = timezone(timedelta(hours=-8))

DEFAULT_TEXT_RPD_LIMIT = 500
DEFAULT_VOICE_SESSIONS_LIMIT = 5
DEFAULT_DAILY_TOKEN_BUDGET = 1_000_000


def _pt_today_str() -> str:
    return datetime.now(TZ_PACIFIC).strftime("%Y-%m-%d")


def _seconds_until_pt_reset() -> int:
    now_pt = datetime.now(TZ_PACIFIC)
    next_midnight = (now_pt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(0, int((next_midnight - now_pt).total_seconds()))


def _new_day_bucket(day_pt: str) -> dict[str, Any]:
    return {
        "day_pt": day_pt,
        "text_requests": 0,
        "voice_sessions": 0,
        "voice_turns": 0,
        "prompt_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "total_tokens": 0,
        "by_model": {},
        "recent": [],
    }


class ApiUsageTracker:
    """线程安全的本地 JSON 用量账本，记录每日请求数、Token 消耗与最近调用流水。"""

    def __init__(self, file_path: Path | None = None) -> None:
        self.file_path = file_path or (PROJECT_ROOT / "data" / "api_usage.json")
        self._lock = threading.Lock()

    def _load(self) -> dict[str, Any]:
        if not self.file_path.exists():
            return {
                "limits": {
                    "text_rpd": DEFAULT_TEXT_RPD_LIMIT,
                    "voice_sessions_rpd": DEFAULT_VOICE_SESSIONS_LIMIT,
                    "daily_tokens": DEFAULT_DAILY_TOKEN_BUDGET,
                },
                "days": {},
            }
        try:
            data = json.loads(self.file_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("invalid")
            data.setdefault("limits", {})
            data["limits"].setdefault("text_rpd", DEFAULT_TEXT_RPD_LIMIT)
            data["limits"].setdefault("voice_sessions_rpd", DEFAULT_VOICE_SESSIONS_LIMIT)
            data["limits"].setdefault("daily_tokens", DEFAULT_DAILY_TOKEN_BUDGET)
            data.setdefault("days", {})
            return data
        except Exception:
            return {
                "limits": {
                    "text_rpd": DEFAULT_TEXT_RPD_LIMIT,
                    "voice_sessions_rpd": DEFAULT_VOICE_SESSIONS_LIMIT,
                    "daily_tokens": DEFAULT_DAILY_TOKEN_BUDGET,
                },
                "days": {},
            }

    def _save(self, data: dict[str, Any]) -> None:
        # 仅保留最近 30 天记录，避免文件膨胀
        days = data.get("days", {})
        if len(days) > 30:
            keep = sorted(days.keys())[-30:]
            data["days"] = {k: days[k] for k in keep}
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.file_path)

    def record_text_call(
        self,
        model: str,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
        total_tokens: int = 0,
        note: str = "",
    ) -> dict[str, Any]:
        total = total_tokens or (prompt_tokens + output_tokens)
        with self._lock:
            data = self._load()
            day = _pt_today_str()
            bucket = data["days"].setdefault(day, _new_day_bucket(day))
            bucket["text_requests"] += 1
            bucket["prompt_tokens"] += max(0, int(prompt_tokens))
            bucket["output_tokens"] += max(0, int(output_tokens))
            bucket["cached_tokens"] += max(0, int(cached_tokens))
            bucket["total_tokens"] += max(0, int(total))

            m_stat = bucket["by_model"].setdefault(model, {"requests": 0, "tokens": 0})
            m_stat["requests"] += 1
            m_stat["tokens"] += max(0, int(total))

            bucket["recent"].insert(
                0,
                {
                    "ts": datetime.now(TZ_SHANGHAI).strftime("%H:%M:%S"),
                    "kind": "text",
                    "model": model,
                    "prompt_tokens": int(prompt_tokens),
                    "output_tokens": int(output_tokens),
                    "total_tokens": int(total),
                    "note": note[:40],
                },
            )
            bucket["recent"] = bucket["recent"][:20]
            self._save(data)
        return self.get_summary()

    def record_voice_session(self, model: str) -> dict[str, Any]:
        with self._lock:
            data = self._load()
            day = _pt_today_str()
            bucket = data["days"].setdefault(day, _new_day_bucket(day))
            bucket["voice_sessions"] += 1
            m_stat = bucket["by_model"].setdefault(model, {"requests": 0, "tokens": 0})
            m_stat["requests"] += 1
            bucket["recent"].insert(
                0,
                {
                    "ts": datetime.now(TZ_SHANGHAI).strftime("%H:%M:%S"),
                    "kind": "voice_session",
                    "model": model,
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "note": "开启全双工语音会话",
                },
            )
            bucket["recent"] = bucket["recent"][:20]
            self._save(data)
        return self.get_summary()

    def record_voice_usage(
        self,
        model: str,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: int = 0,
    ) -> dict[str, Any]:
        total = total_tokens or (prompt_tokens + output_tokens)
        with self._lock:
            data = self._load()
            day = _pt_today_str()
            bucket = data["days"].setdefault(day, _new_day_bucket(day))
            bucket["voice_turns"] += 1
            bucket["prompt_tokens"] += max(0, int(prompt_tokens))
            bucket["output_tokens"] += max(0, int(output_tokens))
            bucket["total_tokens"] += max(0, int(total))
            m_stat = bucket["by_model"].setdefault(model, {"requests": 0, "tokens": 0})
            m_stat["tokens"] += max(0, int(total))
            self._save(data)
        return self.get_summary()

    def update_limits(
        self,
        text_rpd: int | None = None,
        voice_sessions_rpd: int | None = None,
        daily_tokens: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            data = self._load()
            if text_rpd is not None and text_rpd > 0:
                data["limits"]["text_rpd"] = int(text_rpd)
            if voice_sessions_rpd is not None and voice_sessions_rpd > 0:
                data["limits"]["voice_sessions_rpd"] = int(voice_sessions_rpd)
            if daily_tokens is not None and daily_tokens > 0:
                data["limits"]["daily_tokens"] = int(daily_tokens)
            self._save(data)
        return self.get_summary()

    def reset_today(self) -> dict[str, Any]:
        with self._lock:
            data = self._load()
            day = _pt_today_str()
            data["days"][day] = _new_day_bucket(day)
            self._save(data)
        return self.get_summary()

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            data = self._load()
            day = _pt_today_str()
            bucket = data["days"].get(day) or _new_day_bucket(day)
            limits = data["limits"]
            sec_left = _seconds_until_pt_reset()
            hrs, rem = divmod(sec_left, 3600)
            mins = rem // 60

            text_limit = max(1, int(limits.get("text_rpd", DEFAULT_TEXT_RPD_LIMIT)))
            voice_limit = max(1, int(limits.get("voice_sessions_rpd", DEFAULT_VOICE_SESSIONS_LIMIT)))
            token_limit = max(1, int(limits.get("daily_tokens", DEFAULT_DAILY_TOKEN_BUDGET)))

            text_pct = round(min(100.0, bucket["text_requests"] / text_limit * 100.0), 1)
            voice_pct = round(min(100.0, bucket["voice_sessions"] / voice_limit * 100.0), 1)
            token_pct = round(min(100.0, bucket["total_tokens"] / token_limit * 100.0), 1)

            return {
                "day_pt": day,
                "reset_in": f"{hrs}小时{mins}分后重置（PT午夜）",
                "text_requests": bucket["text_requests"],
                "text_rpd_limit": text_limit,
                "text_pct": text_pct,
                "voice_sessions": bucket["voice_sessions"],
                "voice_sessions_limit": voice_limit,
                "voice_pct": voice_pct,
                "voice_turns": bucket["voice_turns"],
                "prompt_tokens": bucket["prompt_tokens"],
                "output_tokens": bucket["output_tokens"],
                "cached_tokens": bucket["cached_tokens"],
                "total_tokens": bucket["total_tokens"],
                "daily_tokens_limit": token_limit,
                "token_pct": token_pct,
                "by_model": bucket["by_model"],
                "recent": bucket["recent"],
            }


usage_tracker = ApiUsageTracker()
