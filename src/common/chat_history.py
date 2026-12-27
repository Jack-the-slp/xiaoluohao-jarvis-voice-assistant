"""Echo 对话历史本地持久化模块（线程安全 JSON 存储，最多保留 200 条）。"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.common.config import PROJECT_ROOT

TZ_SHANGHAI = timezone(timedelta(hours=8))
HISTORY_DIR = PROJECT_ROOT / "data" / "history"
HISTORY_PATH = HISTORY_DIR / "chat_history.json"
MAX_HISTORY_ITEMS = 200

_lock = threading.Lock()


def _read_all_unlocked() -> list[dict[str, Any]]:
    if not HISTORY_PATH.exists():
        return []
    try:
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
    except Exception:
        pass
    return []


def _write_all_unlocked(items: list[dict[str, Any]]) -> None:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    trimmed = items[-MAX_HISTORY_ITEMS:]
    tmp_path = HISTORY_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(trimmed, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(HISTORY_PATH)


def load_history(limit: int = 80) -> list[dict[str, Any]]:
    with _lock:
        items = _read_all_unlocked()
    lim = max(1, min(MAX_HISTORY_ITEMS, int(limit or 80)))
    return items[-lim:]


def _history_entry(role: str, text: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    clean_text = str(text or "").strip()
    if not clean_text:
        return {}
    clean_role = role if role in ("user", "assistant", "system") else "system"
    return {
        "id": uuid.uuid4().hex[:12],
        "ts": datetime.now(TZ_SHANGHAI).strftime("%Y-%m-%d %H:%M:%S"),
        "role": clean_role,
        "text": clean_text,
        "extra": extra if isinstance(extra, dict) else {},
    }


def append_turn(query: str, answer: str, extra: dict[str, Any] | None = None) -> None:
    """一次写入完整问答对，并发请求不会错配。"""
    entries = [_history_entry("user", query), _history_entry("assistant", answer, extra)]
    with _lock:
        _write_all_unlocked(_read_all_unlocked() + [entry for entry in entries if entry])


def append_history(role: str, text: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    entry = _history_entry(role, text, extra)
    if not entry:
        return {}
    with _lock:
        items = _read_all_unlocked()
        items.append(entry)
        _write_all_unlocked(items)
    return entry


def clear_history() -> dict[str, Any]:
    with _lock:
        _write_all_unlocked([])
    return {"ok": True, "message": "已清空本地对话历史。"}


def load_recent_qa_turns(max_turns: int = 6) -> list[dict[str, str]]:
    """从本地对话历史中提取最近 N 轮 user + assistant 配对，供冷启动恢复多轮上下文。"""
    items = load_history(limit=max(40, max_turns * 6))
    pairs: list[dict[str, str]] = []
    pending_user = ""
    for it in items:
        role = it.get("role")
        txt = str(it.get("text") or "").strip()
        if not txt:
            continue
        if role == "user":
            pending_user = txt
        elif role == "assistant" and pending_user:
            pairs.append({"query": pending_user[:240], "answer": txt[:600]})
            pending_user = ""
    return pairs[-max(1, max_turns) :]
