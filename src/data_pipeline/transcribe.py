"""录音转写预处理模块：基于 Gemini Transcribe 1（最长 8 小时 + 8 人说话人分离 + 云端临时文件自动清理）。"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

from src.common.config import is_valid_api_key, load_settings

TZ_SHANGHAI = timezone(timedelta(hours=8))


def transcribe_audio_to_jsonl(
    audio_path: Path,
    output_jsonl: Path,
    model_id: str = "gemini-transcribe-1",
    recording_start_iso: str | None = None,
) -> Path:
    """调用 Gemini Transcribe 1 转写本地音频并落盘为带说话人 ID 的标准 JSONL。"""
    if str(load_settings()["app"]["privacy_mode"]).strip().lower() == "offline":
        raise RuntimeError("离线模式下已停用云端音频转写。")
    from google import genai
    from google.genai import types

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not is_valid_api_key(api_key):
        raise RuntimeError("未设置有效的 GEMINI_API_KEY，无法调用 Gemini Transcribe 1。")

    client = genai.Client(api_key=api_key, http_options={"timeout": 180000})
    uploaded = None
    try:
        uploaded = client.files.upload(file=str(audio_path))
        # 轮询等待大音频文件在云端完成预处理变为 ACTIVE
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            state_obj = getattr(uploaded, "state", None)
            state_name = str(getattr(state_obj, "name", state_obj) or "").upper()
            if not state_name or state_name.split(".")[-1] == "ACTIVE":
                break
            if "FAILED" in state_name:
                raise RuntimeError(f"云端音频预处理失败：{uploaded.name} ({state_name})")
            time.sleep(1.5)
            uploaded = client.files.get(name=uploaded.name)
        else:
            raise TimeoutError("音频预处理超时，未提交转写。")

        prompt = (
            "请精准转写这段中文音频，保留词级时间偏移并区分不同说话人（speaker_1, speaker_2...）。"
            "严格以 JSON 数组返回，每项包含 start_sec, speaker, text 三个字段。"
        )
        resp = client.models.generate_content(
            model=model_id,
            contents=[uploaded, prompt],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        segments: list[dict[str, Any]] = json.loads(resp.text or "[]")
    finally:
        try:
            if getattr(uploaded, "name", None):
                client.files.delete(name=uploaded.name)
        except Exception:
            pass
        finally:
            client.close()

    base_dt = (
        datetime.fromisoformat(recording_start_iso)
        if recording_start_iso
        else datetime.now(TZ_SHANGHAI)
    )
    if base_dt.tzinfo is None:
        base_dt = base_dt.replace(tzinfo=TZ_SHANGHAI)

    if not isinstance(segments, list):
        raise ValueError("转写结果格式异常，已保留原文件。")
    lines = []
    for seg in segments:
        if not isinstance(seg, dict) or not str(seg.get("text") or "").strip():
            continue
        try:
            offset = float(seg.get("start_sec") or 0.0)
            ts = (base_dt + timedelta(seconds=offset)).isoformat()
        except (TypeError, ValueError, OverflowError):
            ts = base_dt.isoformat()
        row = {
            "timestamp": ts,
            "speaker": str(seg.get("speaker") or "unknown"),
            "text": str(seg["text"]).strip(),
            "audio_file": audio_path.name,
        }
        lines.append(json.dumps(row, ensure_ascii=False))
    if not lines:
        raise ValueError("没有有效转写内容，已保留原文件。")
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_jsonl.with_suffix(".jsonl.tmp")
    try:
        tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp_path.replace(output_jsonl)
    finally:
        tmp_path.unlink(missing_ok=True)
    return output_jsonl
