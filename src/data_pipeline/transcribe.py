"""录音转写预处理模块：基于 Gemini Transcribe 1（最长 8 小时 + 8 人说话人分离）。"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

TZ_SHANGHAI = timezone(timedelta(hours=8))


def transcribe_audio_to_jsonl(
    audio_path: Path,
    output_jsonl: Path,
    model_id: str = "gemini-transcribe-1",
    recording_start_iso: str | None = None,
) -> Path:
    """调用 Gemini Transcribe 1 转写本地音频并落盘为带说话人 ID 的标准 JSONL。"""
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("未设置 GEMINI_API_KEY，无法调用 Gemini Transcribe 1。")

    client = genai.Client(api_key=api_key)
    uploaded = client.files.upload(file=str(audio_path))
    prompt = (
        "请精准转写这段中文音频，保留词级时间偏移并区分不同说话人（speaker_1, speaker_2...）。"
        "严格以 JSON 数组返回，每项包含 start_sec, speaker, text 三个字段。"
    )
    resp = client.models.generate_content(
        model=model_id,
        contents=[uploaded, prompt],
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    segments: list[dict[str, Any]] = json.loads(resp.text)

    base_dt = (
        datetime.fromisoformat(recording_start_iso)
        if recording_start_iso
        else datetime.now(TZ_SHANGHAI)
    )
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for seg in segments:
            offset = float(seg.get("start_sec", 0.0))
            ts = (base_dt + timedelta(seconds=offset)).isoformat()
            row = {
                "timestamp": ts,
                "speaker": seg.get("speaker", "unknown"),
                "text": str(seg.get("text", "")).strip(),
                "audio_file": audio_path.name,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return output_jsonl
