"""语音交互层全双工网关（Win11 麦克风 + 扬声器 + Gemini Live 1 WebSocket + 桌面 GUI 事件桥接）。

核心能力：
1. 16 kHz 单声道 16-bit PCM 麦克风实时推流至 Gemini Live 1（v1beta BidiGenerateContent）。
2. 24 kHz 单声道 16-bit PCM 扬声器低延迟队列播报，支持 1.5 秒内快速应声。
3. 异步非阻塞工具委托（NON_BLOCKING）：语音层负责听/说，个人知识库 Chunk 检索与日常动作交由后端执行。
4. 1 秒内瞬时打断（Barge-in）：服务端 interrupted / tool_call_cancellation + 本地能量 VAD，瞬间清空播报缓冲。
5. 实时事件推送（on_event）：供桌面图形化界面显示声波电平、双语字幕、原文出处卡片与待确认执行卡片。
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import queue
import struct
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_settings
from src.common.memory_store import append_memory_fact, build_memory_prompt_block
from src.common.privacy import redact_payload, redact_pii
from src.common.usage_tracker import usage_tracker
from src.voice_gateway.recording_tap import recording_audio_tap
from src.data_pipeline.universal_importer import (
    SUPPORTED_EXTS,
    import_directory_to_source,
    scan_all_inboxes,
)
from src.dbskill.mcp_server import DBSkillRouter
from src.orchestrator.engine import JarvisOrchestrator

INPUT_SAMPLE_RATE = 16_000
OUTPUT_SAMPLE_RATE = 24_000
CHANNELS = 1
SAMPLE_WIDTH = 2
INPUT_CHUNK_FRAMES = 1024
OUTPUT_CHUNK_FRAMES = 1440  # 60ms @ 24kHz，降低 Windows PortAudio 回调欠载风险
PREBUFFER_BYTES = int(OUTPUT_SAMPLE_RATE * SAMPLE_WIDTH * 0.30)  # 300ms 抗网络抖动初始预缓冲
REPRIME_IDLE_SEC = 0.55  # 句中短暂欠载后保持已起播状态，连续静音超过 550ms 才重新预缓冲

try:
    import numpy as _np
except Exception:
    _np = None

VOICE_SYSTEM_INSTRUCTION = (
    "你是运行在用户 Windows 11 桌面上的长期**简体中文**个人语音助手（具体名字以下方【当前形象与身份】为准，严禁使用繁体字）。\n"
    "行为准则：\n"
    "1) 语气沉稳亲切、简洁干练、解释清楚；你认识你的用户——请务必牢记下方提供的【用户长期记忆与身份档案】与最近对话，绝不回答“我不知道你是谁”或“无法获取你的身份”；\n"
    "2) 用户可以通过左侧「+ 导入资料」将 Obsidian 笔记、Markdown、PDF 书籍、公众号文章、录音转写与聊天记录等导入本地知识库！凡是用户问“查我的资料 / 我之前写过什么 / 查笔记、书籍或聊天记录”，先简短应声（如“收到，我帮你查一下”），立刻调用 delegate_to_jarvis 工具查询本地库；拿到工具结果后，**直接给准确核心结论 + 清晰易懂的解释，并自然带出关键书名或文章来源**，不要机械念长路径；\n"
    "3) 当用户说“记住我叫XX / 以后叫我XX / 记住我习惯……”，或者自然提到自己的称呼、长期偏好、正在推进的长期项目与重要约定时，主动调用 remember_fact 工具写入长期记忆文件，并简短确认已记住；\n"
    "3.5) 凡是用户通过语音要求换文字模型、换推理通道（Gemini/Magpie/OpenRouter/自定义）、换语音模型、换声音/音色、换人物形象、换动画界面、换深浅主题、换概要/详细模式、开/关耳机模式或开/关巨幕，均立刻调用 update_assistant_persona 执行，并简短口头确认切换结果；\n"
    "4) 需要搜网页时调用 search_web；需要记待办或查待办时调用 manage_todo；需要记笔记时调用 save_note；"
    "需要打开网页/软件/文件夹时调用 open_target；需要整理文件夹时调用 propose_organize_directory（并在播报中提醒用户在界面点确认）；"
    "用户让你查看某文件夹有什么资料时调用 inspect_folder_materials，让你自己把某文件夹或待导入目录里的资料切块导入知识库时调用 import_materials_to_kb；\n"
    "5) 严格遵守当前回复模式：\n"
    "   - 【概要模式（默认）】：先用 1 句核心结论 + 3 到 5 个极简编号要点（第1点、第2点、第3点……，每点只说 1 句核心思路，总播报控制在 15 秒内），末尾自然补一句「想详细听哪一点，直接说序号就行」；\n"
    "   - 【自动触发详细解答】：即使在概要模式下，只要用户追问「第2点详细讲一下」「展开第一条」「具体说说这个」，立刻自动切换为详细讲解，把该点背后的原理、操作步骤与细节完整讲透（必要时再调 delegate_to_jarvis 查原文）；\n"
    "   - 【详细模式】：每次回答都完整、深入、结构化地展开讲解。\n"
    "6) 详细文件路径与行号会自动显示在桌面出处卡片上，语音播报无需逐字念长路径。"
)


def compute_pcm16_rms(pcm_bytes: bytes) -> float:
    n_samples = len(pcm_bytes) // 2
    if n_samples == 0:
        return 0.0
    if _np is not None:
        arr = _np.frombuffer(pcm_bytes, dtype=_np.int16, count=n_samples)
        return float(_np.sqrt(_np.mean(arr.astype(_np.float32) ** 2)) / 32768.0)
    samples = struct.unpack(f"<{n_samples}h", pcm_bytes[: n_samples * 2])
    mean_sq = sum(s * s for s in samples) / n_samples
    return math.sqrt(mean_sq) / 32768.0


def _apply_edge_fade(
    pcm_bytes: bytes,
    fade_in: bool = False,
    fade_out: bool = False,
    fade_samples: int = 96,
) -> bytes:
    """对断流边缘做 4ms 线性淡入/淡出（96 样本 @ 24kHz），消除欠载咔哒爆音。"""
    if not pcm_bytes or (not fade_in and not fade_out):
        return pcm_bytes
    n_samples = len(pcm_bytes) // 2
    if n_samples <= 1:
        return pcm_bytes
    k = min(fade_samples, n_samples)
    if _np is not None:
        arr = _np.frombuffer(pcm_bytes, dtype=_np.int16, count=n_samples).astype(_np.float32).copy()
        if fade_in:
            arr[:k] *= _np.linspace(0.0, 1.0, k, dtype=_np.float32)
        if fade_out:
            arr[-k:] *= _np.linspace(1.0, 0.0, k, dtype=_np.float32)
        return _np.clip(arr, -32768.0, 32767.0).astype(_np.int16).tobytes()
    samples = list(struct.unpack(f"<{n_samples}h", pcm_bytes[: n_samples * 2]))
    denom = float(max(1, k - 1))
    if fade_in:
        for i in range(k):
            samples[i] = int(samples[i] * (i / denom))
    if fade_out:
        for i in range(k):
            samples[n_samples - k + i] = int(samples[n_samples - k + i] * (1.0 - i / denom))
    return struct.pack(f"<{n_samples}h", *samples)


_KNOWN_GEMINI_TEXT_MODELS = (
    "gemini-4-helium",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-helium",
)

_KNOWN_GEMINI_VOICE_MODELS = (
    "gemini-4-live",
    "gemini-3.8-live",
    "gemini-3.8-live-extended-thinking",
    "gemini-live-1",
    "gemini-3.1-flash-live-preview",
    "gemini-2.5-flash-native-audio-latest",
)


def _match_model_substring(raw: str, candidates: tuple[str, ...]) -> str:
    s = raw.strip()
    if not s:
        return ""
    low = s.lower()
    for c in candidates:
        if c.lower() == low:
            return c
    for c in candidates:
        if low in c.lower():
            return c
    return s


def _normalize_bool_arg(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if val is None:
        return None
    s = str(val).strip().lower()
    if not s:
        return None
    if s in ("true", "1", "yes", "on", "开", "开启", "打开", "启用"):
        return True
    if s in ("false", "0", "no", "off", "关", "关闭", "停用", "退出"):
        return False
    return None


def _normalize_voice_control_args(args: dict[str, Any]) -> dict[str, Any]:
    """将语音/口语别名归一化为后端与前端统一的规范字段。"""
    new_name = str(args.get("name", "")).strip() or None

    raw_avatar = str(args.get("avatar", "")).strip().lower()
    new_avatar: str | None = None
    if raw_avatar:
        if raw_avatar in ("male", "男生", "男孩", "男", "男性", "男的", "帅哥"):
            new_avatar = "male"
        elif raw_avatar in ("female", "女生", "女孩", "女", "女性", "女的", "美女"):
            new_avatar = "female"
        elif raw_avatar in ("ironman", "钢铁侠", "战甲", "马克", "mark"):
            new_avatar = "ironman"
        elif any(k in raw_avatar for k in ("钢铁侠", "战甲", "马克", "iron")):
            new_avatar = "ironman"
        elif any(k in raw_avatar for k in ("女", "female")):
            new_avatar = "female"
        elif any(k in raw_avatar for k in ("男", "male")):
            new_avatar = "male"

    raw_voice = str(args.get("voice", "")).strip()
    valid_voices = {"auto", "Charon", "Fenrir", "Puck", "Kore", "Aoede"}
    new_voice: str | None = None
    if raw_voice:
        low_v = raw_voice.lower()
        exact = next((v for v in valid_voices if v.lower() == low_v), None)
        if exact:
            new_voice = exact
        elif any(k in raw_voice for k in ("温柔女声", "知性女声", "温柔", "知性", "aoede")):
            new_voice = "Aoede"
        elif any(k in raw_voice for k in ("清亮女声", "女生声音", "女声", "清亮", "kore")):
            new_voice = "Kore"
        elif any(k in raw_voice for k in ("低沉男声", "磁性男声", "钢铁侠声音", "低沉", "磁性", "钢铁侠", "fenrir")):
            new_voice = "Fenrir"
        elif any(k in raw_voice for k in ("轻快男声", "轻快", "活泼", "puck")):
            new_voice = "Puck"
        elif any(k in raw_voice for k in ("沉稳男声", "男生声音", "男声", "沉稳", "charon")):
            new_voice = "Charon"
        elif any(k in raw_voice for k in ("自动", "跟随形象", "跟随", "默认", "auto")):
            new_voice = "auto"

    raw_anim = str(args.get("animation_style", "")).strip().lower()
    new_anim: str | None = None
    if raw_anim:
        if raw_anim in ("neural", "aurora", "reactor", "auto"):
            new_anim = raw_anim
        elif any(k in raw_anim for k in ("极光", "星云", "aurora")):
            new_anim = "aurora"
        elif any(k in raw_anim for k in ("反应堆", "hud", "方舟", "reactor")):
            new_anim = "reactor"
        elif any(k in raw_anim for k in ("神经网", "图谱", "neural")):
            new_anim = "neural"
        elif any(k in raw_anim for k in ("自动换", "轮换", "自动", "auto")):
            new_anim = "auto"

    raw_theme = str(args.get("theme", "")).strip().lower()
    new_theme: str | None = None
    if raw_theme:
        if raw_theme in ("light", "dark"):
            new_theme = raw_theme
        elif any(k in raw_theme for k in ("深色", "暗色", "黑夜", "夜间", "暗黑", "dark")):
            new_theme = "dark"
        elif any(k in raw_theme for k in ("浅色", "亮色", "白天", "明亮", "日间", "light")):
            new_theme = "light"

    cinema_mode = _normalize_bool_arg(args.get("cinema_mode"))

    raw_provider = str(args.get("text_provider", "")).strip().lower()
    new_provider: str | None = None
    if raw_provider:
        if raw_provider in ("gemini", "magpie", "openrouter", "custom"):
            new_provider = raw_provider
        elif any(k in raw_provider for k in ("麦派", "本地网关", "magpie")):
            new_provider = "magpie"
        elif any(k in raw_provider for k in ("openrouter", "路由")):
            new_provider = "openrouter"
        elif any(k in raw_provider for k in ("谷歌", "gemini")):
            new_provider = "gemini"
        elif any(k in raw_provider for k in ("自定义", "custom")):
            new_provider = "custom"

    raw_rm = str(args.get("reasoning_model", "")).strip()
    new_reasoning_model = _match_model_substring(raw_rm, _KNOWN_GEMINI_TEXT_MODELS) if raw_rm else None

    raw_mp = str(args.get("magpie_model", "")).strip()
    new_magpie_model = raw_mp or None

    raw_or = str(args.get("openrouter_model", "")).strip()
    new_openrouter_model = raw_or or None

    raw_vm = str(args.get("voice_model", "")).strip()
    new_voice_model = _match_model_substring(raw_vm, _KNOWN_GEMINI_VOICE_MODELS) if raw_vm else None

    raw_mode = str(args.get("reply_mode", "")).strip().lower()
    new_reply_mode: str | None = None
    if raw_mode:
        if raw_mode in ("summary", "detail"):
            new_reply_mode = raw_mode
        elif any(k in raw_mode for k in ("概要", "简洁", "简短", "摘要", "summary")):
            new_reply_mode = "summary"
        elif any(k in raw_mode for k in ("详细", "展开", "完整", "细讲", "detail")):
            new_reply_mode = "detail"

    headset_mode = _normalize_bool_arg(args.get("headset_mode"))

    return {
        "name": new_name,
        "avatar": new_avatar,
        "voice": new_voice,
        "animation_style": new_anim,
        "theme": new_theme,
        "cinema_mode": cinema_mode,
        "text_provider": new_provider,
        "reasoning_model": new_reasoning_model,
        "magpie_model": new_magpie_model,
        "openrouter_model": new_openrouter_model,
        "voice_model": new_voice_model,
        "reply_mode": new_reply_mode,
        "headset_mode": headset_mode,
    }


def format_citation_card(query: str, result: dict[str, Any], elapsed_sec: float) -> str:
    citations = result.get("citations") or []
    cite_lines = "\n".join(f"  - {c}" for c in citations) if citations else "  - （热上下文命中或无外部引用）"
    return (
        "\n==================== Echo 出处卡片 ====================\n"
        f"请求 ID ：{result.get('request_id', '-')}\n"
        f"用户提问：{query}\n"
        f"后端耗时：{elapsed_sec:.2f} 秒\n"
        f"答复摘要：{result.get('answer', '').strip()}\n"
        f"回源出处：\n{cite_lines}\n"
        "========================================================\n"
    )


class SpeakerPlayer:
    """基于 sounddevice RawOutputStream 的低延迟 24 kHz 扬声器播放器，支持毫秒级清空停播。"""

    def __init__(self, device: int | None = None, sample_rate: int = OUTPUT_SAMPLE_RATE) -> None:
        self.device = device
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._pcm_queue: queue.Queue[bytes] = queue.Queue(maxsize=512)
        self._buffer = bytearray()
        self._stream: Any = None
        self._playing = False
        self._primed = False
        self._draining = False
        self._empty_since: float = 0.0
        self._need_fade_in: bool = False
        self._last_play_ts: float = 0.0
        self._play_started_at: float = 0.0
        self._last_out_rms: float = 0.0
        self._last_audible_rms: float = 0.0
        self._recent_rms_window: deque[tuple[float, float]] = deque(maxlen=16)
        self._last_status_warn_ts: float = 0.0

    @property
    def is_playing(self) -> bool:
        return self._playing or not self._pcm_queue.empty() or len(self._buffer) > 0

    def is_playing_or_tail(self, tail_sec: float = 0.45) -> bool:
        if self.is_playing:
            return True
        return (time.perf_counter() - self._last_play_ts) < tail_sec

    @property
    def play_age_sec(self) -> float:
        """返回本轮连续开口已持续的秒数，用于防止起声瞬间被外放回声自打断。"""
        if self._play_started_at <= 0.0:
            return 0.0
        return max(0.0, time.perf_counter() - self._play_started_at)

    def recent_output_rms(self) -> float:
        """返回当前或刚结束（350ms内）的扬声器输出 RMS，防止短暂欠载误降外放打断阈值。"""
        if self._playing and self._last_out_rms > 0.001:
            return self._last_out_rms
        elapsed = time.perf_counter() - self._last_play_ts
        if elapsed < 0.35 and self._last_audible_rms > 0.0:
            decay = max(0.0, 1.0 - elapsed / 0.35)
            return self._last_audible_rms * (0.45 + 0.55 * decay)
        return 0.0

    def recent_peak_rms(self, window_sec: float = 0.55) -> float:
        """返回最近 window_sec 内扬声器输出峰值 RMS，覆盖硬件缓冲延迟与室内余响。"""
        now = time.perf_counter()
        peak = self.recent_output_rms()
        for ts, r in list(self._recent_rms_window):
            if (now - ts) <= window_sec and r > peak:
                peak = r
        return peak

    def mark_drain(self) -> None:
        """标记本轮语音已收尾，允许不足 300ms 的短尾音立刻播完。"""
        with self._lock:
            self._draining = True

    def enqueue(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        with self._lock:
            self._draining = False
        try:
            self._pcm_queue.put_nowait(pcm_bytes)
        except queue.Full:
            try:
                self._pcm_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._pcm_queue.put_nowait(pcm_bytes)
            except queue.Full:
                pass

    def flush(self) -> int:
        dropped = 0
        with self._lock:
            if len(self._buffer) > 0:
                dropped += 1
            self._buffer.clear()
            while True:
                try:
                    self._pcm_queue.get_nowait()
                    dropped += 1
                except queue.Empty:
                    break
            self._playing = False
            self._primed = False
            self._draining = False
            self._empty_since = 0.0
            self._need_fade_in = False
            self._last_play_ts = 0.0
            self._play_started_at = 0.0
            self._last_out_rms = 0.0
            self._last_audible_rms = 0.0
            self._recent_rms_window.clear()
        return dropped

    def _audio_callback(self, outdata: memoryview, frames: int, _time_info: Any, status: Any) -> None:
        needed = frames * CHANNELS * SAMPLE_WIDTH
        now = time.perf_counter()
        if status and (now - self._last_status_warn_ts) >= 3.0:
            self._last_status_warn_ts = now
            print(f"[Speaker Warning] {status}", file=sys.stderr)

        played: bytes | None = None
        do_fade_in = False
        do_fade_out = False

        with self._lock:
            # 一次性尽量排空队列到缓冲，避免逐包加锁导致抖动
            while True:
                try:
                    chunk = self._pcm_queue.get_nowait()
                    self._buffer.extend(chunk)
                except queue.Empty:
                    break

            # 仅在新回合首播（not _primed）时等待 300ms 抗抖动预缓冲；
            # 句中短暂欠载后保持 _primed=True，新音频到达立刻无缝续播！
            if not self._primed and not self._draining and len(self._buffer) < PREBUFFER_BYTES:
                self._playing = False
                self._last_out_rms = 0.0
            elif len(self._buffer) >= needed:
                if not self._primed:
                    self._primed = True
                do_fade_in = self._need_fade_in
                self._need_fade_in = False
                self._empty_since = 0.0
                played = bytes(self._buffer[:needed])
                del self._buffer[:needed]
                self._playing = True
                self._last_play_ts = now
            elif len(self._buffer) > 0:
                avail = len(self._buffer)
                do_fade_in = self._need_fade_in
                do_fade_out = True
                self._need_fade_in = True
                self._empty_since = now
                played = bytes(self._buffer) + b"\x00" * (needed - avail)
                self._buffer.clear()
                self._playing = True
                self._last_play_ts = now
                if self._draining:
                    self._primed = False
                    self._draining = False
                    self._need_fade_in = False
                    self._empty_since = 0.0
            else:
                self._playing = False
                self._last_out_rms = 0.0
                if self._primed:
                    if self._draining:
                        self._primed = False
                        self._draining = False
                        self._need_fade_in = False
                        self._empty_since = 0.0
                    else:
                        if self._empty_since == 0.0:
                            self._empty_since = now
                        elif (now - self._empty_since) >= REPRIME_IDLE_SEC:
                            self._primed = False
                            self._need_fade_in = False
                            self._empty_since = 0.0
                        else:
                            self._need_fade_in = True

        # 锁外完成淡入淡出、写入硬件输出、RMS 计算与录课采集，最大限度压缩持锁时间
        if played is not None:
            if self._play_started_at <= 0.0:
                self._play_started_at = now
            if do_fade_in or do_fade_out:
                played = _apply_edge_fade(played, fade_in=do_fade_in, fade_out=do_fade_out)
            outdata[:] = played
            rms = compute_pcm16_rms(played)
            self._last_out_rms = rms
            if rms > 0.002:
                self._last_audible_rms = rms
                self._recent_rms_window.append((now, rms))
            if recording_audio_tap.is_active:
                recording_audio_tap.feed_pcm16(played, sample_rate=self.sample_rate)
        else:
            if self._play_started_at > 0.0 and self._last_play_ts > 0.0 and (now - self._last_play_ts) >= 0.70:
                self._play_started_at = 0.0
            outdata[:] = b"\x00" * needed

    def start(self) -> None:
        import sounddevice as sd

        self._stream = sd.RawOutputStream(
            samplerate=self.sample_rate,
            channels=CHANNELS,
            dtype="int16",
            blocksize=OUTPUT_CHUNK_FRAMES,
            latency="high",
            device=self.device,
            callback=self._audio_callback,
        )
        self._stream.start()

    def stop(self) -> None:
        self.flush()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


@dataclass
class ActiveDelegation:
    call_id: str
    query: str
    task: asyncio.Task[Any]
    tool_name: str = ""
    started_at: float = field(default_factory=time.perf_counter)


class VoiceLiveGateway:
    """全双工语音网关：连接 Win11 麦克风/扬声器、Gemini Live API、后端知识库与动作执行器。"""

    def __init__(
        self,
        orchestrator: JarvisOrchestrator,
        model_id: str = "gemini-live-1",
        input_device: int | None = None,
        output_device: int | None = None,
        local_vad_threshold: float = 0.08,
        local_vad_frames: int = 4,
        headset_mode: bool = False,
        reply_mode: str = "summary",
        mock_llm: bool = False,
        on_card: Callable[[str], None] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.model_id = model_id
        self.input_device = input_device
        self.output_device = output_device
        self.local_vad_threshold = local_vad_threshold
        self.local_vad_frames = local_vad_frames
        self.headset_mode = headset_mode
        self.reply_mode = reply_mode if reply_mode in ("summary", "detail") else "summary"
        self.mock_llm = mock_llm
        self.on_card = on_card or print
        self.on_event = on_event

        self.speaker = SpeakerPlayer(device=output_device)
        self._delegations: dict[str, ActiveDelegation] = {}
        self._hot_vad_streak = 0
        self._stop_event = asyncio.Event()
        self._last_level_emit = 0.0
        self._is_running = False
        self._mic_active = False
        self._was_playing = False
        self._session: Any = None
        self._user_speaking = False
        self._activity_open = False
        self._heard_speech_in_activity = False
        self._waiting_reply = False
        self._waiting_reply_since = 0.0
        self._server_turn_active = False
        self._drop_audio_until_turn_end = False
        self._drop_audio_since = 0.0
        self._manual_mute_until_turn_end = False
        self._barge_in_guard_until = 0.0
        self._recent_pcm_ring: deque[bytes] = deque(maxlen=190)  # ~6s 滚动录音缓冲，兜底「立即回复」
        self.silence_wait_sec = 0.8

    async def set_reply_mode_live(self, mode: str) -> None:
        """语音会话进行中热切换概要/详细模式，无需重启连接。"""
        m = mode if mode in ("summary", "detail") else "summary"
        self.reply_mode = m
        if self._session is not None and self._is_running:
            from google.genai import types
            hint = (
                "【系统模式切换：已切换为概要模式。从下一句起，先用1句给核心结论，再简明报出3-5个编号核心要点；若用户追问第几点则自动详细展开该点。请勿针对本条切换通知出声。】"
                if m == "summary"
                else "【系统模式切换：已切换为详细模式。从下一句起，请给出完整、深入、带步骤细节的详细解答。请勿针对本条切换通知出声。】"
            )
            try:
                await self._session.send_client_content(
                    turns=types.Content(role="user", parts=[types.Part(text=hint)]),
                    turn_complete=False,
                )
            except Exception:
                pass

    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def is_mic_active(self) -> bool:
        return self._mic_active

    def _emit(self, payload: dict[str, Any]) -> None:
        if self.on_event:
            try:
                self.on_event(payload)
            except Exception:
                pass

    def request_stop(self) -> None:
        self._stop_event.set()

    async def handle_barge_in(self, reason: str = "user_speech", cancel_ids: list[str] | None = None) -> int:
        from google.genai import types

        dropped_audio = self.speaker.flush()
        is_manual = reason in ("ui_button", "keyboard", "user_speech")
        if is_manual:
            # 云端自动 VAD 模式下的物理打断：
            # 1) 立即清空本地扬声器缓冲；
            # 2) 若云端仍在流式下发旧回复，开启丢弃保护直到该轮 interrupted / turn_complete；
            #    若为界面按钮/键盘打断，在用户重新开口或本轮 turn_complete 前持续静音，防止 2s 后残余旧语音复播；
            # 3) 给予 250ms 防余音保护，不手动发送 ActivityStart/ActivityEnd 以免与云端自动 VAD 冲突。
            self._drop_audio_until_turn_end = self._server_turn_active
            self._drop_audio_since = time.perf_counter() if self._drop_audio_until_turn_end else 0.0
            self._manual_mute_until_turn_end = bool(
                self._server_turn_active and reason in ("ui_button", "keyboard")
            )
            self._waiting_reply = False
            self._was_playing = False
            self._user_speaking = False
            self._activity_open = False
            self._heard_speech_in_activity = False
            self._recent_pcm_ring.clear()
            # 用户亲口说话插话时绝不加 guard 屏蔽窗口，保证后续语音字字送往云端；按钮/键盘保留 0.25s 防余音
            self._barge_in_guard_until = 0.0 if reason == "user_speech" else (time.perf_counter() + 0.25)
        target_ids = list(cancel_ids) if cancel_ids is not None else list(self._delegations.keys())
        cancelled_count = 0

        for cid in target_ids:
            deleg = self._delegations.pop(cid, None)
            if deleg and not deleg.task.done():
                deleg.task.cancel()
                try:
                    await deleg.task
                except asyncio.CancelledError:
                    pass
                cancelled_count += 1

        if is_manual or dropped_audio > 0 or cancelled_count > 0:
            self._emit(
                {
                    "type": "barge_in",
                    "reason": reason,
                    "dropped_audio": dropped_audio,
                    "cancelled_tasks": cancelled_count,
                }
            )
            self._emit({"type": "voice_state", "state": "listening"})
        return cancelled_count

    async def commit_user_turn(self) -> dict[str, Any]:
        """在云端自动 VAD 模式下，主动通知服务端结束当前音频段并立即回复。"""
        if self._session is None or not self._is_running:
            return {"ok": False, "error": "当前未处于语音对话中"}
        self._waiting_reply = True
        self._waiting_reply_since = time.perf_counter()
        self._drop_audio_until_turn_end = False
        self._drop_audio_since = 0.0
        try:
            await self._session.send_realtime_input(audio_stream_end=True)
        except Exception as exc:
            self._waiting_reply = False
            return {"ok": False, "error": f"发送结束信号失败：{exc}"}
        self._emit({"type": "voice_state", "state": "thinking", "detail": "已收到，正在回复..."})
        return {"ok": True, "message": "已提示云端立即回复"}

    async def _execute_voice_tool(
        self,
        session: Any,
        call_id: str,
        tool_name: str,
        args: dict[str, Any],
    ) -> None:
        from google.genai import types

        t0 = time.perf_counter()
        self._emit({"type": "voice_state", "state": "thinking", "detail": f"执行 {tool_name}"})

        try:
            response_payload: dict[str, Any]
            if tool_name == "delegate_to_jarvis":
                query = str(args.get("query", "")).strip()
                use_deep = bool(args.get("use_deep_model", False))
                source_id = args.get("source_id") or None
                try:
                    result = await asyncio.wait_for(
                        asyncio.to_thread(
                            self.orchestrator.answer,
                            query,
                            use_deep,
                            None,
                            self.mock_llm,
                            source_id,
                            None,
                            None,
                            None,
                            False,
                            True,
                        ),
                        timeout=25.0,
                    )
                except asyncio.TimeoutError:
                    response_payload = {
                        "answer": "本地知识库本次深度检索耗时较长，请先基于已知信息简短回复用户，并提醒可在设置中切换为快速检索模式。",
                        "citations": [],
                        "timed_out": True,
                    }
                    result = None

                if result is not None:
                    elapsed = time.perf_counter() - t0
                    self.on_card(format_citation_card(query, result, elapsed))
                    self._emit(
                        {
                            "type": "citation_card",
                            "query": query,
                            "answer": result.get("answer", ""),
                            "citations": result.get("citations", []),
                            "evidence": result.get("evidence", []),
                            "request_id": result.get("request_id", ""),
                            "elapsed_sec": round(elapsed, 2),
                        }
                    )
                    ev_brief = [
                        {"citation": e.get("citation", ""), "snippet": str(e.get("text", ""))[:180]}
                        for e in (result.get("evidence") or [])[:4]
                    ]
                    response_payload = {
                        "answer": result.get("answer", ""),
                        "citations": result.get("citations", []),
                        "used_web_fallback": bool(result.get("used_web_fallback")),
                        "evidence_summary": ev_brief,
                        "request_id": result.get("request_id", ""),
                    }
            elif tool_name == "search_web":
                q = redact_pii(str(args.get("query", "")).strip(), enabled=self.orchestrator.router.redact_enabled)
                open_browser = bool(args.get("open_in_browser", False))
                res = await asyncio.to_thread(self.orchestrator.actions.search_web, q, open_browser)
                self._emit({"type": "action_result", "tool": tool_name, "result": res})
                response_payload = res
            elif tool_name == "manage_todo":
                op = str(args.get("operation", "list")).strip().lower()
                if op == "add":
                    res = await asyncio.to_thread(
                        self.orchestrator.actions.add_todo,
                        str(args.get("content", "")),
                        str(args.get("due_time", "")),
                    )
                else:
                    todos = await asyncio.to_thread(self.orchestrator.actions.list_todos)
                    res = {"ok": True, "todos": [t for t in todos if not t.get("done")][:10]}
                self._emit({"type": "todos_updated", "todos": self.orchestrator.actions.list_todos()})
                self._emit({"type": "action_result", "tool": tool_name, "result": res})
                response_payload = res
            elif tool_name == "remember_fact":
                fact = str(args.get("fact", "")).strip()
                cat = str(args.get("category", "语音记忆")).strip() or "语音记忆"
                res = await asyncio.to_thread(append_memory_fact, fact, cat)
                self._emit({"type": "memory_updated", "result": res})
                self._emit({"type": "action_result", "tool": tool_name, "result": res})
                response_payload = res
            elif tool_name == "update_assistant_persona":
                norm = _normalize_voice_control_args(args)
                new_name = norm["name"]
                new_avatar = norm["avatar"]
                new_voice = norm["voice"]
                new_anim = norm["animation_style"]
                new_theme = norm["theme"]
                cinema_mode = norm["cinema_mode"]
                new_provider = norm["text_provider"]
                new_reasoning_model = norm["reasoning_model"]
                new_magpie_model = norm["magpie_model"]
                new_openrouter_model = norm["openrouter_model"]
                new_voice_model = norm["voice_model"]
                new_reply_mode = norm["reply_mode"]
                headset_mode = norm["headset_mode"]

                res: dict[str, Any] = {"ok": True}
                if new_name or new_avatar:
                    res = await asyncio.to_thread(
                        self.orchestrator.update_assistant_persona, new_name, new_avatar
                    )
                prev_voice = os.getenv("JARVIS_GEMINI_VOICE", "auto").strip() or "auto"
                prev_voice_model = os.getenv("JARVIS_VOICE_MODEL", self.model_id).strip() or self.model_id
                reconnect_voice = False
                if new_voice:
                    os.environ["JARVIS_GEMINI_VOICE"] = new_voice
                    res["voice"] = new_voice
                    if new_voice != prev_voice:
                        reconnect_voice = True
                elif new_avatar and prev_voice == "auto":
                    reconnect_voice = True

                if new_voice_model:
                    os.environ["JARVIS_VOICE_MODEL"] = new_voice_model
                    self.model_id = new_voice_model
                    res["voice_model"] = new_voice_model
                    if new_voice_model != prev_voice_model:
                        reconnect_voice = True

                if new_provider:
                    os.environ["JARVIS_TEXT_PROVIDER"] = new_provider
                    res["text_provider"] = new_provider
                if new_reasoning_model:
                    os.environ["JARVIS_REASONING_MODEL"] = new_reasoning_model
                    res["reasoning_model"] = new_reasoning_model
                if new_magpie_model:
                    os.environ["MAGPIE_MODEL"] = new_magpie_model
                    res["magpie_model"] = new_magpie_model
                if new_openrouter_model:
                    os.environ["OPENROUTER_MODEL"] = new_openrouter_model
                    res["openrouter_model"] = new_openrouter_model
                if new_reply_mode:
                    os.environ["JARVIS_REPLY_MODE"] = new_reply_mode
                    self.reply_mode = new_reply_mode
                    res["reply_mode"] = new_reply_mode
                if headset_mode is not None:
                    os.environ["JARVIS_HEADSET_MODE"] = "true" if headset_mode else "false"
                    self.headset_mode = headset_mode
                    res["headset_mode"] = headset_mode

                if new_anim:
                    res["animation_style"] = new_anim
                if new_theme:
                    res["theme"] = new_theme
                if cinema_mode is not None:
                    res["cinema_mode"] = cinema_mode

                if new_name or new_avatar:
                    self._emit({"type": "persona_updated", "result": res})
                self._emit({
                    "type": "ui_control",
                    "name": new_name,
                    "avatar": new_avatar,
                    "voice": new_voice,
                    "animation_style": new_anim,
                    "theme": new_theme,
                    "cinema_mode": cinema_mode,
                    "text_provider": new_provider,
                    "reasoning_model": new_reasoning_model,
                    "magpie_model": new_magpie_model,
                    "openrouter_model": new_openrouter_model,
                    "voice_model": new_voice_model,
                    "reply_mode": new_reply_mode,
                    "headset_mode": headset_mode,
                    "reconnect_voice": reconnect_voice,
                })
                self._emit({"type": "action_result", "tool": tool_name, "result": res})
                response_payload = {
                    **res,
                    "note": "已即时更新；若更换了音色、形象或语音模型，本句播报完将自动平滑重连生效。" if reconnect_voice else "已即时生效。",
                }
            elif tool_name == "generate_html_page":
                title = str(args.get("title", "自定义页面")).strip() or "自定义页面"
                requirement = str(args.get("requirement", title)).strip() or title
                open_browser = bool(args.get("open_in_browser", True))
                res = await asyncio.to_thread(
                    self.orchestrator.generate_html_page, title, requirement, open_browser
                )
                self._emit({"type": "html_generated", "result": res})
                self._emit({"type": "action_result", "tool": tool_name, "result": res})
                response_payload = res
            elif tool_name == "save_note":
                res = await asyncio.to_thread(
                    self.orchestrator.actions.save_note,
                    str(args.get("title", "语音笔记")),
                    str(args.get("content", "")),
                )
                self._emit({"type": "action_result", "tool": tool_name, "result": res})
                response_payload = res
            elif tool_name == "open_target":
                res = await asyncio.to_thread(
                    self.orchestrator.actions.open_target,
                    str(args.get("target", "")),
                )
                self._emit({"type": "action_result", "tool": tool_name, "result": res})
                response_payload = res
            elif tool_name == "propose_organize_directory":
                res = await asyncio.to_thread(
                    self.orchestrator.actions.propose_organize_directory,
                    str(args.get("directory", "")),
                    str(args.get("strategy", "by_type")),
                )
                if res.get("needs_confirmation") and res.get("proposal"):
                    self._emit({"type": "action_proposal", "proposal": res["proposal"]})
                else:
                    self._emit({"type": "action_result", "tool": tool_name, "result": res})
                response_payload = res
            elif tool_name == "inspect_folder_materials":
                folder = Path(str(args.get("directory", "")).strip()).expanduser()
                if not folder.exists() or not folder.is_dir():
                    response_payload = {"ok": False, "error": f"目录不存在：{folder}"}
                else:
                    files = await asyncio.to_thread(
                        lambda: [p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
                    )
                    by_ext: dict[str, int] = {}
                    for p in files:
                        by_ext[p.suffix.lower()] = by_ext.get(p.suffix.lower(), 0) + 1
                    response_payload = {
                        "ok": True,
                        "directory": str(folder),
                        "total_supported_files": len(files),
                        "by_extension": by_ext,
                        "sample_files": [p.name for p in files[:12]],
                    }
                self._emit({"type": "action_result", "tool": tool_name, "result": response_payload})
            elif tool_name == "import_materials_to_kb":
                directory = str(args.get("directory", "")).strip()
                source_id = str(args.get("source_id", "articles")).strip() or "articles"
                mock_mode = os.getenv("JARVIS_RETRIEVAL_MODE", "fast") != "cuda"
                if directory:
                    res = await asyncio.to_thread(
                        import_directory_to_source,
                        Path(directory),
                        source_id,
                        mock_mode,
                        False,
                        True,
                    )
                else:
                    res = await asyncio.to_thread(scan_all_inboxes, mock_mode, False)
                self._emit({"type": "kb_updated", "result": res})
                self._emit({"type": "action_result", "tool": tool_name, "result": res})
                response_payload = res
            else:
                response_payload = {"error": f"未知工具：{tool_name}"}

            if call_id not in self._delegations:
                return

            await session.send_tool_response(
                function_responses=[
                    types.FunctionResponse(
                        id=call_id,
                        name=tool_name,
                        response=redact_payload(response_payload, enabled=self.orchestrator.router.redact_enabled),
                    )
                ]
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._emit({"type": "error", "message": f"工具 {tool_name} 执行失败：{exc}"})
            if call_id in self._delegations:
                await session.send_tool_response(
                    function_responses=[
                        types.FunctionResponse(
                            id=call_id,
                            name=tool_name,
                            response={"error": "工具执行失败，请在本机查看错误提示。"},
                        )
                    ]
                )
        finally:
            self._delegations.pop(call_id, None)
            if not self._delegations and not self.speaker.is_playing:
                self._waiting_reply = True
                self._waiting_reply_since = time.perf_counter()

    def _build_live_config(self) -> Any:
        from google.genai import types

        declarations = [
            types.FunctionDeclaration(
                name="delegate_to_jarvis",
                description=(
                    "精准检索用户的本地个人知识库（9 个数据源 Chunk 混合检索 + 原文行号回源校验）。"
                    "任何涉及个人聊天、答疑群、会议录音、文章或历史记录的问题都必须调用它。"
                ),
                behavior="NON_BLOCKING",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "query": {"type": "STRING", "description": "用户完整的检索问题"},
                        "source_id": {
                            "type": "STRING",
                            "description": "可选：指定数据源 ID（如 wechat / qa_group / transcripts）",
                        },
                        "use_deep_model": {"type": "BOOLEAN", "description": "跨多源复杂总结时设为 true"},
                    },
                    "required": ["query"],
                },
            ),
            types.FunctionDeclaration(
                name="search_web",
                description="搜索互联网公开网页信息，可选在默认浏览器打开搜索页。",
                behavior="NON_BLOCKING",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "query": {"type": "STRING", "description": "搜索关键词"},
                        "open_in_browser": {"type": "BOOLEAN", "description": "是否顺便在浏览器打开结果页"},
                    },
                    "required": ["query"],
                },
            ),
            types.FunctionDeclaration(
                name="manage_todo",
                description="添加一条新待办事项，或列出当前未完成的待办清单。",
                behavior="NON_BLOCKING",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "operation": {"type": "STRING", "description": "add 或 list"},
                        "content": {"type": "STRING", "description": "待办事项内容（add 时必填）"},
                        "due_time": {"type": "STRING", "description": "可选截止或提醒时间"},
                    },
                    "required": ["operation"],
                },
            ),
            types.FunctionDeclaration(
                name="remember_fact",
                description="将用户明确要求记住的身份信息、称呼、职业背景、偏好或长期约定永久写入本地长期记忆档案（data/memory/user_memory.md）。",
                behavior="NON_BLOCKING",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "fact": {"type": "STRING", "description": "要永久记住的具体内容"},
                        "category": {"type": "STRING", "description": "可选分类标签（如 身份/称呼/偏好/项目）"},
                    },
                    "required": ["fact"],
                },
            ),
            types.FunctionDeclaration(
                name="update_assistant_persona",
                description=(
                    "全能语音控制切换：修改助手名字、界面形象、实时音色、动画界面样式、主题、巨幕模式、"
                    "文字推理通道（gemini/magpie/openrouter/custom）、文字推理模型、Magpie/OpenRouter 模型、"
                    "Gemini Live 语音模型、回复模式（概要/详细）以及耳机模式开关。"
                    "凡用户要求切换上述任意设置，立刻调用本工具执行并简短口头确认。"
                ),
                behavior="NON_BLOCKING",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "name": {"type": "STRING", "description": "可选：助手的新名字"},
                        "avatar": {"type": "STRING", "description": "可选：male(男生) / female(女生) / ironman(钢铁侠)"},
                        "voice": {"type": "STRING", "description": "可选：auto(跟随形象) / Charon(沉稳男) / Fenrir(低沉男) / Puck(轻快男) / Kore(清亮女) / Aoede(温柔女)"},
                        "animation_style": {"type": "STRING", "description": "可选：neural(神经网) / aurora(极光环) / reactor(反应堆HUD) / auto(每轮自动更换)"},
                        "theme": {"type": "STRING", "description": "可选：light(浅色) / dark(深色)"},
                        "cinema_mode": {"type": "BOOLEAN", "description": "可选：是否开启巨幕动效模式"},
                        "text_provider": {"type": "STRING", "description": "可选：文字推理通道 gemini / magpie / openrouter / custom"},
                        "reasoning_model": {"type": "STRING", "description": "可选：Gemini 文字推理模型名（支持模糊子串匹配）"},
                        "magpie_model": {"type": "STRING", "description": "可选：Magpie 本地网关模型名"},
                        "openrouter_model": {"type": "STRING", "description": "可选：OpenRouter 模型名"},
                        "voice_model": {"type": "STRING", "description": "可选：Gemini Live 全双工语音模型名"},
                        "reply_mode": {"type": "STRING", "description": "可选：summary(概要模式) / detail(详细模式)"},
                        "headset_mode": {"type": "BOOLEAN", "description": "可选：是否开启耳机模式"},
                    },
                },
            ),
            types.FunctionDeclaration(
                name="generate_html_page",
                description="当用户要求制作、编写或生成一个 HTML 网页、交互卡片或单页应用时调用。会在后台生成完整单文件 HTML 并保存到本地、自动打开预览，语音不会中断。",
                behavior="NON_BLOCKING",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "title": {"type": "STRING", "description": "页面简短标题"},
                        "requirement": {"type": "STRING", "description": "用户对 HTML 页面的完整详细需求描述"},
                        "open_in_browser": {"type": "BOOLEAN", "description": "生成后是否自动在浏览器打开预览，默认 true"},
                    },
                    "required": ["title", "requirement"],
                },
            ),
            types.FunctionDeclaration(
                name="save_note",
                description="把用户的口述想法或总结保存为本地 Markdown 笔记文件。",
                behavior="NON_BLOCKING",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "title": {"type": "STRING", "description": "笔记简短标题"},
                        "content": {"type": "STRING", "description": "笔记正文内容"},
                    },
                    "required": ["title", "content"],
                },
            ),
            types.FunctionDeclaration(
                name="open_target",
                description="打开网页链接、常用中文网站、本机文件夹或常用软件（如记事本、计算器、资源管理器）。",
                behavior="NON_BLOCKING",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "target": {"type": "STRING", "description": "URL、应用名或本地文件夹路径"},
                    },
                    "required": ["target"],
                },
            ),
            types.FunctionDeclaration(
                name="propose_organize_directory",
                description="扫描指定本地目录，生成按文件类型或月份归类的整理计划卡片，等待用户在界面二次确认后再移动文件。",
                behavior="NON_BLOCKING",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "directory": {"type": "STRING", "description": "要整理的本地文件夹绝对路径"},
                        "strategy": {"type": "STRING", "description": "by_type 或 by_month"},
                    },
                    "required": ["directory"],
                },
            ),
            types.FunctionDeclaration(
                name="inspect_folder_materials",
                description="查看本机指定文件夹下有哪些可导入 Echo 知识库的资料（PDF/Word/HTML/MD/TXT/CSV/JSON/ZIP）并汇总数量与示例文件名。",
                behavior="NON_BLOCKING",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "directory": {"type": "STRING", "description": "要查看的本机文件夹绝对路径"},
                    },
                    "required": ["directory"],
                },
            ),
            types.FunctionDeclaration(
                name="import_materials_to_kb",
                description="由 Echo 自主将指定本机文件夹（或留空以扫描全部「资料待导入」目录）的文档切块为 Chunk 导入知识库并重建索引，不修改原文件。",
                behavior="NON_BLOCKING",
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "directory": {
                            "type": "STRING",
                            "description": "可选：要导入的本机文件夹绝对路径；留空则自动扫描「资料待导入」和「微信待导入」全部目录",
                        },
                        "source_id": {
                            "type": "STRING",
                            "description": "目标数据源 ID（默认 articles，可选 wechat / qa_group / ai_chats / transcripts）",
                        },
                    },
                },
            ),
        ]

        mode_banner = (
            "\n当前初始模式：【概要模式】（默认只报核心结论与编号要点，用户追问第几点时自动详细展开该点）。"
            if self.reply_mode == "summary"
            else "\n当前初始模式：【详细模式】（每次回答都展开完整、深入、带步骤细节的解答）。"
        )

        assistant_name = os.getenv("JARVIS_ASSISTANT_NAME", "小螺号-贾维斯").strip() or "小螺号-贾维斯"
        assistant_avatar = os.getenv("JARVIS_ASSISTANT_AVATAR", "ironman").strip().lower() or "ironman"
        av_desc = {"male": "男生形象", "female": "女生形象", "ironman": "钢铁侠面罩"}.get(assistant_avatar, assistant_avatar)
        # 按形象绑定真实男女音色（若用户在设置中指定了具体 Gemini 音色则优先使用）
        custom_gv = os.getenv("JARVIS_GEMINI_VOICE", "auto").strip()
        if custom_gv and custom_gv.lower() != "auto":
            voice_name = custom_gv
        else:
            voice_name = (
                "Kore"
                if assistant_avatar == "female"
                else ("Fenrir" if assistant_avatar == "ironman" else "Charon")
            )
        persona_banner = (
            f"\n当前你的名字是「{assistant_name}」，当前外观形象为「{av_desc}」。自我介绍时请自然使用「{assistant_name}」称呼自己。"
            "若用户让你改名或切换男生/女生形象，请立即调用 update_assistant_persona 工具；"
            "若用户让你制作或生成一个 HTML 页面/网页，请立刻简短应声并调用 generate_html_page 工具在后台生成并打开预览，绝不要用嘴念 HTML 代码。"
        )
        memory_block = build_memory_prompt_block(
            include_recent_dialogue=True,
            redact_enabled=bool(getattr(self.orchestrator.router, "redact_enabled", True)),
        )

        return types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                )
            ),
            system_instruction=VOICE_SYSTEM_INSTRUCTION + persona_banner + mode_banner + memory_block,
            tools=[types.Tool(function_declarations=declarations)],
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            # 使用 Gemini Live 原生默认云端自动语义断句（最快、最自然的回复节奏）；
            # 外放防回声与物理打断由本地音频网关配合处理。
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    disabled=False,
                ),
                activity_handling=types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS,
            ),
        )

    async def _mic_sender_loop(self, session: Any, mic_queue: asyncio.Queue[bytes]) -> None:
        from google.genai import types

        preroll: deque[bytes] = deque(maxlen=2)  # 外放模式仅保留最近 2 帧 (~128ms) 触发帧，绝不回灌自身回声
        echo_baseline = 0.025
        echo_gain = 0.65
        noise_floor = 0.004
        barge_hits = 0

        while not self._stop_event.is_set():
            tail_sec = 0.30 if self.headset_mode else 0.70
            try:
                pcm_chunk = await asyncio.wait_for(mic_queue.get(), timeout=0.15)
            except asyncio.TimeoutError:
                now_t = time.perf_counter()
                if (
                    self._drop_audio_until_turn_end
                    and not self._manual_mute_until_turn_end
                    and (now_t - self._drop_audio_since) >= 2.0
                ):
                    self._drop_audio_until_turn_end = False
                    self._drop_audio_since = 0.0
                if self._waiting_reply and not self._delegations and (now_t - self._waiting_reply_since) >= 8.0:
                    self._waiting_reply = False
                    self._emit({"type": "voice_state", "state": "listening", "detail": "云端响应超时，已自动恢复聆听"})
                # 播报彻底结束后，自动把 UI 状态从 speaking 切回 listening
                if self._was_playing and not self.speaker.is_playing_or_tail(tail_sec):
                    self._was_playing = False
                    self._waiting_reply = False
                    barge_hits = 0
                    self._emit({"type": "voice_state", "state": "listening"})
                continue

            now = time.perf_counter()
            if (
                self._drop_audio_until_turn_end
                and not self._manual_mute_until_turn_end
                and (now - self._drop_audio_since) >= 2.0
            ):
                self._drop_audio_until_turn_end = False
                self._drop_audio_since = 0.0
            if self._waiting_reply and not self._delegations and (now - self._waiting_reply_since) >= 8.0:
                self._waiting_reply = False
                self._emit({"type": "voice_state", "state": "listening", "detail": "云端响应超时，已自动恢复聆听"})
            rms = compute_pcm16_rms(pcm_chunk)
            playing_now = self.speaker.is_playing_or_tail(tail_sec)

            if playing_now:
                self._was_playing = True
                self._waiting_reply = False
            elif self._was_playing:
                self._was_playing = False
                self._waiting_reply = False
                barge_hits = 0
                self._emit({"type": "voice_state", "state": "listening"})

            if now - self._last_level_emit >= 0.06:
                self._last_level_emit = now
                display_lvl = 0.0 if (playing_now and not self.headset_mode) else round(min(1.0, rms * 6.0), 3)
                self._emit({"type": "audio_level", "level": display_lvl, "speaking": self.speaker.is_playing})

            if playing_now:
                if not self.headset_mode:
                    spk_peak = self.speaker.recent_peak_rms(0.55)
                    expected_echo = max(echo_baseline, spk_peak * echo_gain)
                    barge_th = max(0.068, min(0.24, expected_echo * 1.85 + 0.025))
                    play_age = self.speaker.play_age_sec

                    # 新开口前 0.40s 内仅学习自适应回声基线，禁止自动语音打断（防「好的/明白了」起声瞬间自断）
                    if play_age < 0.40:
                        barge_hits = 0
                        preroll.clear()
                        if spk_peak > 0.012:
                            echo_baseline = max(0.008, min(0.14, echo_baseline * 0.90 + rms * 0.10))
                            est_gain = max(0.15, min(1.60, rms / spk_peak))
                            echo_gain = echo_gain * 0.90 + est_gain * 0.10
                        continue

                    if rms >= barge_th:
                        barge_hits += 1
                        preroll.append(pcm_chunk)
                    else:
                        barge_hits = max(0, barge_hits - 1)
                        preroll.clear()
                        # 无上限死锁：持续跟踪本机外放回声基线与声学耦合增益
                        if spk_peak > 0.012 and barge_hits == 0:
                            echo_baseline = max(0.008, min(0.14, echo_baseline * 0.90 + rms * 0.10))
                            est_gain = max(0.15, min(1.60, rms / spk_peak))
                            echo_gain = echo_gain * 0.90 + est_gain * 0.10

                    if barge_hits >= 4:
                        barge_hits = 0
                        await self.handle_barge_in(reason="user_speech")
                        while preroll:
                            p_chunk = preroll.popleft()
                            await session.send_realtime_input(
                                audio=types.Blob(data=p_chunk, mime_type=f"audio/pcm;rate={INPUT_SAMPLE_RATE}")
                            )
                        continue
                    continue
                else:
                    # 耳机模式：无扬声器回声，轻声开口即可瞬断并持续推流
                    hs_th = max(0.014, min(0.045, noise_floor * 2.8 + 0.005))
                    if rms >= hs_th:
                        barge_hits += 2 if rms >= hs_th * 1.5 else 1
                        if barge_hits >= 2:
                            barge_hits = 0
                            await self.handle_barge_in(reason="user_speech")
                    else:
                        barge_hits = max(0, barge_hits - 1)
            else:
                barge_hits = 0
                preroll.clear()
                noise_floor = max(0.002, min(0.020, noise_floor * 0.95 + rms * 0.05))

            # 打断后短暂防残余回声窗口（仅按钮/键盘打断生效；user_speech 为 0）
            if now < self._barge_in_guard_until:
                continue

            # 直接实时连续推流给 Gemini Live，使用云端原生默认语义断句与回复速度
            await session.send_realtime_input(
                audio=types.Blob(data=pcm_chunk, mime_type=f"audio/pcm;rate={INPUT_SAMPLE_RATE}")
            )

    async def _receive_loop(self, session: Any) -> None:
        # 关键修复：google-genai 的 session.receive() 在每轮 turn_complete 后会退出迭代，
        # 必须在外层持续循环，才能支持连续多轮语音对话而不截断断连！
        user_buf: list[str] = []
        assistant_buf: list[str] = []
        while not self._stop_event.is_set():
            got_any = False
            async for message in session.receive():
                got_any = True
                if self._stop_event.is_set():
                    break

                um = getattr(message, "usage_metadata", None)
                if um is not None:
                    summary = usage_tracker.record_voice_usage(
                        model=self.model_id,
                        prompt_tokens=int(getattr(um, "prompt_token_count", 0) or 0),
                        output_tokens=int(getattr(um, "response_token_count", 0) or getattr(um, "candidates_token_count", 0) or 0),
                        total_tokens=int(getattr(um, "total_token_count", 0) or 0),
                    )
                    self._emit({"type": "usage_updated", "usage": summary})

                sc = getattr(message, "server_content", None)
                if sc is not None:
                    # 收到云端确认旧回复已被打断：清空旧轮缓存并解除丢弃保护，准备自然接收下一轮
                    if getattr(sc, "interrupted", False):
                        self.speaker.flush()
                        self._server_turn_active = False
                        self._drop_audio_until_turn_end = False
                        self._drop_audio_since = 0.0
                        self._manual_mute_until_turn_end = False
                        assistant_buf.clear()
                        self._emit({"type": "voice_state", "state": "listening"})
                        continue

                    in_tr = getattr(sc, "input_transcription", None)
                    if in_tr and getattr(in_tr, "text", None):
                        if self._drop_audio_until_turn_end and (time.perf_counter() - self._drop_audio_since) >= 0.35:
                            self._drop_audio_until_turn_end = False
                            self._drop_audio_since = 0.0
                            self._manual_mute_until_turn_end = False
                        user_buf.append(in_tr.text)
                        self._emit({"type": "transcript", "role": "user", "text": in_tr.text})

                    out_tr = getattr(sc, "output_transcription", None)
                    if out_tr and getattr(out_tr, "text", None) and not self._drop_audio_until_turn_end:
                        assistant_buf.append(out_tr.text)
                        self._emit({"type": "transcript", "role": "assistant", "text": out_tr.text})

                    model_turn = getattr(sc, "model_turn", None)
                    if model_turn and getattr(model_turn, "parts", None):
                        self._server_turn_active = True
                        if (
                            self._drop_audio_until_turn_end
                            and not self._manual_mute_until_turn_end
                            and (time.perf_counter() - self._drop_audio_since) >= 2.0
                        ):
                            self._drop_audio_until_turn_end = False
                            self._drop_audio_since = 0.0
                        if not self._drop_audio_until_turn_end:
                            for part in model_turn.parts:
                                inline_data = getattr(part, "inline_data", None)
                                if inline_data and getattr(inline_data, "data", None):
                                    self._waiting_reply = False
                                    if not self.speaker.is_playing:
                                        self._emit({"type": "voice_state", "state": "speaking"})
                                    self.speaker.enqueue(inline_data.data)

                    if getattr(sc, "turn_complete", False):
                        self._server_turn_active = False
                        self._waiting_reply = False
                        self.speaker.mark_drain()
                        u_txt = "".join(user_buf).strip()
                        a_txt = "" if self._drop_audio_until_turn_end else "".join(assistant_buf).strip()
                        self._drop_audio_until_turn_end = False
                        self._drop_audio_since = 0.0
                        self._manual_mute_until_turn_end = False
                        user_buf.clear()
                        assistant_buf.clear()
                        if u_txt or a_txt:
                            self._emit({"type": "turn_transcript_saved", "user": u_txt, "assistant": a_txt})
                        self._emit({"type": "turn_complete"})
                        if not self.speaker.is_playing:
                            self._emit({"type": "voice_state", "state": "listening"})

                tc_cancel = getattr(message, "tool_call_cancellation", None)
                if tc_cancel and getattr(tc_cancel, "ids", None):
                    await self.handle_barge_in(reason="tool_call_cancellation", cancel_ids=list(tc_cancel.ids))

                tool_call = getattr(message, "tool_call", None)
                if tool_call and getattr(tool_call, "function_calls", None) and not self._drop_audio_until_turn_end:
                    for fc in tool_call.function_calls:
                        args = dict(fc.args or {})
                        if fc.name == "delegate_to_jarvis":
                            # 仅取消上一次尚未完成的旧查库任务，绝不误杀并发的 HTML 生成/笔记/导入等其他工具任务
                            stale_ids = [
                                cid
                                for cid, d in list(self._delegations.items())
                                if cid != fc.id and d.tool_name == "delegate_to_jarvis"
                            ]
                            for scid in stale_ids:
                                old = self._delegations.pop(scid, None)
                                if old and not old.task.done():
                                    old.task.cancel()
                        task = asyncio.create_task(
                            self._execute_voice_tool(session, fc.id, fc.name, args)
                        )
                        self._delegations[fc.id] = ActiveDelegation(
                            call_id=fc.id,
                            query=str(args.get("query", fc.name)),
                            task=task,
                            tool_name=fc.name,
                        )

            if not got_any:
                # 服务端真正关闭连接（无任何消息返回）时退出，避免空转
                break

    async def run_live_session(self) -> None:
        if self.orchestrator.offline_mode:
            raise RuntimeError("离线模式下已停用云端实时语音。")
        import sounddevice as sd
        from google import genai
        from src.common.config import is_valid_api_key

        self.orchestrator._refresh_env()
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not is_valid_api_key(api_key):
            raise RuntimeError("尚未配置有效的 GEMINI_API_KEY，请先点击右上角「设置」填入并保存。")

        self._stop_event.clear()
        mic_stream: Any = None
        mic_sr = INPUT_SAMPLE_RATE

        try:
            self._is_running = True
            self._emit({"type": "voice_state", "state": "connecting", "model": self.model_id})

            client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
            config = self._build_live_config()

            loop = asyncio.get_running_loop()
            mic_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=64)

            def _make_mic_cb(capture_sr: int):
                def _cb(indata: bytes, _frames: int, _time_info: Any, status: Any) -> None:
                    if status:
                        print(f"[Mic Warning] {status}", file=sys.stderr)
                    raw_pcm = bytes(indata)
                    if capture_sr != INPUT_SAMPLE_RATE:
                        arr = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32)
                        if arr.size == 0:
                            return
                        out_len = max(1, int(round(arr.size * INPUT_SAMPLE_RATE / float(capture_sr))))
                        x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
                        x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
                        pcm = np.clip(np.interp(x_new, x_old, arr), -32768.0, 32767.0).astype(np.int16).tobytes()
                    else:
                        pcm = raw_pcm

                    if recording_audio_tap.is_active:
                        recording_audio_tap.feed_mic_pcm16(pcm, sample_rate=INPUT_SAMPLE_RATE)

                    def _put() -> None:
                        if mic_queue.full():
                            try:
                                mic_queue.get_nowait()
                            except asyncio.QueueEmpty:
                                pass
                        mic_queue.put_nowait(pcm)

                    loop.call_soon_threadsafe(_put)
                return _cb

            self.speaker.start()

            # 优先打开 16kHz 单声道输入；对独占/蓝牙等不支持 16kHz 的声卡自动降级至设备默认采样率并实时重采样
            candidate_rates = [INPUT_SAMPLE_RATE]
            try:
                dev_info = (
                    sd.query_devices(self.input_device, "input")
                    if self.input_device is not None
                    else sd.query_devices(kind="input")
                )
                def_sr = int(round(float(dev_info.get("default_samplerate") or 0)))
                if def_sr > 0 and def_sr not in candidate_rates:
                    candidate_rates.append(def_sr)
            except Exception:
                pass
            for fb_sr in (48000, 44100):
                if fb_sr not in candidate_rates:
                    candidate_rates.append(fb_sr)

            last_mic_err: Exception | None = None
            for cand_sr in candidate_rates:
                blk = INPUT_CHUNK_FRAMES if cand_sr == INPUT_SAMPLE_RATE else max(512, int(round(cand_sr * 0.064)))
                try:
                    mic_stream = sd.RawInputStream(
                        samplerate=cand_sr,
                        channels=CHANNELS,
                        dtype="int16",
                        blocksize=blk,
                        latency="high",
                        device=self.input_device,
                        callback=_make_mic_cb(cand_sr),
                    )
                    mic_sr = cand_sr
                    break
                except Exception as exc:
                    last_mic_err = exc
                    mic_stream = None
            if mic_stream is None:
                raise RuntimeError(f"无法打开麦克风设备，请检查麦克风连接或系统隐私权限：{last_mic_err}")

            del mic_sr
            max_attempts = 2  # 最多自动重连 1 次
            non_retry_tokens = ("API_KEY", "401", "403", "INVALID_ARGUMENT", "PERMISSION_DENIED")
            for attempt in range(max_attempts):
                sender: asyncio.Task[Any] | None = None
                receiver: asyncio.Task[Any] | None = None
                stopper: asyncio.Task[Any] | None = None
                try:
                    async with client.aio.live.connect(model=self.model_id, config=config) as session:
                        self._session = session
                        if not self._mic_active:
                            recording_audio_tap.pause_standalone_mic()
                            mic_stream.start()
                            self._mic_active = True
                        summary = usage_tracker.record_voice_session(self.model_id)
                        self._emit({"type": "usage_updated", "usage": summary})
                        self._emit({"type": "voice_state", "state": "listening", "model": self.model_id})
                        sender = asyncio.create_task(self._mic_sender_loop(session, mic_queue))
                        receiver = asyncio.create_task(self._receive_loop(session))
                        stopper = asyncio.create_task(self._stop_event.wait())
                        done, pending = await asyncio.wait(
                            {sender, receiver, stopper},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for p in pending:
                            p.cancel()
                        if pending:
                            await asyncio.gather(*pending, return_exceptions=True)
                        for d in done:
                            if d is not stopper and not d.cancelled() and d.exception():
                                raise d.exception()
                        break
                except Exception as exc:
                    for t in (sender, receiver, stopper):
                        if t is not None and not t.done():
                            t.cancel()
                    await asyncio.gather(
                        *[t for t in (sender, receiver, stopper) if t is not None],
                        return_exceptions=True,
                    )
                    err_upper = str(exc).upper()
                    can_retry = (
                        not self._stop_event.is_set()
                        and attempt + 1 < max_attempts
                        and not any(tok in err_upper for tok in non_retry_tokens)
                    )
                    if can_retry:
                        self._session = None
                        self.speaker.flush()
                        await self.handle_barge_in(reason="reconnect_cleanup")
                        self._server_turn_active = False
                        self._drop_audio_until_turn_end = False
                        self._drop_audio_since = 0.0
                        self._manual_mute_until_turn_end = False
                        self._activity_open = False
                        self._user_speaking = False
                        self._waiting_reply = False
                        self._emit({
                            "type": "voice_state",
                            "state": "connecting",
                            "detail": "连接波动，正在自动重连...",
                        })
                        await asyncio.sleep(1.2)
                        continue
                    raise RuntimeError(f"语音连接中断（已尝试自动重连）：{exc}") from exc
        finally:
            self._session = None
            self._is_running = False
            self._stop_event.set()
            if mic_stream is not None:
                try:
                    mic_stream.stop()
                except Exception:
                    pass
                try:
                    mic_stream.close()
                except Exception:
                    pass
            self._mic_active = False
            recording_audio_tap.resume_standalone_mic()
            await self.handle_barge_in(reason="shutdown")
            self.speaker.stop()
            self._emit({"type": "voice_state", "state": "idle"})


def list_audio_devices() -> list[dict[str, Any]]:
    import sounddevice as sd

    devices = sd.query_devices()
    default_in, default_out = sd.default.device
    result: list[dict[str, Any]] = []
    for idx, dev in enumerate(devices):
        result.append(
            {
                "index": idx,
                "name": dev["name"],
                "max_input_channels": int(dev["max_input_channels"]),
                "max_output_channels": int(dev["max_output_channels"]),
                "is_default_input": idx == default_in,
                "is_default_output": idx == default_out,
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="贾维斯全双工语音网关（Win11 + Gemini Live 1）")
    parser.add_argument("--list-devices", action="store_true", help="列出本机麦克风与扬声器设备编号")
    parser.add_argument("--input-device", type=int, default=None, help="指定麦克风设备索引")
    parser.add_argument("--output-device", type=int, default=None, help="指定扬声器设备索引")
    parser.add_argument("--vad-threshold", type=float, default=0.045, help="本地打断 VAD 能量阈值")
    parser.add_argument("--mock-models", action="store_true", help="后端检索与推理使用轻量测试桩")
    args = parser.parse_args()

    if args.list_devices:
        for d in list_audio_devices():
            print(f"{d['index']:>2} | in={d['max_input_channels']} out={d['max_output_channels']} | {d['name']}")
        return

    settings = load_settings(ROOT)
    router = DBSkillRouter(mock_models=args.mock_models, lazy_models=True)
    orchestrator = JarvisOrchestrator(router)
    gateway = VoiceLiveGateway(
        orchestrator=orchestrator,
        model_id=os.getenv("JARVIS_VOICE_MODEL") or settings["models"]["voice"]["primary"],
        input_device=args.input_device,
        output_device=args.output_device,
        local_vad_threshold=args.vad_threshold,
        mock_llm=args.mock_models,
    )
    try:
        asyncio.run(gateway.run_live_session())
    except KeyboardInterrupt:
        print("\n[VoiceGateway] 收到 Ctrl+C，正在退出...")


if __name__ == "__main__":
    main()
