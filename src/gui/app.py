"""贾维斯桌面图形化应用后端（Starlette + Uvicorn + WebSocket + Gemini Live 1 语音桥接）。"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, closing
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.daily_rebalance import run_rebalance
from src.actions.executor import JarvisActionExecutor
from src.common.chat_history import append_turn, clear_history, load_history
from src.common.config import (
    PROJECT_ROOT,
    is_valid_api_key,
    load_settings,
    load_sources,
    resolve_path,
    save_env_updates,
)
from src.data_pipeline.cleaner import normalize_timestamp
from src.common.memory_store import (
    USER_MEMORY_PATH,
    append_memory_fact,
    auto_extract_memory_from_turn,
    read_user_memory,
    save_user_memory,
)
from src.common.usage_tracker import usage_tracker
from src.data_pipeline.universal_importer import (
    UNIVERSAL_INBOX_DIR,
    ensure_inbox_structure,
    import_directory_to_source,
    import_single_bytes,
    scan_all_inboxes,
)
from src.data_pipeline.wechat_importer import DEFAULT_INBOX_DIR, import_wechat_folder
from src.dbskill.mcp_server import DBSkillRouter
from src.gui.wechat_formatter import render_standalone_preview_page
from src.orchestrator.engine import JarvisOrchestrator
from src.voice_gateway.live_gateway import VoiceLiveGateway, list_audio_devices
from src.voice_gateway.local_tts import local_tts_manager
from src.voice_gateway.recording_tap import recording_audio_tap

TZ_SHANGHAI = timezone(timedelta(hours=8))
STATIC_DIR = Path(__file__).resolve().parent / "static"
ENV_FILE = PROJECT_ROOT / ".env"


def _load_env_map() -> dict[str, str]:
    data: dict[str, str] = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            data[k.strip()] = v.strip().strip('"').strip("'")
    for k, v in data.items():
        if v and k not in os.environ:
            os.environ[k] = v
    return data


def _save_env_updates(updates: dict[str, str | None]) -> None:
    save_env_updates(updates, root=PROJECT_ROOT)


def _mask_key(key: str) -> str:
    k = (key or "").strip()
    if not is_valid_api_key(k):
        return ""
    if len(k) <= 8:
        return "****"
    return f"{k[:4]}...{k[-4:]}"


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_trusted_local_origin(origin: str, host_header: str) -> bool:
    """校验 Origin / Host 均属于本机回环地址，阻断外部恶意网页 CSRF 与 CSWSH 劫持。"""
    try:
        host = urlparse("//" + host_header.strip())
        if host.hostname not in _LOOPBACK_HOSTS or host.username is not None or host.path or host.query or host.fragment:
            return False
        port = host.port
        if not origin:
            return True
        parsed = urlparse(origin.strip())
        if parsed.scheme not in ("http", "https") or parsed.username is not None or parsed.path or parsed.query or parsed.fragment:
            return False
        default_port = 443 if parsed.scheme == "https" else 80
        return parsed.hostname == host.hostname and (parsed.port or default_port) == (port or default_port)
    except ValueError:
        return False


class _LocalOriginCSRFMiddleware(BaseHTTPMiddleware):
    _MULTIPART_PATHS = frozenset(
        {
            "/api/knowledge/upload",
            "/api/tts/cosyvoice/prompt",
            "/api/persona/avatar-upload",
            "/api/recordings/upload",
        }
    )

    async def dispatch(self, request: Request, call_next: Any) -> Any:
        host_hdr = request.headers.get("host", "")
        origin_hdr = request.headers.get("origin", "")
        sec_site = (request.headers.get("sec-fetch-site", "") or "").strip().lower()

        if not _is_trusted_local_origin(origin_hdr, host_hdr):
            return JSONResponse({"ok": False, "error": "拒绝非本机同源请求（Origin/Host 校验未通过）"}, status_code=403)

        if request.method in ("POST", "PUT", "DELETE", "PATCH"):
            if sec_site == "cross-site":
                return JSONResponse({"ok": False, "error": "拒绝跨站写请求（Sec-Fetch-Site: cross-site）"}, status_code=403)
            path = request.url.path
            if path not in self._MULTIPART_PATHS:
                clen_raw = request.headers.get("content-length", "0").strip()
                has_body = clen_raw not in ("", "0") or "transfer-encoding" in request.headers
                ctype = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if has_body and ctype != "application/json":
                    return JSONResponse(
                        {"ok": False, "error": "写接口要求 Content-Type: application/json"},
                        status_code=415,
                    )
        return await call_next(request)


async def _read_json_dict(request: Request) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    try:
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > 16 * 1024 * 1024:
                return None, JSONResponse({"ok": False, "error": "JSON 超过 16MB，请改用文件上传"}, status_code=413)
            raw.extend(chunk)
        if not raw or not raw.strip():
            return {}, None
        data = json.loads(raw)
        if not isinstance(data, dict):
            return None, JSONResponse({"ok": False, "error": "JSON 请求体必须为对象"}, status_code=400)
        return data, None
    except (ValueError, RecursionError):
        return None, JSONResponse({"ok": False, "error": "非法 JSON 请求体"}, status_code=400)


class JarvisDesktopState:
    """维护桌面应用单例状态、WebSocket 广播、Chunk 索引状态与语音会话。"""

    def __init__(self) -> None:
        _load_env_map()
        self.settings = load_settings(PROJECT_ROOT)
        self.sources = load_sources(PROJECT_ROOT)
        self.actions = JarvisActionExecutor(PROJECT_ROOT)
        self.clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None

        self.retrieval_mode = os.getenv("JARVIS_RETRIEVAL_MODE", "fast")  # fast | cuda
        self.voice_model = os.getenv("JARVIS_VOICE_MODEL") or self.settings["models"]["voice"]["primary"]
        self.reasoning_model = os.getenv("JARVIS_REASONING_MODEL") or "gemini-3.5-flash-lite"
        self.text_provider = os.getenv("JARVIS_TEXT_PROVIDER", "gemini").strip().lower()
        self.openrouter_model = os.getenv("OPENROUTER_MODEL", "anthropic/claude-3.5-sonnet").strip()
        self.magpie_base_url = (os.getenv("MAGPIE_BASE_URL", "http://127.0.0.1:3425/v1").strip() or "http://127.0.0.1:3425/v1")
        self.magpie_model = os.getenv("MAGPIE_MODEL", "auto/deepseek-v4.1-flash").strip()
        self.custom_base_url = os.getenv("CUSTOM_OPENAI_BASE_URL", "https://api.deepseek.com/v1").strip()
        self.custom_model = os.getenv("CUSTOM_OPENAI_MODEL", "deepseek-chat").strip()
        self.input_device = self._parse_opt_int(os.getenv("JARVIS_INPUT_DEVICE"))
        self.output_device = self._parse_opt_int(os.getenv("JARVIS_OUTPUT_DEVICE"))
        self.headset_mode = os.getenv("JARVIS_HEADSET_MODE", "false").lower() in ("1", "true", "yes")
        self.auto_web_fallback = os.getenv("JARVIS_AUTO_WEB_FALLBACK", "true").lower() in ("1", "true", "yes")
        self.auto_watch_inbox = os.getenv("JARVIS_AUTO_WATCH_INBOX", "false").lower() in ("1", "true", "yes")
        rm = os.getenv("JARVIS_REPLY_MODE", "summary").strip().lower()
        self.reply_mode = rm if rm in ("summary", "detail") else "summary"
        self.assistant_name = os.getenv("JARVIS_ASSISTANT_NAME", "小螺号-贾维斯").strip() or "小螺号-贾维斯"
        av = os.getenv("JARVIS_ASSISTANT_AVATAR", "ironman").strip().lower()
        self.assistant_avatar = av if av in ("male", "female", "ironman") else "ironman"
        te = os.getenv("JARVIS_TTS_ENGINE", "gemini").strip().lower()
        self.tts_engine = te if te in ("kokoro", "cosyvoice2", "windows", "gemini") else "gemini"
        self.kokoro_voice = os.getenv("JARVIS_KOKORO_VOICE", "auto").strip() or "auto"
        self.gemini_voice = os.getenv("JARVIS_GEMINI_VOICE", "auto").strip() or "auto"
        self.auto_speak_replies = os.getenv("JARVIS_AUTO_SPEAK", "false").lower() in ("1", "true", "yes")

        self.router = DBSkillRouter(
            mock_models=(self.retrieval_mode != "cuda"),
            lazy_models=True,
        )
        self.orchestrator = JarvisOrchestrator(self.router, actions=self.actions)
        self._bind_vram_guard()

        self.gateway: VoiceLiveGateway | None = None
        self.voice_task: asyncio.Task[Any] | None = None
        self._voice_lock = asyncio.Lock()
        self.history_lock = asyncio.Lock()
        self.history_generation = 0
        self._reconnect_task: asyncio.Task[Any] | None = None
        self._ws_orphan_rec_task: asyncio.Task[Any] | None = None
        self.voice_state: str = "idle"
        self.last_error: str = ""
        self._source_summary_cache: list[dict[str, Any]] | None = None
        self._source_summary_ts: float = 0.0

        # 首次启动若索引为空，自动构建内置样本 Chunk 索引（秒级完成）
        self._ensure_initial_index()

    @staticmethod
    def _parse_opt_int(raw: str | None) -> int | None:
        if raw is None or raw.strip() == "":
            return None
        try:
            return int(raw.strip())
        except ValueError:
            return None

    def _ensure_initial_index(self) -> None:
        counts = self.get_chunk_counts()
        if sum(counts.values()) == 0:
            try:
                run_rebalance(mock_models=(self.retrieval_mode != "cuda"))
            except Exception:
                pass

    def _bind_vram_guard(self) -> None:
        """在 CosyVoice2 加载到 CUDA 前自动卸载 BGE Reranker，避免 8GB 显存争抢 OOM。"""
        def _before_cosyvoice_gpu_load() -> None:
            try:
                router = getattr(self, "router", None)
                reranker = getattr(router, "reranker", None)
                if reranker is not None and hasattr(reranker, "unload"):
                    reranker.unload()
            except Exception:
                pass

        local_tts_manager.set_before_gpu_load_hook(_before_cosyvoice_gpu_load)

    def rebuild_router(self) -> None:
        _, prev_last, prev_turns = self.orchestrator.conversation_snapshot()
        self.router = DBSkillRouter(
            mock_models=(self.retrieval_mode != "cuda"),
            lazy_models=True,
        )
        replacement = JarvisOrchestrator(self.router, actions=self.actions)
        replacement._recent_turns = prev_turns
        replacement._last_turn = prev_last
        self.orchestrator = replacement
        if self.gateway is not None:
            self.gateway.orchestrator = self.orchestrator
        self._bind_vram_guard()

    def run_rebalance_sync(self) -> dict[str, int]:
        use_mock = self.retrieval_mode != "cuda"
        shared_embedder = None if use_mock else self.router.embedder
        stats = run_rebalance(mock_models=use_mock, embedder=shared_embedder)
        self.invalidate_source_cache()
        return stats

    def get_chunk_counts(self) -> dict[str, int]:
        db_path = resolve_path(self.settings["paths"]["fts_db_path"], PROJECT_ROOT)
        counts: dict[str, int] = {}
        if not db_path.exists():
            return counts
        try:
            with closing(sqlite3.connect(str(db_path), timeout=10.0)) as conn:
                rows = conn.execute(
                    "SELECT source_type, COUNT(*) FROM chunks_meta GROUP BY source_type"
                ).fetchall()
                for st, cnt in rows:
                    counts[str(st)] = int(cnt)
        except Exception:
            pass
        return counts

    def invalidate_source_cache(self) -> None:
        self._source_summary_cache = None
        self._source_summary_ts = 0.0
        if getattr(self, "router", None) is not None:
            self.router.invalidate_caches()

    def get_source_summary(self, force: bool = False) -> list[dict[str, Any]]:
        now = time.perf_counter()
        if not force and self._source_summary_cache is not None and (now - self._source_summary_ts) < 60.0:
            return self._source_summary_cache
        raw_root = resolve_path(self.settings["paths"]["raw_readonly_dir"], PROJECT_ROOT)
        chunk_counts = self.get_chunk_counts()
        out: list[dict[str, Any]] = []
        for sid, cfg in self.sources.items():
            if not cfg.get("enabled", False):
                continue
            src_dir = raw_root / cfg["relative_dir"]
            file_count = len(list(src_dir.rglob("*.jsonl"))) if src_dir.exists() else 0
            out.append(
                {
                    "source_id": sid,
                    "display_name": cfg["display_name"],
                    "cutoff_time": cfg["cutoff_time"],
                    "file_count": file_count,
                    "chunk_count": chunk_counts.get(sid, 0),
                }
            )
        self._source_summary_cache = out
        self._source_summary_ts = now
        return out

    def get_status_payload(self) -> dict[str, Any]:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        has_key = is_valid_api_key(api_key)
        or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        has_or_key = is_valid_api_key(or_key)
        custom_key = os.getenv("CUSTOM_OPENAI_API_KEY", "").strip()
        has_custom_key = is_valid_api_key(custom_key)
        sources = self.get_source_summary()
        av_dir = STATIC_DIR / "avatars"
        av_mtimes = [
            int(p.stat().st_mtime)
            for p in (av_dir / "male.png", av_dir / "female.png", av_dir / "ironman.png")
            if p.exists()
        ]
        avatar_ts = max(av_mtimes) if av_mtimes else 1
        return {
            "version": self.settings["app"]["version"],
            "privacy_mode": self.settings["app"]["privacy_mode"],
            "voice_state": self.voice_state,
            "voice_running": bool(self.gateway and self.gateway.is_running),
            "has_api_key": has_key,
            "api_key_masked": _mask_key(api_key) if has_key else "",
            "text_provider": self.text_provider,
            "has_openrouter_key": has_or_key,
            "openrouter_key_masked": _mask_key(or_key) if has_or_key else "",
            "openrouter_model": self.openrouter_model,
            "magpie_base_url": self.magpie_base_url,
            "magpie_model": self.magpie_model,
            "custom_base_url": self.custom_base_url,
            "custom_model": self.custom_model,
            "has_custom_key": has_custom_key,
            "custom_key_masked": _mask_key(custom_key) if has_custom_key else "",
            "voice_model": self.voice_model,
            "reasoning_model": self.reasoning_model,
            "retrieval_mode": self.retrieval_mode,
            "input_device": self.input_device,
            "output_device": self.output_device,
            "headset_mode": self.headset_mode,
            "auto_web_fallback": self.auto_web_fallback,
            "auto_watch_inbox": self.auto_watch_inbox,
            "reply_mode": self.reply_mode,
            "assistant_name": os.getenv("JARVIS_ASSISTANT_NAME", self.assistant_name).strip() or "小螺号-贾维斯",
            "assistant_avatar": os.getenv("JARVIS_ASSISTANT_AVATAR", self.assistant_avatar).strip().lower() or "ironman",
            "has_ironman_png": (STATIC_DIR / "avatars" / "ironman.png").exists(),
            "avatar_ts": avatar_ts,
            "tts_engine": self.tts_engine,
            "kokoro_voice": self.kokoro_voice,
            "gemini_voice": self.gemini_voice,
            "auto_speak_replies": self.auto_speak_replies,
            "tts_engines": local_tts_manager.get_engines_status(),
            "sources": sources,
            "total_chunks": sum(s["chunk_count"] for s in sources),
            "todos": self.actions.list_todos(),
            "pending_actions": self.actions.list_pending_actions(),
            "usage": usage_tracker.get_summary(),
            "last_error": self.last_error,
        }

    def schedule_smooth_reconnect(self, notice: str = "已切换语音配置，已自动为您平滑重连。") -> None:
        if self._reconnect_task and not self._reconnect_task.done():
            self._reconnect_task.cancel()
        self._reconnect_task = asyncio.create_task(self.smooth_reconnect_voice(notice))

    async def smooth_reconnect_voice(self, notice: str = "已切换语音配置，已自动为您平滑重连。") -> None:
        """等待当前播报自然收尾后再无缝重启语音会话，单实例防连点竞争。"""
        try:
            if not (self.gateway and self.gateway.is_running):
                return
            deadline = time.perf_counter() + 4.5
            while (
                self.gateway
                and self.gateway.is_running
                and self.gateway.speaker.is_playing_or_tail(0.25)
                and time.perf_counter() < deadline
            ):
                await asyncio.sleep(0.15)
            if not (self.gateway and self.gateway.is_running):
                return
            await self.stop_voice(broadcast_idle=False)
            await self.start_voice()
            await self.broadcast({
                "type": "status_sync",
                "status": await asyncio.to_thread(self.get_status_payload),
            })
            await self.broadcast({"type": "system", "message": notice})
        except asyncio.CancelledError:
            return

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if payload.get("type") == "turn_transcript_saved":
            u = str(payload.get("user") or "").strip()
            a = str(payload.get("assistant") or "").strip()
            if u or a:
                async with self.history_lock:
                    await asyncio.to_thread(append_turn, u, a, {"source": "voice"})
            if u:
                saved = await asyncio.to_thread(auto_extract_memory_from_turn, u, a)
                if saved:
                    summary_txt = "；".join(str(x.get("message", "")).replace("已记住：", "") for x in saved)
                    await self.broadcast({"type": "system", "message": f"🧠 已自动记住：{summary_txt}"})
            return
        if payload.get("type") == "voice_state":
            self.voice_state = str(payload.get("state", "idle"))
        if payload.get("type") == "ui_control":
            env_patch: dict[str, str] = {}
            reply_mode_changed = False
            if payload.get("name"):
                self.assistant_name = str(payload["name"]).strip()[:24]
                env_patch["JARVIS_ASSISTANT_NAME"] = self.assistant_name
            if payload.get("avatar") in ("male", "female", "ironman"):
                self.assistant_avatar = str(payload["avatar"])
                env_patch["JARVIS_ASSISTANT_AVATAR"] = self.assistant_avatar
            if payload.get("voice") in ("auto", "Charon", "Fenrir", "Puck", "Kore", "Aoede"):
                self.gemini_voice = str(payload["voice"])
                env_patch["JARVIS_GEMINI_VOICE"] = self.gemini_voice
            if payload.get("text_provider") in ("gemini", "magpie", "openrouter", "custom"):
                self.text_provider = str(payload["text_provider"])
                env_patch["JARVIS_TEXT_PROVIDER"] = self.text_provider
            if payload.get("reasoning_model"):
                self.reasoning_model = str(payload["reasoning_model"]).strip()
                env_patch["JARVIS_REASONING_MODEL"] = self.reasoning_model
            if payload.get("magpie_model"):
                self.magpie_model = str(payload["magpie_model"]).strip()
                env_patch["MAGPIE_MODEL"] = self.magpie_model
            if payload.get("openrouter_model"):
                self.openrouter_model = str(payload["openrouter_model"]).strip()
                env_patch["OPENROUTER_MODEL"] = self.openrouter_model
            if payload.get("voice_model"):
                self.voice_model = str(payload["voice_model"]).strip()
                env_patch["JARVIS_VOICE_MODEL"] = self.voice_model
            if payload.get("reply_mode") in ("summary", "detail"):
                next_rm = str(payload["reply_mode"])
                if next_rm != self.reply_mode:
                    reply_mode_changed = True
                self.reply_mode = next_rm
                env_patch["JARVIS_REPLY_MODE"] = self.reply_mode
            if isinstance(payload.get("headset_mode"), bool):
                self.headset_mode = payload["headset_mode"]
                env_patch["JARVIS_HEADSET_MODE"] = "true" if self.headset_mode else "false"
                if self.gateway:
                    self.gateway.headset_mode = self.headset_mode
            if env_patch:
                await asyncio.to_thread(_save_env_updates, env_patch)
            if reply_mode_changed and self.gateway and self.gateway.is_running:
                await self.gateway.set_reply_mode_live(self.reply_mode)
            if payload.get("reconnect_voice") and self.gateway and self.gateway.is_running:
                self.schedule_smooth_reconnect("已切换语音配置，已自动为您平滑重连。")
            status_payload = await asyncio.to_thread(self.get_status_payload)
            dead_ui: list[WebSocket] = []
            ui_text = json.dumps(payload, ensure_ascii=False)
            sync_text = json.dumps({"type": "status_sync", "status": status_payload}, ensure_ascii=False)
            for ws in list(self.clients):
                try:
                    await ws.send_text(ui_text)
                    await ws.send_text(sync_text)
                except Exception:
                    dead_ui.append(ws)
            for ws in dead_ui:
                self.clients.discard(ws)
            return
        if payload.get("type") == "kb_updated":
            self.invalidate_source_cache()
            payload = {"type": "status_sync", "status": await asyncio.to_thread(self.get_status_payload)}
        dead: list[WebSocket] = []
        text = json.dumps(payload, ensure_ascii=False)
        for ws in list(self.clients):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    def emit_from_any_thread(self, payload: dict[str, Any]) -> None:
        if payload.get("type") == "voice_state":
            self.voice_state = str(payload.get("state", "idle"))
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast(payload), self.loop)

    async def start_voice(self) -> dict[str, Any]:
        async with self._voice_lock:
            if self.orchestrator.offline_mode:
                return {"ok": False, "error": "离线模式下已停用云端实时语音，可使用本地文字推理。"}
            if self.voice_task and not self.voice_task.done():
                return {"ok": True, "state": self.voice_state, "message": "语音对话已在运行中"}

            self.orchestrator._refresh_env()
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not is_valid_api_key(api_key):
                return {"ok": False, "need_api_key": True, "error": "请先在右上角「设置」中填入有效的 GEMINI_API_KEY。"}

            self.last_error = ""
            self.voice_state = "connecting"
            await self.broadcast({"type": "voice_state", "state": "connecting", "model": self.voice_model})

            self.gateway = VoiceLiveGateway(
                orchestrator=self.orchestrator,
                model_id=self.voice_model,
                input_device=self.input_device,
                output_device=self.output_device,
                headset_mode=self.headset_mode,
                reply_mode=self.reply_mode,
                mock_llm=False,
                on_card=lambda _card: None,
                on_event=self.emit_from_any_thread,
            )

            async def _runner() -> None:
                try:
                    assert self.gateway is not None
                    await self.gateway.run_live_session()
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    self.last_error = str(exc)
                    await self.broadcast({"type": "error", "message": f"语音连接中断：{exc}"})
                finally:
                    self.voice_state = "idle"
                    await self.broadcast({"type": "voice_state", "state": "idle"})

            self.voice_task = asyncio.create_task(_runner())
            return {"ok": True, "state": "connecting", "message": f"正在连接 {self.voice_model}..."}

    async def stop_voice(self, broadcast_idle: bool = True) -> dict[str, Any]:
        async with self._voice_lock:
            if self.gateway:
                self.gateway.request_stop()
            if self.voice_task and not self.voice_task.done():
                try:
                    await asyncio.wait_for(self.voice_task, timeout=3.0)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    if not self.voice_task.done():
                        self.voice_task.cancel()
                        try:
                            await self.voice_task
                        except (asyncio.CancelledError, Exception):
                            pass
            self.voice_state = "idle"
            if broadcast_idle:
                await self.broadcast({"type": "voice_state", "state": "idle"})
            return {"ok": True, "state": "idle", "message": "已关闭麦克风对话"}

    async def barge_in(self) -> dict[str, Any]:
        local_tts_manager.stop_speaking()
        if self.gateway and self.gateway.is_running:
            await self.gateway.handle_barge_in(reason="ui_button")
            return {"ok": True, "message": "已打断当前播报"}
        return {"ok": True, "message": "已停止本地语音播报"}

    async def commit_voice(self) -> dict[str, Any]:
        if self.gateway and self.gateway.is_running:
            return await self.gateway.commit_user_turn()
        return {"ok": False, "error": "当前未处于语音对话中"}


state = JarvisDesktopState()


# ---------------- HTTP & WebSocket 路由 ----------------

async def homepage(_request: Request) -> FileResponse:
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


async def api_health(_request: Request) -> JSONResponse:
    """启动探针不扫描语料目录，也不读取个人用量和对话资料。"""
    return JSONResponse({"ok": True, "service": "jarvis", "version": state.settings["app"]["version"]})


async def api_status(_request: Request) -> JSONResponse:
    return JSONResponse(await asyncio.to_thread(state.get_status_payload))


async def api_devices(_request: Request) -> JSONResponse:
    try:
        devices = await asyncio.to_thread(list_audio_devices)
        inputs = [d for d in devices if d["max_input_channels"] > 0]
        outputs = [d for d in devices if d["max_output_channels"] > 0]
        return JSONResponse({"ok": True, "inputs": inputs, "outputs": outputs})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc), "inputs": [], "outputs": []})


def _fetch_available_gemini_models() -> dict[str, Any]:
    """实时拉取当前 API Key 下可用的最新 Gemini 语音（Live）与文字推理模型列表。"""
    fallback_voice = [
        "gemini-4-live",
        "gemini-3.8-live",
        "gemini-3.8-live-extended-thinking",
        "gemini-live-1",
        "gemini-3.1-flash-live-preview",
        "gemini-2.5-flash-native-audio-latest",
    ]
    fallback_text = [
        "gemini-4-helium",
        "gemini-4-neon",
        "gemini-4-carbon",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
        "gemini-helium",
    ]
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if state.orchestrator.offline_mode or not is_valid_api_key(api_key):
        return {"ok": True, "source": "preset", "voice_models": fallback_voice, "text_models": fallback_text}

    try:
        from google import genai

        with genai.Client(api_key=api_key, http_options={"api_version": "v1beta", "timeout": 15000}) as client:
            models = list(client.models.list())
        voice_set: list[str] = []
        text_set: list[str] = []

        for m in models:
            name = str(getattr(m, "name", "") or "").replace("models/", "")
            if not name or not name.startswith("gemini"):
                continue
            low = name.lower()
            actions = [str(a).lower() for a in (getattr(m, "supported_actions", None) or [])]
            if any("bidi" in a for a in actions) or ("live" in low and "translate" not in low and "transcribe" not in low):
                if "translate" not in low and "transcribe" not in low:
                    voice_set.append(name)
            elif any("generatecontent" in a for a in actions):
                # 排除纯图片/纯TTS/嵌入等非聊天推理模型
                if any(skip in low for skip in ("image", "tts", "embed", "imagen", "veo", "lyria", "robotics", "aqa")):
                    continue
                text_set.append(name)

        # 按“最新旗舰优先”排序，同时保留当前已选模型
        def rank_model(n: str) -> tuple[int, str]:
            low = n.lower()
            if "gemini-4-" in low:
                return (0, n)
            if "gemini-3.8" in low:
                return (1, n)
            if "gemini-3.5" in low:
                return (2, n)
            if "gemini-3.1" in low or "gemini-3-" in low:
                return (3, n)
            if "gemini-live" in low or "gemini-helium" in low:
                return (4, n)
            if "gemini-2.5" in low:
                return (5, n)
            return (6, n)

        voice_sorted = sorted(set(voice_set) | set(fallback_voice[:4]), key=rank_model)
        text_sorted = sorted(set(text_set), key=rank_model)
        return {
            "ok": True,
            "source": "live",
            "voice_models": voice_sorted or fallback_voice,
            "text_models": text_sorted or fallback_text,
        }
    except Exception as exc:
        return {
            "ok": True,
            "source": "preset",
            "error": "暂时无法获取在线模型，已使用预设列表。",
            "voice_models": fallback_voice,
            "text_models": fallback_text,
        }


def _fetch_magpie_models() -> list[str]:
    if state.orchestrator.offline_mode:
        return []
    import httpx
    base_url = (os.getenv("MAGPIE_BASE_URL", "").strip() or "http://127.0.0.1:3425/v1").rstrip("/")
    magpie_key = os.getenv("MAGPIE_API_KEY", "").strip()
    headers = {"Authorization": f"Bearer {magpie_key}"} if magpie_key else {}
    try:
        r = httpx.get(f"{base_url}/models", headers=headers, timeout=2.5)
        if r.status_code == 200:
            items = r.json().get("data") or []
            ids = [str(m.get("id")) for m in items if isinstance(m, dict) and m.get("id")]
            if ids:
                return ids
    except Exception:
        pass
    return []


async def api_models(request: Request) -> JSONResponse:
    force = request.query_params.get("refresh") == "1"
    now = time.perf_counter()
    cache = getattr(state, "_models_cache", None)
    cache_ts = getattr(state, "_models_cache_ts", 0.0)
    if not force and cache is not None and (now - cache_ts) < 300.0:
        return JSONResponse(cache)
    res, magpie_models = await asyncio.gather(
        asyncio.to_thread(_fetch_available_gemini_models),
        asyncio.to_thread(_fetch_magpie_models),
    )
    res["magpie_models"] = magpie_models
    state._models_cache = res
    state._models_cache_ts = now
    return JSONResponse(res)


async def api_settings(request: Request) -> JSONResponse:
    body, err = await _read_json_dict(request)
    if err is not None or body is None:
        return err or JSONResponse({"ok": False, "error": "请求无效"}, status_code=400)
    updates: dict[str, str | None] = {}
    # 先校验整份输入，避免错误设备编号造成配置只保存了一半。
    for name, value in body.items():
        if name in ("input_device", "output_device"):
            if value not in (None, "", "default") and not re.fullmatch(r"\d{1,6}", str(value)):
                return JSONResponse({"ok": False, "error": "无效的音频设备索引"}, status_code=400)
        elif name.startswith("clear_") or name in ("headset_mode", "auto_web_fallback", "auto_watch_inbox", "auto_speak_replies"):
            if not isinstance(value, bool):
                return JSONResponse({"ok": False, "error": "开关必须为布尔值"}, status_code=400)
        elif not isinstance(value, str) or "".join(value.splitlines()) != value or "\x00" in value:
            return JSONResponse({"ok": False, "error": "设置值必须是单行文本"}, status_code=400)

    if body.get("clear_api_key"):
        updates["GEMINI_API_KEY"] = ""
    elif "api_key" in body and str(body["api_key"]).strip():
        updates["GEMINI_API_KEY"] = str(body["api_key"]).strip()

    if body.get("clear_openrouter_api_key"):
        updates["OPENROUTER_API_KEY"] = ""
    elif "openrouter_api_key" in body and str(body["openrouter_api_key"]).strip():
        updates["OPENROUTER_API_KEY"] = str(body["openrouter_api_key"]).strip()

    if "text_provider" in body and str(body["text_provider"]).strip().lower() in ("gemini", "openrouter", "magpie", "custom"):
        state.text_provider = str(body["text_provider"]).strip().lower()
        updates["JARVIS_TEXT_PROVIDER"] = state.text_provider
    if "custom_base_url" in body and str(body["custom_base_url"]).strip():
        state.custom_base_url = str(body["custom_base_url"]).strip()
        updates["CUSTOM_OPENAI_BASE_URL"] = state.custom_base_url
    if "custom_model" in body and str(body["custom_model"]).strip():
        state.custom_model = str(body["custom_model"]).strip()
        updates["CUSTOM_OPENAI_MODEL"] = state.custom_model
    if body.get("clear_custom_api_key"):
        updates["CUSTOM_OPENAI_API_KEY"] = ""
    elif "custom_api_key" in body and str(body["custom_api_key"]).strip():
        updates["CUSTOM_OPENAI_API_KEY"] = str(body["custom_api_key"]).strip()
    if "magpie_base_url" in body and str(body["magpie_base_url"]).strip():
        state.magpie_base_url = str(body["magpie_base_url"]).strip()
        updates["MAGPIE_BASE_URL"] = state.magpie_base_url
    if "magpie_model" in body and str(body["magpie_model"]).strip():
        state.magpie_model = str(body["magpie_model"]).strip()
        updates["MAGPIE_MODEL"] = state.magpie_model
    if body.get("clear_magpie_api_key"):
        updates["MAGPIE_API_KEY"] = ""
    elif "magpie_api_key" in body and str(body["magpie_api_key"]).strip():
        updates["MAGPIE_API_KEY"] = str(body["magpie_api_key"]).strip()
    if "openrouter_model" in body and str(body["openrouter_model"]).strip():
        state.openrouter_model = str(body["openrouter_model"]).strip()
        updates["OPENROUTER_MODEL"] = state.openrouter_model
    voice_config_changed = False
    if "voice_model" in body and str(body["voice_model"]).strip():
        next_vm = str(body["voice_model"]).strip()
        if next_vm != state.voice_model:
            voice_config_changed = True
        state.voice_model = next_vm
        updates["JARVIS_VOICE_MODEL"] = state.voice_model
    if "reasoning_model" in body and str(body["reasoning_model"]).strip():
        state.reasoning_model = str(body["reasoning_model"]).strip()
        updates["JARVIS_REASONING_MODEL"] = state.reasoning_model
    if "retrieval_mode" in body and body["retrieval_mode"] in ("fast", "cuda"):
        changed = state.retrieval_mode != body["retrieval_mode"]
        state.retrieval_mode = body["retrieval_mode"]
        updates["JARVIS_RETRIEVAL_MODE"] = state.retrieval_mode
        if changed:
            if state.retrieval_mode == "cuda":
                await asyncio.to_thread(local_tts_manager.unload_cosyvoice)
            state.rebuild_router()
    if "input_device" in body:
        val = body["input_device"]
        try:
            state.input_device = None if val in (None, "", "default") else int(val)
        except (TypeError, ValueError):
            return JSONResponse({"ok": False, "error": "无效的输入设备索引"}, status_code=400)
        updates["JARVIS_INPUT_DEVICE"] = "" if state.input_device is None else str(state.input_device)
    if "output_device" in body:
        val = body["output_device"]
        try:
            state.output_device = None if val in (None, "", "default") else int(val)
        except (TypeError, ValueError):
            return JSONResponse({"ok": False, "error": "无效的输出设备索引"}, status_code=400)
        updates["JARVIS_OUTPUT_DEVICE"] = "" if state.output_device is None else str(state.output_device)
    if "headset_mode" in body:
        state.headset_mode = bool(body["headset_mode"])
        updates["JARVIS_HEADSET_MODE"] = "true" if state.headset_mode else "false"
        if state.gateway:
            state.gateway.headset_mode = state.headset_mode
    if "auto_web_fallback" in body:
        state.auto_web_fallback = bool(body["auto_web_fallback"])
        updates["JARVIS_AUTO_WEB_FALLBACK"] = "true" if state.auto_web_fallback else "false"
    if "auto_watch_inbox" in body:
        state.auto_watch_inbox = bool(body["auto_watch_inbox"])
        updates["JARVIS_AUTO_WATCH_INBOX"] = "true" if state.auto_watch_inbox else "false"
    if "reply_mode" in body and str(body["reply_mode"]).strip().lower() in ("summary", "detail"):
        state.reply_mode = str(body["reply_mode"]).strip().lower()
        updates["JARVIS_REPLY_MODE"] = state.reply_mode
        if state.gateway and state.gateway.is_running:
            await state.gateway.set_reply_mode_live(state.reply_mode)
    if "assistant_name" in body and str(body["assistant_name"]).strip():
        state.assistant_name = str(body["assistant_name"]).strip()[:24]
        updates["JARVIS_ASSISTANT_NAME"] = state.assistant_name
    if "assistant_avatar" in body and str(body["assistant_avatar"]).strip().lower() in ("male", "female", "ironman"):
        next_av = str(body["assistant_avatar"]).strip().lower()
        if next_av != state.assistant_avatar:
            voice_config_changed = True
        state.assistant_avatar = next_av
        updates["JARVIS_ASSISTANT_AVATAR"] = state.assistant_avatar
    if "tts_engine" in body and str(body["tts_engine"]).strip().lower() in ("kokoro", "cosyvoice2", "windows", "gemini"):
        prev_engine = state.tts_engine
        state.tts_engine = str(body["tts_engine"]).strip().lower()
        updates["JARVIS_TTS_ENGINE"] = state.tts_engine
        if prev_engine == "cosyvoice2" and state.tts_engine != "cosyvoice2":
            asyncio.create_task(asyncio.to_thread(local_tts_manager.unload_cosyvoice))
    if "kokoro_voice" in body and str(body["kokoro_voice"]).strip():
        state.kokoro_voice = str(body["kokoro_voice"]).strip()
        updates["JARVIS_KOKORO_VOICE"] = state.kokoro_voice
    if "gemini_voice" in body and str(body["gemini_voice"]).strip():
        next_gv = str(body["gemini_voice"]).strip()
        if next_gv != state.gemini_voice:
            voice_config_changed = True
        state.gemini_voice = next_gv
        updates["JARVIS_GEMINI_VOICE"] = state.gemini_voice
    if "auto_speak_replies" in body:
        state.auto_speak_replies = bool(body["auto_speak_replies"])
        updates["JARVIS_AUTO_SPEAK"] = "true" if state.auto_speak_replies else "false"

    if updates:
        _save_env_updates(updates)
        state._models_cache = None

    voice_reconnected = False
    if voice_config_changed and state.gateway and state.gateway.is_running:
        state.schedule_smooth_reconnect("已切换语音配置，已自动为您平滑重连。")
        voice_reconnected = True

    payload = await asyncio.to_thread(state.get_status_payload)
    await state.broadcast({"type": "status_sync", "status": payload})
    return JSONResponse({"ok": True, "status": payload, "voice_reconnected": voice_reconnected})


async def api_voice_start(_request: Request) -> JSONResponse:
    state.loop = asyncio.get_running_loop()
    res = await state.start_voice()
    return JSONResponse(res)


async def api_voice_stop(_request: Request) -> JSONResponse:
    res = await state.stop_voice()
    return JSONResponse(res)


async def api_voice_barge_in(_request: Request) -> JSONResponse:
    res = await state.barge_in()
    return JSONResponse(res)


async def api_voice_commit(_request: Request) -> JSONResponse:
    res = await state.commit_voice()
    return JSONResponse(res)


async def api_chat(request: Request) -> JSONResponse:
    body, err = await _read_json_dict(request)
    if err is not None or body is None:
        return err or JSONResponse({"ok": False, "error": "请求无效"}, status_code=400)
    query = body["query"].strip() if isinstance(body.get("query"), str) else ""
    source_id = body.get("source_id") or None
    if source_id and (not isinstance(source_id, str) or not state.sources.get(source_id, {}).get("enabled")):
        return JSONResponse({"ok": False, "error": "数据源不可用"}, status_code=400)
    use_deep = bool(body.get("use_deep_model", False))
    if not query:
        return JSONResponse({"ok": False, "error": "请输入内容"}, status_code=400)

    generation = state.history_generation
    t0 = time.perf_counter()
    try:
        result = await asyncio.to_thread(
            state.orchestrator.answer,
            query,
            use_deep,
            None,
            False,
            source_id,
        )
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"推理失败：{exc}"}, status_code=500)

    elapsed = round(time.perf_counter() - t0, 2)
    result["elapsed_sec"] = elapsed

    async with state.history_lock:
        if generation != state.history_generation:
            return JSONResponse({"ok": True, "discarded": True})
        await asyncio.to_thread(append_turn, query, result.get("answer", ""), {
            "question": query,
            "elapsed_sec": elapsed,
            "evidence": (result.get("evidence") or [])[:4],
            "request_id": result.get("request_id", ""),
            "usedWebFallback": bool(result.get("used_web_fallback")),
            "autoExpanded": bool(result.get("auto_expanded")),
        })

    # 若产生了待办更新或待确认动作提案，同步推送给前端
    if result.get("action_kind") in ("todo", "todo_list"):
        await state.broadcast({"type": "todos_updated", "todos": state.actions.list_todos()})
    if result.get("action_kind") == "kb_import":
        state.invalidate_source_cache()
        await state.broadcast({"type": "status_sync", "status": await asyncio.to_thread(state.get_status_payload)})
    if result.get("action_kind") == "persona":
        act_res = result.get("action_result") or {}
        reconnect_voice = False
        reply_mode_changed = False
        if act_res.get("assistant_name"):
            state.assistant_name = str(act_res["assistant_name"]).strip()[:24]
        if act_res.get("assistant_avatar") in ("male", "female", "ironman"):
            if act_res["assistant_avatar"] != state.assistant_avatar and state.gemini_voice == "auto":
                reconnect_voice = True
            state.assistant_avatar = str(act_res["assistant_avatar"])
        if act_res.get("text_provider") in ("gemini", "magpie", "openrouter", "custom"):
            state.text_provider = str(act_res["text_provider"])
        if act_res.get("reasoning_model"):
            state.reasoning_model = str(act_res["reasoning_model"]).strip()
        if act_res.get("magpie_model"):
            state.magpie_model = str(act_res["magpie_model"]).strip()
        if act_res.get("openrouter_model"):
            state.openrouter_model = str(act_res["openrouter_model"]).strip()
        if act_res.get("voice_model"):
            vm = str(act_res["voice_model"]).strip()
            if vm != state.voice_model:
                reconnect_voice = True
            state.voice_model = vm
        if act_res.get("voice") in ("auto", "Charon", "Fenrir", "Puck", "Kore", "Aoede"):
            gv = str(act_res["voice"])
            if gv != state.gemini_voice:
                reconnect_voice = True
            state.gemini_voice = gv
        if act_res.get("reply_mode") in ("summary", "detail"):
            rm = str(act_res["reply_mode"])
            if rm != state.reply_mode:
                reply_mode_changed = True
            state.reply_mode = rm
        if isinstance(act_res.get("headset_mode"), bool):
            state.headset_mode = act_res["headset_mode"]
            if state.gateway:
                state.gateway.headset_mode = state.headset_mode
        if reply_mode_changed and state.gateway and state.gateway.is_running:
            await state.gateway.set_reply_mode_live(state.reply_mode)
        if reconnect_voice and state.gateway and state.gateway.is_running:
            state.schedule_smooth_reconnect("已切换语音配置，已自动为您平滑重连。")
        await state.broadcast({"type": "status_sync", "status": state.get_status_payload()})
    if result.get("action_kind") == "action_proposal":
        act_res = result.get("action_result") or {}
        if act_res.get("proposal"):
            await state.broadcast({"type": "action_proposal", "proposal": act_res["proposal"]})

    saved_mems = await asyncio.to_thread(auto_extract_memory_from_turn, query, result.get("answer", ""))
    if saved_mems:
        summary_txt = "；".join(str(x.get("message", "")).replace("已记住：", "") for x in saved_mems)
        await state.broadcast({"type": "system", "message": f"🧠 已自动记住：{summary_txt}"})

    usage_summary = usage_tracker.get_summary()
    await state.broadcast({"type": "usage_updated", "usage": usage_summary})
    return JSONResponse({"ok": True, "result": result, "usage": usage_summary})


async def api_usage_get(_request: Request) -> JSONResponse:
    return JSONResponse({"ok": True, "usage": usage_tracker.get_summary()})


async def api_usage_limits(request: Request) -> JSONResponse:
    body, err = await _read_json_dict(request)
    if err is not None or body is None:
        return err or JSONResponse({"ok": False, "error": "请求无效"}, status_code=400)
    try:
        summary = usage_tracker.update_limits(
            text_rpd=int(body["text_rpd"]) if body.get("text_rpd") else None,
            voice_sessions_rpd=int(body["voice_sessions_rpd"]) if body.get("voice_sessions_rpd") else None,
            daily_tokens=int(body["daily_tokens"]) if body.get("daily_tokens") else None,
        )
    except (TypeError, ValueError):
        return JSONResponse({"ok": False, "error": "额度上限必须为正整数"}, status_code=400)
    await state.broadcast({"type": "usage_updated", "usage": summary})
    return JSONResponse({"ok": True, "usage": summary})


async def api_usage_reset(_request: Request) -> JSONResponse:
    summary = usage_tracker.reset_today()
    await state.broadcast({"type": "usage_updated", "usage": summary})
    return JSONResponse({"ok": True, "usage": summary})


async def api_export_html(request: Request) -> JSONResponse:
    """将单条回答一键排版为公众号呼吸感 HTML 页面并保存至本地 data/exports/。"""
    body, err = await _read_json_dict(request)
    if err is not None or body is None:
        return err or JSONResponse({"ok": False, "error": "请求无效"}, status_code=400)
    brand = (os.getenv("JARVIS_ASSISTANT_NAME", "小螺号-贾维斯") or "小螺号-贾维斯").strip()
    question = str(body.get("question", "")).strip() or f"{brand} 知识整理"
    answer = str(body.get("answer", "")).strip()
    evidence = body.get("evidence") if isinstance(body.get("evidence"), list) else []
    if not answer:
        return JSONResponse({"ok": False, "error": "回答内容为空"}, status_code=400)

    evidence = [e for e in evidence if isinstance(e, dict)]
    page_html, body_html = render_standalone_preview_page(question, answer, evidence)
    exports_dir = PROJECT_ROOT / "data" / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(TZ_SHANGHAI).strftime("%Y%m%d_%H%M%S")
    safe_q = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff-]+", "_", question)[:24] or "echo_note"
    filename = f"echo_{stamp}_{safe_q}_{uuid.uuid4().hex[:8]}.html"
    out_path = exports_dir / filename
    out_path.write_text(page_html, encoding="utf-8")

    return JSONResponse(
        {
            "ok": True,
            "filename": filename,
            "url": f"/exports/{filename}",
            "path": str(out_path),
            "body_html": body_html,
        }
    )


async def serve_export_html(request: Request) -> FileResponse:
    filename = request.path_params["filename"]
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".html"):
        return JSONResponse({"ok": False, "error": "非法文件名"}, status_code=400)  # type: ignore[return-value]
    exports_root = (PROJECT_ROOT / "data" / "exports").resolve()
    target = (exports_root / filename).resolve()
    if not target.is_relative_to(exports_root) or not target.is_file():
        return JSONResponse({"ok": False, "error": "文件不存在"}, status_code=404)  # type: ignore[return-value]
    return FileResponse(
        target,
        headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            # 强制在独立不透明沙盒源中渲染导出页，彻底隔离对 127.0.0.1:8765/api/* 的同源访问权限
            "Content-Security-Policy": (
                "sandbox allow-scripts; default-src 'none'; "
                "style-src 'unsafe-inline'; img-src data: http: https:; "
                "font-src data:; media-src data: blob:; script-src 'unsafe-inline'"
            ),
        },
    )


async def api_todos_get(_request: Request) -> JSONResponse:
    return JSONResponse({"ok": True, "todos": state.actions.list_todos()})


async def api_todos_post(request: Request) -> JSONResponse:
    body, err = await _read_json_dict(request)
    if err is not None or body is None:
        return err or JSONResponse({"ok": False, "error": "请求无效"}, status_code=400)
    res = state.actions.add_todo(str(body.get("content", "")), str(body.get("due_time", "")))
    await state.broadcast({"type": "todos_updated", "todos": state.actions.list_todos()})
    return JSONResponse({**res, "todos": state.actions.list_todos()})


async def api_todos_toggle(request: Request) -> JSONResponse:
    todo_id = request.path_params["todo_id"]
    res = state.actions.toggle_todo(todo_id)
    await state.broadcast({"type": "todos_updated", "todos": state.actions.list_todos()})
    return JSONResponse({**res, "todos": state.actions.list_todos()})


async def api_todos_delete(request: Request) -> JSONResponse:
    todo_id = request.path_params["todo_id"]
    res = state.actions.delete_todo(todo_id)
    await state.broadcast({"type": "todos_updated", "todos": state.actions.list_todos()})
    return JSONResponse({**res, "todos": state.actions.list_todos()})


async def api_action_confirm(request: Request) -> JSONResponse:
    action_id = request.path_params["action_id"]
    res = await asyncio.to_thread(state.actions.confirm_action, action_id)
    await state.broadcast({"type": "action_confirmed", "action_id": action_id, "result": res})
    return JSONResponse(res)


async def api_action_cancel(request: Request) -> JSONResponse:
    action_id = request.path_params["action_id"]
    res = state.actions.cancel_action(action_id)
    await state.broadcast({"type": "action_cancelled", "action_id": action_id, "result": res})
    return JSONResponse(res)


async def api_knowledge_import(request: Request) -> JSONResponse:
    """将粘贴的文本或 JSONL 规范写入 data/raw_readonly/<source_id>/ 并立即切块建索引。"""
    body, err = await _read_json_dict(request)
    if err is not None or body is None:
        return err or JSONResponse({"ok": False, "error": "请求无效"}, status_code=400)
    source_id = str(body.get("source_id", "")).strip()
    raw_content = str(body.get("content", "")).strip()
    speaker = str(body.get("speaker", "我")).strip() or "我"
    title = str(body.get("title", "import")).strip() or "import"

    if source_id not in state.sources:
        return JSONResponse({"ok": False, "error": f"未知数据源：{source_id}"}, status_code=400)
    if not raw_content:
        return JSONResponse({"ok": False, "error": "导入内容不能为空"}, status_code=400)

    raw_root = resolve_path(state.settings["paths"]["raw_readonly_dir"], PROJECT_ROOT)
    src_dir = raw_root / state.sources[source_id]["relative_dir"]
    src_dir.mkdir(parents=True, exist_ok=True)

    safe_name = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff-]+", "_", title)[:32] or "import"
    now_dt = datetime.now(TZ_SHANGHAI)
    stamp = now_dt.strftime("%Y%m%d_%H%M%S")
    out_file = src_dir / f"{stamp}_{safe_name}_{uuid.uuid4().hex[:8]}.jsonl"

    now_iso = now_dt.isoformat(timespec="seconds")
    jsonl_lines: list[str] = []
    for raw_line in raw_content.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and "text" in obj:
                    norm_ts, _ = normalize_timestamp(str(obj.get("timestamp") or ""), fallback_dt=now_dt)
                    obj["timestamp"] = norm_ts
                    obj["speaker"] = str(obj.get("speaker") or speaker).strip() or speaker
                    obj["text"] = str(obj.get("text") or "").strip()
                    if obj["text"]:
                        jsonl_lines.append(json.dumps(obj, ensure_ascii=False))
                    continue
            except json.JSONDecodeError:
                pass
        jsonl_lines.append(
            json.dumps({"timestamp": now_iso, "speaker": speaker, "text": line}, ensure_ascii=False)
        )

    if not jsonl_lines:
        return JSONResponse({"ok": False, "error": "未解析出有效文本行"}, status_code=400)

    out_file.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
    stats = await asyncio.to_thread(state.run_rebalance_sync)
    status = await asyncio.to_thread(state.get_status_payload)
    await state.broadcast({"type": "status_sync", "status": status})
    return JSONResponse(
        {
            "ok": True,
            "file": out_file.relative_to(raw_root).as_posix(),
            "lines_written": len(jsonl_lines),
            "rebalance_stats": stats,
            "status": status,
        }
    )


async def api_knowledge_reindex(_request: Request) -> JSONResponse:
    stats = await asyncio.to_thread(state.run_rebalance_sync)
    status = await asyncio.to_thread(state.get_status_payload)
    await state.broadcast({"type": "status_sync", "status": status})
    return JSONResponse({"ok": True, "rebalance_stats": stats, "status": status})


async def api_wechat_inbox_open(_request: Request) -> JSONResponse:
    DEFAULT_INBOX_DIR.mkdir(parents=True, exist_ok=True)
    res = await asyncio.to_thread(state.actions.open_target, str(DEFAULT_INBOX_DIR))
    return JSONResponse({**res, "inbox_dir": str(DEFAULT_INBOX_DIR)})


async def api_wechat_inbox_import(request: Request) -> JSONResponse:
    body, err = await _read_json_dict(request)
    if err is not None or body is None:
        return err or JSONResponse({"ok": False}, status_code=400)
    source_id = str(body.get("source_id", "wechat")).strip() or "wechat"
    if not state.sources.get(source_id, {}).get("enabled"):
        return JSONResponse({"ok": False, "error": "数据源不可用"}, status_code=400)
    res = await asyncio.to_thread(
        import_wechat_folder,
        DEFAULT_INBOX_DIR,
        source_id,
        state.retrieval_mode != "cuda",
        False,
    )
    state.invalidate_source_cache()
    status = await asyncio.to_thread(state.get_status_payload)
    await state.broadcast({"type": "status_sync", "status": status})
    return JSONResponse({**res, "status": status})


async def api_universal_inbox_open(_request: Request) -> JSONResponse:
    inbox = await asyncio.to_thread(ensure_inbox_structure)
    res = await asyncio.to_thread(state.actions.open_target, str(inbox))
    return JSONResponse({**res, "inbox_dir": str(inbox)})


async def api_universal_inbox_scan(_request: Request) -> JSONResponse:
    res = await asyncio.to_thread(scan_all_inboxes, state.retrieval_mode != "cuda", False)
    state.invalidate_source_cache()
    status = await asyncio.to_thread(state.get_status_payload)
    await state.broadcast({"type": "status_sync", "status": status})
    return JSONResponse({**res, "status": status})


async def api_knowledge_upload(request: Request) -> JSONResponse:
    """接收前端多格式文件上传（PDF/Word/HTML/MD/TXT/CSV/JSON/ZIP）并切块入库。"""
    async with request.form(max_files=1, max_fields=8) as form:
        source_id = str(form.get("source_id") or "articles").strip()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"ok": False, "error": "请选择要导入的文件"}, status_code=400)
        filename = getattr(upload, "filename", "") or "uploaded.txt"
        max_upload_bytes = 120 * 1024 * 1024
        raw_bytes = await upload.read(max_upload_bytes + 1)
        if len(raw_bytes) > max_upload_bytes:
            return JSONResponse({"ok": False, "error": "单个上传文件超过 120MB 上限，请放入待导入目录批量扫描"}, status_code=413)
    if not raw_bytes:
        return JSONResponse({"ok": False, "error": "文件内容为空"}, status_code=400)
    try:
        res = await asyncio.to_thread(
            import_single_bytes,
            filename,
            raw_bytes,
            source_id,
            state.retrieval_mode != "cuda",
            False,
        )
        if res.get("ok"):
            res["rebalance_stats"] = await asyncio.to_thread(state.run_rebalance_sync)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"解析失败：{exc}"}, status_code=400)
    state.invalidate_source_cache()
    status = await asyncio.to_thread(state.get_status_payload)
    await state.broadcast({"type": "status_sync", "status": status})
    return JSONResponse({**res, "status": status})


async def api_knowledge_import_folder(request: Request) -> JSONResponse:
    """将用户指定的任意本机文件夹批量解析导入指定数据源（只读原件，不修改）。"""
    body, err = await _read_json_dict(request)
    if err is not None or body is None:
        return err or JSONResponse({"ok": False, "error": "请求无效"}, status_code=400)
    folder = str(body.get("folder", "")).strip().strip('"').strip("'")
    source_id = str(body.get("source_id", "articles")).strip() or "articles"
    if not folder:
        return JSONResponse({"ok": False, "error": "请填写文件夹路径"}, status_code=400)
    res = await asyncio.to_thread(
        import_directory_to_source,
        Path(folder),
        source_id,
        state.retrieval_mode != "cuda",
        False,
        False,
    )
    if res.get("ok") and int(res.get("imported_files", 0) or 0) > 0:
        res["rebalance_stats"] = await asyncio.to_thread(state.run_rebalance_sync)
    state.invalidate_source_cache()
    status = await asyncio.to_thread(state.get_status_payload)
    await state.broadcast({"type": "status_sync", "status": status})
    return JSONResponse({**res, "status": status})


async def api_tts_speak(request: Request) -> JSONResponse:
    body, err = await _read_json_dict(request)
    if err is not None or body is None:
        return err or JSONResponse({"ok": False, "error": "请求无效"}, status_code=400)
    text = str(body.get("text", "")).strip()
    engine = str(body.get("engine") or state.tts_engine or "kokoro").strip().lower()
    if engine == "gemini":
        engine = "kokoro"
    gender = str(body.get("gender") or ("female" if state.assistant_avatar == "female" else "male")).strip().lower()
    kv_raw = str(body.get("kokoro_voice") or state.kokoro_voice or "auto").strip()
    kokoro_sid = int(kv_raw) if kv_raw.isdigit() else None
    try:
        raw_speed = float(body.get("speed") if body.get("speed") is not None else 1.05)
        speed = max(0.5, min(2.0, raw_speed)) if math.isfinite(raw_speed) else 1.05
    except (TypeError, ValueError):
        speed = 1.05
    res = local_tts_manager.speak_async(
        text=text,
        engine=engine,
        gender=gender,
        speed=speed,
        output_device=state.output_device,
        kokoro_sid=kokoro_sid,
    )
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


async def api_tts_cosyvoice_prompt(request: Request) -> JSONResponse:
    async with request.form(max_files=1, max_fields=8) as form:
        gender = str(form.get("gender") or "male").strip().lower()
        prompt_text = str(form.get("prompt_text") or "").strip()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"ok": False, "error": "请选择一段 5–10 秒的参考音频文件（.wav / .mp3 / .flac）"}, status_code=400)
        filename = getattr(upload, "filename", "") or "voice.wav"
        raw_bytes = await upload.read(25 * 1024 * 1024 + 1)
    if len(raw_bytes) > 25 * 1024 * 1024:
        return JSONResponse({"ok": False, "error": "参考音频不能超过 25MB"}, status_code=413)
    res = await asyncio.to_thread(
        local_tts_manager.save_cosyvoice_prompt, gender, raw_bytes, filename, prompt_text
    )
    if res.get("ok"):
        status = state.get_status_payload()
        await state.broadcast({"type": "status_sync", "status": status})
        res["status"] = status
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


async def api_tts_cosyvoice_reset(request: Request) -> JSONResponse:
    body, err = await _read_json_dict(request)
    if err is not None or body is None:
        return err or JSONResponse({"ok": False, "error": "请求无效"}, status_code=400)
    gender = str(body.get("gender") or "male").strip().lower()
    res = await asyncio.to_thread(local_tts_manager.reset_cosyvoice_prompt, gender)
    status = state.get_status_payload()
    await state.broadcast({"type": "status_sync", "status": status})
    res["status"] = status
    return JSONResponse(res)


async def api_tts_stop(_request: Request) -> JSONResponse:
    local_tts_manager.stop_speaking()
    return JSONResponse({"ok": True, "message": "已停止本地 TTS 朗读"})


async def serve_avatar_image(request: Request) -> FileResponse | JSONResponse:
    name = Path(str(request.path_params.get("filename", ""))).name
    if name not in ("male.png", "female.png", "ironman.png"):
        return JSONResponse({"ok": False, "error": "头像不存在"}, status_code=404)
    path = STATIC_DIR / "avatars" / name
    if not path.exists():
        return JSONResponse({"ok": False, "error": "头像尚未生成"}, status_code=404)
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})


async def api_persona_avatar_upload(request: Request) -> JSONResponse:
    """上传自定义形象头像（支持 png/jpg/jpeg/webp），居中裁剪为 512x512 PNG 并立即生效。"""
    import io
    from PIL import Image, ImageOps

    async with request.form(max_files=1, max_fields=8) as form:
        avatar = str(form.get("avatar") or state.assistant_avatar or "ironman").strip().lower()
        if avatar not in ("male", "female", "ironman"):
            return JSONResponse({"ok": False, "error": "不支持的形象类型"}, status_code=400)
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"ok": False, "error": "请选择图片文件"}, status_code=400)
        raw = await upload.read(15 * 1024 * 1024 + 1)
    if not raw or len(raw) > 15 * 1024 * 1024:
        return JSONResponse({"ok": False, "error": "图片为空或超过 15MB"}, status_code=400)

    def _save_cropped() -> Path:
        av_dir = STATIC_DIR / "avatars"
        av_dir.mkdir(parents=True, exist_ok=True)
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img).convert("RGBA")
        # 居中裁剪为正方形并高质量缩放到 512x512
        cropped = ImageOps.fit(img, (512, 512), method=Image.Resampling.LANCZOS, centering=(0.5, 0.45))
        dst = av_dir / f"{avatar}.png"
        cropped.save(dst, format="PNG")
        return dst

    try:
        dst_path = await asyncio.to_thread(_save_cropped)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"图片解析失败：{exc}"}, status_code=400)

    state.assistant_avatar = avatar
    os.environ["JARVIS_ASSISTANT_AVATAR"] = avatar
    await asyncio.to_thread(_save_env_updates, {"JARVIS_ASSISTANT_AVATAR": avatar})
    payload = await asyncio.to_thread(state.get_status_payload)
    await state.broadcast({"type": "status_sync", "status": payload})
    return JSONResponse({
        "ok": True,
        "avatar": avatar,
        "path": str(dst_path),
        "status": payload,
        "message": "自定义头像已上传并生效",
    })


async def api_memory_get(_request: Request) -> JSONResponse:
    content = await asyncio.to_thread(read_user_memory)
    return JSONResponse({"ok": True, "path": str(USER_MEMORY_PATH), "content": content})


async def api_memory_save(request: Request) -> JSONResponse:
    body, err = await _read_json_dict(request)
    if err is not None or body is None:
        return err or JSONResponse({"ok": False, "error": "请求无效"}, status_code=400)
    if not isinstance(body.get("content"), str):
        return JSONResponse({"ok": False, "error": "缺少记忆正文，原文件未修改"}, status_code=400)
    content = body["content"]
    res = await asyncio.to_thread(save_user_memory, content)
    return JSONResponse(res)


async def api_memory_append(request: Request) -> JSONResponse:
    body, err = await _read_json_dict(request)
    if err is not None or body is None:
        return err or JSONResponse({"ok": False, "error": "请求无效"}, status_code=400)
    fact = str(body.get("fact", "")).strip()
    category = str(body.get("category", "手动添加")).strip() or "手动添加"
    res = await asyncio.to_thread(append_memory_fact, fact, category)
    if res.get("ok"):
        res["content"] = await asyncio.to_thread(read_user_memory)
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


async def api_history_get(_request: Request) -> JSONResponse:
    messages = await asyncio.to_thread(load_history, 80)
    return JSONResponse({"ok": True, "messages": messages})


async def api_history_clear(_request: Request) -> JSONResponse:
    async with state.history_lock:
        state.history_generation += 1
        state.orchestrator.clear_conversation_memory()
        await asyncio.to_thread(clear_history)
    await state.broadcast({"type": "history_cleared"})
    return JSONResponse({"ok": True})


async def _inbox_watcher_loop() -> None:
    """每 60 秒检查一次待导入目录；仅在开启自动监听且未处于语音会话时执行增量扫描。"""
    while True:
        try:
            await asyncio.sleep(60)
            if not state.auto_watch_inbox:
                continue
            if state.gateway and state.gateway.is_running:
                continue
            res = await asyncio.to_thread(
                scan_all_inboxes,
                state.retrieval_mode != "cuda",
                False,
            )
            imported = int(res.get("imported_files", 0) or 0) if isinstance(res, dict) else 0
            if imported > 0:
                state.invalidate_source_cache()
                await state.broadcast({"type": "status_sync", "status": await asyncio.to_thread(state.get_status_payload)})
                await state.broadcast(
                    {
                        "type": "system",
                        "message": f"后台监听已自动导入 {imported} 个新文件并更新知识库索引。",
                    }
                )
        except asyncio.CancelledError:
            break
        except Exception:
            pass


@asynccontextmanager
async def _lifespan(_app: Starlette):
    state.loop = asyncio.get_running_loop()
    watcher_task = asyncio.create_task(_inbox_watcher_loop())
    warmup_task = asyncio.create_task(asyncio.to_thread(state.router.vec.warmup))
    try:
        yield
    finally:
        watcher_task.cancel()
        warmup_task.cancel()
        if state._reconnect_task and not state._reconnect_task.done():
            state._reconnect_task.cancel()
        if state._ws_orphan_rec_task and not state._ws_orphan_rec_task.done():
            state._ws_orphan_rec_task.cancel()
        for t in (watcher_task, warmup_task):
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        try:
            await state.stop_voice(broadcast_idle=False)
        except Exception:
            pass
        try:
            local_tts_manager.stop_speaking()
        except Exception:
            pass
        try:
            recording_audio_tap.cancel()
        except Exception:
            pass


def _find_ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    winget_link = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
    if winget_link.is_file():
        return str(winget_link)
    return None


def _find_ffprobe() -> str | None:
    found = shutil.which("ffprobe")
    if found:
        return found
    winget_link = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / "ffprobe.exe"
    if winget_link.is_file():
        return str(winget_link)
    return None


def _has_audio_stream(media_path: Path) -> bool:
    ffprobe_bin = _find_ffprobe()
    if ffprobe_bin:
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=codec_type",
                    "-of",
                    "csv=p=0",
                    str(media_path),
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            return proc.returncode == 0 and "audio" in (proc.stdout or "").lower()
        except Exception:
            pass
    # 无 ffprobe 时降级使用 ffmpeg -i 解析音轨信息，防止误判丢弃浏览器麦克风音轨
    ffmpeg_bin = _find_ffmpeg()
    if not ffmpeg_bin:
        return False
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-i", str(media_path)],
            capture_output=True,
            text=True, errors="replace",
            timeout=15,
        )
        return "audio:" in (proc.stderr or "").lower()
    except Exception:
        return False


def _transcode_to_1080p_mp4(
    src_webm: Path,
    dst_mp4: Path,
    assistant_wav: Path | None = None,
    duration_sec: float = 0.0,
) -> bool:
    ffmpeg_bin = _find_ffmpeg()
    if not ffmpeg_bin:
        return False
    vf = "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1"
    has_assistant = bool(assistant_wav and assistant_wav.exists() and assistant_wav.stat().st_size > 44)
    has_src_audio = _has_audio_stream(src_webm)

    if has_assistant and has_src_audio and assistant_wav is not None:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(src_webm),
            "-i",
            str(assistant_wav),
            "-filter_complex",
            "[0:a]volume=1.0[a0];[1:a]volume=1.0[a1];[a0][a1]amix=inputs=2:duration=longest:normalize=0,apad[aout]",
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-shortest",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(dst_mp4),
        ]
    elif has_assistant and assistant_wav is not None:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(src_webm),
            "-i",
            str(assistant_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-af", "apad",
            "-shortest",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(dst_mp4),
        ]
    else:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(src_webm),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(dst_mp4),
        ]
    timeout_sec = max(300, int(max(0.0, duration_sec) * 3.0) + 120)
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_sec)
        return proc.returncode == 0 and dst_mp4.exists() and dst_mp4.stat().st_size > 0
    except Exception:
        return False


async def api_recordings_start(_request: Request) -> JSONResponse:
    """开启后端双轨直采（麦克风人声 + 小贾语音，单调时间轴抗回声混音）。"""
    gw_mic = bool(state.gateway and state.gateway.is_running and getattr(state.gateway, "is_mic_active", False))
    try:
        info = await asyncio.to_thread(recording_audio_tap.start, state.input_device, state.headset_mode, gw_mic)
    except RuntimeError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=409)
    return JSONResponse({
        "ok": True,
        "recording_id": info["recording_id"],
        "backend_mic": info["mic_active"],
        "mic_mode": info["mic_mode"],
    })


async def api_recordings_cancel(request: Request) -> JSONResponse:
    """取消或中止录屏时立即释放后端独立麦克风流。"""
    body, err = await _read_json_dict(request)
    if err is not None or body is None:
        return err or JSONResponse({"ok": False}, status_code=400)
    rec_id = str(body.get("recording_id") or "").strip()
    if not rec_id:
        return JSONResponse({"ok": False, "error": "缺少录屏编号"}, status_code=400)
    await asyncio.to_thread(recording_audio_tap.cancel, rec_id)
    return JSONResponse({"ok": True})


async def api_recordings_upload(request: Request) -> JSONResponse:
    """接收前端录屏 .webm 文件，混入后端直采双轨音频并转码为高清 1080P MP4；异常时确保释放麦克风并保留音轨。"""
    recording_id = ""
    tmp_webm: Path | None = None
    try:
        async with request.form(max_files=1, max_fields=8) as form:
            upload = form.get("file")
            recording_id = str(form.get("recording_id") or "").strip()
            if upload is None or not hasattr(upload, "read"):
                if recording_id:
                    await asyncio.to_thread(recording_audio_tap.cancel, recording_id)
                return JSONResponse({"ok": False, "error": "录屏文件缺失"}, status_code=400)

            rec_dir = PROJECT_ROOT / "data" / "recordings"
            rec_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(TZ_SHANGHAI).strftime("%Y%m%d_%H%M%S")
            short_id = uuid.uuid4().hex[:10]
            tmp_webm = rec_dir / f"echo_rec_{stamp}_{short_id}.tmp.webm"
            out_mp4 = rec_dir / f"echo_rec_{stamp}_{short_id}_1080p.mp4"

            max_rec_bytes = 2 * 1024 * 1024 * 1024  # 2GB 流式写入保护
            written = 0
            with tmp_webm.open("wb") as wf:
                while True:
                    chunk = await upload.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_rec_bytes:
                        raise ValueError("单次录屏文件超过 2GB 上限")
                    wf.write(chunk)

        if written <= 0:
            tmp_webm.unlink(missing_ok=True)
            if recording_id:
                await asyncio.to_thread(recording_audio_tap.cancel, recording_id)
            return JSONResponse({"ok": False, "error": "录屏内容为空"}, status_code=400)
    except Exception as exc:
        if tmp_webm is not None:
            tmp_webm.unlink(missing_ok=True)
        if recording_id:
            await asyncio.to_thread(recording_audio_tap.cancel, recording_id)
        return JSONResponse({"ok": False, "error": f"接收录屏失败：{exc}"}, status_code=400)

    assistant_wav, audio_stats = None, {}
    if recording_id:
        assistant_wav, audio_stats = await asyncio.to_thread(recording_audio_tap.stop, recording_id, rec_dir)
    dur_sec = float(audio_stats.get("duration_sec") or 0.0)
    ok_mp4 = await asyncio.to_thread(_transcode_to_1080p_mp4, tmp_webm, out_mp4, assistant_wav, dur_sec)

    has_audio = ok_mp4 and await asyncio.to_thread(_has_audio_stream, out_mp4)
    if ok_mp4 and (assistant_wav is None or has_audio):
        if assistant_wav is not None:
            assistant_wav.unlink(missing_ok=True)
        tmp_webm.unlink(missing_ok=True)
        size_mb = round(out_mp4.stat().st_size / (1024 * 1024), 2)
        has_mic = bool(audio_stats.get("has_mic"))
        has_asst = bool(audio_stats.get("has_assistant"))
        if has_mic and has_asst:
            audio_tag = "含麦克风+小贾双轨音轨"
        elif has_mic:
            audio_tag = "含麦克风音轨"
        elif has_asst:
            audio_tag = "含小贾音轨"
        else:
            audio_tag = "含音轨" if has_audio else "无音轨"
        return JSONResponse(
            {
                "ok": True,
                "filename": out_mp4.name,
                "path": str(out_mp4),
                "size_mb": size_mb,
                "resolution": "1920x1080",
                "format": "mp4",
                "has_audio": has_audio,
                "audio_stats": audio_stats,
                "message": f"高清 1080P 录屏已保存（{size_mb} MB · {audio_tag}）：{out_mp4}",
            }
        )

    # 转码未成功（如未安装 FFmpeg 或长视频转码超时）：严禁删除唯一双轨 WAV 录音！与 WebM 并列保留
    out_mp4.unlink(missing_ok=True)
    fallback_webm = rec_dir / f"echo_rec_{stamp}_{short_id}.webm"
    tmp_webm.replace(fallback_webm)
    saved_audio_path = ""
    if assistant_wav is not None and assistant_wav.exists():
        kept_wav = rec_dir / f"echo_rec_{stamp}_{short_id}_audio.wav"
        try:
            assistant_wav.replace(kept_wav)
            saved_audio_path = str(kept_wav)
        except Exception:
            saved_audio_path = str(assistant_wav)
    size_mb = round(fallback_webm.stat().st_size / (1024 * 1024), 2)
    audio_hint = f"，双轨录音已单独保留：{saved_audio_path}" if saved_audio_path else ""
    return JSONResponse(
        {
            "ok": True,
            "filename": fallback_webm.name,
            "path": str(fallback_webm),
            "audio_path": saved_audio_path,
            "size_mb": size_mb,
            "format": "webm",
            "audio_stats": audio_stats,
            "message": f"录屏已保存（{size_mb} MB，未转码为 MP4{audio_hint}）：{fallback_webm}",
        }
    )


async def api_recordings_open(_request: Request) -> JSONResponse:
    rec_dir = PROJECT_ROOT / "data" / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)
    res = await asyncio.to_thread(state.actions.open_target, str(rec_dir))
    return JSONResponse({**res, "dir": str(rec_dir)})


async def _reap_orphan_recording_if_no_clients() -> None:
    """当所有浏览器标签页关闭且 20 秒内未重连时，自动释放遗留的后端录课麦克风流。"""
    try:
        await asyncio.sleep(20.0)
        if not state.clients and recording_audio_tap.is_active:
            await asyncio.to_thread(recording_audio_tap.cancel)
    except asyncio.CancelledError:
        return


async def ws_endpoint(websocket: WebSocket) -> None:
    origin_hdr = websocket.headers.get("origin", "")
    host_hdr = websocket.headers.get("host", "")
    sec_site = (websocket.headers.get("sec-fetch-site", "") or "").strip().lower()
    if sec_site == "cross-site" or not _is_trusted_local_origin(origin_hdr, host_hdr):
        await websocket.close(code=1008)
        return

    await websocket.accept()
    state.loop = asyncio.get_running_loop()
    state.clients.add(websocket)
    if state._ws_orphan_rec_task and not state._ws_orphan_rec_task.done():
        state._ws_orphan_rec_task.cancel()
    try:
        await websocket.send_text(
            json.dumps({"type": "status_sync", "status": await asyncio.to_thread(state.get_status_payload)}, ensure_ascii=False)
        )
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
                if msg.get("type") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
            except Exception:
                pass
    except WebSocketDisconnect:
        pass
    finally:
        state.clients.discard(websocket)
        if not state.clients and recording_audio_tap.is_active:
            state._ws_orphan_rec_task = asyncio.create_task(_reap_orphan_recording_if_no_clients())


routes = [
    Route("/", homepage),
    Route("/api/health", api_health, methods=["GET"]),
    Route("/api/status", api_status, methods=["GET"]),
    Route("/api/devices", api_devices, methods=["GET"]),
    Route("/api/models", api_models, methods=["GET"]),
    Route("/api/settings", api_settings, methods=["POST"]),
    Route("/api/voice/start", api_voice_start, methods=["POST"]),
    Route("/api/voice/stop", api_voice_stop, methods=["POST"]),
    Route("/api/voice/barge-in", api_voice_barge_in, methods=["POST"]),
    Route("/api/voice/commit", api_voice_commit, methods=["POST"]),
    Route("/api/tts/speak", api_tts_speak, methods=["POST"]),
    Route("/api/tts/stop", api_tts_stop, methods=["POST"]),
    Route("/api/tts/cosyvoice/prompt", api_tts_cosyvoice_prompt, methods=["POST"]),
    Route("/api/tts/cosyvoice/reset", api_tts_cosyvoice_reset, methods=["POST"]),
    Route("/api/chat", api_chat, methods=["POST"]),
    Route("/api/history", api_history_get, methods=["GET"]),
    Route("/api/history/clear", api_history_clear, methods=["POST"]),
    Route("/api/memory", api_memory_get, methods=["GET"]),
    Route("/api/memory", api_memory_save, methods=["POST"]),
    Route("/api/memory/append", api_memory_append, methods=["POST"]),
    Route("/api/usage", api_usage_get, methods=["GET"]),
    Route("/api/usage/limits", api_usage_limits, methods=["POST"]),
    Route("/api/usage/reset", api_usage_reset, methods=["POST"]),
    Route("/api/export/html", api_export_html, methods=["POST"]),
    Route("/exports/{filename}", serve_export_html, methods=["GET"]),
    Route("/avatars/{filename}", serve_avatar_image, methods=["GET"]),
    Route("/api/persona/avatar-upload", api_persona_avatar_upload, methods=["POST"]),
    Route("/api/recordings/start", api_recordings_start, methods=["POST"]),
    Route("/api/recordings/cancel", api_recordings_cancel, methods=["POST"]),
    Route("/api/recordings/upload", api_recordings_upload, methods=["POST"]),
    Route("/api/recordings/open", api_recordings_open, methods=["POST"]),
    Route("/api/todos", api_todos_get, methods=["GET"]),
    Route("/api/todos", api_todos_post, methods=["POST"]),
    Route("/api/todos/{todo_id}/toggle", api_todos_toggle, methods=["POST"]),
    Route("/api/todos/{todo_id}", api_todos_delete, methods=["DELETE"]),
    Route("/api/actions/{action_id}/confirm", api_action_confirm, methods=["POST"]),
    Route("/api/actions/{action_id}/cancel", api_action_cancel, methods=["POST"]),
    Route("/api/knowledge/import", api_knowledge_import, methods=["POST"]),
    Route("/api/knowledge/upload", api_knowledge_upload, methods=["POST"]),
    Route("/api/knowledge/import-folder", api_knowledge_import_folder, methods=["POST"]),
    Route("/api/knowledge/reindex", api_knowledge_reindex, methods=["POST"]),
    Route("/api/knowledge/inbox/open", api_universal_inbox_open, methods=["POST"]),
    Route("/api/knowledge/inbox/scan-all", api_universal_inbox_scan, methods=["POST"]),
    Route("/api/knowledge/wechat-inbox/open", api_wechat_inbox_open, methods=["POST"]),
    Route("/api/knowledge/wechat-inbox/import", api_wechat_inbox_import, methods=["POST"]),
    WebSocketRoute("/ws", ws_endpoint),
]

app = Starlette(
    routes=routes,
    lifespan=_lifespan,
    middleware=[Middleware(_LocalOriginCSRFMiddleware)],
)


def main() -> None:
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="启动贾维斯图形化桌面助手服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
