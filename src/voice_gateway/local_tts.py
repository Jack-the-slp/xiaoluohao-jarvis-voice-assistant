"""小螺号-贾维斯 统一本地离线 TTS 引擎（支持 Kokoro v1.1-zh 82M / CosyVoice2-0.5B / Windows 离线语音）。

特点：
1. 懒加载（首次使用才加载对应模型，不拖慢启动，按需释放显存）。
2. 自动根据助手形象（男生 / 女生 / 钢铁侠）匹配对应的中文男声 / 女声。
3. 内置线程安全播放器，支持毫秒级物理打断（stop_speaking），Windows TTS 通过环境变量传参彻底杜绝引号注入与合成锁死锁。
"""

from __future__ import annotations

import gc
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.voice_gateway.recording_tap import recording_audio_tap

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_ROOT = PROJECT_ROOT.parent / "models"
KOKORO_DIR = MODELS_ROOT / "kokoro-multi-lang-v1_1"
COSYVOICE_REPO = MODELS_ROOT / "CosyVoice"
COSYVOICE2_MODEL_DIR = COSYVOICE_REPO / "pretrained_models" / "CosyVoice2-0.5B"
PROMPT_CACHE_DIR = PROJECT_ROOT / "data" / "tts_prompts"

KOKORO_VOICES: dict[str, list[tuple[int, str]]] = {
    "female": [(2, "zf_001 知性女声"), (3, "zf_002 温柔女声"), (4, "zf_003 清亮女声")],
    "male": [(57, "zm_009 沉稳男声"), (58, "zm_010 温润男声"), (59, "zm_011 干练男声")],
}

_WIN_TTS_PS_SCRIPT = (
    "Add-Type -AssemblyName System.Speech; "
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
    "$t = $env:JARVIS_WIN_TTS_TEXT; "
    "if ($t) { $s.Speak($t) }"
)


def _clamp_speed(speed: Any, default: float = 1.05) -> float:
    try:
        val = float(speed)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    return max(0.5, min(2.0, val))


def _clean_text_for_tts(text: str) -> str:
    """清理 Markdown 符号、URL 与代码围栏，让朗读更自然流畅。"""
    t = re.sub(r"```[\s\S]*?```", "（代码块已略）", text or "")
    t = re.sub(r"`([^`]+)`", r"\1", t)
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"[#*_~>|]+", " ", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _split_sentences(text: str, max_len: int = 120) -> list[str]:
    clean = _clean_text_for_tts(text)
    if not clean:
        return []
    parts = re.split(r"(?<=[。！？!?；;\n])", clean)
    out: list[str] = []
    buf = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(buf) + len(p) <= max_len:
            buf += p
        else:
            if buf:
                out.append(buf)
            buf = p
    if buf:
        out.append(buf)
    return out


def _float_to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    arr = np.asarray(samples, dtype=np.float32)
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class LocalTTSManager:
    """管理 Kokoro v1.1-zh、CosyVoice2-0.5B 与 Windows 离线语音的合成与实时播放。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self._kokoro: Any = None
        self._cosyvoice: Any = None
        self._before_gpu_load_hook: Callable[[], None] | None = None
        self._stop_event = threading.Event()
        self._play_thread: threading.Thread | None = None
        self._win_tts_proc: subprocess.Popen[Any] | None = None
        self._is_speaking = False
        self._play_epoch = 0

    def set_before_gpu_load_hook(self, fn: Callable[[], None] | None) -> None:
        """注册在 CosyVoice2 加载到 CUDA 前执行的显存清理钩子（如卸载 BGE Reranker）。"""
        self._before_gpu_load_hook = fn

    def unload_cosyvoice(self) -> bool:
        """在合成锁保护下安全释放 CosyVoice2 模型并回收 CUDA 显存。"""
        if self._cosyvoice is None:
            return False
        with self._synth_lock:
            if self._cosyvoice is None:
                return False
            self._cosyvoice = None
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            return True

    def get_engines_status(self) -> dict[str, Any]:
        kokoro_ok = (KOKORO_DIR / "model.onnx").exists()
        cosy_ok = (COSYVOICE2_MODEL_DIR / "cosyvoice2.yaml").exists() or (
            COSYVOICE2_MODEL_DIR / "llm.pt"
        ).exists()
        return {
            "kokoro": {
                "installed": kokoro_ok,
                "label": "Kokoro v1.1-zh (82M · 超快纯离线 · 零显存)",
                "path": str(KOKORO_DIR),
                "voices": KOKORO_VOICES,
            },
            "cosyvoice2": {
                "installed": cosy_ok,
                "label": "CosyVoice2-0.5B (阿里通义 · 拟真口语 · RTX 3050)",
                "path": str(COSYVOICE2_MODEL_DIR),
                "custom_prompts": self.get_cosyvoice_custom_prompts_status(),
            },
            "windows": {
                "installed": True,
                "label": "Windows 系统自带离线中文语音",
            },
            "gemini": {
                "installed": True,
                "label": "Gemini Live 原生云端语音（默认）",
            },
        }

    def get_cosyvoice_custom_prompts_status(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for g in ("male", "female"):
            wav_p = PROMPT_CACHE_DIR / f"custom_{g}_16k.wav"
            meta_p = PROMPT_CACHE_DIR / f"custom_{g}.json"
            if wav_p.exists() and meta_p.exists():
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
                out[g] = {
                    "has_custom": True,
                    "filename": meta.get("filename", wav_p.name),
                    "prompt_text": meta.get("prompt_text", ""),
                    "updated_at": meta.get("updated_at", ""),
                }
            else:
                out[g] = {"has_custom": False, "filename": "", "prompt_text": "", "updated_at": ""}
        return out

    def save_cosyvoice_prompt(
        self,
        gender: str,
        audio_bytes: bytes,
        filename: str,
        prompt_text: str,
    ) -> dict[str, Any]:
        """将用户上传的 3–15 秒人声参考音频自动转为 16kHz 单声道 WAV，供 CosyVoice2 克隆发声。"""
        g = "female" if str(gender).strip().lower() == "female" else "male"
        pt = (prompt_text or "").strip()
        if not audio_bytes:
            return {"ok": False, "error": "上传音频不能为空"}
        if len(pt) < 2:
            return {"ok": False, "error": "请填写这段参考录音里说的对应文字（至少 2 个字），克隆还原度才会高"}

        with self._synth_lock:
            PROMPT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            suffix = Path(filename or "voice.wav").suffix.lower() or ".wav"
            dst_wav = PROMPT_CACHE_DIR / f"custom_{g}_16k.wav"
            tmp_dst_wav = PROMPT_CACHE_DIR / f"custom_{g}_16k.tmp.wav"
            meta_p = PROMPT_CACHE_DIR / f"custom_{g}.json"

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                tf.write(audio_bytes)
                tmp_path = Path(tf.name)
            try:
                import librosa
                import soundfile as sf

                y, _sr = librosa.load(str(tmp_path), sr=16000, mono=True)
                if y is None or len(y) < 8000:
                    return {"ok": False, "error": "参考音频过短（不足 0.5 秒），建议上传 5–10 秒清晰人声"}
                max_samples = 16000 * 15
                if len(y) > max_samples:
                    y = y[:max_samples]
                sf.write(str(tmp_dst_wav), y.astype(np.float32), 16000, subtype="PCM_16")
                tmp_dst_wav.replace(dst_wav)
            except Exception as exc:
                tmp_dst_wav.unlink(missing_ok=True)
                return {"ok": False, "error": f"音频解码失败（建议使用 .wav / .mp3 / .flac）：{exc}"}
            finally:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass

            meta = {
                "filename": Path(filename or "custom.wav").name,
                "prompt_text": pt,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            tmp_meta = meta_p.with_suffix(".json.tmp")
            tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_meta.replace(meta_p)

        return {
            "ok": True,
            "gender": g,
            "filename": meta["filename"],
            "prompt_text": pt,
            "message": f"已保存{'女生' if g == 'female' else '男生/钢铁侠'}的 CosyVoice2 自定义克隆音色！",
            "custom_prompts": self.get_cosyvoice_custom_prompts_status(),
        }

    def reset_cosyvoice_prompt(self, gender: str) -> dict[str, Any]:
        g = "female" if str(gender).strip().lower() == "female" else "male"
        with self._synth_lock:
            for p in (PROMPT_CACHE_DIR / f"custom_{g}_16k.wav", PROMPT_CACHE_DIR / f"custom_{g}.json"):
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
        return {
            "ok": True,
            "gender": g,
            "message": f"已恢复{'女生' if g == 'female' else '男生/钢铁侠'}的默认 CosyVoice2 音色。",
            "custom_prompts": self.get_cosyvoice_custom_prompts_status(),
        }

    def _load_kokoro(self) -> Any:
        if self._kokoro is not None:
            return self._kokoro
        if not (KOKORO_DIR / "model.onnx").exists():
            raise RuntimeError(f"未找到 Kokoro 模型：{KOKORO_DIR}")
        import sherpa_onnx

        lexicons = [str(KOKORO_DIR / "lexicon-us-en.txt"), str(KOKORO_DIR / "lexicon-zh.txt")]
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                    model=str(KOKORO_DIR / "model.onnx"),
                    voices=str(KOKORO_DIR / "voices.bin"),
                    tokens=str(KOKORO_DIR / "tokens.txt"),
                    data_dir=str(KOKORO_DIR / "espeak-ng-data"),
                    dict_dir=str(KOKORO_DIR / "dict"),
                    lexicon=",".join(lexicons),
                ),
                num_threads=4,
                provider="cpu",
            ),
        )
        self._kokoro = sherpa_onnx.OfflineTts(cfg)
        return self._kokoro

    def _ensure_cosyvoice_prompt_wav(self, gender: str) -> tuple[Path, str]:
        """为 CosyVoice2 准备干净的 16kHz 中文参考音色（优先使用用户上传的自定义克隆音色）。"""
        PROMPT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        g = "female" if gender == "female" else "male"
        custom_wav = PROMPT_CACHE_DIR / f"custom_{g}_16k.wav"
        custom_meta = PROMPT_CACHE_DIR / f"custom_{g}.json"
        if custom_wav.exists() and custom_wav.stat().st_size > 2000 and custom_meta.exists():
            try:
                meta = json.loads(custom_meta.read_text(encoding="utf-8"))
                pt = str(meta.get("prompt_text") or "").strip()
                if pt:
                    return custom_wav, pt
            except Exception:
                pass

        prompt_text = "你好，我是你的长期个人语音助手，声音自然清晰，语速适中。"
        prompt_wav = PROMPT_CACHE_DIR / f"prompt_{g}_16k.wav"
        if prompt_wav.exists() and prompt_wav.stat().st_size > 2000:
            return prompt_wav, prompt_text

        if (KOKORO_DIR / "model.onnx").exists():
            samples, sr = self._synth_kokoro_raw(prompt_text, gender=g, speed=1.0)
            import soundfile as sf
            if sr != 16000:
                target_len = int(len(samples) * 16000 / sr)
                x_old = np.linspace(0, 1, len(samples), endpoint=False)
                x_new = np.linspace(0, 1, target_len, endpoint=False)
                samples = np.interp(x_new, x_old, samples).astype(np.float32)
            sf.write(str(prompt_wav), samples, 16000)
            return prompt_wav, prompt_text

        fallback = COSYVOICE_REPO / "asset" / "zero_shot_prompt.wav"
        if fallback.exists():
            return fallback, "希望你以后能够做的比我还好呦。"
        raise RuntimeError("未找到 CosyVoice2 参考音色文件。")

    def _load_cosyvoice2(self) -> Any:
        if self._cosyvoice is not None:
            return self._cosyvoice
        if not COSYVOICE2_MODEL_DIR.exists():
            raise RuntimeError(f"未找到 CosyVoice2-0.5B 模型目录：{COSYVOICE2_MODEL_DIR}")
        repo_str = str(COSYVOICE_REPO)
        matcha_str = str(COSYVOICE_REPO / "third_party" / "Matcha-TTS")
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        if matcha_str not in sys.path:
            sys.path.insert(0, matcha_str)

        if self._before_gpu_load_hook is not None:
            try:
                self._before_gpu_load_hook()
            except Exception as exc:
                print(f"[LocalTTS Hook Error] {exc}", file=sys.stderr)
        gc.collect()

        import torch
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        from cosyvoice.cli.cosyvoice import CosyVoice2

        use_fp16 = torch.cuda.is_available()
        self._cosyvoice = CosyVoice2(
            str(COSYVOICE2_MODEL_DIR),
            load_jit=False,
            load_trt=False,
            fp16=use_fp16,
        )
        return self._cosyvoice

    def _synth_kokoro_raw(self, text: str, gender: str = "male", speed: float = 1.05, sid: int | None = None) -> tuple[np.ndarray, int]:
        tts = self._load_kokoro()
        if sid is None:
            sid = 2 if gender == "female" else 57
        audio = tts.generate(text, sid=int(sid), speed=_clamp_speed(speed))
        return np.asarray(audio.samples, dtype=np.float32), int(audio.sample_rate)

    def _synth_cosyvoice2_raw(self, text: str, gender: str = "male", speed: float = 1.0) -> tuple[np.ndarray, int]:
        cv = self._load_cosyvoice2()
        prompt_path, prompt_text = self._ensure_cosyvoice_prompt_wav(gender)
        chunks: list[np.ndarray] = []
        for out in cv.inference_zero_shot(
            text,
            prompt_text,
            str(prompt_path),
            stream=False,
            speed=_clamp_speed(speed, default=1.0),
            text_frontend=False,
        ):
            wav = out["tts_speech"].squeeze(0).detach().cpu().numpy().astype(np.float32)
            chunks.append(wav)
        if not chunks:
            return np.zeros(1, dtype=np.float32), int(cv.sample_rate)
        return np.concatenate(chunks), int(cv.sample_rate)

    def synthesize_wav(
        self,
        text: str,
        engine: str = "kokoro",
        gender: str = "male",
        speed: float = 1.05,
    ) -> tuple[bytes, int, float]:
        clean = _clean_text_for_tts(text)
        if not clean:
            raise ValueError("待合成文本为空")
        eng = (engine or "kokoro").strip().lower()
        safe_speed = _clamp_speed(speed)
        t0 = time.perf_counter()
        with self._synth_lock:
            if eng == "cosyvoice2":
                samples, sr = self._synth_cosyvoice2_raw(clean, gender=gender, speed=safe_speed)
            elif eng == "kokoro":
                samples, sr = self._synth_kokoro_raw(clean, gender=gender, speed=safe_speed)
            else:
                raise ValueError(f"不支持合成 WAV 的引擎：{eng}")
        wav_bytes = _float_to_wav_bytes(samples, sr)
        return wav_bytes, sr, round(time.perf_counter() - t0, 2)

    def _kill_win_tts_proc(self) -> None:
        with self._lock:
            proc = self._win_tts_proc
            self._win_tts_proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=1.5)
            except Exception:
                pass

    def stop_speaking(self) -> None:
        self._stop_event.set()
        self._kill_win_tts_proc()
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass
        self._is_speaking = False

    def speak_async(
        self,
        text: str,
        engine: str = "kokoro",
        gender: str = "male",
        speed: float = 1.05,
        output_device: int | None = None,
        kokoro_sid: int | None = None,
    ) -> dict[str, Any]:
        """后台异步朗读文本（按句分段合成播放，支持随时 stop_speaking 毫秒级打断）。"""
        clean = _clean_text_for_tts(text)
        if not clean:
            return {"ok": False, "error": "没有可朗读的文本"}
        self.stop_speaking()
        self._stop_event.clear()

        eng = (engine or "kokoro").strip().lower()
        safe_speed = _clamp_speed(speed)
        sentences = _split_sentences(clean, max_len=110)
        with self._lock:
            self._play_epoch += 1
            my_epoch = self._play_epoch

        def _worker() -> None:
            if my_epoch != self._play_epoch or self._stop_event.is_set():
                return

            # Windows 系统 TTS：独立进程 + 环境变量传参（零命令注入风险，且不占 _synth_lock、可秒级 kill）
            if eng == "windows":
                self._is_speaking = True
                proc: subprocess.Popen[Any] | None = None
                try:
                    env = os.environ.copy()
                    env["JARVIS_WIN_TTS_TEXT"] = clean[:800]
                    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    proc = subprocess.Popen(
                        ["powershell", "-NoProfile", "-NonInteractive", "-Command", _WIN_TTS_PS_SCRIPT],
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=creationflags,
                    )
                    with self._lock:
                        if my_epoch != self._play_epoch or self._stop_event.is_set():
                            proc.kill()
                            return
                        self._win_tts_proc = proc
                    while proc.poll() is None:
                        if self._stop_event.is_set() or my_epoch != self._play_epoch:
                            proc.kill()
                            break
                        time.sleep(0.05)
                except Exception as exc:
                    print(f"[LocalTTS Windows Error] {exc}", file=sys.stderr)
                finally:
                    with self._lock:
                        if self._win_tts_proc is proc:
                            self._win_tts_proc = None
                    if my_epoch == self._play_epoch:
                        self._is_speaking = False
                return

            with self._synth_lock:
                if my_epoch != self._play_epoch or self._stop_event.is_set():
                    return
                self._is_speaking = True
                try:
                    import sounddevice as sd

                    for sent in sentences:
                        if self._stop_event.is_set() or my_epoch != self._play_epoch:
                            break
                        if eng == "cosyvoice2":
                            cv = self._load_cosyvoice2()
                            prompt_path, prompt_text = self._ensure_cosyvoice_prompt_wav(gender)
                            sr = int(cv.sample_rate)
                            with sd.OutputStream(samplerate=sr, channels=1, dtype="float32", device=output_device) as stream:
                                for out in cv.inference_zero_shot(
                                    sent,
                                    prompt_text,
                                    str(prompt_path),
                                    stream=True,
                                    speed=safe_speed,
                                    text_frontend=False,
                                ):
                                    if self._stop_event.is_set() or my_epoch != self._play_epoch:
                                        break
                                    wav = out["tts_speech"].squeeze(0).detach().cpu().numpy().astype(np.float32)
                                    if recording_audio_tap.is_active:
                                        recording_audio_tap.feed_float32(wav, sample_rate=sr)
                                    stream.write(wav.reshape(-1, 1))
                        else:
                            samples, sr = self._synth_kokoro_raw(sent, gender=gender, speed=safe_speed, sid=kokoro_sid)
                            if self._stop_event.is_set() or my_epoch != self._play_epoch:
                                break
                            chunk_len = max(1, int(sr * 0.1))
                            arr = np.asarray(samples, dtype=np.float32).reshape(-1)
                            with sd.OutputStream(samplerate=sr, channels=1, dtype="float32", device=output_device) as stream:
                                for start_i in range(0, arr.size, chunk_len):
                                    if self._stop_event.is_set() or my_epoch != self._play_epoch:
                                        return
                                    chunk = arr[start_i:start_i + chunk_len]
                                    if recording_audio_tap.is_active:
                                        recording_audio_tap.feed_float32(chunk, sample_rate=sr)
                                    stream.write(chunk.reshape(-1, 1))
                except Exception as exc:
                    print(f"[LocalTTS Error] {exc}", file=sys.stderr)
                finally:
                    if my_epoch == self._play_epoch:
                        self._is_speaking = False

        t = threading.Thread(target=_worker, daemon=True)
        self._play_thread = t
        t.start()
        return {"ok": True, "engine": eng, "sentences": len(sentences)}


local_tts_manager = LocalTTSManager()
