"""录课期间的双轨直采缓冲（麦克风人声 + 小贾语音，单调时间轴 + 外放抗回声混音）。"""

from __future__ import annotations

import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np


def _resample_float32(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if samples.size == 0 or src_rate == dst_rate or src_rate <= 0:
        return samples
    out_len = max(1, int(round(samples.size * (dst_rate / float(src_rate)))))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def _render_monotonic_track(
    chunks: list[tuple[float, int, bytes]],
    started_at: float,
    target_sr: int,
    gap_jump_sec: float = 0.16,
) -> np.ndarray:
    """使用单调游标重建音轨，彻底消除 PortAudio 突发回调导致的音频重叠回声与爆音。"""
    if not chunks:
        return np.zeros(0, dtype=np.float32)

    gap_jump_samples = int(round(gap_jump_sec * target_sr))
    placed: list[tuple[int, np.ndarray]] = []
    cursor = 0
    max_end = 0

    for ts, src_sr, raw in chunks:
        usable = len(raw) - (len(raw) % 2)
        if usable <= 0:
            continue
        arr = np.frombuffer(raw[:usable], dtype=np.int16).astype(np.float32) / 32768.0
        if src_sr != target_sr:
            arr = _resample_float32(arr, src_sr, target_sr)
        if arr.size == 0:
            continue

        wall_idx = max(0, int(round((ts - started_at) * target_sr)))
        if not placed:
            start_idx = wall_idx
        elif wall_idx - cursor > gap_jump_samples:
            # 真正的静音停顿间隔，按真实时间轴跳到新位置
            start_idx = wall_idx
        else:
            # 连续音频或 PortAudio 突发批量补流，紧接上一块末尾，严禁重叠叠加
            start_idx = cursor

        placed.append((start_idx, arr))
        cursor = start_idx + arr.size
        if cursor > max_end:
            max_end = cursor

    if max_end <= 0:
        return np.zeros(0, dtype=np.float32)

    buf = np.zeros(max_end, dtype=np.float32)
    for start_idx, arr in placed:
        end_idx = start_idx + arr.size
        buf[start_idx:end_idx] = arr
    return buf


def _frame_rms(sig: np.ndarray, hop: int) -> np.ndarray:
    n_frames = max(1, (sig.size + hop - 1) // hop)
    padded_len = n_frames * hop
    if sig.size < padded_len:
        padded = np.zeros(padded_len, dtype=np.float32)
        padded[: sig.size] = sig
    else:
        padded = sig[:padded_len]
    blocks = padded.reshape(n_frames, hop)
    return np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)


MAX_RECORDING_SEC = 4 * 3600.0
MAX_RECORDING_CHUNKS = 240_000


class RecordingAudioTap:
    """按真实单调时间轴直采麦克风与 Gemini Live / 本地 TTS 语音，并输出抗回声 24kHz mono WAV。"""

    def __init__(self, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self.is_active = False
        self._recording_id = ""
        self._started_at = 0.0
        self._assistant_chunks: list[tuple[float, int, bytes]] = []
        self._mic_chunks: list[tuple[float, int, bytes]] = []
        self._input_device: int | None = None
        self._headset_mode = False
        self._gateway_mic_active = False
        self._standalone_mic_stream: Any = None
        self._standalone_mic_sr: int = 16000

    def _stop_standalone_mic_unlocked(self) -> None:
        stream = self._standalone_mic_stream
        self._standalone_mic_stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _start_standalone_mic_unlocked(self) -> bool:
        self._stop_standalone_mic_unlocked()
        try:
            import sounddevice as sd
        except Exception:
            return False

        dev = self._input_device
        candidate_rates: list[int] = [16000]
        try:
            info = sd.query_devices(dev, "input") if dev is not None else sd.query_devices(kind="input")
            default_sr = int(round(float(info.get("default_samplerate") or 0)))
            if default_sr > 0 and default_sr not in candidate_rates:
                candidate_rates.append(default_sr)
        except Exception:
            pass
        for fallback in (48000, 44100):
            if fallback not in candidate_rates:
                candidate_rates.append(fallback)

        for sr in candidate_rates:
            blocksize = max(512, int(round(sr * 0.064)))

            def _cb(indata: bytes, _frames: int, _time_info: Any, _status: Any, _sr: int = sr) -> None:
                if self.is_active and not self._gateway_mic_active:
                    self.feed_mic_pcm16(bytes(indata), sample_rate=_sr)

            stream = None
            try:
                stream = sd.RawInputStream(
                    samplerate=sr,
                    channels=1,
                    dtype="int16",
                    blocksize=blocksize,
                    device=dev,
                    callback=_cb,
                )
                stream.start()
                self._standalone_mic_stream = stream
                self._standalone_mic_sr = sr
                return True
            except Exception:
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                continue
        return False

    def start(
        self,
        input_device: int | None = None,
        headset_mode: bool = False,
        gateway_mic_active: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self.is_active:
                raise RuntimeError("已有录屏正在进行，请先结束当前录屏。")
            self._stop_standalone_mic_unlocked()
            self._recording_id = uuid.uuid4().hex[:12]
            self._started_at = time.perf_counter()
            self._assistant_chunks = []
            self._mic_chunks = []
            self._input_device = input_device
            self._headset_mode = bool(headset_mode)
            self._gateway_mic_active = bool(gateway_mic_active)
            self.is_active = True

            mic_ok = False
            if not self._gateway_mic_active:
                mic_ok = self._start_standalone_mic_unlocked()

            mic_mode = "gateway" if self._gateway_mic_active else ("standalone" if mic_ok else "none")
            return {
                "recording_id": self._recording_id,
                "mic_active": bool(self._gateway_mic_active or mic_ok),
                "mic_mode": mic_mode,
                "mic_samplerate": 16000 if self._gateway_mic_active else (self._standalone_mic_sr if mic_ok else 0),
            }

    def pause_standalone_mic(self) -> None:
        """语音网关即将启动自己的麦克风流时调用，避免 Windows 麦克风双开冲突。"""
        with self._lock:
            self._gateway_mic_active = True
            self._stop_standalone_mic_unlocked()

    def resume_standalone_mic(self) -> None:
        """语音网关结束时调用，若录屏仍在进行则无缝恢复独立麦克风采集。"""
        with self._lock:
            self._gateway_mic_active = False
            if self.is_active:
                self._start_standalone_mic_unlocked()

    def feed_pcm16(self, pcm_bytes: bytes, sample_rate: int = 24000) -> None:
        if not self.is_active or not pcm_bytes:
            return
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if usable <= 0:
            return
        now = time.perf_counter()
        raw = bytes(pcm_bytes[:usable])
        with self._lock:
            if not self.is_active:
                return
            if len(self._assistant_chunks) >= MAX_RECORDING_CHUNKS or (now - self._started_at) > MAX_RECORDING_SEC:
                return
            self._assistant_chunks.append((now, int(sample_rate or self.sample_rate), raw))

    def feed_float32(self, samples: np.ndarray, sample_rate: int) -> None:
        if not self.is_active or samples is None:
            return
        flat = np.asarray(samples, dtype=np.float32).reshape(-1)
        if flat.size == 0:
            return
        pcm16 = np.clip(flat * 32767.0, -32768.0, 32767.0).astype(np.int16)
        self.feed_pcm16(pcm16.tobytes(), sample_rate=sample_rate)

    def feed_mic_pcm16(self, pcm_bytes: bytes, sample_rate: int = 16000) -> None:
        if not self.is_active or not pcm_bytes:
            return
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if usable <= 0:
            return
        now = time.perf_counter()
        raw = bytes(pcm_bytes[:usable])
        # PortAudio 的 stop() 会等待回调结束，回调不能反过来等待关闭线程持有的锁。
        if not self._lock.acquire(blocking=False):
            return
        try:
            if not self.is_active:
                return
            if len(self._mic_chunks) >= MAX_RECORDING_CHUNKS or (now - self._started_at) > MAX_RECORDING_SEC:
                return
            self._mic_chunks.append((now, int(sample_rate or 16000), raw))
        finally:
            self._lock.release()

    def cancel(self, recording_id: str = "") -> None:
        with self._lock:
            if recording_id and self._recording_id and recording_id != self._recording_id:
                return
            self.is_active = False
            self._stop_standalone_mic_unlocked()
            self._assistant_chunks = []
            self._mic_chunks = []
            self._recording_id = ""
            self._gateway_mic_active = False

    def stop(self, recording_id: str, out_dir: Path) -> tuple[Path | None, dict[str, Any]]:
        with self._lock:
            if recording_id and self._recording_id and recording_id != self._recording_id:
                return None, {"has_mic": False, "has_assistant": False, "skipped": True}
            if not self.is_active:
                return None, {"has_mic": False, "has_assistant": False, "skipped": True}
            self.is_active = False
            self._stop_standalone_mic_unlocked()
            rec_id = self._recording_id or uuid.uuid4().hex[:12]
            started_at = self._started_at
            headset_mode = self._headset_mode
            asst_chunks = self._assistant_chunks
            mic_chunks = self._mic_chunks
            self._assistant_chunks = []
            self._mic_chunks = []
            self._recording_id = ""
            self._gateway_mic_active = False
            total_dur = max(0.0, time.perf_counter() - started_at)

        sr = self.sample_rate
        asst = _render_monotonic_track(asst_chunks, started_at, sr, gap_jump_sec=0.16)
        mic = _render_monotonic_track(mic_chunks, started_at, sr, gap_jump_sec=0.16)

        total_len = max(int(round(total_dur * sr)), asst.size, mic.size)
        if total_len <= 0:
            return None, {"has_mic": False, "has_assistant": False, "mic_chunks": 0, "assistant_chunks": 0}

        if asst.size < total_len:
            buf_a = np.zeros(total_len, dtype=np.float32)
            buf_a[: asst.size] = asst
            asst = buf_a
        if mic.size < total_len:
            buf_m = np.zeros(total_len, dtype=np.float32)
            buf_m[: mic.size] = mic
            mic = buf_m

        asst_peak = float(np.max(np.abs(asst))) if asst.size else 0.0
        mic_peak = float(np.max(np.abs(mic))) if mic.size else 0.0
        has_assistant = asst_peak > 0.002
        has_mic = mic_peak > 0.002

        stats: dict[str, Any] = {
            "has_mic": has_mic,
            "has_assistant": has_assistant,
            "mic_chunks": len(mic_chunks),
            "assistant_chunks": len(asst_chunks),
            "mic_peak": round(mic_peak, 4),
            "assistant_peak": round(asst_peak, 4),
            "headset_mode": headset_mode,
            "duration_sec": round(total_len / float(sr), 2),
        }

        if not has_mic and not has_assistant:
            return None, stats

        hop = max(1, int(round(sr * 0.02)))  # 20ms
        dilated: np.ndarray | None = None

        # 外放模式抗回声压制（先压制原始 mic 回声，再基于纯净人声段做增益，彻底消除延迟回音）
        if has_mic and has_assistant and not headset_mode:
            a_rms = _frame_rms(asst, hop)
            m_rms_raw = _frame_rms(mic, hop)
            n_frames = a_rms.size
            active = a_rms > 0.008
            dilated = active.copy()
            # 1 帧前瞻（20ms）防起音泄露
            if n_frames > 1:
                dilated[:-1] |= active[1:]
            tail_hops = 30  # +600ms 覆盖 WASAPI high-latency 播放缓冲与室内混响尾巴
            for shift in range(1, tail_hops + 1):
                if shift < n_frames:
                    dilated[shift:] |= active[:-shift]

            # 滑动窗口峰值包络 a_env[k] = 过去 600ms 内外放声最大 RMS，精准对齐延迟到达麦克风的回声
            a_env = np.zeros(n_frames, dtype=np.float32)
            for k in range(n_frames):
                lo = max(0, k - tail_hops)
                a_env[k] = float(np.max(a_rms[lo : k + 1]))

            target_gain = np.ones(n_frames, dtype=np.float32)
            for k in range(n_frames):
                if dilated[k]:
                    # 仅在原始麦克风信号显著超过延迟外放包络时（真实大声插话）才放行，否则深压至 -40 dB
                    if m_rms_raw[k] > max(0.085, a_env[k] * 1.15):
                        target_gain[k] = 0.85
                    else:
                        target_gain[k] = 0.01

            smooth_gain = np.ones(n_frames, dtype=np.float32)
            g = 1.0
            for k in range(n_frames):
                tgt = float(target_gain[k])
                alpha = 0.85 if tgt < g else 0.14
                g = g + alpha * (tgt - g)
                smooth_gain[k] = g

            x_hops = np.arange(n_frames, dtype=np.float32) * hop + hop * 0.5
            x_samples = np.arange(total_len, dtype=np.float32)
            gain_samples = np.interp(x_samples, x_hops, smooth_gain).astype(np.float32)
            mic = mic * gain_samples
            stats["echo_ducking"] = True
        else:
            stats["echo_ducking"] = False

        # 仅基于非压制段的纯净用户人声计算温和增益（1.0~2.6x），避免放大任何残余回声
        if has_mic:
            m_rms_post = _frame_rms(mic, hop)
            if dilated is not None and dilated.size == m_rms_post.size:
                voiced = m_rms_post[(~dilated) & (m_rms_post > 0.008)]
            else:
                voiced = m_rms_post[m_rms_post > 0.008]
            if voiced.size >= 3:
                top_cut = float(np.percentile(voiced, 70))
                active_rms = float(np.mean(voiced[voiced >= top_cut]))
                if active_rms > 1e-4:
                    makeup = float(np.clip(0.11 / active_rms, 1.0, 2.6))
                    mic = mic * makeup
                    stats["mic_makeup_gain"] = round(makeup, 2)

        mixed = asst + mic
        peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
        if peak > 0.94:
            # 轻柔峰值限制，确保零削波爆音
            mixed = np.tanh(mixed / 0.92) * 0.92
            peak = float(np.max(np.abs(mixed)))
        stats["mixed_peak"] = round(peak, 4)

        final_pcm = np.clip(mixed * 32767.0, -32768.0, 32767.0).astype(np.int16)
        out_dir.mkdir(parents=True, exist_ok=True)
        wav_path = out_dir / f"mixed_{rec_id}.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(final_pcm.tobytes())
        return wav_path, stats


recording_audio_tap = RecordingAudioTap(sample_rate=24000)
