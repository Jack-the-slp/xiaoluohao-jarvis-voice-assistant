"""本地向量化模块：EmbeddingGemma 2（270M 纯文本 + bfloat16 强制锁定 + 256d MRL 截断）。"""

from __future__ import annotations

import gc
import hashlib
import math
from typing import Sequence

import numpy as np


class LocalEmbedder:
    """封装 EmbeddingGemma 2，严格规避 float16 静默 NaN 问题。"""

    def __init__(
        self,
        model_id: str = "google/embeddinggemma-2",
        truncate_dim: int = 256,
        device: str = "cuda",
        text_only: bool = True,
        mock_mode: bool = False,
        lazy_load: bool = False,
    ) -> None:
        self.model_id = model_id
        self.truncate_dim = truncate_dim
        self.device = device
        self.text_only = text_only
        self.mock_mode = mock_mode
        self.lazy_load = lazy_load
        self._model = None

        if not mock_mode and not lazy_load:
            self._load_real_model()

    @property
    def vector_profile(self) -> str:
        """只有相同编码方式的向量才能复用和比较。"""
        if self.mock_mode:
            return f"hash-v1:{self.truncate_dim}"
        return f"windows-v1:{self.model_id}:{self.truncate_dim}:{int(self.text_only)}"

    def _release_cuda(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _ensure_model(self) -> None:
        if not self.mock_mode and self._model is None:
            self._load_real_model()

    def _load_real_model(self) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            use_device = self.device if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
            # RTX 3050 (Ampere) 原生支持 bfloat16；严禁使用 float16
            dtype = torch.bfloat16 if (use_device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
            config_kwargs = {"vision_config": None, "audio_config": None} if self.text_only else {}

            self._model = SentenceTransformer(
                self.model_id,
                device=use_device,
                model_kwargs={"torch_dtype": dtype},
                config_kwargs=config_kwargs,
            )
        except Exception as exc:
            err_l = str(exc).lower()
            if "cuda" in err_l or "out of memory" in err_l or "oom" in err_l:
                print(f"[Embedder Warning] CUDA 显存不足，自动降级轻量向量：{exc}")
                self._release_cuda()
                self.mock_mode = True
                return
            raise

    def _mock_encode(self, texts: Sequence[str]) -> np.ndarray:
        """无 GPU/离线单元测试使用的确定性字符 N-gram 哈希向量（256 维单位向量）。"""
        vecs = np.zeros((len(texts), self.truncate_dim), dtype=np.float32)
        for row_idx, t in enumerate(texts):
            clean = t.strip().lower()
            tokens = [clean[i:i + 2] for i in range(max(1, len(clean) - 1))]
            for tok in tokens:
                digest = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
                vecs[row_idx, digest % self.truncate_dim] += 1.0
            norm = math.sqrt(float(np.dot(vecs[row_idx], vecs[row_idx])))
            if norm > 0:
                vecs[row_idx] /= norm
        return vecs

    def _encode_document_windows(self, texts: Sequence[str], titles: Sequence[str] | None) -> np.ndarray:
        """限制每批实际 token 数。超长单行分窗编码，再按长度加权合并，保留原文行号。"""
        if titles is not None and len(titles) != len(texts):
            raise ValueError("文档与标题数量不一致")
        result = np.zeros((len(texts), self.truncate_dim), dtype=np.float32)
        tokenizer = self._model.tokenizer
        for start in range(0, len(texts), 512):
            docs = texts[start:start + 512]
            encoded = tokenizer(list(docs), add_special_tokens=False, truncation=False)
            windows = []
            for offset, ids in enumerate(encoded["input_ids"]):
                idx = start + offset
                prefix = f"title: {titles[idx]} | text: " if titles is not None else ""
                for pos in range(0, max(1, len(ids)), 1024):
                    part = ids[pos:pos + 1024]
                    content = docs[offset] if len(ids) <= 1024 else tokenizer.decode(part)
                    windows.append((idx, max(1, len(part)), prefix + content))
            windows.sort(key=lambda w: w[1], reverse=True)
            i = 0
            while i < len(windows):
                size = min(32, max(1, 8192 // (windows[i][1] + 96)))
                batch = windows[i:i + size]
                vectors = self._model.encode(
                    [w[2] for w in batch], batch_size=len(batch), show_progress_bar=False,
                    prompt_name="Document" if titles is None else None,
                    truncate_dim=self.truncate_dim, normalize_embeddings=True, convert_to_numpy=True,
                )
                for (idx, weight, _), vector in zip(batch, vectors, strict=True):
                    result[idx] += np.asarray(vector, dtype=np.float32) * weight
                i += len(batch)
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 0).any():
            raise RuntimeError("文档向量异常，已中止本次建库。")
        return result / norms

    def encode_documents(self, texts: Sequence[str], titles: Sequence[str] | None = None) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.truncate_dim), dtype=np.float32)
        if self.mock_mode:
            return self._mock_encode(texts)
        self._ensure_model()
        if self.mock_mode or self._model is None:
            raise RuntimeError("语义模型未能加载，已停止建库并保留原索引。")

        try:
            return self._encode_document_windows(texts, titles)
        except Exception as exc:
            err_l = str(exc).lower()
            if "cuda" in err_l or "out of memory" in err_l or "oom" in err_l:
                self._release_cuda()
                raise RuntimeError("文档向量化显存不足，已停止建库并保留原索引。") from exc
            raise

    def encode_query(self, query: str) -> np.ndarray:
        q_trunc = (query or "")[:1000]
        if self.mock_mode:
            return self._mock_encode([q_trunc])[0]
        self._ensure_model()
        if self.mock_mode or self._model is None:
            return self._mock_encode([q_trunc])[0]
        try:
            emb = self._model.encode(
                q_trunc,
                prompt_name="SearchQuery",
                truncate_dim=self.truncate_dim,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            arr = np.asarray(emb, dtype=np.float32)
            if np.isnan(arr).any():
                raise RuntimeError("查询向量出现 NaN，请检查模型精度配置。")
            return arr
        except Exception as exc:
            err_l = str(exc).lower()
            if "cuda" in err_l or "out of memory" in err_l or "oom" in err_l:
                print(f"[Embedder Warning] 查询向量化 CUDA 显存不足，自动降级：{exc}")
                self._release_cuda()
                self.mock_mode = True
                return self._mock_encode([q_trunc])[0]
            raise
