"""本地向量化模块：EmbeddingGemma 2（270M 纯文本 + bfloat16 强制锁定 + 256d MRL 截断）。"""

from __future__ import annotations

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

    def _ensure_model(self) -> None:
        if not self.mock_mode and self._model is None:
            self._load_real_model()

    def _load_real_model(self) -> None:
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

    def encode_documents(self, texts: Sequence[str], titles: Sequence[str] | None = None) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.truncate_dim), dtype=np.float32)
        if self.mock_mode:
            return self._mock_encode(texts)
        self._ensure_model()

        if titles:
            formatted = [f"title: {t} | text: {doc}" for t, doc in zip(titles, texts)]
            emb = self._model.encode(
                formatted,
                truncate_dim=self.truncate_dim,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        else:
            emb = self._model.encode(
                list(texts),
                prompt_name="Document",
                truncate_dim=self.truncate_dim,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        arr = np.asarray(emb, dtype=np.float32)
        if np.isnan(arr).any():
            raise RuntimeError("检测到 NaN 向量，请检查模型精度是否为 bfloat16/float32（严禁 float16）。")
        return arr

    def encode_query(self, query: str) -> np.ndarray:
        if self.mock_mode:
            return self._mock_encode([query])[0]
        self._ensure_model()
        emb = self._model.encode(
            query,
            prompt_name="SearchQuery",
            truncate_dim=self.truncate_dim,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        arr = np.asarray(emb, dtype=np.float32)
        if np.isnan(arr).any():
            raise RuntimeError("查询向量出现 NaN，请检查模型精度配置。")
        return arr
