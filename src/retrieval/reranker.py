"""本地精排模块：BGE-Reranker-v2.5-Gemma2（Q4 量化，RTX 3050 占约 2.2GB 显存）。"""

from __future__ import annotations

import gc
from typing import Any, Sequence


class LocalReranker:
    def __init__(
        self,
        model_id: str = "BAAI/bge-reranker-v2.5-gemma2-lightweight",
        load_in_4bit: bool = True,
        device: str = "cuda",
        mock_mode: bool = False,
        lazy_load: bool = False,
    ) -> None:
        self.model_id = model_id
        self.load_in_4bit = load_in_4bit
        self.device = device
        self.mock_mode = mock_mode
        self.lazy_load = lazy_load
        self._tokenizer = None
        self._model = None
        self._unloaded = False

        if not mock_mode and not lazy_load:
            self._load_real_model()

    def _load_real_model(self) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            if self.load_in_4bit and torch.cuda.is_available():
                qconfig = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                )
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_id,
                    quantization_config=qconfig,
                    device_map="auto",
                )
            else:
                dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_id,
                    torch_dtype=dtype,
                ).to(self.device if torch.cuda.is_available() else "cpu")
            self._model.eval()
        except Exception as exc:
            print(f"[Reranker Warning] 加载模型失败，自动降级轻量精排：{exc}")
            self.unload()

    def unload(self) -> None:
        """切换纯离线 Gemma 4 E4B 前主动卸载 Reranker 释放显存。"""
        self._model = None
        self._tokenizer = None
        self._unloaded = True
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _fallback_rerank(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        top_k: int = 8,
    ) -> list[dict[str, Any]]:
        """轻量词面重叠 + 原始 RRF 分数精排（用于快速模式或显存不足时的无感降级）。"""
        q_chars = {ch for ch in query if ch.strip()}
        scored = []
        for item in candidates:
            text = item.get("text", "")
            overlap = sum(1 for ch in q_chars if ch in text) / max(1, len(q_chars))
            score = round(0.7 * overlap + 0.3 * float(item.get("rrf_score", 0.0)) * 30.0, 4)
            enriched = dict(item)
            enriched["rerank_score"] = score
            scored.append(enriched)
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_k]

    def rerank(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        top_k: int = 8,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []

        if not self.mock_mode and self._model is None and self.lazy_load and not self._unloaded:
            self._load_real_model()

        if self.mock_mode or self._model is None:
            return self._fallback_rerank(query, candidates, top_k)

        import torch

        # 截断超长输入并使用小批量推理（batch_size=4, max_length=512），防止 RTX 3050 显存溢出
        q_trunc = query[:400]
        pairs = [[q_trunc, str(c.get("text", ""))[:900]] for c in candidates]
        scores: list[float] = []
        batch_size = 4
        try:
            with torch.inference_mode():
                for i in range(0, len(pairs), batch_size):
                    batch = pairs[i : i + batch_size]
                    inputs = self._tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt",
                    ).to(self._model.device)
                    logits = self._model(**inputs, return_dict=True).logits.view(-1).float()
                    scores.extend(torch.sigmoid(logits).cpu().tolist())
                    del inputs, logits
        except Exception as exc:
            err_l = str(exc).lower()
            if "cuda" in err_l or "out of memory" in err_l or "oom" in err_l:
                print(f"[Reranker Warning] CUDA 显存不足，已释放显存并自动降级轻量精排：{exc}")
                self.unload()
                return self._fallback_rerank(query, candidates, top_k)
            raise
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        enriched_list = []
        for item, s in zip(candidates, scores):
            enriched = dict(item)
            enriched["rerank_score"] = round(float(s), 4)
            enriched_list.append(enriched)
        enriched_list.sort(key=lambda x: x["rerank_score"], reverse=True)
        return enriched_list[:top_k]
