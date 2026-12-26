"""本地磁盘直读向量库：优先 LanceDB，未安装时自动降级为本地 NumPy 磁盘存储。"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.data_pipeline.chunker import Chunk


class LocalVectorStore:
    def __init__(self, store_dir: Path, dim: int = 256) -> None:
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self._use_lancedb = False
        self._db = None
        self._table = None
        self._table_lock = threading.Lock()
        try:
            import lancedb
            self._db = lancedb.connect(str(self.store_dir))
            self._use_lancedb = True
        except ImportError:
            self._use_lancedb = False

    def _get_table(self) -> Any:
        if not self._use_lancedb or self._db is None:
            return None
        if self._table is not None:
            return self._table
        with self._table_lock:
            if self._table is not None:
                return self._table
            try:
                existing = list(self._db.list_tables()) if hasattr(self._db, "list_tables") else self._db.table_names()
                if "jarvis_chunks" in existing:
                    self._table = self._db.open_table("jarvis_chunks")
            except Exception:
                return None
            return self._table

    def warmup(self) -> None:
        """后台静默预打开 LanceDB 表并执行一次轻预热，消除首次提问冷盘延迟。"""
        tbl = self._get_table()
        if tbl is None:
            return
        try:
            dummy = np.zeros(self.dim, dtype=np.float32).tolist()
            tbl.search(dummy).limit(1).to_list()
        except Exception:
            pass

    def upsert_chunks(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> int:
        if not chunks:
            return 0
        rows = []
        for c, vec in zip(chunks, vectors):
            rows.append({
                "chunk_id": c.chunk_id,
                "source_type": c.source_type,
                "source_path": c.source_path,
                "line_start": c.line_start,
                "line_end": c.line_end,
                "timestamp_start": c.timestamp_start,
                "timestamp_end": c.timestamp_end,
                "speakers": c.speakers,
                "tier": c.tier,
                "text": c.text,
                "vector": vec.astype(np.float32).tolist(),
            })

        if self._use_lancedb:
            existing = list(self._db.list_tables()) if hasattr(self._db, "list_tables") else self._db.table_names()
            if "jarvis_chunks" in existing:
                if len(rows) >= 500:
                    self._db.create_table("jarvis_chunks", data=rows, mode="overwrite")
                else:
                    tbl = self._db.open_table("jarvis_chunks")
                    for i in range(0, len(rows), 200):
                        batch_ids = ", ".join(f"'{r['chunk_id']}'" for r in rows[i : i + 200])
                        tbl.delete(f"chunk_id IN ({batch_ids})")
                    tbl.add(rows)
            else:
                self._db.create_table("jarvis_chunks", data=rows)
            with self._table_lock:
                self._table = None
            return len(rows)

        # Fallback: 轻量磁盘 NPZ + JSONL（便于无 lancedb 环境的单测）
        meta_file = self.store_dir / "fallback_meta.json"
        vec_file = self.store_dir / "fallback_vecs.npy"
        existing_meta: dict[str, dict[str, Any]] = {}
        if meta_file.exists():
            existing_meta = {m["chunk_id"]: m for m in json.loads(meta_file.read_text(encoding="utf-8"))}
        existing_vecs: dict[str, np.ndarray] = {}
        if vec_file.exists() and existing_meta:
            arr = np.load(vec_file)
            for k, v in zip(existing_meta.keys(), arr):
                existing_vecs[k] = v

        for r in rows:
            vec = np.asarray(r.pop("vector"), dtype=np.float32)
            existing_meta[r["chunk_id"]] = r
            existing_vecs[r["chunk_id"]] = vec

        ordered_ids = list(existing_meta.keys())
        meta_file.write_text(
            json.dumps([existing_meta[i] for i in ordered_ids], ensure_ascii=False),
            encoding="utf-8",
        )
        np.save(vec_file, np.stack([existing_vecs[i] for i in ordered_ids], axis=0))
        return len(rows)

    def search(
        self,
        query_vec: np.ndarray,
        source_types: Sequence[str] | None = None,
        cutoff_time: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        speaker: str | None = None,
        tiers: Sequence[str] | None = None,
        top_k: int = 30,
    ) -> list[dict[str, Any]]:
        if self._use_lancedb:
            tbl = self._get_table()
            if tbl is None:
                return []
            q = tbl.search(query_vec.astype(np.float32).tolist())
            filters = []
            if source_types:
                quoted = ", ".join(f"'{s}'" for s in source_types)
                filters.append(f"source_type IN ({quoted})")
            if cutoff_time:
                filters.append(f"timestamp_end >= '{cutoff_time}'")
            if date_from:
                filters.append(f"timestamp_end >= '{date_from}'")
            if date_to:
                filters.append(f"timestamp_start <= '{date_to}'")
            if tiers:
                quoted = ", ".join(f"'{t}'" for t in tiers)
                filters.append(f"tier IN ({quoted})")
            if filters:
                q = q.where(" AND ".join(filters))
            results = q.limit(top_k).to_list()
            if speaker:
                results = [r for r in results if speaker in r.get("speakers", "")]
            return results

        # Fallback search
        meta_file = self.store_dir / "fallback_meta.json"
        vec_file = self.store_dir / "fallback_vecs.npy"
        if not meta_file.exists() or not vec_file.exists():
            return []
        metas = json.loads(meta_file.read_text(encoding="utf-8"))
        vecs = np.load(vec_file)
        sims = vecs @ query_vec.astype(np.float32)

        scored: list[tuple[float, dict[str, Any]]] = []
        for m, s in zip(metas, sims):
            if source_types and m["source_type"] not in source_types:
                continue
            if cutoff_time and m["timestamp_end"] < cutoff_time:
                continue
            if date_from and m["timestamp_end"] < date_from:
                continue
            if date_to and m["timestamp_start"] > date_to:
                continue
            if speaker and speaker not in m.get("speakers", ""):
                continue
            if tiers and m.get("tier") not in tiers:
                continue
            item = dict(m)
            item["vector_score"] = float(s)
            scored.append((float(s), item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]
