"""本地磁盘直读向量库：优先 LanceDB，未安装时自动降级为本地 NumPy 磁盘存储。"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from itertools import chain
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.data_pipeline.chunker import Chunk


def _sql_quote(val: str) -> str:
    """转义 DataFusion / LanceDB SQL 字符串字面量中的单引号，阻断注入与语法崩溃。"""
    clean = str(val or "").replace("\x00", "").replace("'", "''")
    return f"'{clean}'"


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

    def _list_table_names(self) -> list[str]:
        if not self._use_lancedb or self._db is None:
            return []
        if hasattr(self._db, "list_tables"):
            res = self._db.list_tables()
            if hasattr(res, "tables"):
                return list(res.tables)
            return list(res)
        return list(self._db.table_names())

    def invalidate_cache(self) -> None:
        """在外部进程或重建任务改写磁盘表后，强制丢弃缓存表句柄。"""
        with self._table_lock:
            self._table = None

    def _get_table(self) -> Any:
        if not self._use_lancedb or self._db is None:
            return None
        if self._table is not None:
            return self._table
        with self._table_lock:
            if self._table is not None:
                return self._table
            try:
                if "jarvis_chunks" in self._list_table_names():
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

    @staticmethod
    def _build_rows(chunks: Sequence[Chunk], vectors: np.ndarray) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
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
        return rows

    def reuse_vectors(
        self, chunks: Sequence[Chunk], profile: str, output: np.ndarray,
    ) -> list[int]:
        """只复用同模型、同文件、同正文且数值有效的语义向量，返回仍需计算的位置。"""
        table = self._get_table()
        if not chunks or table is None or "vector_profile" not in table.schema.names:
            return list(range(len(chunks)))
        by_id = {c.chunk_id: i for i, c in enumerate(chunks)}
        found = np.zeros(len(chunks), dtype=bool)
        reader = (table.search().where(f"vector_profile = {_sql_quote(profile)}")
                  .select(["chunk_id", "source_path", "text", "vector"]).to_batches(512))
        for batch in reader:
            if not batch.num_rows:
                continue
            ids = batch.column("chunk_id").to_pylist()
            paths = batch.column("source_path").to_pylist()
            texts = batch.column("text").to_pylist()
            values = batch.column("vector").flatten().to_numpy().reshape(len(ids), -1)
            if values.shape[1] != self.dim:
                continue
            valid = np.isclose(np.linalg.norm(values, axis=1), 1, atol=0.02)
            for row, cid in enumerate(ids):
                i = by_id.get(cid)
                if (i is not None and valid[row] and chunks[i].source_path == paths[row]
                        and chunks[i].text == texts[row]):
                    output[i] = values[row]
                    found[i] = True
        return np.flatnonzero(~found).tolist()

    def replace_all_chunks(
        self, chunks: Sequence[Chunk], vectors: np.ndarray, *, profile: str = "",
    ) -> int:
        """全量重平衡专用：原子覆写整张向量表，彻底清理已删源文件的过期向量。"""
        if vectors.shape != (len(chunks), self.dim) or not np.isfinite(vectors).all():
            raise ValueError("向量数量、维度或数值异常，未更新索引")
        if self._use_lancedb and self._db is not None:
            with self._table_lock:
                self._table = None
                if not chunks:
                    if "jarvis_chunks" in self._list_table_names():
                        self._db.drop_table("jarvis_chunks")
                    return 0

                import pyarrow as pa

                # 一次提交，按批传递 Arrow 数据，避免上千万个 Python 浮点对象同时驻留。
                def batches():
                    for start in range(0, len(chunks), 512):
                        section = chunks[start:start + 512]
                        metadata = [{**asdict(c), "vector_profile": profile} for c in section]
                        data = pa.RecordBatch.from_pylist(metadata)
                        flat = np.asarray(vectors[start:start + len(section)], dtype=np.float32).ravel()
                        column = pa.FixedSizeListArray.from_arrays(pa.array(flat), self.dim)
                        yield data.append_column("vector", column)

                stream = batches()
                first = next(stream)
                reader = pa.RecordBatchReader.from_batches(first.schema, chain([first], stream))
                self._db.create_table("jarvis_chunks", data=reader, mode="overwrite")
                return len(chunks)

        meta_file = self.store_dir / "fallback_meta.json"
        vec_file = self.store_dir / "fallback_vecs.npy"
        if not chunks:
            meta_file.unlink(missing_ok=True)
            vec_file.unlink(missing_ok=True)
            return 0

        tmp_meta = meta_file.with_suffix(".json.tmp")
        with tmp_meta.open("w", encoding="utf-8") as stream:
            stream.write("[")
            for i, chunk in enumerate(chunks):
                if i:
                    stream.write(",")
                json.dump({**asdict(chunk), "vector_profile": profile}, stream, ensure_ascii=False)
            stream.write("]")
        tmp_vec = vec_file.with_suffix(".npy.tmp")
        with tmp_vec.open("wb") as stream:
            np.save(stream, np.asarray(vectors, dtype=np.float32))
        tmp_vec.replace(vec_file)
        tmp_meta.replace(meta_file)
        return len(chunks)

    def upsert_chunks(
        self, chunks: Sequence[Chunk], vectors: np.ndarray, *, profile: str = "",
    ) -> int:
        """真正增量 Upsert：仅按 chunk_id 更新/插入目标记录，绝不抹除其他数据源的既有向量。"""
        if not chunks:
            return 0
        rows = self._build_rows(chunks, vectors)

        if self._use_lancedb and self._db is not None:
            with self._table_lock:
                existing = self._list_table_names()
                if "jarvis_chunks" in existing:
                    tbl = self._db.open_table("jarvis_chunks")
                    if "vector_profile" in tbl.schema.names:
                        for row in rows:
                            row["vector_profile"] = profile
                    for i in range(0, len(rows), 200):
                        batch_ids = ", ".join(_sql_quote(r["chunk_id"]) for r in rows[i : i + 200])
                        tbl.delete(f"chunk_id IN ({batch_ids})")
                    tbl.add(rows)
                else:
                    for row in rows:
                        row["vector_profile"] = profile
                    self._db.create_table("jarvis_chunks", data=rows)
                self._table = None
            return len(rows)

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
            item = dict(r)
            vec = np.asarray(item.pop("vector"), dtype=np.float32)
            item["vector_profile"] = profile
            existing_meta[item["chunk_id"]] = item
            existing_vecs[item["chunk_id"]] = vec

        ordered_ids = list(existing_meta.keys())
        tmp_meta = meta_file.with_suffix(".json.tmp")
        tmp_meta.write_text(
            json.dumps([existing_meta[i] for i in ordered_ids], ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_meta.replace(meta_file)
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
        profile: str | None = None,
    ) -> list[dict[str, Any]]:
        if self._use_lancedb:
            tbl = self._get_table()
            if tbl is None:
                return []
            # 旧表没有记录编码方式，重建前保留全文检索，避免混用哈希和语义向量。
            if profile and "vector_profile" not in tbl.schema.names:
                return []
            q = tbl.search(query_vec.astype(np.float32).tolist())
            filters = []
            if profile:
                filters.append(f"vector_profile = {_sql_quote(profile)}")
            if source_types:
                quoted = ", ".join(_sql_quote(s) for s in source_types)
                filters.append(f"source_type IN ({quoted})")
            if cutoff_time:
                filters.append(f"timestamp_end >= {_sql_quote(cutoff_time)}")
            if date_from:
                filters.append(f"timestamp_end >= {_sql_quote(date_from)}")
            if date_to:
                filters.append(f"timestamp_start <= {_sql_quote(date_to)}")
            if tiers:
                quoted = ", ".join(_sql_quote(t) for t in tiers)
                filters.append(f"tier IN ({quoted})")
            if filters:
                q = q.where(" AND ".join(filters))
            fetch_k = max(top_k * 3, 60) if speaker else top_k
            results = q.limit(fetch_k).to_list()
            if speaker:
                results = [r for r in results if speaker in r.get("speakers", "")][:top_k]
            return results

        meta_file = self.store_dir / "fallback_meta.json"
        vec_file = self.store_dir / "fallback_vecs.npy"
        if not meta_file.exists() or not vec_file.exists():
            return []
        metas = json.loads(meta_file.read_text(encoding="utf-8"))
        vecs = np.load(vec_file)
        sims = vecs @ query_vec.astype(np.float32)

        scored: list[tuple[float, dict[str, Any]]] = []
        for m, s in zip(metas, sims):
            if profile and m.get("vector_profile") != profile:
                continue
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
