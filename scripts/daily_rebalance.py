"""每日冷热温三层重平衡任务：清洗去重 → 重建近 2 天热上下文快照 → 原子重建本地索引（线程安全互斥）。"""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_settings, load_sources, resolve_path
from src.data_pipeline.chunker import build_chunks
from src.data_pipeline.cleaner import CleanRecord, deduplicate_records, load_and_clean_jsonl, normalize_timestamp
from src.data_pipeline.tiering import apply_tiering, build_hot_context_snapshot
from src.retrieval.embedder import LocalEmbedder
from src.retrieval.fts_store import FTSStore
from src.retrieval.vector_store import LocalVectorStore

_REBALANCE_LOCK = threading.Lock()


def run_rebalance(
    mock_models: bool = False,
    root_dir: Path | None = None,
    embedder: LocalEmbedder | None = None,
) -> dict[str, int]:
    base_root = (root_dir or ROOT).resolve()
    with _REBALANCE_LOCK:
        settings = load_settings(base_root)
        sources = load_sources(base_root)
        raw_root = resolve_path(settings["paths"]["raw_readonly_dir"], base_root)

        all_records: list[CleanRecord] = []
        for sid, cfg in sources.items():
            if not cfg.get("enabled", False):
                continue
            src_dir = raw_root / cfg["relative_dir"]
            if not src_dir.exists():
                continue
            cutoff = normalize_timestamp(cfg["cutoff_time"])[1]
            for jsonl_file in sorted(src_dir.rglob("*.jsonl")):
                records = load_and_clean_jsonl(jsonl_file, raw_root, source_type=sid)
                all_records.extend(r for r in records if r.epoch_sec >= cutoff)

        deduped = deduplicate_records(
            all_records,
            window_minutes=int(settings["chunking"]["dedup_window_minutes"]),
        )

        compact_max = int(settings["chunking"]["compact"]["max_chars"])
        precise_max = int(settings["chunking"]["precise"]["max_chars"])
        compact_sources = {sid for sid, cfg in sources.items() if cfg.get("chunk_profile") == "compact"}
        compact_recs = [r for r in deduped if r.source_type in compact_sources]
        precise_recs = [r for r in deduped if r.source_type not in compact_sources]
        chunks = (
            build_chunks(precise_recs, max_chars=precise_max)
            + build_chunks(compact_recs, max_chars=compact_max)
        )
        apply_tiering(
            chunks,
            hot_days=int(settings["tiering"]["hot_days"]),
            warm_days=int(settings["tiering"]["warm_days"]),
        )

        # 全量索引（热/温/冷全部入库，保证当日新导入与历史语料均可被检索与回源）
        to_index = chunks

        embed_cfg = settings["models"]["embedding"]
        active_embedder = embedder
        if active_embedder is None or active_embedder.mock_mode != mock_models:
            active_embedder = LocalEmbedder(
                model_id=embed_cfg["model_id"],
                truncate_dim=int(embed_cfg["truncate_dim"]),
                device=settings["hardware"]["device"],
                text_only=bool(embed_cfg["text_only"]),
                mock_mode=mock_models,
                lazy_load=True,
            )

        fts = FTSStore(resolve_path(settings["paths"]["fts_db_path"], base_root))
        vec = LocalVectorStore(
            resolve_path(settings["paths"]["lancedb_dir"], base_root),
            dim=int(embed_cfg["truncate_dim"]),
        )

        profile = active_embedder.vector_profile
        vectors = np.empty((len(to_index), vec.dim), dtype=np.float32)
        pending = (list(range(len(to_index))) if mock_models
                   else vec.reuse_vectors(to_index, profile, vectors))
        if pending:
            fresh = active_embedder.encode_documents(
                [to_index[i].text for i in pending],
                titles=[to_index[i].source_path for i in pending],
            )
            if active_embedder.mock_mode != mock_models or active_embedder.vector_profile != profile:
                raise RuntimeError("建库时向量模型发生降级，已保留原有索引。")
            if fresh.shape != (len(pending), vec.dim):
                raise ValueError("文档与向量数量或维度不符，已保留原有索引。")
            vectors[pending] = fresh
        vec.replace_all_chunks(to_index, vectors, profile=profile)
        fts.replace_all_chunks(to_index)

        _, hot_count = build_hot_context_snapshot(
            deduped,
            output_path=resolve_path(settings["paths"]["hot_context_file"], base_root),
            hot_days=int(settings["tiering"]["hot_days"]),
            max_chars=int(settings["tiering"]["hot_max_chars"]),
        )

        return {
            "raw_records": len(all_records),
            "deduped_records": len(deduped),
            "hot_records": hot_count,
            "indexed_chunks": len(to_index),
            "reused_vectors": len(to_index) - len(pending),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="执行贾维斯冷热分层与本地索引重建")
    parser.add_argument("--mock-models", action="store_true", help="使用轻量哈希向量替代真实模型做快速验证")
    parser.add_argument("--cuda-models", action="store_true", help="强制使用真实语义模型建库")
    args = parser.parse_args()
    use_mock = bool(args.mock_models) and not bool(args.cuda_models)
    stats = run_rebalance(mock_models=use_mock)
    print(f"[Rebalance 完成] {stats}")
