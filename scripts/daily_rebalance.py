"""每日冷热温三层重平衡任务：清洗去重 → 重建近 2 天热上下文快照 → 增量写入本地索引。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_settings, load_sources, resolve_path
from src.data_pipeline.chunker import build_chunks
from src.data_pipeline.cleaner import CleanRecord, deduplicate_records, load_and_clean_jsonl
from src.data_pipeline.tiering import apply_tiering, build_hot_context_snapshot
from src.retrieval.embedder import LocalEmbedder
from src.retrieval.fts_store import FTSStore
from src.retrieval.vector_store import LocalVectorStore


def run_rebalance(mock_models: bool = False) -> dict[str, int]:
    settings = load_settings(ROOT)
    sources = load_sources(ROOT)
    raw_root = resolve_path(settings["paths"]["raw_readonly_dir"], ROOT)

    all_records: list[CleanRecord] = []
    for sid, cfg in sources.items():
        if not cfg.get("enabled", False):
            continue
        src_dir = raw_root / cfg["relative_dir"]
        if not src_dir.exists():
            continue
        for jsonl_file in sorted(src_dir.rglob("*.jsonl")):
            all_records.extend(load_and_clean_jsonl(jsonl_file, raw_root, source_type=sid))

    deduped = deduplicate_records(
        all_records,
        window_minutes=int(settings["chunking"]["dedup_window_minutes"]),
    )

    _, hot_count = build_hot_context_snapshot(
        deduped,
        output_path=resolve_path(settings["paths"]["hot_context_file"], ROOT),
        hot_days=int(settings["tiering"]["hot_days"]),
        max_chars=int(settings["tiering"]["hot_max_chars"]),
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
    hot_chunks, index_chunks = apply_tiering(
        chunks,
        hot_days=int(settings["tiering"]["hot_days"]),
        warm_days=int(settings["tiering"]["warm_days"]),
    )

    # 全量索引（热/温/冷全部入库，保证当日新导入与历史语料均可被检索与回源）
    to_index = chunks

    embed_cfg = settings["models"]["embedding"]
    embedder = LocalEmbedder(
        model_id=embed_cfg["model_id"],
        truncate_dim=int(embed_cfg["truncate_dim"]),
        device=settings["hardware"]["device"],
        text_only=bool(embed_cfg["text_only"]),
        mock_mode=mock_models,
    )
    fts = FTSStore(resolve_path(settings["paths"]["fts_db_path"], ROOT))
    vec = LocalVectorStore(resolve_path(settings["paths"]["lancedb_dir"], ROOT), dim=int(embed_cfg["truncate_dim"]))

    fts.replace_all_chunks(to_index)
    vectors = embedder.encode_documents(
        [c.text for c in to_index],
        titles=[c.source_path for c in to_index],
    )
    vec.upsert_chunks(to_index, vectors)

    return {
        "raw_records": len(all_records),
        "deduped_records": len(deduped),
        "hot_records": hot_count,
        "indexed_chunks": len(to_index),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="执行贾维斯冷热分层与本地索引重建")
    parser.add_argument("--mock-models", action="store_true", help="使用轻量哈希向量替代真实模型做快速验证")
    args = parser.parse_args()
    stats = run_rebalance(mock_models=args.mock_models)
    print(f"[Rebalance 完成] {stats}")
