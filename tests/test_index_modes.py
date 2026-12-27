"""隔离检查重建时的向量兼容性、显存保护、长文处理和双击导入。"""
from __future__ import annotations

import importlib.util
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scripts.daily_rebalance import run_rebalance
from src.common.config import PROJECT_ROOT
from src.data_pipeline import universal_importer, wechat_importer
from src.data_pipeline.chunker import Chunk
from src.retrieval.embedder import LocalEmbedder
from src.retrieval.vector_store import LocalVectorStore


class IndexModeTests(unittest.TestCase):
    def test_importers_follow_desktop_setting(self):
        for mode, flag, fast in (("cuda", [], False), ("fast", [], True), ("fast", ["--cuda-models"], False)):
            for module, entry in ((universal_importer, "scan_all_inboxes"), (wechat_importer, "import_wechat_folder")):
                with patch.dict(os.environ, JARVIS_RETRIEVAL_MODE=mode), \
                     patch.object(module, "load_settings") as settings, \
                     patch.object(module, entry, return_value={}) as importer, \
                     patch("sys.argv", ["import", *flag]), patch("builtins.print"):
                    module.main()
                    settings.assert_called_once()
                    self.assertEqual(importer.call_args.kwargs["mock_models"], fast)

    def test_long_record_includes_tail_and_preserves_order(self):
        embedder = LocalEmbedder(lazy_load=True, truncate_dim=2)
        model = embedder._model = Mock()
        model.tokenizer.side_effect = lambda docs, **kw: {"input_ids": [list(d) for d in docs]}
        model.tokenizer.decode.side_effect = "".join
        model.encode.side_effect = lambda docs, **kw: np.array([
            [1, 0] if d.endswith("甲") else [0, 1] for d in docs
        ], dtype=np.float32)
        arr = embedder.encode_documents(["乙", "甲"*1024 + "乙"*512], ["a", "b"])
        np.testing.assert_allclose(arr[0], [0, 1])
        np.testing.assert_allclose(arr[1], np.array([2, 1]) / np.sqrt(5), atol=1e-6)
        self.assertEqual(sum(len(call.args[0]) for call in model.encode.call_args_list), 3)

    def test_oom_does_not_replace_semantic_index(self):
        embedder = LocalEmbedder(lazy_load=True)
        embedder._model = Mock()
        with patch.object(embedder, "_encode_document_windows", side_effect=RuntimeError("CUDA out of memory")), \
             patch.object(embedder, "_release_cuda") as release, patch.object(embedder, "_mock_encode") as fallback:
            with self.assertRaisesRegex(RuntimeError, "保留原索引"):
                embedder.encode_documents(["样例"])
            release.assert_called_once()
            fallback.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("lancedb"), "未安装 LanceDB")
    def test_reuse_across_batches_and_skip_unmarked_legacy_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp))
            items = [
                Chunk(str(i), "books", "a", i, i, "2026", "2026", "甲", f"示例{i}")
                for i in range(1, 1034)
            ]
            vectors = np.zeros((len(items), 256), dtype=np.float32)
            vectors[np.arange(len(items)), np.arange(len(items)) % 256] = 1
            output = np.zeros_like(vectors)
            store._db.create_table("jarvis_chunks", data=store._build_rows(items[:1], vectors[:1]))
            self.assertEqual(store.search(vectors[0], profile="deep"), [])
            self.assertEqual(store.reuse_vectors(items[:1], "deep", output), [0])
            store.replace_all_chunks(items, vectors, profile="deep")
            self.assertEqual(store.reuse_vectors(items, "deep", output), [])
            np.testing.assert_array_equal(vectors, output)
            store.invalidate_cache()

    def test_numpy_store_rejects_mismatched_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalVectorStore(Path(tmp))
            store._use_lancedb = False
            sample = Chunk("z", "books", "a", 1, 1, "2026", "2026", "甲", "样例")
            vectors = np.eye(1, 256, dtype="float32")
            store.replace_all_chunks([sample], vectors, profile="quick")
            self.assertEqual(store.search(vectors[0], profile="deep"), [])
            self.assertEqual(len(store.search(vectors[0], profile="quick")), 1)

    @unittest.skipUnless(importlib.util.find_spec("lancedb"), "未安装 LanceDB")
    def test_reuse_only_identical_vectors_and_reject_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(PROJECT_ROOT / "config", root / "config")
            folder = root / "data/raw_readonly/qa_group"
            folder.mkdir(parents=True)
            def put(name, text):
                (folder / name).write_text('{"text":"' + text + '","timestamp":"2026-01-01"}\n', encoding="utf8")
            put("a.jsonl", "样例甲")
            put("b.jsonl", "样例乙")
            model = LocalEmbedder(lazy_load=True)
            def encode(docs, titles):
                return np.eye(len(docs), 256, dtype="float32")
            with patch.object(model, "encode_documents", side_effect=encode) as encoder:
                first = run_rebalance(root_dir=root, embedder=model)
                self.assertEqual(first["indexed_chunks"], 2)
                self.assertEqual(run_rebalance(root_dir=root, embedder=model)["reused_vectors"], 2)
                self.assertEqual(encoder.call_count, 1)
                put("a.jsonl", "替换后的样例")
                self.assertEqual(run_rebalance(root_dir=root, embedder=model)["reused_vectors"], 1)
                self.assertEqual(len(encoder.call_args.args[0]), 1)
                self.assertIn("替换后的样例", encoder.call_args.args[0][0])
                model.model_id = "example/changed"
                self.assertEqual(run_rebalance(root_dir=root, embedder=model)["reused_vectors"], 0)
                vec = LocalVectorStore(root / "data/index/lancedb")
                query = np.eye(1, 256, dtype="float32")[0]
                self.assertEqual(len(vec.search(query, profile=model.vector_profile)), 2)
                self.assertEqual(vec.search(query, profile=LocalEmbedder(mock_mode=True).vector_profile), [])
                def degrade(docs, titles):
                    model.mock_mode = True
                    return encode(docs, titles)
                encoder.side_effect = degrade
                put("b.jsonl", "第三个样例")
                with self.assertRaisesRegex(RuntimeError, "降级"):
                    run_rebalance(root_dir=root, embedder=model)
                vec.invalidate_cache()
                self.assertEqual(vec.search(query, profile=model.vector_profile), [])
