"""自动化验收测试：在独立临时沙盒目录验证去重、切块、混合检索、回源校验、越界拦截、PII 脱敏与日志回放。

严禁读写生产 PROJECT_ROOT/data/ 目录，防止覆盖真实用户语料与 GPU 向量索引。
"""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from scripts.daily_rebalance import run_rebalance
from src.common.config import PROJECT_ROOT
from src.common.privacy import redact_pii
from src.dbskill.mcp_server import DBSkillRouter, _normalize_opt_date
from src.orchestrator.engine import JarvisOrchestrator


class TestJarvisPipeline(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str] | None = None
    sandbox_root: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="jarvis_test_sandbox_")
        cls.sandbox_root = Path(cls._tmpdir.name).resolve()

        # 拷贝只读配置模板至临时沙盒，绝不触碰生产 data/
        (cls.sandbox_root / "config").mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_ROOT / "config" / "settings.yaml", cls.sandbox_root / "config" / "settings.yaml")
        shutil.copy2(PROJECT_ROOT / "config" / "sources.yaml", cls.sandbox_root / "config" / "sources.yaml")

        qa_dir = cls.sandbox_root / "data" / "raw_readonly" / "qa_group"
        qa_dir.mkdir(parents=True, exist_ok=True)

        # 构造 10 行基准样本：2 行噪声（撤回 + 纯表情）、1 行 5 分钟内重复转发 → 清洗 8 条、去重后 7 条
        sample_rows = [
            {"timestamp": "2026-12-16T09:00:00+08:00", "speaker": "李老师", "text": "上周三构音评估方案三步：第一步口腔轮替与下颌稳定性筛查。"},
            {"timestamp": "2026-12-16T09:01:00+08:00", "speaker": "李老师", "text": "第二步按音位习得年龄分层抽测声母与韵母错误类型（替代、省略、歪曲）。"},
            {"timestamp": "2026-12-16T09:02:00+08:00", "speaker": "李老师", "text": "第三步结合可刺激性测试（Stimulability）确定优先干预目标音位。"},
            {"timestamp": "2026-12-16T09:04:00+08:00", "speaker": "家长A", "text": "上周三构音评估方案三步：第一步口腔轮替与下颌稳定性筛查。"},  # 5分钟内重复转发
            {"timestamp": "2026-12-16T09:05:00+08:00", "speaker": "系统", "text": "王老师撤回了一条消息"},  # 噪声 1
            {"timestamp": "2026-12-16T09:06:00+08:00", "speaker": "家长B", "text": "[微笑][抱拳]"},  # 噪声 2
            {"timestamp": "2026-12-16T09:10:00+08:00", "speaker": "督导老师", "text": "家庭听能与自我语音监控练习建议每天固定 15 分钟高质量互动。"},
            {"timestamp": "2026-12-16T09:15:00+08:00", "speaker": "李老师", "text": "评估记录表需同步标注连续语流清晰度百分比。"},
            {"timestamp": "2026-12-16T09:20:00+08:00", "speaker": "治疗师小周", "text": "针对舌根音 g/k 替代为舌尖音 d/t，可借助压舌板辅助建立后置发音位。"},
            {"timestamp": "2026-12-16T09:25:00+08:00", "speaker": "李老师", "text": "两周后复评对比基线准确率变化。"},
        ]
        sample_file = qa_dir / "sample_qa.jsonl"
        sample_file.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in sample_rows) + "\n",
            encoding="utf-8",
        )

        cls.stats = run_rebalance(mock_models=True, root_dir=cls.sandbox_root)
        cls.router = DBSkillRouter(mock_models=True, root_dir=cls.sandbox_root)
        cls.orchestrator = JarvisOrchestrator(cls.router)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()
            cls._tmpdir = None

    def test_deduplication_and_noise_filtering(self) -> None:
        self.assertEqual(self.stats["raw_records"], 8)
        self.assertEqual(self.stats["deduped_records"], 7)

    def test_hybrid_search_and_line_verification(self) -> None:
        res = self.router.search_source(
            source_id="qa_group",
            query="构音评估方案三步",
            top_k=5,
        )
        self.assertTrue(len(res["hits"]) >= 1)
        top_hit = res["hits"][0]
        self.assertIn("qa_group/sample_qa.jsonl:", top_hit["citation"])
        self.assertIn("构音评估方案", top_hit["text"])

    def test_cutoff_clamp_with_non_padded_date_and_quotes(self) -> None:
        # 非补零日期 2020-9-1 应被正确归一化并钳制到 qa_group 的 2022-01-01 cutoff，带单引号亦不可抛错
        res = self.router.search_source(
            source_id="qa_group",
            query="构音评估",
            date_from="2020-9-1",
            date_to="2027-01-01' OR '1'='1",
            top_k=5,
        )
        self.assertNotIn("error", res)
        self.assertTrue(len(res["hits"]) >= 1)

    def test_end_date_includes_fractional_seconds_but_respects_precise_times(self) -> None:
        from src.data_pipeline.cleaner import normalize_timestamp

        for day in ("2026-12-27", "2026/12/27", "2026年12月27日", "20261227"):
            self.assertEqual(_normalize_opt_date(day, True), "2026-12-27T23:59:59.999999+08:00")
        for instant in ("1798387200", "1798387200012", "2026-12-27T09:35:00+08:00"):
            self.assertEqual(_normalize_opt_date(instant, True), normalize_timestamp(instant)[0])

    def test_filtered_lines_and_citations_in_old_and_new_indexes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(self.sandbox_root / "config", root / "config")
            folder = root / "data/raw_readonly/qa_group"
            folder.mkdir(parents=True)
            rows = [
                ("2021-01-01", "甲", "截止以前"), ("2025-10-03", "甲", "三号"),
                ("2025-10-02T23:59:59.950+08:00", "甲乙", "二号"), ("2025-10-01", "甲", "一号"),
            ]
            file = folder / "example.jsonl"
            file.write_text("\n".join(json.dumps({
                "timestamp": t, "speaker": who, "text": "样例进度" + label,
            }, ensure_ascii=False) for t, who, label in rows), encoding="utf-8-sig")
            stats = run_rebalance(mock_models=True, root_dir=root)
            self.assertEqual(stats["raw_records"], 3)
            router = DBSkillRouter(mock_models=True, root_dir=root)
            for filters, expected, nums in (
                ({"speaker": "甲"}, "样例进度三号\n样例进度一号", "2,4"),
                ({"speaker": "甲", "date_to": "2025-10-02"}, "样例进度一号", "4"),
                ({"date_from": "2025-10-02", "date_to": "2025年10月2日"}, "样例进度二号", "3"),
            ):
                single = router.search_source("qa_group", "样例进度", **filters)["hits"]
                multi = router.search_multi_sources(["qa_group", "wechat"], "样例进度", **filters)
                for result in (single, multi):
                    self.assertEqual([row["text"] for row in result], [expected])
                    self.assertEqual(result[0]["citation"], "qa_group/example.jsonl:" + nums)
            # 模拟已有索引在配置变更后跨越新的最早可查询日期。
            router.sources["qa_group"]["cutoff_time"] = "2025-10-03T00:00:00+08:00"
            hits = router.search_source("qa_group", "样例进度")["hits"]
            self.assertEqual([h["text"] for h in hits], ["样例进度三号"])
            hits = router.search_multi_sources(["qa_group", "wechat"], "样例进度")
            self.assertEqual([h["text"] for h in hits], ["样例进度三号"])

    def test_source_dedup_and_failed_vector_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(self.sandbox_root / "config", root / "config")
            for source in ("qa_group", "wechat"):
                folder = root / "data/raw_readonly" / source
                folder.mkdir(parents=True)
                (folder / "demo.jsonl").write_text(json.dumps({
                    "text": "共同记录", "speaker": "甲", "timestamp": "2025-11-01"
                }), encoding="utf8")
            stats = run_rebalance(mock_models=True, root_dir=root)
            self.assertEqual(stats["deduped_records"], 2)
            with patch("scripts.daily_rebalance.LocalVectorStore.replace_all_chunks", side_effect=OSError), \
                 patch("scripts.daily_rebalance.FTSStore.replace_all_chunks") as fts, \
                 patch("scripts.daily_rebalance.build_hot_context_snapshot") as hot:
                with self.assertRaises(OSError):
                    run_rebalance(mock_models=True, root_dir=root)
                fts.assert_not_called()
                hot.assert_not_called()

    def test_pii_redaction(self) -> None:
        masked = redact_pii("联系电话 13812345678，邮箱 testuser@example.com", enabled=True)
        self.assertIn("138****5678", masked)
        self.assertNotIn("13812345678", masked)
        self.assertIn("te***@example.com", masked)

    def test_unauthorized_source_blocked(self) -> None:
        res = self.router.search_source(source_id="non_existent_source", query="测试")
        self.assertIn("error", res)
        self.assertEqual(res["hits"], [])

    def test_readonly_write_proposal(self) -> None:
        prop = self.router.propose_write_action("send_wechat", "王老师", "明天准时开会")
        self.assertEqual(prop["status"], "REQUIRES_USER_CONFIRMATION")
        self.assertTrue(prop["read_only_sandbox"])

    def test_end_to_end_answer_and_trace_replay(self) -> None:
        out = self.orchestrator.answer("上周三构音评估方案", mock_llm=True)
        self.assertTrue(out["request_id"].startswith("req_"))
        self.assertTrue(len(out["citations"]) >= 1)
        replayed = self.router.logger.replay(out["request_id"])
        self.assertIsNotNone(replayed)
        self.assertEqual(replayed["request_id"], out["request_id"])


if __name__ == "__main__":
    unittest.main()
