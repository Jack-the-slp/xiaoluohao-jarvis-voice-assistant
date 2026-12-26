"""自动化验收测试：覆盖去重、切块、混合检索、回源校验、越界拦截、PII 脱敏与日志回放。"""

from __future__ import annotations

import unittest
from pathlib import Path

from scripts.daily_rebalance import run_rebalance
from src.common.privacy import redact_pii
from src.dbskill.mcp_server import DBSkillRouter
from src.orchestrator.engine import JarvisOrchestrator


class TestJarvisPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.stats = run_rebalance(mock_models=True)
        cls.router = DBSkillRouter(mock_models=True)
        cls.orchestrator = JarvisOrchestrator(cls.router)

    def test_deduplication_and_noise_filtering(self) -> None:
        # 样本共 10 行，其中 2 行噪声（撤回+纯表情）、1 行 5 分钟内重复转发 → 清洗去重后应为 7 条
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
