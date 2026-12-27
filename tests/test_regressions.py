"""只用临时文件、虚构记录和模拟通道验证审计修复。"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from src.common.config import is_valid_api_key, refresh_env, save_env_updates
from src.common.observability import TraceLogger
from src.data_pipeline import transcribe
from src.orchestrator.engine import JarvisOrchestrator
from src.voice_gateway.recording_tap import RecordingAudioTap


class RegressionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        env = patch.dict(os.environ, {
            "JARVIS_TEXT_PROVIDER": "gemini", "GEMINI_API_KEY": "",
            "JARVIS_REPLY_MODE": "summary", "JARVIS_AUTO_WEB_FALLBACK": "true",
        })
        env.start()
        self.addCleanup(env.stop)
        self.router = Mock(root_dir=self.root, redact_enabled=True)
        self.router.settings = {"app": {"privacy_mode": "hybrid"}, "paths": {"hot_context_file": "hot.txt"}}
        self.router.list_enabled_sources.return_value = [{"source_id": "a"}, {"source_id": "b"}]
        self.router.search_multi_sources.return_value = []
        self.router.search_source.return_value = {"hits": []}
        self.router.logger = TraceLogger(self.root / "trace")
        self.actions = Mock()
        self.actions.search_web.return_value = {"results": []}
        self.engine = JarvisOrchestrator(self.router, actions=self.actions)

    def test_mock_does_not_search_or_act(self):
        for q in ("帮我记一个待办：样例", "搜索网页：示例", "没有命中的问题"):
            self.engine.answer(q, mock_llm=True)
        self.assertEqual(self.actions.mock_calls, [])

    def test_source_change_does_not_reuse_other_evidence(self):
        self.router.search_source.side_effect = [
            {"hits": [{"citation": "a:1", "text": "第一份资料", "rerank_score": 0.9}]},
            {"hits": []}, {"hits": []},
        ]
        self.engine.answer("概述", source_id="a")
        same = self.engine.answer("展开第一点", source_id="a")
        other = self.engine.answer("展开第一点", source_id="b")
        self.assertEqual(same["citations"], ["a:1"])
        self.assertEqual(other["evidence"], [])
        self.assertEqual(other["citations"], [])
        self.actions.search_web.assert_not_called()

    def test_clear_while_retrieving_does_not_restore_history(self):
        def clear_in_flight(**kwargs):
            self.engine.clear_conversation_memory()
            return []
        self.router.search_multi_sources.side_effect = clear_in_flight
        self.engine.answer("先前请求", mock_llm=True)
        self.assertEqual(self.engine.conversation_snapshot(), (1, None, []))

    def test_cloud_and_web_redact_before_sending(self):
        os.environ["GEMINI_API_KEY"] = "unit-test"
        phone = "13812345678"
        self.actions.search_web.return_value = {"results": [{"title": phone, "snippet": phone}]}
        self.router.search_multi_sources.return_value = [{"citation": "a:1", "text": "弱命中", "rerank_score": 0.1}]
        with patch.object(self.engine, "_call_gemini_api", return_value="模拟答复") as cloud:
            result = self.engine.answer("查询 " + phone)
            self.assertNotIn(phone, str(cloud.call_args))
        self.assertIn("138****5678", self.actions.search_web.call_args.args[0])
        self.assertEqual(result["citations"], [])
        self.assertTrue(result["used_web_fallback"])
        self.assertNotIn(phone, self.router.logger.replay(result["request_id"])["query"])

    def test_offline_includes_direct_commands_and_exports(self):
        self.router.settings["app"]["privacy_mode"] = "offline"
        os.environ["GEMINI_API_KEY"] = "unit-test"
        with patch.object(self.engine, "_call_ollama_gemma4", return_value="<html>本地</html>") as local:
            self.engine.answer("一般提问")
            res = self.engine._try_direct_action("搜索网页：示例", offline=True)
            self.assertFalse(res["action_result"]["ok"])
            first = self.engine.generate_html_page("测试", "示例")
            second = self.engine.generate_html_page("测试", "示例")
            self.assertEqual(local.call_count, 3)
        self.assertNotEqual(first["filename"], second["filename"])
        self.assertTrue(Path(first["path"]).is_relative_to(self.root))
        self.assertEqual(self.actions.mock_calls, [])

    def test_questions_do_not_trigger_settings_or_imports(self):
        for q in ("怎么把形象换成男生？", "切换音色为女声后为什么没声音？", "上次导入新资料失败了吗？", "为什么要生成一个 HTML 页面？"):
            self.assertIsNone(self.engine._try_direct_action(q))
        self.assertFalse((self.root / ".env").exists())

    def test_concurrent_config_saves_and_clearing(self):
        def save(i):
            save_env_updates({f"TEST_SETTING_{i}": str(i)}, self.root)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(save, range(12)))
        save_env_updates({"TEST_VALUE": "text\n\nOTHER=bad", "TEST_SETTING_3": ""}, self.root)
        refresh_env(self.root)
        lines = (self.root / ".env").read_text("utf8").splitlines()
        self.assertEqual(len(lines), 13)
        self.assertNotIn("OTHER=bad", lines)
        self.assertNotIn("TEST_SETTING_3", os.environ)
        self.assertFalse(is_valid_api_key("your_gemini_api_key_here"))
        self.assertFalse((self.root / ".env.tmp").exists())

    def test_recording_ownership_and_callback_during_close(self):
        tap = RecordingAudioTap()
        rec_id = tap.start(gateway_mic_active=True)["recording_id"]
        with self.assertRaises(RuntimeError):
            tap.start(gateway_mic_active=True)
        tap.cancel("other")
        self.assertTrue(tap.is_active)
        with ThreadPoolExecutor(max_workers=1) as pool:
            with tap._lock:
                pool.submit(tap.feed_mic_pcm16, b"\0\0" * 64).result(timeout=1)
        tap.cancel(rec_id)
        self.assertFalse(tap.is_active)

    def test_empty_transcript_never_replaces_prior_file(self):
        output = self.root / "saved.jsonl"
        output.write_text("原始内容", encoding="utf8")
        os.environ["GEMINI_API_KEY"] = "unit-test"
        with patch.object(transcribe, "load_settings", return_value=self.router.settings), \
             patch("google.genai.Client") as ctor:
            client = ctor.return_value
            client.files.upload.return_value = Mock(state=None)
            client.models.generate_content.return_value.text = json.dumps([])
            with self.assertRaises(ValueError):
                transcribe.transcribe_audio_to_jsonl(self.root / "mock.wav", output)
            client.files.delete.assert_called_once()
        self.assertEqual(output.read_text(encoding="utf8"), "原始内容")
