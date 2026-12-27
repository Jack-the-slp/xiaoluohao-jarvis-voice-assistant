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

    def test_new_detail_topic_does_not_reuse_previous_citations(self):
        for mode in ("summary", "detail"):
            os.environ["JARVIS_REPLY_MODE"] = mode
            self.router.search_source.side_effect = [
                {"hits": [{"citation": "a:1", "text": "种植记录", "rerank_score": 0.9}]},
                {"hits": []}, {"hits": []},
            ]
            self.engine.answer("苹果怎么种", source_id="a")
            self.assertEqual(self.engine.answer("第 2 点详细讲讲", source_id="a")["citations"], ["a:1"])
            question = "详细讲讲海洋洋流"
            self.assertEqual(self.engine.answer(question, source_id="a")["citations"], [])
            self.assertEqual(self.router.search_source.call_args.kwargs["query"], question)
            self.assertEqual(self.engine.conversation_snapshot()[1]["query"], question)

    def test_scoped_todo_and_readonly_queries(self):
        self.actions.add_todo.return_value = {"ok": True, "message": "已记录"}
        with patch.object(self.router, "root_dir", None), patch.object(self.engine, "_refresh_env"):
            result = self.engine.answer("帮我记一个待办：复查表格", source_id="a")
            self.assertEqual(result["action_kind"], "todo")
            self.router.search_source.assert_not_called()
            self.engine.answer("添加待办功能怎么用？", source_id="a")
            self.engine.answer("添加待办：只读", source_id="a", allow_actions=False)
            self.engine.answer("记住：这是书里的内容", source_id="a")
            self.engine.answer("搜索网页：示例", source_id="a")
        self.actions.add_todo.assert_called_once_with("复查表格")
        self.actions.search_web.assert_not_called()
        self.assertFalse((self.root / ".env").exists())

    def test_local_custom_failure_does_not_go_online(self):
        os.environ.update(JARVIS_TEXT_PROVIDER="custom", GEMINI_API_KEY="unit-test")
        with patch("httpx.post", side_effect=RuntimeError("模拟服务不可用")) as post, \
             patch.object(self.engine, "_call_gemini_api") as cloud:
            for host in ("127.0.0.1", "[::1]", "localhost"):
                os.environ["CUSTOM_OPENAI_BASE_URL"] = f"http://{host}:11434/v1"
                with self.assertRaisesRegex(RuntimeError, "模拟服务不可用"):
                    self.engine.answer("没有本地命中")
                self.assertFalse(post.call_args.kwargs["trust_env"])
                self.assertFalse(self.engine.generate_html_page("测试", "示例", open_in_browser=False)["ok"])
            self.router.search_multi_sources.return_value = [
                {"citation": "a:1", "text": "本地原文样例", "rerank_score": 0.9}
            ]
            self.assertIn("本地原文样例", self.engine.answer("样例")["answer"])
            os.environ["CUSTOM_OPENAI_BASE_URL"] = ""
            self.assertIn("本地原文样例", self.engine.answer("样例")["answer"])
        cloud.assert_not_called()
        self.actions.search_web.assert_not_called()

    def test_negated_name_and_memory_rejection(self):
        from src.common.memory_store import auto_extract_memory_from_turn
        with patch("src.common.memory_store.append_memory_fact", return_value={"ok": True}) as save:
            auto_extract_memory_from_turn("以后不要叫我小蓝")
            auto_extract_memory_from_turn("不要记住这条示范内容")
            save.assert_not_called()
            auto_extract_memory_from_turn("以后叫我小蓝吧")
            self.assertEqual(save.call_count, 1)
        with patch("src.orchestrator.engine.append_memory_fact", return_value={"ok": False, "error": "已拦截"}):
            self.assertEqual(self.engine._try_direct_action("记住：虚构数据")["answer"], "已拦截")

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
