"""推理编排中枢：近 2 天热上下文隐式缓存优先 → 9 源 Chunk 混合检索 + 回源校验 → Gemini / 本地 Gemma 4。"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.actions.executor import JarvisActionExecutor
from src.common.chat_history import load_recent_qa_turns
from src.common.config import PROJECT_ROOT, is_valid_api_key, refresh_env, resolve_path, save_env_updates
from src.common.memory_store import append_memory_fact, build_memory_prompt_block
from src.common.observability import TraceContext
from src.common.privacy import redact_payload, redact_pii
from src.common.usage_tracker import usage_tracker
from src.data_pipeline.universal_importer import (
    SUPPORTED_EXTS,
    import_directory_to_source,
    scan_all_inboxes,
)
from src.dbskill.mcp_server import DBSkillRouter


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").rstrip(".")
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class JarvisOrchestrator:
    def __init__(
        self,
        router: DBSkillRouter,
        actions: JarvisActionExecutor | None = None,
    ) -> None:
        self.router = router
        self.base_root = router.root_dir or PROJECT_ROOT
        self.actions = actions or JarvisActionExecutor(self.base_root)
        self.settings = router.settings
        self.hot_context_path = resolve_path(self.settings["paths"]["hot_context_file"], self.base_root)
        self._turns_lock = threading.Lock()
        self._history_generation = 0
        self._last_turn: dict[str, Any] | None = None
        self._recent_turns: list[dict[str, str]] = [] if router.root_dir is not None else load_recent_qa_turns(6)

    def clear_conversation_memory(self) -> None:
        with self._turns_lock:
            self._history_generation += 1
            self._last_turn = None
            self._recent_turns = []

    def conversation_snapshot(self) -> tuple[int, dict[str, Any] | None, list[dict[str, str]]]:
        # 每轮发布后不再修改其中的字典，锁内只取快照，不阻塞耗时的检索或推理。
        with self._turns_lock:
            return self._history_generation, self._last_turn, list(self._recent_turns[-6:])

    @staticmethod
    def _build_recent_turns_block(recent_snapshot: list[dict[str, str]], max_chars: int = 2400) -> str:
        if not recent_snapshot:
            return ""
        lines: list[str] = []
        total_len = 0
        for turn in reversed(recent_snapshot):
            q = str(turn.get("query") or "").strip()[:200]
            a = str(turn.get("answer") or "").strip()[:350]
            if not q and not a:
                continue
            entry = f"- 问：{q}\n  答：{a}"
            if total_len + len(entry) > max_chars and lines:
                break
            lines.append(entry)
            total_len += len(entry)
        if not lines:
            return ""
        lines.reverse()
        return f"\n\n【近期对话上下文（近 {len(lines)} 轮，供指代消解与连续追问）】\n" + "\n".join(lines) + "\n"

    @staticmethod
    def _is_expand_request(query: str) -> bool:
        """识别用户追问某一点要求详细展开（如：第2点详细说说 / 展开讲讲第一条 / 详细解答一下）。"""
        return bool(
            re.search(
                r"(?:第\s*[一二三四五六七八九十\d]+\s*[点条项个步]|展开|详细|具体|深入|细说|多说点|讲透)",
                query or "",
            )
        )

    @staticmethod
    def _refers_to_previous(query: str) -> bool:
        """详细程度与追问分开判断，带新主题的提问不沿用旧证据。"""
        q = re.sub(r"[\s，,。！？!?、]", "", query)
        if len(q) > 40 or not JarvisOrchestrator._is_expand_request(query):
            return False
        remainder = re.sub(
            r"请|麻烦|帮我|能不能|能否|再|继续|把|就|针对|对|刚才|上面|上一个|上一条|"
            r"上次|前面|这点|这一点|这个问题|这个|的|第[一二三四五六七八九十\d]+[点条项个步]|"
            r"详细|具体|深入|展开|细说|讲透|解答|解释|多说点|说|讲|谈谈|分析|一下|一些|点|些|吧|吗",
            "", q,
        )
        return not remainder

    def _build_style_directive(self, reply_mode: str, is_expand: bool) -> str:
        if reply_mode == "detail" or is_expand:
            return (
                "【回答模式：详细模式】请围绕用户要求展开完整、深入、结构化的详细解答，"
                "给出具体原理、临床实操步骤或案例细节，并保留原文/页码出处。"
            )
        return (
            "【回答模式：概要模式】请务必精炼，不要长篇大论！"
            "严格按以下格式输出：先用 1 句话给核心结论，再列出 3–5 个编号核心要点（1. / 2. / 3. ...），"
            "每条要点控制在 1 句话（30 字以内），最后补一句「需要我详细展开第几点，直接告诉我」。"
        )

    def _load_hot_context(self, query: str = "") -> str:
        memory_block = (
            ""
            if self.router.root_dir is not None
            else build_memory_prompt_block(
                query=query,
                include_recent_dialogue=False,
                redact_enabled=self.router.redact_enabled,
            )
        )
        if not self.hot_context_path.exists():
            return memory_block
        text = self.hot_context_path.read_text(encoding="utf-8", errors="replace")
        return memory_block + "\n" + redact_pii(text, enabled=self.router.redact_enabled)

    def _refresh_env(self) -> None:
        """热读取 .env（界面保存 GEMINI_API_KEY 后无需重启进程即可生效）。"""
        if self.router.root_dir is None:
            refresh_env(self.base_root)

    @property
    def offline_mode(self) -> bool:
        return str(self.settings["app"]["privacy_mode"]).strip().lower() == "offline"

    @staticmethod
    def _is_interrogative_query(q: str) -> bool:
        """判断是否为知识提问/排查疑问句，避免非锚定关键词误触发文件生成或设置篡改。"""
        if "?" in q or "？" in q:
            return True
        return bool(
            re.search(
                r"(?:为什么|为何|怎么|如何|之前|上次|刚才|哪里|哪儿|报错|失败|什么意思|什么配色|有哪些|是不是|能不能讲)",
                q,
            )
        )

    def _try_todo(self, q: str) -> dict[str, Any] | None:
        # 1) 记待办 / 提醒
        m_todo = re.match(r"^(?:请)?(?:帮我)?(?:记(?:一个|个|一)?待办|添加待办|加个?待办|提醒我)[:：\s]*([^：:\s].*)$", q)
        if m_todo and not q.endswith(("?", "？")):
            res = self.actions.add_todo(m_todo.group(1))
            return {"kind": "todo", "action_result": res, "answer": res.get("message") or res.get("error") or "未能记录待办。"}

        # 2) 查看待办
        if re.match(r"^(?:帮我)?(?:查看|列出|看看|有什么)(?:我的)?待办(?:事项|列表)?[。！？!?]?$", q):
            todos = self.actions.list_todos()
            open_todos = [t for t in todos if not t.get("done")]
            if not open_todos:
                ans = "当前没有未完成的待办事项。"
            else:
                lines = [f"{idx}. {t['content']}" for idx, t in enumerate(open_todos[:10], start=1)]
                ans = f"当前有 {len(open_todos)} 条未完成待办：\n" + "\n".join(lines)
            return {"kind": "todo_list", "action_result": {"ok": True, "todos": open_todos}, "answer": ans}

        return None

    def _try_direct_action(self, query: str, *, offline: bool = False) -> dict[str, Any] | None:
        """识别明确指令型日常动作（记待办、搜网页、打开网页/软件、记笔记、整理文件夹）。"""
        q = query.strip()
        todo = self._try_todo(q)
        if todo is not None:
            return todo
        is_question = self._is_interrogative_query(q)

        # 0) 写入长期记忆（记住：... / 以后叫我...）
        m_mem = re.match(r"^(?:请)?(?:帮我)?(?:记住|记一下|牢记|以后叫我|以后称呼我)[:：,，\s]*(.+)$", q)
        if m_mem and not q.endswith(("?", "？")):
            fact = m_mem.group(1).strip()
            if q.startswith(("以后叫我", "以后称呼我")):
                fact = f"用户希望以后称呼为：{fact}"
            res = append_memory_fact(fact, category="文字对话")
            return {"kind": "memory", "action_result": res, "answer": res.get("message") or res.get("error") or "未能写入长期记忆。"}

        # 0.5) 助手自我改名 / 切换男生女生形象
        m_rename = re.match(
            r"^(?:以后你叫|你以后叫|给你改名叫|把你名字改成|改名叫|给自己改名叫)[:：\s]*([\u4e00-\u9fffA-Za-z0-9_\-·]{1,20})$",
            q,
        )
        if m_rename and not is_question and not q.endswith(("吗", "呢")):
            new_name = m_rename.group(1).strip()
            res = self.update_assistant_persona(name=new_name)
            return {"kind": "persona", "action_result": res, "answer": res.get("message", f"好的，以后我就叫 {new_name}。")}

        m_avatar = (
            None
            if is_question
            else re.match(
                r"^(?:请)?(?:帮我)?(?:把你(?:的)?形象|把形象|换个?形象|形象换成|切换形象(?:为|成)?)(?:换成|改成|设为|为|成)?\s*(男生|男性|男的|帅哥|女生|女性|女的|美女|钢铁侠)\s*[。！!]?$",
                q,
            )
        )
        if m_avatar:
            raw_av = m_avatar.group(1)
            av = "male" if raw_av in ("男生", "男性", "男的", "帅哥") else ("female" if raw_av in ("女生", "女性", "女的", "美女") else "ironman")
            res = self.update_assistant_persona(avatar=av)
            return {"kind": "persona", "action_result": res, "answer": res.get("message", "已切换形象。")}

        # 0.55) 快捷切换推理通道 / 模型 / 音色 / 回复模式 / 耳机模式
        m_provider = re.search(
            r"^(?:请)?(?:帮我)?(?:切换(?:推理)?通道|切通道|换(?:个)?通道|把通道(?:切|换|改))(?:到|为|成|至)?\s*(magpie|麦派|本地网关|gemini|谷歌|openrouter|路由|custom|自定义)\s*$",
            q,
            re.IGNORECASE,
        )
        if m_provider:
            raw_p = m_provider.group(1).strip().lower()
            if raw_p in ("magpie", "麦派", "本地网关"):
                provider, label = "magpie", "Magpie 本地网关"
            elif raw_p in ("gemini", "谷歌"):
                provider, label = "gemini", "Gemini"
            elif raw_p in ("openrouter", "路由"):
                provider, label = "openrouter", "OpenRouter"
            else:
                provider, label = "custom", "自定义通道"
            self._save_env_updates({"JARVIS_TEXT_PROVIDER": provider})
            res = {"ok": True, "text_provider": provider, "message": f"已将文字推理通道切换为「{label}」。"}
            return {"kind": "persona", "action_result": res, "answer": res["message"]}

        m_rm = re.search(
            r"^(?:请)?(?:帮我)?(?:切换|换|改)(?:文字|推理)?模型(?:到|为|成|至)?\s*([A-Za-z0-9._:/-]+)\s*$",
            q,
            re.IGNORECASE,
        )
        if m_rm:
            model_name = m_rm.group(1).strip()
            self._save_env_updates({"JARVIS_REASONING_MODEL": model_name})
            res = {"ok": True, "reasoning_model": model_name, "message": f"已将文字推理模型切换为「{model_name}」。"}
            return {"kind": "persona", "action_result": res, "answer": res["message"]}

        m_vm = re.search(
            r"^(?:请)?(?:帮我)?(?:切换|换|改)语音模型(?:到|为|成|至)?\s*([A-Za-z0-9._:/-]+)\s*$",
            q,
            re.IGNORECASE,
        )
        if m_vm:
            voice_model = m_vm.group(1).strip()
            self._save_env_updates({"JARVIS_VOICE_MODEL": voice_model})
            res = {"ok": True, "voice_model": voice_model, "message": f"已将实时语音模型切换为「{voice_model}」。"}
            return {"kind": "persona", "action_result": res, "answer": res["message"]}

        m_voice = re.search(
            r"^(?:请)?(?:帮我)?(?:切换|换|改)(?:个)?(?:音色|声音)(?:到|为|成|至)?\s*(.+?)\s*$",
            q,
            re.IGNORECASE,
        )
        if m_voice and not is_question and not q.endswith(("吗", "呢")):
            raw_v = m_voice.group(1).strip()
            low_v = raw_v.lower()
            valid_voices = {"auto", "Charon", "Fenrir", "Puck", "Kore", "Aoede"}
            voice_id = next((v for v in valid_voices if v.lower() == low_v), None)
            if not voice_id:
                if any(k in raw_v for k in ("温柔女声", "知性女声", "温柔", "知性")):
                    voice_id = "Aoede"
                elif any(k in raw_v for k in ("清亮女声", "女生声音", "女声", "清亮")):
                    voice_id = "Kore"
                elif any(k in raw_v for k in ("低沉男声", "磁性男声", "钢铁侠声音", "低沉", "磁性", "钢铁侠")):
                    voice_id = "Fenrir"
                elif any(k in raw_v for k in ("轻快男声", "轻快", "活泼")):
                    voice_id = "Puck"
                elif any(k in raw_v for k in ("沉稳男声", "男生声音", "男声", "沉稳")):
                    voice_id = "Charon"
                elif any(k in raw_v for k in ("自动", "跟随形象", "跟随", "默认")):
                    voice_id = "auto"
            if voice_id:
                self._save_env_updates({"JARVIS_GEMINI_VOICE": voice_id})
                res = {"ok": True, "voice": voice_id, "message": f"已将实时音色切换为「{voice_id}」。"}
                return {"kind": "persona", "action_result": res, "answer": res["message"]}

        m_mode = re.search(
            r"^(?:请)?(?:帮我)?(?:切(?:换)?|换|改)(?:到|为|成|至)?\s*(详细|展开|完整|概要|简洁|简短)\s*模式\s*$",
            q,
        )
        if m_mode:
            raw_m = m_mode.group(1)
            mode = "detail" if raw_m in ("详细", "展开", "完整") else "summary"
            label = "详细模式" if mode == "detail" else "概要模式"
            self._save_env_updates({"JARVIS_REPLY_MODE": mode})
            res = {"ok": True, "reply_mode": mode, "message": f"已切换为「{label}」。"}
            return {"kind": "persona", "action_result": res, "answer": res["message"]}

        m_headset = re.search(r"^(?:请)?(?:帮我)?(开启|打开|开|关闭|关掉|关)耳机模式\s*$", q)
        if m_headset:
            enabled = m_headset.group(1) in ("开启", "打开", "开")
            self._save_env_updates({"JARVIS_HEADSET_MODE": "true" if enabled else "false"})
            state_txt = "开启" if enabled else "关闭"
            res = {"ok": True, "headset_mode": enabled, "message": f"已{state_txt}耳机模式。"}
            return {"kind": "persona", "action_result": res, "answer": res["message"]}

        # 0.6) 直接生成独立 HTML 页面并保存/预览（必须为明确首尾指令且非疑问句）
        m_html = (
            None
            if is_question
            else re.match(
                r"^(?:请)?(?:帮我)?(?:做|写|生成|创建|制作)(?:一个|一份|一张)?(.{1,60}?)的?\s*(?:html|HTML)\s*(?:页面|网页|文件|卡片)\s*[。！!]?$",
                q,
            )
        )
        if m_html:
            topic = m_html.group(1).strip(" ，。：:") or "自定义页面"
            res = self.generate_html_page(title=topic, requirement=q, open_in_browser=True, offline=offline)
            if res.get("ok"):
                return {
                    "kind": "html_page",
                    "action_result": res,
                    "answer": f"已为你生成独立 HTML 页面「{res['title']}」并自动打开预览。\n文件路径：`{res['path']}`",
                }
            return {"kind": "html_page", "action_result": res, "answer": f"生成 HTML 页面失败：{res.get('error', '未知错误')}"}

        # 3) 搜索网页
        m_web = re.match(r"^(?:帮我)?(?:上网|去网上|搜索网页|百度一下|必应搜索|搜一下网页|网上搜一下?)[:：\s]*(.+)$", q)
        if m_web:
            if offline:
                return {"kind": "web_search", "action_result": {"ok": False}, "answer": "离线模式下已停用联网搜索。"}
            kw = redact_pii(m_web.group(1).strip(), enabled=self.router.redact_enabled)
            res = self.actions.search_web(kw, open_in_browser=False)
            if res.get("results"):
                lines = [f"- {r['title']}：{r['snippet'][:80]}" for r in res["results"][:4]]
                ans = f"已为你搜索“{kw}”：\n" + "\n".join(lines)
            else:
                ans = res.get("message", f"已生成“{kw}”的搜索链接。")
            return {"kind": "web_search", "action_result": res, "answer": ans}

        # 4) 打开网站 / 软件 / 文件夹
        m_open = re.match(r"^(?:帮我)?打开[:：\s]*(.+)$", q)
        if m_open and not is_question:
            target = m_open.group(1).strip()
            if offline and (target.lower().startswith(("http://", "https://", "//", "\\\\")) or not Path(target).is_absolute()):
                return {"kind": "open", "action_result": {"ok": False}, "answer": "离线模式下仅允许打开本机绝对路径。"}
            res = self.actions.open_target(target)
            if res.get("ok"):
                return {"kind": "open", "action_result": res, "answer": res.get("message", f"已打开 {target}")}

        # 5) 整理文件夹（仅生成待确认提案卡片，不擅自动文件）
        m_org = re.match(r"^(?:帮我)?整理(?:一下)?(?:文件夹|目录)?[:：\s]*([A-Za-z]:\\[^\s]+|~?[/\\][^\s]+)", q)
        if m_org:
            target_dir = m_org.group(1).strip()
            strategy = "by_month" if ("按月" in q or "日期" in q) else "by_type"
            res = self.actions.propose_organize_directory(target_dir, strategy=strategy)
            return {"kind": "action_proposal", "action_result": res, "answer": res.get("message", res.get("error", ""))}

        # 6) 记笔记
        m_note = re.match(r"^(?:帮我)?(?:记笔记|写笔记|记录一下)[:：\s]*(.+)$", q)
        if m_note:
            content = m_note.group(1).strip()
            res = self.actions.save_note(content[:18], content)
            return {"kind": "note", "action_result": res, "answer": res.get("message", "已保存笔记。")}

        # 7) Echo 自主查看某目录可导入资料
        m_inspect = re.match(
            r"^(?:Echo[，,\s]*)?(?:帮我)?(?:看看|查看|扫描|盘点)(?:一下)?\s*([A-Za-z]:\\[^\s，。]+)",
            q,
            re.IGNORECASE,
        )
        if m_inspect and any(k in q for k in ("资料", "文件", "文档", "导入", "pdf", "html", "看看", "盘点")):
            folder = Path(m_inspect.group(1).strip()).expanduser()
            if not folder.exists() or not folder.is_dir():
                return {"kind": "inspect_folder", "action_result": {"ok": False}, "answer": f"目录不存在：{folder}"}
            files = [p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
            by_ext: dict[str, int] = {}
            for p in files:
                by_ext[p.suffix.lower()] = by_ext.get(p.suffix.lower(), 0) + 1
            summary = "、".join(f"{k} {v}份" for k, v in sorted(by_ext.items(), key=lambda x: -x[1]))
            samples = "\n".join(f"- {p.name}" for p in files[:8])
            ans = (
                f"我在 `{folder}` 里共看到 {len(files)} 份可导入 Echo 的资料（{summary or '无受支持文本/文档'}）。"
                + (f"\n示例文件：\n{samples}\n需要的话直接说「把这里导进知识库」我就自动帮你切块入库。" if files else "")
            )
            return {
                "kind": "inspect_folder",
                "action_result": {"ok": True, "folder": str(folder), "count": len(files), "by_ext": by_ext},
                "answer": ans,
            }

        # 8) Echo 自主导入待导入目录或指定本机目录
        if not is_question and re.match(r"^(?:请)?(?:帮我)?(?:一键)?(?:扫描|导入).{0,8}(?:待导入|新资料|微信待导入)\s*[。！!]?$", q):
            mock_mode = os.getenv("JARVIS_RETRIEVAL_MODE", "fast") != "cuda"
            res = scan_all_inboxes(mock_models=mock_mode, force=False)
            self.router.invalidate_caches()
            chunks = (res.get("rebalance_stats") or {}).get("indexed_chunks")
            ans = (
                f"已完成全部待导入目录扫描：新导入 {res['imported_files']} 个文件（{res['total_records']} 段，跳过已导入 {res['skipped_files']} 个）"
                + (f"，当前索引总计 {chunks} 段 Chunk。" if chunks else "。")
            )
            return {"kind": "kb_import", "action_result": res, "answer": ans}

        m_imp = (
            None
            if is_question
            else re.match(
                r"^(?:请)?(?:帮我)?(?:把\s*)?(?:(?:导入|导进|同步)\s*([A-Za-z]:\\[^\s，。？?]+)|([A-Za-z]:\\[^\s，。？?]+)\s*.{0,10}(?:导入|导进|切块))(?:到知识库|进知识库)?\s*[。！!]?$",
                q,
            )
        )
        if m_imp:
            folder_str = (m_imp.group(1) or m_imp.group(2) or "").strip()
            target_sid = "wechat" if "微信" in q else "qa_group" if "群" in q else "ai_chats" if ("AI" in q or "对话" in q) else "transcripts" if ("录音" in q or "笔记" in q) else "articles"
            mock_mode = os.getenv("JARVIS_RETRIEVAL_MODE", "fast") != "cuda"
            res = import_directory_to_source(Path(folder_str), source_id=target_sid, mock_models=mock_mode, force=False, rebalance=True)
            self.router.invalidate_caches()
            if not res.get("ok"):
                return {"kind": "kb_import", "action_result": res, "answer": res.get("error", "导入失败")}
            chunks = (res.get("rebalance_stats") or {}).get("indexed_chunks")
            ans = (
                f"已将 `{folder_str}` 中的资料切块导入到「{target_sid}」：新导入 {res['imported_files']} 个文件（{res['total_records']} 段，跳过已导入 {res['skipped_files']} 个）"
                + (f"，当前索引总计 {chunks} 段 Chunk。" if chunks else "。")
            )
            return {"kind": "kb_import", "action_result": res, "answer": ans}

        return None

    def _build_system_instruction(self, hot_ctx: str, max_ctx_chars: int = 12000) -> str:
        name = os.getenv("JARVIS_ASSISTANT_NAME", "小螺号-贾维斯").strip() or "小螺号-贾维斯"
        ctx = hot_ctx[:max_ctx_chars] if max_ctx_chars > 0 else hot_ctx
        return (
            f"你是「{name}」，用户的长期个人知识与言语-听觉-语言康复协作助理（始终使用简体中文）。\n"
            "回答准确性与清晰度准则：\n"
            "1) **结论先行，解释清楚**：先用一句话直接回答核心问题，再分点讲清原理、区别或可操作步骤，避免绕弯和空话；\n"
            "2) **严格区分出处**：凡是引用本地检索证据的事实，必须明确标注源文件/书名与行号页码（如「📚 本地已核实依据」）；"
            "严禁编造不存在的出处、页码或未出现在记录中的个人经历；\n"
            "3) **本地不足时透明补充**：若本地证据只覆盖部分概念或属于通用专业知识，先呈现已核实的本地依据，"
            "再用「💡 专业知识补充说明」给出准确清晰的完整解答；若是网络搜索结果，明确标注「🌐 网络检索补充」；\n"
            "4) **适合口头与阅读**：措辞自然干练，避免生硬堆砌原文碎片。\n\n"
            + ctx
        )

    def answer(
        self,
        query: str,
        use_deep_model: bool = False,
        offline: bool | None = None,
        mock_llm: bool = False,
        source_id: str | None = None,
        speaker: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        allow_actions: bool = True,
        allow_web_fallback: bool = True,
    ) -> dict[str, Any]:
        if not mock_llm:
            self._refresh_env()
        is_offline = bool(offline) or self.offline_mode
        redact = self.router.redact_enabled
        trace = TraceContext(query=redact_pii(query, enabled=redact))
        generation, previous, recent = self.conversation_snapshot()
        scope = (source_id, speaker, date_from, date_to)
        if previous and previous.get("scope") != scope:
            previous = None
            recent = []

        # 若命中明确日常动作指令，优先执行并返回结构化结果
        if allow_actions and not mock_llm and self.router.root_dir is None:
            # 数据源筛选不影响明确的本地待办指令。其他动作仍受检索范围限制。
            act = self._try_todo(query.strip()) if any(scope) else self._try_direct_action(query, offline=is_offline)
            if act is not None:
                log_path = self.router.logger.write(trace)
                return {
                    "request_id": trace.request_id,
                    "answer": act["answer"],
                    "citations": [],
                    "evidence": [],
                    "action_kind": act["kind"],
                    "action_result": act["action_result"],
                    "log_file": str(log_path),
                }

        # 指定范围时不向模型附带全库热快照和其他来源的近期对话。
        scoped = any(scope)
        hot_ctx = "" if scoped or mock_llm else self._load_hot_context(query=query)

        # 确定本次实际生效的回复模式（概要模式 / 详细模式；概要下追问“第X点/详细说说”自动升档详细模式）
        configured_mode = (os.getenv("JARVIS_REPLY_MODE", "summary").strip().lower() or "summary")
        if configured_mode not in ("summary", "detail"):
            configured_mode = "summary"
        is_expand = (configured_mode == "summary") and self._is_expand_request(query)
        effective_mode = "detail" if (configured_mode == "detail" or is_expand) else "summary"

        # 若为追问上一轮概要的某一点（如“第2点详细讲讲”），自动拼接上一轮问题做检索，避免检索词太短漏查
        retrieval_query = query
        prev_ctx_block = ""
        follow_up = previous is not None and self._refers_to_previous(query)
        if follow_up:
            prev_q = str(previous.get("query") or "")
            prev_a = str(previous.get("answer") or "")
            if prev_q and len(query) <= 30:
                retrieval_query = f"{prev_q} {query}"
            if prev_a:
                prev_ctx_block = f"\n\n【上一轮对话概要上下文（供精准对应用户提到的序号）】\n上一轮问题：{prev_q}\n上一轮概要回复：\n{prev_a[:1500]}\n"

        # 跨数据源统一召回 + 单次全局精排 + 回源校验（更快更准，自动跳过空源）
        enabled = [s["source_id"] for s in self.router.list_enabled_sources()]
        target_sources = [source_id] if source_id else enabled
        if len(target_sources) == 1:
            sid = target_sources[0]
            res = self.router.search_source(
                source_id=sid,
                query=retrieval_query,
                date_from=date_from,
                date_to=date_to,
                speaker=speaker,
                top_k=8,
                trace=trace,
            )
            evidence = []
            for h in res.get("hits", []):
                h["source_id"] = sid
                evidence.append(h)
        else:
            evidence = self.router.search_multi_sources(
                source_ids=target_sources,
                query=retrieval_query,
                date_from=date_from,
                date_to=date_to,
                speaker=speaker,
                per_source_candidates=12,
                top_k=8,
                trace=trace,
            )

        # 过滤极低相关度噪声，避免无关闲聊干扰专业回答
        strong_evidence = [e for e in evidence if float(e.get("rerank_score", 0.0)) >= 0.22]
        if strong_evidence:
            evidence = strong_evidence
        # 若追问某一点时本轮检索未命中但上一轮已有已核验原书证据，复用上一轮证据做深度展开
        if not evidence and follow_up and previous.get("evidence"):
            evidence = list(previous["evidence"])

        # 若没有任何命中，或最高相关分过低（明显属于库外问题），则自动联网检索公开网页作为补充
        top_score = float(evidence[0].get("rerank_score", 0.0)) if evidence else 0.0
        text_provider = os.getenv("JARVIS_TEXT_PROVIDER", "gemini").strip().lower()
        custom_url = os.getenv("CUSTOM_OPENAI_BASE_URL", "").strip()
        local_custom = text_provider == "custom" and (not custom_url or _is_loopback_url(custom_url))
        auto_web_fallback = os.getenv("JARVIS_AUTO_WEB_FALLBACK", "true").lower() in ("1", "true", "yes")
        used_web_fallback = False
        web_results: list[dict[str, str]] = []
        web_evidence_for_llm: list[dict[str, Any]] = []
        if (not evidence or top_score < 0.28) and allow_web_fallback and auto_web_fallback and not (is_offline or mock_llm or scoped or local_custom):
            web_res = self.actions.search_web(redact_pii(retrieval_query, enabled=redact), open_in_browser=False, max_results=5)
            web_results = list(web_res.get("results") or [])
            if web_results:
                used_web_fallback = True
                evidence = []  # 丢弃不相关的弱匹配噪声，避免混淆来源
                for i, wr in enumerate(web_results, start=1):
                    web_evidence_for_llm.append(
                        {
                            "citation": f"网络搜索#{i} {wr.get('title', '')}",
                            "url": wr.get("url", ""),
                            "text": wr.get("snippet", ""),
                        }
                    )

        style_directive = self._build_style_directive(configured_mode, is_expand)
        recent_block = "" if scoped or prev_ctx_block else self._build_recent_turns_block(recent)
        llm_evidence = web_evidence_for_llm if used_web_fallback else evidence
        base_prompt_prefix = style_directive + prev_ctx_block + recent_block
        if used_web_fallback:
            llm_query = (
                f"{base_prompt_prefix}\n【提示：本地个人知识库未命中相关记录，以下为自动联网检索到的公开网页结果。"
                f"请在回答开头注明「本地知识库未命中，以下来自网络检索补充」，并如实总结】\n用户问题：{query}"
            )
        else:
            llm_query = f"{base_prompt_prefix}\n用户问题：{query}"

        # 同步最终保留的出处，避免弱证据被网络结果替换后仍显示本地引用。
        trace.verified_citations = [e["citation"] for e in evidence]
        if not is_offline and not mock_llm and redact:
            llm_query = redact_pii(llm_query)
            llm_evidence = redact_payload(llm_evidence)
        t_llm = time.perf_counter()
        raw_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        api_key = raw_api_key if is_valid_api_key(raw_api_key) else ""
        raw_or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        or_key = raw_or_key if is_valid_api_key(raw_or_key) else ""
        raw_custom_key = os.getenv("CUSTOM_OPENAI_API_KEY", "").strip()
        custom_key = raw_custom_key if is_valid_api_key(raw_custom_key) else ""

        provider_warning = ""
        if text_provider == "openrouter" and not or_key:
            provider_warning = "（提示：当前选中的 OpenRouter 通道尚未填写有效 API Key，已临时回退至可用通道或本地回源结果）\n"
        elif text_provider == "custom" and not custom_url:
            provider_warning = "（提示：当前选中的自定义接口尚未填写 Base URL，仅显示本地检索结果）\n"
        use_openrouter = (text_provider == "openrouter" and bool(or_key))
        use_magpie = (text_provider == "magpie")
        use_custom = (text_provider == "custom" and bool(custom_url))
        effective_mock = mock_llm or (
            not is_offline and (
                (text_provider == "custom" and not custom_url)
                or (not api_key and not use_openrouter and not use_magpie and not use_custom)
            )
        )

        if effective_mock:
            if evidence:
                lines = [
                    f"「{e['citation']}」{e['text']}"
                    for e in evidence[:3]
                ]
                prefix = (
                    provider_warning
                    + "已根据本地 Chunk 混合检索与原文回源校验整理出以下记录"
                    + ("（当前未配置可用的 API Key，已直接呈现精准回源原文）" if (not mock_llm and not api_key and not use_openrouter and not use_magpie) else "")
                    + "：\n"
                )
                answer_text = prefix + "\n".join(lines)
            elif used_web_fallback:
                lines = [f"- {w.get('title','')}：{w.get('snippet','')[:100]}" for w in web_results[:4]]
                answer_text = provider_warning + "本地知识库未命中，以下来自网络检索补充：\n" + "\n".join(lines)
            else:
                answer_text = provider_warning + "在当前个人知识库中暂未检索到匹配的回源记录，你可以先导入相关资料或换个关键词试试。"
        elif is_offline:
            answer_text = self._call_ollama_gemma4(llm_query, hot_ctx, llm_evidence)
        elif use_custom:
            answer_text = self._call_custom_openai_api(llm_query, hot_ctx, llm_evidence, custom_url, custom_key)
        elif use_magpie:
            answer_text = self._call_magpie_api(llm_query, hot_ctx, llm_evidence)
        elif use_openrouter:
            answer_text = self._call_openrouter_api(llm_query, hot_ctx, llm_evidence, or_key)
        else:
            answer_text = provider_warning + self._call_gemini_api(llm_query, hot_ctx, llm_evidence, use_deep_model)

        trace.mark_stage("reasoning_llm", time.perf_counter() - t_llm)
        log_path = self.router.logger.write(trace)

        with self._turns_lock:
            if generation == self._history_generation:
                if self._last_turn and self._last_turn.get("scope") != scope:
                    self._recent_turns.clear()
                self._last_turn = {
                    "query": previous["query"] if follow_up else query,
                    "answer": answer_text,
                    "evidence": evidence,
                    "mode": effective_mode,
                    "scope": scope,
                }
                self._recent_turns.append({"query": query[:240], "answer": answer_text[:600]})
                self._recent_turns = self._recent_turns[-6:]

        return {
            "request_id": trace.request_id,
            "answer": answer_text,
            "citations": trace.verified_citations,
            "evidence": evidence,
            "used_web_fallback": used_web_fallback,
            "web_results": web_results,
            "reply_mode": effective_mode,
            "auto_expanded": is_expand,
            "log_file": str(log_path),
        }

    def _call_magpie_api(
        self,
        query: str,
        hot_ctx: str,
        evidence: list[dict[str, Any]],
    ) -> str:
        """通过本机 Magpie 网关（OpenAI 兼容接口，默认 http://127.0.0.1:3425/v1）调用模型。"""
        import httpx

        base_url = (os.getenv("MAGPIE_BASE_URL", "").strip() or "http://127.0.0.1:3425/v1").rstrip("/")
        model_id = os.getenv("MAGPIE_MODEL", "").strip() or "auto/deepseek-v4.1-flash"
        magpie_key = os.getenv("MAGPIE_API_KEY", "").strip()

        system_instruction = self._build_system_instruction(hot_ctx, max_ctx_chars=12000)
        evidence_block = json.dumps(evidence, ensure_ascii=False, indent=2)
        user_prompt = f"用户问题：{query}\n\n本地检索并回源校验后的证据：\n{evidence_block}"

        headers = {"Content-Type": "application/json"}
        if magpie_key:
            headers["Authorization"] = f"Bearer {magpie_key}"

        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            resp = httpx.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=60.0,
            )
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            text = ""
            if choices:
                text = str(((choices[0].get("message") or {}).get("content")) or "").strip()
            usage = data.get("usage") or {}
            usage_tracker.record_text_call(
                model=f"mp:{model_id}",
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
                cached_tokens=0,
                total_tokens=int(usage.get("total_tokens") or 0),
                note=query,
            )
            if text:
                return text
        except Exception as exc:
            if os.getenv("GEMINI_API_KEY", "").strip():
                try:
                    return self._call_gemini_api(query, hot_ctx, evidence, False)
                except Exception:
                    pass
            if evidence:
                lines = [f"「{e['citation']}」{e['text']}" for e in evidence[:3]]
                return f"（Magpie 网关暂不可用：{str(exc)[:100]}，已直接呈现本地回源原文）\n" + "\n".join(lines)
            raise RuntimeError(f"Magpie 调用失败：{exc}")
        if evidence:
            lines = [f"「{e['citation']}」{e['text']}" for e in evidence[:3]]
            return "（Magpie 模型返回内容为空，已直接呈现本地回源原文）\n" + "\n".join(lines)
        return "（Magpie 模型未返回有效文字内容，请检查模型状态或切换推理通道。）"

    def _save_env_updates(self, updates: dict[str, str]) -> None:
        """线程安全且原子地增量更新 .env 与当前进程环境变量。"""
        save_env_updates(updates, root=self.base_root)

    def update_assistant_persona(self, name: str | None = None, avatar: str | None = None) -> dict[str, Any]:
        """更新助手名字与形象（male / female / ironman），写入 .env 并立即生效。"""
        updates: dict[str, str] = {}
        if name and name.strip():
            clean_name = name.strip()[:24]
            updates["JARVIS_ASSISTANT_NAME"] = clean_name
        if avatar and avatar.strip().lower() in ("male", "female", "ironman"):
            clean_av = avatar.strip().lower()
            updates["JARVIS_ASSISTANT_AVATAR"] = clean_av
        if updates:
            self._save_env_updates(updates)

        cur_name = os.getenv("JARVIS_ASSISTANT_NAME", "小螺号-贾维斯").strip() or "小螺号-贾维斯"
        cur_av = os.getenv("JARVIS_ASSISTANT_AVATAR", "ironman").strip().lower() or "ironman"
        av_label = {"male": "男生形象", "female": "女生形象", "ironman": "钢铁侠面罩"}.get(cur_av, cur_av)
        return {
            "ok": True,
            "assistant_name": cur_name,
            "assistant_avatar": cur_av,
            "message": f"已更新：当前助手名称为「{cur_name}」，形象为「{av_label}」。",
        }

    def generate_html_page(self, title: str, requirement: str, open_in_browser: bool = True, *, offline: bool = False) -> dict[str, Any]:
        """调用当前文字推理通道生成完整单文件 HTML 页面，保存到 data/exports/ 并可选在浏览器打开。"""
        self._refresh_env()
        safe_title = (title or "自定义页面").strip()[:40]
        prompt = (
            "请你作为资深前端设计师，根据以下需求生成一个**完整、美观、可直接双击在浏览器运行的单文件 HTML5 页面**。\n"
            "要求：\n"
            "1. 必须包含完整的 <!DOCTYPE html><html>...</html>，所有 CSS 和 JS 内联在同一文件内，不依赖外部不可访问的 CDN；\n"
            "2. 界面美观现代、留白舒适、适配电脑桌面与平板，中文清晰，交互完整可用；\n"
            "3. 只输出纯 HTML 代码本身，不要在前后附加多余解释文字。\n\n"
            f"页面标题：{safe_title}\n"
            f"具体需求：{requirement}\n"
        )
        raw_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        api_key = raw_api_key if is_valid_api_key(raw_api_key) else ""
        raw_or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        or_key = raw_or_key if is_valid_api_key(raw_or_key) else ""
        raw_custom_key = os.getenv("CUSTOM_OPENAI_API_KEY", "").strip()
        custom_key = raw_custom_key if is_valid_api_key(raw_custom_key) else ""
        text_provider = os.getenv("JARVIS_TEXT_PROVIDER", "gemini").strip().lower()

        custom_url = os.getenv("CUSTOM_OPENAI_BASE_URL", "").strip()
        local_only = offline or self.offline_mode
        if not local_only:
            prompt = redact_pii(prompt, enabled=self.router.redact_enabled)
        try:
            if local_only:
                raw = self._call_ollama_gemma4(prompt, "", [])
            elif text_provider == "custom":
                if not custom_url:
                    return {"ok": False, "error": "请先填写自定义接口地址。"}
                raw = self._call_custom_openai_api(prompt, "", [], custom_url, custom_key)
            elif text_provider == "magpie":
                raw = self._call_magpie_api(prompt, "", [])
            elif text_provider == "openrouter" and or_key:
                raw = self._call_openrouter_api(prompt, "", [], or_key)
            elif api_key:
                raw = self._call_gemini_api(prompt, "", [], False)
            else:
                raw = ""
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

        # 从 Markdown 代码块中提取纯 HTML
        m = re.search(r"```(?:html)?\s*(<!DOCTYPE html[\s\S]*?</html>|<html[\s\S]*?</html>)\s*```", raw, re.IGNORECASE)
        html_code = m.group(1).strip() if m else raw.strip()
        if "<html" not in html_code.lower():
            # 兜底包装成精美 HTML 页面，绝不返回空文件
            import html as _html
            body_txt = _html.escape(html_code or requirement)
            html_code = (
                "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='UTF-8'>"
                f"<title>{_html.escape(safe_title)}</title>"
                "<style>body{font-family:'Microsoft YaHei UI',sans-serif;max-width:820px;margin:48px auto;padding:24px;line-height:1.8;background:#f6f5f1;color:#18181b;}"
                ".card{background:#fff;border-radius:16px;padding:28px 32px;box-shadow:0 10px 30px rgba(0,0,0,.06);white-space:pre-wrap;}</style></head>"
                f"<body><div class='card'><h1>{_html.escape(safe_title)}</h1><div>{body_txt}</div></div></body></html>"
            )

        export_dir = self.base_root / "data" / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        slug = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff-]+", "_", safe_title)[:28] or "page"
        filename = f"{stamp}_{slug}_{uuid.uuid4().hex[:8]}.html"
        out_path = export_dir / filename
        out_path.write_text(html_code, encoding="utf-8")

        if open_in_browser and self.router.root_dir is None:
            try:
                self.actions.open_target(str(out_path))
            except Exception:
                pass

        return {
            "ok": True,
            "title": safe_title,
            "filename": filename,
            "path": str(out_path),
            "preview_url": f"/exports/{filename}",
            "message": f"已生成 HTML 页面「{safe_title}」并保存至 {out_path}",
        }

    def _call_custom_openai_api(
        self,
        query: str,
        hot_ctx: str,
        evidence: list[dict[str, Any]],
        base_url: str,
        api_key: str,
    ) -> str:
        """通用 OpenAI 兼容接口（支持 DeepSeek / 火山豆包 / 通义千问 / 硅基流动 / 本地 Ollama 等）。"""
        import httpx

        local_endpoint = _is_loopback_url(base_url)
        url = base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        model_id = os.getenv("CUSTOM_OPENAI_MODEL", "").strip() or "deepseek-chat"
        system_instruction = self._build_system_instruction(hot_ctx, max_ctx_chars=12000)
        evidence_block = json.dumps(evidence, ensure_ascii=False, indent=2)
        user_prompt = f"用户问题：{query}\n\n本地检索并回源校验后的证据：\n{evidence_block}"

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            resp = httpx.post(url, headers=headers, json=payload, timeout=60.0, trust_env=not local_endpoint)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            text = ""
            if choices:
                text = str(((choices[0].get("message") or {}).get("content")) or "").strip()
            usage = data.get("usage") or {}
            usage_tracker.record_text_call(
                model=f"custom:{model_id}",
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
                cached_tokens=0,
                total_tokens=int(usage.get("total_tokens") or 0),
                note=query,
            )
            if text:
                return text
        except Exception as exc:
            if not local_endpoint and is_valid_api_key(os.getenv("GEMINI_API_KEY")):
                try:
                    return self._call_gemini_api(query, hot_ctx, evidence, False)
                except Exception:
                    pass
            if evidence:
                lines = [f"「{e['citation']}」{e['text']}" for e in evidence[:3]]
                return f"（自定义接口暂不可用：{str(exc)[:100]}，已直接呈现本地回源原文）\n" + "\n".join(lines)
            raise RuntimeError(f"自定义 OpenAI 接口调用失败：{exc}")
        if evidence:
            lines = [f"「{e['citation']}」{e['text']}" for e in evidence[:3]]
            return "（自定义接口返回内容为空，已直接呈现本地回源原文）\n" + "\n".join(lines)
        return "（自定义接口未返回有效文字内容，请检查模型配置。）"

    def _call_openrouter_api(
        self,
        query: str,
        hot_ctx: str,
        evidence: list[dict[str, Any]],
        api_key: str,
    ) -> str:
        """通过 OpenRouter（OpenAI 兼容接口）调用 Claude / GPT / DeepSeek / Gemini / Qwen 等任意模型。"""
        import httpx

        model_id = os.getenv("OPENROUTER_MODEL", "").strip() or "anthropic/claude-3.5-sonnet"
        system_instruction = self._build_system_instruction(hot_ctx, max_ctx_chars=12000)
        evidence_block = json.dumps(evidence, ensure_ascii=False, indent=2)
        user_prompt = f"用户问题：{query}\n\n本地检索并回源校验后的证据：\n{evidence_block}"

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://127.0.0.1:8765",
            "X-Title": "Echo Personal SLP Assistant",
        }
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            resp = httpx.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=60.0,
            )
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            text = ""
            if choices:
                text = str(((choices[0].get("message") or {}).get("content")) or "").strip()
            usage = data.get("usage") or {}
            usage_tracker.record_text_call(
                model=f"or:{model_id}",
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
                cached_tokens=0,
                total_tokens=int(usage.get("total_tokens") or 0),
                note=query,
            )
            if text:
                return text
        except Exception as exc:
            # 若配了 Gemini Key 则平滑回退，否则返回本地回源原文
            if os.getenv("GEMINI_API_KEY", "").strip():
                try:
                    return self._call_gemini_api(query, hot_ctx, evidence, False)
                except Exception:
                    pass
            if evidence:
                lines = [f"「{e['citation']}」{e['text']}" for e in evidence[:3]]
                return f"（OpenRouter 调用暂不可用：{str(exc)[:100]}，已直接呈现本地回源原文）\n" + "\n".join(lines)
            raise RuntimeError(f"OpenRouter 调用失败：{exc}")
        if evidence:
            lines = [f"「{e['citation']}」{e['text']}" for e in evidence[:3]]
            return "（OpenRouter 模型返回内容为空，已直接呈现本地回源原文）\n" + "\n".join(lines)
        return "（OpenRouter 模型未返回有效文字内容，请检查模型状态。）"

    def _call_gemini_api(
        self,
        query: str,
        hot_ctx: str,
        evidence: list[dict[str, Any]],
        use_deep_model: bool,
    ) -> str:
        from google import genai
        from google.genai import types

        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not is_valid_api_key(api_key):
            raise RuntimeError("未配置有效的 GEMINI_API_KEY。")

        primary = os.getenv("JARVIS_REASONING_MODEL", "").strip() or (
            "gemini-4-helium" if use_deep_model else "gemini-3.5-flash-lite"
        )
        candidates = list(
            dict.fromkeys(
                [
                    primary,
                    "gemini-3.5-flash-lite",
                    "gemini-3.1-flash-lite",
                    "gemini-3-flash-preview",
                    "gemini-4-helium",
                ]
            )
        )

        system_instruction = self._build_system_instruction(hot_ctx, max_ctx_chars=0)
        evidence_block = json.dumps(evidence, ensure_ascii=False, indent=2)
        user_prompt = f"用户问题：{query}\n\n本地检索并回源校验后的证据：\n{evidence_block}"

        last_err: Exception | None = None
        fatal_auth_tokens = ("API_KEY_INVALID", "API_KEY_EXPIRED", "PERMISSION_DENIED", "401", "403")
        with genai.Client(api_key=api_key, http_options={"api_version": "v1beta", "timeout": 45000}) as client:
            for model_id in candidates:
                try:
                    resp = client.models.generate_content(
                        model=model_id,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                        ),
                    )
                    if resp.text:
                        um = getattr(resp, "usage_metadata", None)
                        usage_tracker.record_text_call(
                            model=model_id,
                            prompt_tokens=int(getattr(um, "prompt_token_count", 0) or 0) if um else 0,
                            output_tokens=int(getattr(um, "candidates_token_count", 0) or 0) if um else 0,
                            cached_tokens=int(getattr(um, "cached_content_token_count", 0) or 0) if um else 0,
                            total_tokens=int(getattr(um, "total_token_count", 0) or 0) if um else 0,
                            note=query,
                        )
                        return resp.text
                except Exception as exc:
                    last_err = exc
                    if any(tok in str(exc).upper() for tok in fatal_auth_tokens):
                        break
                    continue

        # 若全部云端模型暂不可用，优雅降级直接返回本地回源核验原文（不报 500 崩溃）
        if evidence:
            lines = [f"「{e['citation']}」{e['text']}" for e in evidence[:3]]
            return "（云端模型暂忙，已直接为你返回本地回源校验原文）\n" + "\n".join(lines)
        raise RuntimeError("云端模型暂不可用，请检查密钥、模型名称和配额。") from last_err

    def _call_ollama_gemma4(
        self,
        query: str,
        hot_ctx: str,
        evidence: list[dict[str, Any]],
    ) -> str:
        """纯离线兜底模式：先卸载 Reranker 释放 RTX 3050 显存，再调用本地 Ollama Gemma 4 E4B。"""
        import httpx

        self.router.reranker.unload()
        base_url = os.getenv("OLLAMA_BASE_URL", "").strip() or "http://127.0.0.1:11434"
        try:
            endpoint = urlparse(base_url)
            if endpoint.scheme not in ("http", "https") or endpoint.hostname not in ("localhost", "127.0.0.1", "::1"):
                return "离线模式仅支持本机 Ollama 地址，请检查 OLLAMA_BASE_URL。"
        except ValueError:
            return "Ollama 地址格式无效，请检查 OLLAMA_BASE_URL。"
        model_id = self.settings["models"]["reasoning"]["offline_fallback"]
        prompt = (
            f"热上下文（截取）：\n{hot_ctx[:4000]}\n\n"
            f"本地证据：\n{json.dumps(evidence, ensure_ascii=False)}\n\n"
            f"请用简短中文回答并标注出处：{query}"
        )
        try:
            r = httpx.post(
                f"{base_url.rstrip('/')}/api/generate",
                json={"model": model_id, "prompt": prompt, "stream": False, "keep_alive": 0},
                timeout=120.0, trust_env=False,
            )
            r.raise_for_status()
            txt = str(r.json().get("response") or "").strip()
            if txt:
                return txt
        except Exception as exc:
            if evidence:
                lines = [f"「{e['citation']}」{e['text']}" for e in evidence[:3]]
                return f"（本地离线 Ollama 服务未就绪：{str(exc)[:100]}，已直接呈现本地回源原文）\n" + "\n".join(lines)
            return f"本地离线推理服务（Ollama: {base_url}）暂未启动或模型 `{model_id}` 未拉取：{exc}"
        if evidence:
            lines = [f"「{e['citation']}」{e['text']}" for e in evidence[:3]]
            return "（本地离线模型返回为空，已直接呈现本地回源原文）\n" + "\n".join(lines)
        return "本地离线模型未返回有效回答。"
