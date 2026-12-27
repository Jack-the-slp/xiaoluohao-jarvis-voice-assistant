"""贾维斯可控动作执行层：日常安全操作直接执行，文件整理等写操作经二次确认卡片后落盘。"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import urllib.parse
import uuid
import webbrowser
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from src.common.config import PROJECT_ROOT

TZ_SHANGHAI = timezone(timedelta(hours=8))

# 常见 Windows 日常应用白名单（支持中文口语别名）
_APP_ALIASES: dict[str, list[str]] = {
    "记事本": ["notepad.exe"],
    "notepad": ["notepad.exe"],
    "计算器": ["calc.exe"],
    "calc": ["calc.exe"],
    "画图": ["mspaint.exe"],
    "资源管理器": ["explorer.exe"],
    "文件管理器": ["explorer.exe"],
    "explorer": ["explorer.exe"],
    "浏览器": ["cmd", "/c", "start", "", "https://www.baidu.com"],
    "chrome": ["cmd", "/c", "start", "", "chrome"],
    "edge": ["cmd", "/c", "start", "", "msedge"],
    "设置": ["cmd", "/c", "start", "", "ms-settings:"],
}

# 禁止通过 open_target 无确认直接执行的脚本/可执行后缀
_BLOCKED_EXEC_EXTS = frozenset(
    {
        ".exe", ".bat", ".cmd", ".ps1", ".vbs", ".vbe", ".js", ".jse",
        ".wsf", ".wsh", ".msi", ".msp", ".scr", ".com", ".pif", ".hta",
        ".reg", ".dll", ".cpl", ".jar", ".lnk",
    }
)

_FILE_CATEGORY_MAP: dict[str, str] = {
    ".pdf": "文档_PDF",
    ".doc": "文档_Office",
    ".docx": "文档_Office",
    ".xls": "表格_Office",
    ".xlsx": "表格_Office",
    ".ppt": "演示_Office",
    ".pptx": "演示_Office",
    ".txt": "纯文本",
    ".md": "纯文本",
    ".csv": "表格_Office",
    ".json": "数据文件",
    ".jsonl": "数据文件",
    ".png": "图片",
    ".jpg": "图片",
    ".jpeg": "图片",
    ".webp": "图片",
    ".gif": "图片",
    ".svg": "图片",
    ".mp4": "音视频",
    ".mov": "音视频",
    ".mp3": "音视频",
    ".wav": "音视频",
    ".zip": "压缩包",
    ".rar": "压缩包",
    ".7z": "压缩包",
}


def _now_iso() -> str:
    return datetime.now(TZ_SHANGHAI).isoformat(timespec="seconds")


class JarvisActionExecutor:
    """统一管理待办、笔记、网页搜索、打开应用/文件夹与待确认文件整理动作。"""

    def __init__(self, project_root: Path | None = None) -> None:
        self.root = (project_root or PROJECT_ROOT).resolve()
        self.raw_readonly_dir = (self.root / "data" / "raw_readonly").resolve()
        self.todos_path = self.root / "data" / "todos.json"
        self.notes_dir = self.root / "data" / "notes"
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        self.todos_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._pending_actions: dict[str, dict[str, Any]] = {}

    # ---------------- 待办管理 ----------------

    def _read_todos_unlocked(self) -> list[dict[str, Any]]:
        if not self.todos_path.exists():
            return []
        try:
            data = json.loads(self.todos_path.read_text(encoding="utf-8", errors="replace"))
            return [x for x in data if isinstance(x, dict)] if isinstance(data, list) else []
        except Exception:
            return []

    def _save_todos_unlocked(self, items: list[dict[str, Any]]) -> None:
        self.todos_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.todos_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(items, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(self.todos_path)

    def list_todos(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._read_todos_unlocked()

    def add_todo(self, content: str, due_time: str = "") -> dict[str, Any]:
        clean = (content or "").strip()
        if not clean:
            return {"ok": False, "error": "待办内容不能为空"}
        todo = {
            "id": f"td_{uuid.uuid4().hex[:8]}",
            "content": clean,
            "due_time": (due_time or "").strip(),
            "done": False,
            "created_at": _now_iso(),
        }
        with self._lock:
            items = self._read_todos_unlocked()
            items.insert(0, todo)
            self._save_todos_unlocked(items)
        return {"ok": True, "todo": todo, "message": f"已记下待办：{clean}"}

    def toggle_todo(self, todo_id: str, done: bool | None = None) -> dict[str, Any]:
        with self._lock:
            items = self._read_todos_unlocked()
            for item in items:
                if item.get("id") == todo_id:
                    item["done"] = (not item.get("done", False)) if done is None else bool(done)
                    self._save_todos_unlocked(items)
                    return {"ok": True, "todo": dict(item)}
        return {"ok": False, "error": f"未找到待办：{todo_id}"}

    def delete_todo(self, todo_id: str) -> dict[str, Any]:
        with self._lock:
            items = self._read_todos_unlocked()
            new_items = [i for i in items if i.get("id") != todo_id]
            if len(new_items) == len(items):
                return {"ok": False, "error": f"未找到待办：{todo_id}"}
            self._save_todos_unlocked(new_items)
        return {"ok": True, "deleted": todo_id}

    # ---------------- 笔记保存 ----------------

    def save_note(self, title: str, content: str) -> dict[str, Any]:
        safe_title = re.sub(r'[\\/:*?"<>|]+', "_", (title or "随手笔记").strip())[:50] or "随手笔记"
        stamp = datetime.now(TZ_SHANGHAI).strftime("%Y%m%d_%H%M%S")
        file_path = self.notes_dir / f"{stamp}_{safe_title}.md"
        body = f"# {title or safe_title}\n\n> 记录时间：{_now_iso()}\n\n{(content or '').strip()}\n"
        file_path.write_text(body, encoding="utf-8")
        return {
            "ok": True,
            "path": str(file_path),
            "filename": file_path.name,
            "message": f"已保存笔记到 {file_path.name}",
        }

    # ---------------- 网页搜索 ----------------

    def search_web(self, query: str, open_in_browser: bool = False, max_results: int = 5) -> dict[str, Any]:
        q = (query or "").strip()
        if not q:
            return {"ok": False, "error": "搜索关键词不能为空", "results": []}

        encoded = urllib.parse.quote(q)
        search_url = f"https://www.bing.com/search?q={encoded}"
        results: list[dict[str, str]] = []

        try:
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                )
            }
            resp = httpx.get(
                f"https://www.bing.com/search?format=rss&setlang=zh-Hans&mkt=zh-CN&q={encoded}",
                headers=headers,
                timeout=8.0,
                follow_redirects=True,
            )
            if resp.status_code == 200 and "<item>" in resp.text:
                import xml.etree.ElementTree as ET

                root = ET.fromstring(resp.text)
                for item in root.findall(".//item")[:max_results]:
                    title_el = item.find("title")
                    link_el = item.find("link")
                    desc_el = item.find("description")
                    url_val = (link_el.text or "").strip() if link_el is not None else ""
                    if not url_val.lower().startswith(("http://", "https://")):
                        continue
                    results.append(
                        {
                            "title": (title_el.text or "").strip() if title_el is not None else "",
                            "url": url_val,
                            "snippet": (desc_el.text or "").strip() if desc_el is not None else "",
                        }
                    )
        except Exception:
            pass

        if open_in_browser:
            try:
                webbrowser.open(search_url)
            except Exception:
                pass

        return {
            "ok": True,
            "query": q,
            "search_url": search_url,
            "opened_browser": open_in_browser,
            "results": results,
            "message": (
                f"已为你搜索“{q}”，找到 {len(results)} 条结果。"
                if results
                else f"已生成“{q}”的搜索链接" + ("并在浏览器中打开。" if open_in_browser else "。")
            ),
        }

    # ---------------- 打开网页 / 文件夹 / 日常软件 ----------------

    def open_target(self, target: str) -> dict[str, Any]:
        raw = (target or "").strip()
        if not raw:
            return {"ok": False, "error": "目标不能为空"}

        lower = raw.lower()
        # 1) 网页链接（仅限 http/https）
        if lower.startswith(("http://", "https://")):
            webbrowser.open(raw)
            return {"ok": True, "kind": "url", "target": raw, "message": f"已在浏览器打开：{raw}"}

        # 2) 常见软件别名
        if lower in _APP_ALIASES:
            cmd = _APP_ALIASES[lower]
            subprocess.Popen(cmd, shell=False)
            return {"ok": True, "kind": "app", "target": raw, "message": f"已启动：{raw}"}

        # 3) 本机存在的文件夹或安全文档文件（拦截可执行程序与脚本）
        path = Path(raw).expanduser()
        if path.exists():
            resolved = path.resolve()
            if resolved.is_file() and resolved.suffix.lower() in _BLOCKED_EXEC_EXTS:
                return {
                    "ok": False,
                    "error": f"出于安全保护，禁止直接执行脚本或程序文件（{resolved.suffix}）：{resolved.name}",
                }
            os.startfile(str(resolved))  # type: ignore[attr-defined]
            return {"ok": True, "kind": "path", "target": str(resolved), "message": f"已打开：{resolved}"}

        # 4) 常见网站简称
        shortcuts = {
            "百度": "https://www.baidu.com",
            "必应": "https://www.bing.com",
            "知乎": "https://www.zhihu.com",
            "b站": "https://www.bilibili.com",
            "哔哩哔哩": "https://www.bilibili.com",
            "小红书": "https://www.xiaohongshu.com",
            "微信公众号": "https://mp.weixin.qq.com",
            "google": "https://www.google.com",
        }
        if lower in shortcuts:
            url = shortcuts[lower]
            webbrowser.open(url)
            return {"ok": True, "kind": "url", "target": url, "message": f"已打开 {raw}（{url}）"}

        return {"ok": False, "error": f"未识别的应用或不存在的路径：{raw}"}

    # ---------------- 文件整理（先生成预演提案，二次确认后执行） ----------------

    def _is_protected_path(self, target: Path) -> bool:
        try:
            resolved = target.resolve()
        except Exception:
            return True

        # 严禁整理磁盘根目录（如 C:\ 或 D:\）或用户主目录本身
        if resolved.parent == resolved:
            return True
        try:
            if resolved == Path.home().resolve():
                return True
        except Exception:
            pass

        # 保护项目自身目录（含 .env、src、data/raw_readonly 等）以及共享 AI-Context 目录
        protected_trees = [
            self.root,
            self.raw_readonly_dir,
            Path("C:/Windows"),
            Path("C:/Program Files"),
            Path("C:/Program Files (x86)"),
            Path("C:/ProgramData"),
            Path.home() / "AI-Context",
        ]
        for pt in protected_trees:
            try:
                rp = pt.resolve()
                if resolved == rp or resolved.is_relative_to(rp) or rp.is_relative_to(resolved):
                    return True
            except Exception:
                continue
        return False

    def propose_organize_directory(self, directory: str, strategy: str = "by_type") -> dict[str, Any]:
        """扫描指定目录（不递归破坏子项目），生成可审阅的文件归类计划，等待用户点击确认。"""
        dir_path = Path(directory).expanduser()
        if not dir_path.exists() or not dir_path.is_dir():
            return {"ok": False, "error": f"目录不存在或不是文件夹：{directory}"}
        if self._is_protected_path(dir_path):
            return {"ok": False, "error": "该目录受项目/只读/系统安全保护，禁止整理。"}

        plan: list[dict[str, str]] = []
        for entry in sorted(dir_path.iterdir()):
            if not entry.is_file():
                continue
            if entry.name.startswith("."):
                continue
            if strategy == "by_month":
                mtime = datetime.fromtimestamp(entry.stat().st_mtime, TZ_SHANGHAI)
                bucket = mtime.strftime("%Y-%m")
            else:
                bucket = _FILE_CATEGORY_MAP.get(entry.suffix.lower(), "其他文件")
            dest = dir_path / bucket / entry.name
            plan.append({"src": str(entry), "dest": str(dest), "bucket": bucket, "name": entry.name})

        if not plan:
            return {"ok": True, "needs_confirmation": False, "message": f"目录 {dir_path} 下没有需要整理的散落文件。"}

        action_id = f"act_{uuid.uuid4().hex[:8]}"
        proposal = {
            "action_id": action_id,
            "action_type": "organize_directory",
            "status": "pending",
            "title": f"整理文件夹：{dir_path.name}",
            "directory": str(dir_path),
            "strategy": strategy,
            "file_count": len(plan),
            "preview": plan[:12],
            "full_plan": plan,
            "created_at": _now_iso(),
            "summary": f"计划将 {len(plan)} 个文件按{'月份' if strategy == 'by_month' else '类型'}归类到子文件夹（不删除任何文件）。",
        }
        with self._lock:
            self._pending_actions[action_id] = proposal
        return {
            "ok": True,
            "needs_confirmation": True,
            "proposal": {k: v for k, v in proposal.items() if k != "full_plan"},
            "message": proposal["summary"] + " 请在界面卡片中点击「确认执行」。",
        }

    def propose_generic_action(self, action_type: str, target: str, content: str) -> dict[str, Any]:
        action_id = f"act_{uuid.uuid4().hex[:8]}"
        proposal = {
            "action_id": action_id,
            "action_type": action_type,
            "status": "pending",
            "title": f"待确认动作：{action_type}",
            "target": target,
            "content": content,
            "created_at": _now_iso(),
            "summary": f"目标：{target}｜内容：{content[:120]}",
        }
        with self._lock:
            self._pending_actions[action_id] = proposal
        return {
            "ok": True,
            "needs_confirmation": True,
            "proposal": dict(proposal),
            "message": "已生成待确认动作卡片，请你在界面确认。",
        }

    def list_pending_actions(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {k: v for k, v in p.items() if k != "full_plan"}
                for p in self._pending_actions.values()
                if p.get("status") == "pending"
            ]

    def confirm_action(self, action_id: str) -> dict[str, Any]:
        with self._lock:
            proposal = self._pending_actions.get(action_id)
            if not proposal:
                return {"ok": False, "error": f"未找到待确认动作：{action_id}"}
            if proposal.get("status") != "pending":
                return {"ok": False, "error": f"动作已处理（当前状态：{proposal.get('status')}）"}
            proposal["status"] = "executing"

        atype = proposal["action_type"]
        if atype == "organize_directory":
            moved = 0
            skipped = 0
            errors: list[str] = []
            for step in proposal.get("full_plan", []):
                src = Path(step["src"])
                dest = Path(step["dest"])
                try:
                    if not src.exists():
                        skipped += 1
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.exists():
                        dest = dest.with_stem(f"{dest.stem}_{uuid.uuid4().hex[:4]}")
                    shutil.move(str(src), str(dest))
                    moved += 1
                except Exception as exc:
                    errors.append(f"{src.name}: {exc}")
            with self._lock:
                proposal["status"] = "executed"
            return {
                "ok": True,
                "action_id": action_id,
                "moved": moved,
                "skipped": skipped,
                "errors": errors,
                "message": f"整理完成：成功归类 {moved} 个文件" + (f"，跳过 {skipped} 个" if skipped else "") + "。",
            }

        if atype == "save_note":
            res = self.save_note(proposal.get("target", "随手笔记"), proposal.get("content", ""))
            with self._lock:
                proposal["status"] = "executed"
            return {**res, "action_id": action_id}

        with self._lock:
            proposal["status"] = "confirmed"
        return {
            "ok": True,
            "action_id": action_id,
            "message": f"已确认提案（{atype} → {proposal.get('target', '')}）。内容已就绪。",
        }

    def cancel_action(self, action_id: str) -> dict[str, Any]:
        with self._lock:
            proposal = self._pending_actions.get(action_id)
            if not proposal:
                return {"ok": False, "error": f"未找到待确认动作：{action_id}"}
            if proposal.get("status") not in ("pending",):
                return {"ok": False, "error": f"动作已处理（当前状态：{proposal.get('status')}）"}
            proposal["status"] = "cancelled"
        return {"ok": True, "action_id": action_id, "message": "已取消该操作。"}
