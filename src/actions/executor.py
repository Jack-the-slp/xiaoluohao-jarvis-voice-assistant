"""贾维斯可控动作执行层：日常安全操作直接执行，文件整理等写操作经二次确认卡片后落盘。"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.parse
import uuid
import webbrowser
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from src.common.config import PROJECT_ROOT, resolve_path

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
        self._pending_actions: dict[str, dict[str, Any]] = {}

    # ---------------- 待办管理 ----------------

    def list_todos(self) -> list[dict[str, Any]]:
        if not self.todos_path.exists():
            return []
        try:
            data = json.loads(self.todos_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_todos(self, items: list[dict[str, Any]]) -> None:
        self.todos_path.write_text(
            json.dumps(items, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def add_todo(self, content: str, due_time: str = "") -> dict[str, Any]:
        clean = content.strip()
        if not clean:
            return {"ok": False, "error": "待办内容不能为空"}
        items = self.list_todos()
        todo = {
            "id": f"td_{uuid.uuid4().hex[:8]}",
            "content": clean,
            "due_time": due_time.strip(),
            "done": False,
            "created_at": _now_iso(),
        }
        items.insert(0, todo)
        self._save_todos(items)
        return {"ok": True, "todo": todo, "message": f"已记下待办：{clean}"}

    def toggle_todo(self, todo_id: str, done: bool | None = None) -> dict[str, Any]:
        items = self.list_todos()
        for item in items:
            if item.get("id") == todo_id:
                item["done"] = (not item.get("done", False)) if done is None else bool(done)
                self._save_todos(items)
                return {"ok": True, "todo": item}
        return {"ok": False, "error": f"未找到待办：{todo_id}"}

    def delete_todo(self, todo_id: str) -> dict[str, Any]:
        items = self.list_todos()
        new_items = [i for i in items if i.get("id") != todo_id]
        if len(new_items) == len(items):
            return {"ok": False, "error": f"未找到待办：{todo_id}"}
        self._save_todos(new_items)
        return {"ok": True, "deleted": todo_id}

    # ---------------- 笔记保存 ----------------

    def save_note(self, title: str, content: str) -> dict[str, Any]:
        safe_title = re.sub(r'[\\/:*?"<>|]+', "_", (title or "随手笔记").strip())[:50] or "随手笔记"
        stamp = datetime.now(TZ_SHANGHAI).strftime("%Y%m%d_%H%M%S")
        file_path = self.notes_dir / f"{stamp}_{safe_title}.md"
        body = f"# {title or safe_title}\n\n> 记录时间：{_now_iso()}\n\n{content.strip()}\n"
        file_path.write_text(body, encoding="utf-8")
        return {
            "ok": True,
            "path": str(file_path),
            "filename": file_path.name,
            "message": f"已保存笔记到 {file_path.name}",
        }

    # ---------------- 网页搜索 ----------------

    def search_web(self, query: str, open_in_browser: bool = False, max_results: int = 5) -> dict[str, Any]:
        q = query.strip()
        if not q:
            return {"ok": False, "error": "搜索关键词不能为空", "results": []}

        encoded = urllib.parse.quote(q)
        search_url = f"https://www.bing.com/search?q={encoded}"
        results: list[dict[str, str]] = []

        # 优先抓取轻量摘要（DuckDuckGo HTML / Bing RSS），失败时优雅降级为直接提供搜索链接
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
                    results.append(
                        {
                            "title": (title_el.text or "").strip() if title_el is not None else "",
                            "url": (link_el.text or "").strip() if link_el is not None else "",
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
        raw = target.strip()
        if not raw:
            return {"ok": False, "error": "目标不能为空"}

        lower = raw.lower()
        # 1) 网页链接
        if lower.startswith(("http://", "https://")):
            webbrowser.open(raw)
            return {"ok": True, "kind": "url", "target": raw, "message": f"已在浏览器打开：{raw}"}

        # 2) 常见软件别名
        if lower in _APP_ALIASES:
            cmd = _APP_ALIASES[lower]
            subprocess.Popen(cmd, shell=False)
            return {"ok": True, "kind": "app", "target": raw, "message": f"已启动：{raw}"}

        # 3) 本机存在的文件夹或文件
        path = Path(raw).expanduser()
        if path.exists():
            os.startfile(str(path))  # type: ignore[attr-defined]
            return {"ok": True, "kind": "path", "target": str(path), "message": f"已打开：{path}"}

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
        resolved = target.resolve()
        if str(resolved).lower().startswith(str(self.raw_readonly_dir).lower()):
            return True
        # 保护 Windows 系统目录
        sys_roots = [Path("C:/Windows"), Path("C:/Program Files"), Path("C:/Program Files (x86)")]
        for sr in sys_roots:
            try:
                if str(resolved).lower().startswith(str(sr.resolve()).lower()):
                    return True
            except Exception:
                pass
        return False

    def propose_organize_directory(self, directory: str, strategy: str = "by_type") -> dict[str, Any]:
        """扫描指定目录（不递归破坏子项目），生成可审阅的文件归类计划，等待用户点击确认。"""
        dir_path = Path(directory).expanduser()
        if not dir_path.exists() or not dir_path.is_dir():
            return {"ok": False, "error": f"目录不存在或不是文件夹：{directory}"}
        if self._is_protected_path(dir_path):
            return {"ok": False, "error": "该目录受只读/系统安全保护，禁止整理。"}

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
        self._pending_actions[action_id] = proposal
        return {
            "ok": True,
            "needs_confirmation": True,
            "proposal": proposal,
            "message": "已生成待确认动作卡片，请你在界面确认。",
        }

    def list_pending_actions(self) -> list[dict[str, Any]]:
        return [
            {k: v for k, v in p.items() if k != "full_plan"}
            for p in self._pending_actions.values()
            if p.get("status") == "pending"
        ]

    def confirm_action(self, action_id: str) -> dict[str, Any]:
        proposal = self._pending_actions.get(action_id)
        if not proposal:
            return {"ok": False, "error": f"未找到待确认动作：{action_id}"}
        if proposal.get("status") != "pending":
            return {"ok": False, "error": f"动作已处理（当前状态：{proposal.get('status')}）"}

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
            proposal["status"] = "executed"
            return {**res, "action_id": action_id}

        # 其他外部动作（如发消息草稿）：标记为已确认并复制到可手动发送状态
        proposal["status"] = "confirmed"
        return {
            "ok": True,
            "action_id": action_id,
            "message": f"已确认提案（{atype} → {proposal.get('target', '')}）。内容已就绪。",
        }

    def cancel_action(self, action_id: str) -> dict[str, Any]:
        proposal = self._pending_actions.get(action_id)
        if not proposal:
            return {"ok": False, "error": f"未找到待确认动作：{action_id}"}
        proposal["status"] = "cancelled"
        return {"ok": True, "action_id": action_id, "message": "已取消该操作。"}
