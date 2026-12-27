"""小螺号-贾维斯 长期记忆存储模块（纯本地 Markdown + 智能去重 + 尾部永不截断 + 跨重连对话衔接）。"""

from __future__ import annotations

import re
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.common.chat_history import load_recent_qa_turns
from src.common.config import PROJECT_ROOT
from src.common.privacy import redact_pii

TZ_SHANGHAI = timezone(timedelta(hours=8))
MEMORY_DIR = PROJECT_ROOT / "data" / "memory"
USER_MEMORY_PATH = MEMORY_DIR / "user_memory.md"
SHARED_MEMORY_PATH = MEMORY_DIR / "shared_memory.md"

DYNAMIC_SECTION_HEADER = "## 4. 对话中新增的长期记忆"
_MEMORY_LOCK = threading.Lock()

DEFAULT_USER_MEMORY = """# 小螺号-贾维斯 长期个人记忆档案

## 1. 用户画像与核心工作
- **常用领域**：（可在右上角「🧠 记忆」中填写你的职业、关注领域与日常工作内容）
- **称呼与身份**：（暂未单独设定称呼——你可以随时对我说「记住，以后叫我XX」或点击右上角「🧠 记忆」直接填写）

## 2. 本地已接入的个人资料库（助手可直接检索）
- 支持通过左侧「+ 导入资料」导入 PDF / Word / Markdown / HTML / TXT / CSV / JSON / Obsidian 笔记库 / 聊天记录导出包等，切块索引后即可语音或文字检索并溯源出处。

## 3. 长期协作偏好
- 默认使用**简体中文**回复，表达简洁专业、沉稳自然，不说空洞客套话。
- 默认采用**概要模式**（先给核心结论 + 3–5 条编号要点），用户追问某一点时自动切入**详细模式**展开讲透。
- 支持将任意回答一键排版为公众号手机端“呼吸感” HTML。

## 4. 对话中新增的长期记忆
"""

_SENSITIVE_PATTERNS = (
    "sk-",
    "aiza",
    "aq.a",
    "ghp_",
    "github_pat_",
    "xoxb-",
    "xoxp-",
    "bearer ",
    "eyjhbgci",
    "密码",
    "口令",
    "验证码",
    "api key",
    "apikey",
    "token",
    "secret",
    "身份证",
    "银行卡",
    "手机号",
)

_SENSITIVE_REGEXES = (
    # 中国大陆 11 位手机号（兼容紧邻中文字符，不依赖 \b）
    re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    # 18 位身份证号
    re.compile(r"(?<!\d)\d{6}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[0-9xX](?!\d)"),
    # 16-19 位银行卡号
    re.compile(r"(?<!\d)\d{16,19}(?!\d)"),
)

_MEMORY_TRIGGER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("称呼", re.compile(r"(?:以后|平时|直接)?(?:叫我|称呼我|喊我)(?:做|为)?\s*([^\s，。！？；,.!?]{1,12})")),
    ("明确记住", re.compile(r"(?:记住|请记住|帮我记住|别忘了|不要忘了|帮我记一下)[：:，,\s]*(.{4,80})")),
    ("长期偏好", re.compile(r"((?:我习惯|我喜欢|我偏好|以后都|今后都|默认都|不要再|尽量别|每次都)[^。！？!?\n]{2,70})")),
    ("当前项目", re.compile(r"((?:我最近在做|我现在在做|我近期在推进|我正在做|我的计划是|最近准备做)[^。！？!?\n]{2,70})")),
]


def _atomic_write_unlocked(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(path)


def _ensure_memory_file_unlocked() -> Path:
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    if not USER_MEMORY_PATH.exists():
        _atomic_write_unlocked(USER_MEMORY_PATH, DEFAULT_USER_MEMORY.strip() + "\n")
    return USER_MEMORY_PATH


def ensure_memory_file() -> Path:
    with _MEMORY_LOCK:
        return _ensure_memory_file_unlocked()


def read_user_memory() -> str:
    with _MEMORY_LOCK:
        path = _ensure_memory_file_unlocked()
        return path.read_text(encoding="utf-8", errors="replace")


def save_user_memory(content: str) -> dict[str, Any]:
    cleaned = (content or "").strip() + "\n"
    with _MEMORY_LOCK:
        path = _ensure_memory_file_unlocked()
        _atomic_write_unlocked(path, cleaned)
    return {
        "ok": True,
        "path": str(path),
        "chars": len(cleaned),
        "message": "已保存长期记忆档案。",
    }


def _normalize_fact(text: str) -> str:
    # 去掉时间前缀和标签前缀，再去除空白标点用于去重
    s = re.sub(r"^-\s*\(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}\)\s*", "", text.strip())
    s = re.sub(r"^\[[^\]]+\]\s*", "", s)
    s = re.sub(r"[\s，。！？；：、“”‘’,.!?;:\"'()（）\[\]【】-]", "", s)
    return s.lower()


def _is_sensitive(text: str) -> bool:
    raw = text or ""
    low = raw.lower()
    if any(k in low for k in _SENSITIVE_PATTERNS):
        return True
    return any(rx.search(raw) for rx in _SENSITIVE_REGEXES)


def _split_memory_sections(user_mem: str) -> tuple[str, list[str]]:
    if DYNAMIC_SECTION_HEADER not in user_mem:
        return user_mem.strip(), []
    head, tail = user_mem.split(DYNAMIC_SECTION_HEADER, 1)
    entries: list[str] = []
    for line in tail.splitlines():
        s = line.strip()
        if s.startswith("- "):
            entries.append(s)
    return head.strip(), entries


def append_memory_fact(fact: str, category: str = "") -> dict[str, Any]:
    text = (fact or "").replace("\r", " ").replace("\n", " ").strip()
    if not text:
        return {"ok": False, "error": "记忆内容不能为空"}
    if _is_sensitive(text):
        return {"ok": False, "skipped": True, "error": "已拦截疑似隐私/凭据内容，未写入长期记忆"}

    norm_new = _normalize_fact(text)
    if not norm_new:
        return {"ok": False, "error": "记忆内容无效"}

    with _MEMORY_LOCK:
        path = _ensure_memory_file_unlocked()
        current = path.read_text(encoding="utf-8", errors="replace").rstrip()
        _, existing_entries = _split_memory_sections(current)

        for item in existing_entries:
            norm_old = _normalize_fact(item)
            if norm_old and (norm_new == norm_old or (len(norm_new) >= 6 and norm_new in norm_old)):
                return {
                    "ok": True,
                    "skipped": True,
                    "path": str(path),
                    "entry": item,
                    "message": f"已有相似记忆：{text}",
                }

        stamp = datetime.now(TZ_SHANGHAI).strftime("%Y-%m-%d %H:%M")
        tag = f"[{category.strip()}] " if category and category.strip() else ""
        entry = f"- ({stamp}) {tag}{text}"
        if DYNAMIC_SECTION_HEADER not in current:
            current += f"\n\n{DYNAMIC_SECTION_HEADER}"
        updated = current + "\n" + entry + "\n"
        _atomic_write_unlocked(path, updated)

    return {
        "ok": True,
        "skipped": False,
        "path": str(path),
        "entry": entry,
        "message": f"已记住：{text}",
    }


def auto_extract_memory_from_turn(user_text: str, assistant_text: str = "") -> list[dict[str, Any]]:
    """零额外 API 开销：从用户自然表达中自动提炼持久性偏好、称呼、项目与明确提醒。"""
    del assistant_text
    raw = (user_text or "").strip()
    if len(raw) < 6 or _is_sensitive(raw):
        return []
    # 纯疑问句通常是查询，不自动当成长期事实写入
    if raw.endswith("?") or raw.endswith("？"):
        return []

    saved: list[dict[str, Any]] = []
    seen_norms: set[str] = set()
    for label, pattern in _MEMORY_TRIGGER_PATTERNS:
        for m in pattern.finditer(raw):
            if label in ("称呼", "明确记住") and re.search(
                r"(?:不要|不用|别|不许|不能|不准|禁止|无需|不想让你|不)(?:再|继续|给我|去|总是)*\s*$",
                raw[:m.start()],
            ):
                continue
            captured = m.group(1).strip(" ，。！？；:,.!?")
            if label == "称呼":
                if len(captured) < 1 or captured in ("什么", "啥", "谁", "名字"):
                    continue
                fact = f"以后称呼用户为「{captured}」"
            else:
                if len(captured) < 4:
                    continue
                fact = captured
            if _is_sensitive(fact):
                continue
            norm = _normalize_fact(fact)
            if not norm or norm in seen_norms:
                continue
            seen_norms.add(norm)
            res = append_memory_fact(fact, category=f"自动记忆·{label}")
            if res.get("ok") and not res.get("skipped"):
                saved.append(res)
    return saved


def _score_entry_relevance(entry: str, query: str) -> int:
    q = (query or "").strip().lower()
    if not q:
        return 0
    e = entry.lower()
    tokens = set(re.findall(r"[a-z0-9]{2,}", q))
    zh_seq = "".join(re.findall(r"[\u4e00-\u9fff]+", q))
    for i in range(max(0, len(zh_seq) - 1)):
        tokens.add(zh_seq[i : i + 2])
    if not tokens:
        return 0
    return sum(1 for tok in tokens if tok in e)


def build_memory_prompt_block(
    query: str = "",
    max_chars: int = 4200,
    include_recent_dialogue: bool = True,
    redact_enabled: bool = True,
) -> str:
    """构建永不截断最新记忆的长期记忆提示块，支持按问题相关性召回、对话衔接与出境 PII 脱敏。"""
    parts: list[str] = []
    user_mem = read_user_memory().strip()
    if user_mem:
        static_head, dynamic_entries = _split_memory_sections(user_mem)
        if static_head:
            parts.append(static_head[:1500])

        if dynamic_entries:
            recent_entries = dynamic_entries[-20:]
            selected_set = set(recent_entries)
            older_entries = dynamic_entries[:-20]
            recalled_entries: list[str] = []
            if query and older_entries:
                scored = [
                    (_score_entry_relevance(item, query), idx, item)
                    for idx, item in enumerate(older_entries)
                ]
                scored = [x for x in scored if x[0] > 0]
                scored.sort(key=lambda x: (-x[0], -x[1]))
                for _, _, item in scored[:6]:
                    if item not in selected_set:
                        recalled_entries.append(item)
                        selected_set.add(item)

            block_lines = [DYNAMIC_SECTION_HEADER]
            if recalled_entries:
                block_lines.append("（与当前问题相关的历史记忆）")
                block_lines.extend(recalled_entries)
            block_lines.append("（最新长期记忆，务必牢记）")
            block_lines.extend(recent_entries)
            parts.append("\n".join(block_lines))

    if SHARED_MEMORY_PATH.exists():
        try:
            shared = SHARED_MEMORY_PATH.read_text(encoding="utf-8", errors="replace").strip()
            if shared:
                parts.append("【本机共享长期约定（只读参考）】\n" + shared[:600])
        except Exception:
            pass

    if include_recent_dialogue:
        try:
            recent_turns = load_recent_qa_turns(max_turns=8)
            if recent_turns:
                dlg_lines = ["【最近对话上下文（跨语音重连/文字共享，请自然衔接刚刚聊过的内容）】"]
                for turn in recent_turns:
                    dlg_lines.append(f"- 用户：{turn['query']}")
                    dlg_lines.append(f"  助手：{turn['answer'][:220]}")
                parts.append("\n".join(dlg_lines))
        except Exception:
            pass

    merged = "\n\n".join(parts).strip()
    if len(merged) > max_chars:
        merged = merged[:900] + "\n...\n" + merged[-(max_chars - 920) :]
    block = (
        "\n\n【用户长期记忆与身份档案（你认识这位用户，务必牢记以下已确认背景与最近对话，严禁编造未记录的隐私）】\n"
        + merged
        + "\n"
    )
    return redact_pii(block, enabled=redact_enabled)
