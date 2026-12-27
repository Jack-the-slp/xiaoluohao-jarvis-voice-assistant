"""Echo 全格式万能个人资料导入引擎。

支持格式（纯本地解析，不修改/不删除用户原件）：
1. 微信 / 答疑群聊天记录：.txt / .csv / .json / .jsonl（复用 wechat_importer 智能解析）
2. 公众号长文 / 网页文章 / 教材精读：.html / .htm / .md / .docx
3. PDF 手册与教学文档：.pdf（使用 pypdf 按页提取，自动带 [第X页] 锚点）
4. AI 对话历史导出：ChatGPT conversations.json 或导出 .zip 包、Claude/Gemini JSON/MD
5. 录音转写 / 个人笔记：.txt / .md / .docx / .pdf
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.daily_rebalance import run_rebalance
from src.common.config import PROJECT_ROOT, load_settings, load_sources, resolve_path
from src.data_pipeline.cleaner import is_noise
from src.data_pipeline.wechat_importer import (
    DEFAULT_INBOX_DIR as WECHAT_INBOX_DIR,
    _parse_ts,
    _read_text_auto,
    import_wechat_chat_export_root,
    parse_csv,
    parse_txt_or_md,
    parse_wechat_file,
)

TZ_SHANGHAI = timezone(timedelta(hours=8))


def _resolve_universal_inbox() -> Path:
    env_dir = (os.getenv("JARVIS_INBOX_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    parent = PROJECT_ROOT.parent.resolve()
    if parent != parent.parent and (parent / "资料待导入").exists():
        return parent / "资料待导入"
    return PROJECT_ROOT / "data" / "inbox"


UNIVERSAL_INBOX_DIR = _resolve_universal_inbox()
MANIFEST_PATH = PROJECT_ROOT / "data" / "universal_import_manifest.json"
MAX_ZIP_TOTAL_UNCOMPRESSED = 200 * 1024 * 1024
MAX_ZIP_MEMBER_UNCOMPRESSED = 80 * 1024 * 1024
SUPPORTED_EXTS = {".txt", ".md", ".csv", ".json", ".jsonl", ".html", ".htm", ".docx", ".pdf", ".zip"}

# 分类待导入子目录 → 目标数据源 ID
INBOX_SUBDIRS: list[tuple[str, str, str]] = [
    ("01_微信聊天记录", "wechat", "微信私聊与收藏（.txt / .csv / .json / .jsonl）"),
    ("02_答疑群聊", "qa_group", "答疑群/企微/飞书群聊（.txt / .csv / .json）"),
    ("03_文章与文档_HTML_Word_PDF", "articles", "公众号文章、教材精读、PDF手册、Word文档（.html / .md / .docx / .pdf）"),
    ("04_AI对话历史", "ai_chats", "ChatGPT 导出 .zip 或 conversations.json、Claude/Gemini 对话"),
    ("05_录音转写与笔记", "transcripts", "会议纪要、录音转写、口述笔记（.txt / .md / .docx / .pdf）"),
]


class _CleanHTMLParser(HTMLParser):
    """标准库轻量 HTML 正文提取器，自动跳过 script/style/noscript/svg。"""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "head", "iframe"}
    _BLOCK_TAGS = {
        "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
        "section", "article", "blockquote", "pre", "dd", "dt", "td", "th",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title = ""
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif self._skip_depth == 0:
            self._chunks.append(data)

    def get_paragraphs(self) -> tuple[str, list[str]]:
        raw = "".join(self._chunks)
        lines: list[str] = []
        for line in raw.splitlines():
            clean = re.sub(r"\s+", " ", html.unescape(line)).strip()
            if len(clean) >= 2:
                lines.append(clean)
        return self.title.strip(), lines


def _split_long_paragraph(text: str, max_len: int = 360) -> list[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    if len(clean) <= max_len:
        return [clean]
    # 按中英文句末标点切分，保持语义完整
    sents = re.split(r"(?<=[。！？!?；;])", clean)
    out: list[str] = []
    buf = ""
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if buf and len(buf) + len(s) > max_len:
            out.append(buf)
            buf = s
        else:
            buf = f"{buf}{s}" if buf else s
    if buf:
        out.append(buf)
    return out


def parse_html_bytes(raw_bytes: bytes, title_fallback: str, ts_iso: str) -> list[dict[str, str]]:
    text = ""
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if not text:
        text = raw_bytes.decode("utf-8", errors="replace")

    parser = _CleanHTMLParser()
    parser.feed(text)
    doc_title, paras = parser.get_paragraphs()
    speaker = (doc_title or title_fallback)[:32]

    records: list[dict[str, str]] = []
    for para in paras:
        for seg in _split_long_paragraph(para):
            if not is_noise(seg):
                records.append({"timestamp": ts_iso, "speaker": speaker, "text": seg})
    return records


def parse_docx_bytes(raw_bytes: bytes, title_fallback: str, ts_iso: str) -> list[dict[str, str]]:
    """标准库零依赖解析 .docx 正文段落与表格文字。"""
    records: list[dict[str, str]] = []
    speaker = title_fallback[:32]
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        if "word/document.xml" not in zf.namelist():
            return []
        xml_bytes = zf.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    for p_el in root.findall(".//w:p", ns):
        texts = [t.text for t in p_el.findall(".//w:t", ns) if t.text]
        para = "".join(texts).strip()
        if not para:
            continue
        for seg in _split_long_paragraph(para):
            if not is_noise(seg):
                records.append({"timestamp": ts_iso, "speaker": speaker, "text": seg})
    return records


def parse_pdf_bytes(raw_bytes: bytes, title_fallback: str, ts_iso: str) -> list[dict[str, str]]:
    """使用 pypdf 按页提取文字，每段附 [第X页] 锚点，便于精准定位。"""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw_bytes))
    speaker = title_fallback[:32]
    records: list[dict[str, str]] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            page_text = (page.extract_text() or "").strip()
        except Exception:
            continue
        if not page_text:
            continue
        # 合并页内换行，按空行或句号分段
        blocks = re.split(r"\n\s*\n+", page_text)
        for blk in blocks:
            for seg in _split_long_paragraph(blk, max_len=340):
                if not is_noise(seg):
                    records.append(
                        {
                            "timestamp": ts_iso,
                            "speaker": f"{speaker}·P{page_idx}",
                            "text": f"[第{page_idx}页] {seg}",
                        }
                    )
    return records


def _extract_chatgpt_conversations(data: Any, fallback_dt: datetime) -> list[dict[str, str]]:
    """解析 ChatGPT 官方导出 conversations.json 的 mapping 树结构。"""
    if not isinstance(data, list):
        return []
    records: list[dict[str, str]] = []
    for conv in data:
        if not isinstance(conv, dict) or "mapping" not in conv:
            continue
        title = str(conv.get("title") or "ChatGPT对话").strip()[:28]
        mapping = conv.get("mapping") or {}
        if not isinstance(mapping, dict):
            continue

        # 按 create_time 排序节点
        nodes: list[tuple[float, dict[str, Any]]] = []
        for node in mapping.values():
            if not isinstance(node, dict):
                continue
            msg = node.get("message")
            if not isinstance(msg, dict):
                continue
            ct = msg.get("create_time") or conv.get("create_time") or 0
            try:
                ct_f = float(ct)
            except (TypeError, ValueError):
                ct_f = 0.0
            nodes.append((ct_f, msg))

        nodes.sort(key=lambda x: x[0])
        for ct_f, msg in nodes:
            author = msg.get("author") or {}
            role = str(author.get("role") or "unknown")
            if role == "system":
                continue
            content = msg.get("content") or {}
            parts = content.get("parts") if isinstance(content, dict) else None
            if not isinstance(parts, list):
                continue
            text_parts = [p for p in parts if isinstance(p, str) and p.strip()]
            body = "\n".join(text_parts).strip()
            if not body or is_noise(body):
                continue

            ts_iso = _parse_ts(str(ct_f) if ct_f > 0 else "", fallback_dt)
            speaker = f"我({title})" if role == "user" else f"AI({title})"
            for seg in _split_long_paragraph(body, max_len=380):
                records.append({"timestamp": ts_iso, "speaker": speaker, "text": seg})
    return records


def _extract_claude_or_generic_ai_json(data: Any, fallback_dt: datetime, title_fallback: str) -> list[dict[str, str]]:
    """解析 Claude 官方导出（chat_messages）或通用 AI 对话 JSON。"""
    records: list[dict[str, str]] = []
    items = data if isinstance(data, list) else [data] if isinstance(data, dict) else []
    for conv in items:
        if not isinstance(conv, dict):
            continue
        if isinstance(conv.get("chat_messages"), list):
            title = str(conv.get("name") or title_fallback).strip()[:28]
            for m in conv["chat_messages"]:
                if not isinstance(m, dict):
                    continue
                body = str(m.get("text") or "").strip()
                if not body or is_noise(body):
                    continue
                sender = str(m.get("sender") or "assistant")
                ts_iso = _parse_ts(str(m.get("created_at") or ""), fallback_dt)
                speaker = f"我({title})" if sender == "human" else f"AI({title})"
                for seg in _split_long_paragraph(body, max_len=380):
                    records.append({"timestamp": ts_iso, "speaker": speaker, "text": seg})
    return records


def parse_any_bytes(
    filename: str,
    raw_bytes: bytes,
    source_id: str = "articles",
    mtime_ts: float | None = None,
) -> list[dict[str, str]]:
    """根据扩展名与内容自动解析任意受支持文件为标准 JSONL 记录列表。"""
    ext = Path(filename).suffix.lower()
    stem = Path(filename).stem
    fallback_dt = (
        datetime.fromtimestamp(mtime_ts, TZ_SHANGHAI)
        if mtime_ts
        else datetime.now(TZ_SHANGHAI)
    )
    ts_iso = fallback_dt.isoformat(timespec="seconds")

    if ext in (".html", ".htm"):
        return parse_html_bytes(raw_bytes, stem, ts_iso)

    if ext == ".docx":
        return parse_docx_bytes(raw_bytes, stem, ts_iso)

    if ext == ".pdf":
        return parse_pdf_bytes(raw_bytes, stem, ts_iso)

    if ext == ".zip":
        records: list[dict[str, str]] = []
        total_uncompressed = 0
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            for info in zf.infolist():
                member = info.filename
                if info.is_dir() or member.endswith("/") or "__MACOSX" in member:
                    continue
                m_ext = Path(member).suffix.lower()
                if m_ext not in (".json", ".jsonl", ".txt", ".md", ".html", ".htm", ".csv", ".pdf", ".docx"):
                    continue
                if info.file_size > MAX_ZIP_MEMBER_UNCOMPRESSED:
                    continue
                if total_uncompressed + info.file_size > MAX_ZIP_TOTAL_UNCOMPRESSED:
                    break
                total_uncompressed += info.file_size
                try:
                    records.extend(
                        parse_any_bytes(
                            Path(member).name,
                            zf.read(info),
                            source_id=source_id,
                            mtime_ts=mtime_ts,
                        )
                    )
                except Exception:
                    continue
        return records

    if ext == ".json":
        text = ""
        for enc in ("utf-8-sig", "utf-8", "gb18030"):
            try:
                text = raw_bytes.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []
        # 优先探测 ChatGPT / Claude 官方导出结构
        gpt_recs = _extract_chatgpt_conversations(data, fallback_dt)
        if gpt_recs:
            return gpt_recs
        claude_recs = _extract_claude_or_generic_ai_json(data, fallback_dt, stem)
        if claude_recs:
            return claude_recs
        # 否则退回通用聊天 JSON 解析
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            tf.write(raw_bytes)
            tmp_path = Path(tf.name)
        try:
            return parse_wechat_file(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    # .txt / .md / .csv / .jsonl
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=ext or ".txt", delete=False) as tf:
        tf.write(raw_bytes)
        tmp_path = Path(tf.name)
    try:
        if ext == ".csv":
            return parse_csv(tmp_path, default_speaker=stem[:20] or "记录")
        if ext == ".jsonl":
            return parse_wechat_file(tmp_path)
        # 对文章/笔记类的长 .md/.txt，保留段落切分；对微信/群聊类走对话解析
        if source_id in ("wechat", "qa_group"):
            return parse_txt_or_md(tmp_path, default_speaker=stem[:20] or "微信好友")
        # 先试结构化聊天格式；若无时间戳，按文章段落智能切分
        raw_text = _read_text_auto(tmp_path)
        structured = parse_txt_or_md(tmp_path, default_speaker=stem[:24] or "笔记")
        if structured and any(r["timestamp"] != ts_iso for r in structured[:5]):
            return structured
        records = []
        for blk in re.split(r"\n\s*\n+", raw_text):
            for seg in _split_long_paragraph(blk):
                if not is_noise(seg):
                    records.append({"timestamp": ts_iso, "speaker": stem[:28] or "文档", "text": seg})
        return records
    finally:
        tmp_path.unlink(missing_ok=True)


def _load_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        return {"files": {}}
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"files": {}}


def _save_manifest(manifest: dict[str, Any]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(MANIFEST_PATH)


def ensure_inbox_structure() -> Path:
    """确保资料待导入分类子目录和说明文件存在。"""
    UNIVERSAL_INBOX_DIR.mkdir(parents=True, exist_ok=True)
    for folder_name, _sid, _desc in INBOX_SUBDIRS:
        (UNIVERSAL_INBOX_DIR / folder_name).mkdir(parents=True, exist_ok=True)
    readme = UNIVERSAL_INBOX_DIR / "使用说明.txt"
    if not readme.exists():
        lines = [
            "【Echo 个人资料待导入中心 — 使用说明】",
            "",
            "把你的个人资料直接丢进对应子文件夹，然后在 Echo 界面点「+ 导入资料 → ⚡ 一键扫描全部待导入资料」",
            "或双击外层的「一键导入资料.bat」即可自动切块（Chunk）入库，原文件绝不被修改或删除！",
            "",
        ]
        for folder_name, sid, desc in INBOX_SUBDIRS:
            lines.append(f"  - {folder_name}/  （对应源：{sid}）→ {desc}")
        lines.append("")
        lines.append("注：外层的「微信待导入/」也会一并自动扫描，重复扫描不会重复导入。")
        readme.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return UNIVERSAL_INBOX_DIR


def import_single_bytes(
    filename: str,
    raw_bytes: bytes,
    source_id: str,
    mock_models: bool = True,
    rebalance: bool = True,
) -> dict[str, Any]:
    """直接导入单个上传文件的字节流（供桌面端文件选择器调用）。"""
    settings = load_settings(PROJECT_ROOT)
    sources = load_sources(PROJECT_ROOT)
    if not sources.get(source_id, {}).get("enabled"):
        raise ValueError(f"数据源不可用：{source_id}")

    records = parse_any_bytes(filename, raw_bytes, source_id=source_id)
    if not records:
        return {"ok": False, "error": f"未能从 {filename} 提取到有效文字内容（若为扫描图片版 PDF 需先 OCR）。"}

    sha1 = hashlib.sha1(raw_bytes).hexdigest()
    raw_root = resolve_path(settings["paths"]["raw_readonly_dir"], PROJECT_ROOT)
    target_dir = raw_root / sources[source_id]["relative_dir"]
    target_dir.mkdir(parents=True, exist_ok=True)

    safe_stem = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff-]+", "_", Path(filename).stem)[:36] or "doc"
    out_path = target_dir / f"imp_{safe_stem}_{sha1[:8]}.jsonl"
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    stats = run_rebalance(mock_models=mock_models) if rebalance else None
    return {
        "ok": True,
        "filename": filename,
        "source_id": source_id,
        "output_file": out_path.relative_to(raw_root).as_posix(),
        "records_count": len(records),
        "rebalance_stats": stats,
    }


def import_directory_to_source(
    directory: Path,
    source_id: str,
    mock_models: bool = True,
    force: bool = False,
    rebalance: bool = True,
) -> dict[str, Any]:
    """将任意本机文件夹下所有受支持文件增量解析导入到指定数据源（不改动原件）。"""
    folder = directory.expanduser().resolve()
    if not folder.exists() or not folder.is_dir():
        return {"ok": False, "error": f"目录不存在：{directory}"}

    settings = load_settings(PROJECT_ROOT)
    sources = load_sources(PROJECT_ROOT)
    if not sources.get(source_id, {}).get("enabled"):
        return {"ok": False, "error": f"数据源不可用：{source_id}"}

    # 自动识别 wechat-chat-export 导出根目录（避免重复导入 txt/md/json 三份并自动分流私聊与群聊）
    if (folder / "all_chats_index.json").exists():
        return import_wechat_chat_export_root(
            folder,
            mock_models=mock_models,
            force=force,
            rebalance=rebalance,
        )

    raw_root = resolve_path(settings["paths"]["raw_readonly_dir"], PROJECT_ROOT)
    target_dir = raw_root / sources[source_id]["relative_dir"]
    target_dir.mkdir(parents=True, exist_ok=True)

    manifest = _load_manifest()
    imported_map: dict[str, Any] = manifest.setdefault("files", {})

    scanned = 0
    imported = 0
    skipped = 0
    total_records = 0
    errors: list[str] = []

    for fpath in sorted(folder.rglob("*")):
        if not fpath.resolve().is_relative_to(folder) or not fpath.is_file():
            continue
        if fpath.name in ("使用说明.txt", "README.txt", "README.md"):
            continue
        if fpath.suffix.lower() not in SUPPORTED_EXTS:
            continue

        scanned += 1
        try:
            raw_bytes = fpath.read_bytes()
        except Exception as exc:
            errors.append(f"{fpath.name}: 读取失败 ({exc})")
            continue

        key = f"{source_id}:{hashlib.sha1(raw_bytes).hexdigest()}"
        if not force and key in imported_map:
            skipped += 1
            continue

        try:
            records = parse_any_bytes(
                fpath.name,
                raw_bytes,
                source_id=source_id,
                mtime_ts=fpath.stat().st_mtime,
            )
        except Exception as exc:
            errors.append(f"{fpath.name}: 解析失败 ({exc})")
            continue

        if not records:
            errors.append(f"{fpath.name}: 未提取到有效文字")
            continue

        safe_stem = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff-]+", "_", fpath.stem)[:36] or "doc"
        short_hash = key.split(":")[1][:8]
        out_path = target_dir / f"imp_{safe_stem}_{short_hash}.jsonl"
        out_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
        imported_map[key] = {
            "source_name": fpath.name,
            "source_id": source_id,
            "output_file": out_path.relative_to(raw_root).as_posix(),
            "records": len(records),
            "imported_at": datetime.now(TZ_SHANGHAI).isoformat(timespec="seconds"),
        }
        imported += 1
        total_records += len(records)

    _save_manifest(manifest)
    stats = run_rebalance(mock_models=mock_models) if (rebalance and imported > 0) else None
    return {
        "ok": True,
        "directory": str(folder),
        "source_id": source_id,
        "scanned_files": scanned,
        "imported_files": imported,
        "skipped_files": skipped,
        "total_records": total_records,
        "errors": errors[:10],
        "rebalance_stats": stats,
    }


def scan_all_inboxes(mock_models: bool = True, force: bool = False, *, rebalance: bool = True) -> dict[str, Any]:
    """一次性扫描 `资料待导入/` 全部 5 个分类子目录 + `微信待导入/`，统一重建索引。"""
    ensure_inbox_structure()
    WECHAT_INBOX_DIR.mkdir(parents=True, exist_ok=True)

    targets: list[tuple[Path, str]] = [
        (WECHAT_INBOX_DIR, "wechat"),
        *[(UNIVERSAL_INBOX_DIR / sub, sid) for sub, sid, _ in INBOX_SUBDIRS],
    ]

    total_scanned = 0
    total_imported = 0
    total_skipped = 0
    total_records = 0
    all_errors: list[str] = []
    per_folder: list[dict[str, Any]] = []

    sources = load_sources(PROJECT_ROOT)
    for folder, sid in targets:
        if not sources.get(sid, {}).get("enabled"):
            continue
        res = import_directory_to_source(
            folder,
            source_id=sid,
            mock_models=mock_models,
            force=force,
            rebalance=False,
        )
        total_scanned += res.get("scanned_files", 0)
        total_imported += res.get("imported_files", 0)
        total_skipped += res.get("skipped_files", 0)
        total_records += res.get("total_records", 0)
        all_errors.extend(res.get("errors", []))
        if res.get("scanned_files", 0) > 0:
            per_folder.append(
                {
                    "folder": folder.name,
                    "source_id": sid,
                    "imported": res.get("imported_files", 0),
                    "skipped": res.get("skipped_files", 0),
                    "records": res.get("total_records", 0),
                }
            )

    stats = run_rebalance(mock_models=mock_models) if rebalance and total_imported > 0 else None
    return {
        "ok": True,
        "inbox_root": str(UNIVERSAL_INBOX_DIR),
        "scanned_files": total_scanned,
        "imported_files": total_imported,
        "skipped_files": total_skipped,
        "total_records": total_records,
        "per_folder": per_folder,
        "errors": all_errors[:12],
        "rebalance_stats": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Echo 全格式万能资料导入与 Chunk 建库工具")
    parser.add_argument("--folder", type=str, default="", help="可选：指定任意本机目录导入")
    parser.add_argument("--source", type=str, default="articles", help="指定 --folder 时的目标数据源 ID")
    parser.add_argument("--cuda-models", action="store_true", help="使用 RTX 3050 深度语义模型建库")
    parser.add_argument("--force", action="store_true", help="忽略去重指纹强制重导")
    args = parser.parse_args()

    # 双击一键导入时沿用桌面端配置，避免覆盖已有的语义索引。
    load_settings(PROJECT_ROOT)
    use_cuda = args.cuda_models or os.getenv("JARVIS_RETRIEVAL_MODE", "fast") == "cuda"
    if args.folder:
        res = import_directory_to_source(
            Path(args.folder),
            source_id=args.source,
            mock_models=not use_cuda,
            force=args.force,
        )
    else:
        res = scan_all_inboxes(mock_models=not use_cuda, force=args.force)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
