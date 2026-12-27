"""微信聊天记录多格式批量解析与增量入库工具。

支持自动识别以下常见导出格式（纯本地解析，不修改/不删除用户原件）：
1. 微信电脑版复制粘贴 / 常见文本导出（.txt / .md）：
   - `王老师 2026-12-20 14:30:05` + 下一行正文（支持多行消息）
   - `[2026-12-20 14:30:05] 王老师: 正文` 或 `2026-12-20 14:30:05 王老师：正文`
2. 留痕 / WeChatMsg / Chatlog 等工具导出的 CSV（.csv）：
   - 自动适配常见中英文列名（StrTime/CreateTime/时间, NickName/Sender/发送者/说话人, StrContent/Content/内容）
3. 标准 JSON / JSONL（.json / .jsonl）
4. 普通无时间戳文本（按段切分并以文件修改时间兜底）
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.daily_rebalance import run_rebalance
from src.common.config import PROJECT_ROOT, load_settings, load_sources, resolve_path
from src.data_pipeline.cleaner import is_noise

TZ_SHANGHAI = timezone(timedelta(hours=8))


def _resolve_default_wechat_inbox() -> Path:
    env_dir = (os.getenv("JARVIS_WECHAT_INBOX_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    parent = PROJECT_ROOT.parent.resolve()
    # 兼容主工作区既有兄弟目录，但绝不越界写到盘符根目录（如 C:\ 或 D:\）
    if parent != parent.parent and (parent / "微信待导入").exists():
        return parent / "微信待导入"
    return PROJECT_ROOT / "data" / "wechat_inbox"


DEFAULT_INBOX_DIR = _resolve_default_wechat_inbox()
MANIFEST_PATH = PROJECT_ROOT / "data" / "wechat_import_manifest.json"
SUPPORTED_EXTS = {".txt", ".csv", ".json", ".jsonl", ".md"}

# 格式 A: `张三 2026-12-20 14:30:05` 或 `张三 2026/12/20 14:30`
_RE_HEADER_SPEAKER_TIME = re.compile(
    r"^(?P<speaker>.{1,40}?)\s+(?P<ts>\d{4}[-/]\d{1,2}[-/]\d{1,2}[ T]\d{1,2}:\d{2}(?::\d{2})?)\s*$"
)
# 格式 B: `[2026-12-20 14:30:05] 张三: 内容` 或 `2026-12-20 14:30:05 张三：内容`
_RE_INLINE_TIME_SPEAKER = re.compile(
    r"^\[?(?P<ts>\d{4}[-/]\d{1,2}[-/]\d{1,2}[ T]\d{1,2}:\d{2}(?::\d{2})?)\]?\s+(?P<speaker>[^:：\n]{1,40}?)[:：]\s*(?P<text>.+)$"
)
# 格式 C: `张三 14:30:05`（只有时间，复用最近日期或文件修改日期）
_RE_HEADER_SPEAKER_HMS = re.compile(r"^(?P<speaker>.{1,36}?)\s+(?P<hms>\d{1,2}:\d{2}(?::\d{2})?)\s*$")
# 单独日期分隔行: `2026-12-20` 或 `----- 2026年12月20日 -----`
_RE_DATE_BANNER = re.compile(r"(?P<y>\d{4})[-/年](?P<m>\d{1,2})[-/月](?P<d>\d{1,2})日?")


def _parse_ts(raw: str, fallback_dt: datetime) -> str:
    s = (raw or "").strip()
    if not s:
        return fallback_dt.isoformat(timespec="seconds")

    # Unix 时间戳（秒或毫秒，捕获越界 OSError/OverflowError）
    if re.fullmatch(r"\d{10}(\.\d+)?", s):
        try:
            return datetime.fromtimestamp(float(s), TZ_SHANGHAI).isoformat(timespec="seconds")
        except (ValueError, OSError, OverflowError):
            return fallback_dt.isoformat(timespec="seconds")
    if re.fullmatch(r"\d{13}", s):
        try:
            return datetime.fromtimestamp(int(s) / 1000.0, TZ_SHANGHAI).isoformat(timespec="seconds")
        except (ValueError, OSError, OverflowError):
            return fallback_dt.isoformat(timespec="seconds")

    norm = s.replace("/", "-").replace("T", " ").strip()
    # 尝试 ISO
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=TZ_SHANGHAI)
        else:
            dt = dt.astimezone(TZ_SHANGHAI)
        return dt.isoformat(timespec="seconds")
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(norm, fmt).replace(tzinfo=TZ_SHANGHAI)
            return dt.isoformat(timespec="seconds")
        except ValueError:
            continue
    return fallback_dt.isoformat(timespec="seconds")


def _read_text_auto(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def _file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_txt_or_md(path: Path, default_speaker: str = "微信好友") -> list[dict[str, str]]:
    text = _read_text_auto(path)
    fallback_dt = datetime.fromtimestamp(path.stat().st_mtime, TZ_SHANGHAI)
    current_date = fallback_dt.strftime("%Y-%m-%d")

    records: list[dict[str, str]] = []
    cur_speaker: str | None = None
    cur_ts: str | None = None
    cur_buf: list[str] = []

    def flush() -> None:
        nonlocal cur_buf
        if cur_speaker is not None and cur_buf:
            merged = "\n".join(cur_buf).strip()
            if merged and not is_noise(merged):
                records.append(
                    {
                        "timestamp": cur_ts or fallback_dt.isoformat(timespec="seconds"),
                        "speaker": cur_speaker,
                        "text": merged,
                    }
                )
        cur_buf = []

    matched_structured = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m_inline = _RE_INLINE_TIME_SPEAKER.match(line)
        if m_inline:
            matched_structured = True
            flush()
            cur_speaker = None
            ts = _parse_ts(m_inline.group("ts"), fallback_dt)
            spk = m_inline.group("speaker").strip() or default_speaker
            body = m_inline.group("text").strip()
            if body and not is_noise(body):
                records.append({"timestamp": ts, "speaker": spk, "text": body})
            continue

        m_hdr = _RE_HEADER_SPEAKER_TIME.match(line)
        if m_hdr:
            matched_structured = True
            flush()
            cur_speaker = m_hdr.group("speaker").strip() or default_speaker
            cur_ts = _parse_ts(m_hdr.group("ts"), fallback_dt)
            current_date = cur_ts[:10]
            continue

        m_hms = _RE_HEADER_SPEAKER_HMS.match(line)
        if m_hms and len(line) < 55:
            matched_structured = True
            flush()
            cur_speaker = m_hms.group("speaker").strip() or default_speaker
            cur_ts = _parse_ts(f"{current_date} {m_hms.group('hms')}", fallback_dt)
            continue

        if len(line) <= 32:
            m_date = _RE_DATE_BANNER.search(line)
            if m_date and not re.search(r"[\u4e00-\u9fff]{6,}", line):
                current_date = f"{int(m_date.group('y')):04d}-{int(m_date.group('m')):02d}-{int(m_date.group('d')):02d}"
                continue

        if cur_speaker is not None:
            cur_buf.append(line)
        else:
            # 暂存非结构化行
            cur_buf.append(line)

    flush()

    # 如果整份文件没有任何时间戳/说话人头部，则按非空段落兜底导入
    if not matched_structured and not records and cur_buf:
        for para in cur_buf:
            if not is_noise(para):
                records.append(
                    {
                        "timestamp": fallback_dt.isoformat(timespec="seconds"),
                        "speaker": default_speaker,
                        "text": para,
                    }
                )

    return records


def _pick_col(row: dict[str, Any], candidates: tuple[str, ...]) -> str:
    lower_map = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
    for cand in candidates:
        if cand.lower() in lower_map:
            val = lower_map[cand.lower()]
            if val is not None and str(val).strip() != "":
                return str(val).strip()
    return ""


def _ensure_csv_field_limit() -> None:
    target = 16 * 1024 * 1024
    while target >= 131072:
        try:
            if csv.field_size_limit() < target:
                csv.field_size_limit(target)
            break
        except OverflowError:
            target //= 2


def parse_csv(path: Path, default_speaker: str = "微信好友") -> list[dict[str, str]]:
    _ensure_csv_field_limit()
    text = _read_text_auto(path).replace("\x00", "")
    fallback_dt = datetime.fromtimestamp(path.stat().st_mtime, TZ_SHANGHAI)
    records: list[dict[str, str]] = []

    reader = csv.DictReader(io.StringIO(text, newline=""))
    for row in reader:
        msg_type = _pick_col(row, ("type", "type_name", "消息类型", "类型")).lower()
        # 跳过明显的纯图片/语音二进制/表情包/系统通知行（文本类型通常为 1 或 text/文本）
        if msg_type and msg_type not in ("1", "text", "文本", "文字", "49", "引用", "引用消息"):
            continue

        body = _pick_col(row, ("strcontent", "content", "text", "message", "内容", "消息内容", "正文"))
        if not body or is_noise(body):
            continue

        ts_raw = _pick_col(row, ("strtime", "createtime", "timestamp", "time", "date", "时间", "发送时间", "日期"))
        speaker = _pick_col(row, ("nickname", "remark", "sender", "speaker", "talker", "发送者", "说话人", "昵称", "备注"))
        if not speaker:
            is_sender = _pick_col(row, ("issender", "is_sender", "是否自己"))
            speaker = "我" if is_sender in ("1", "true", "True", "是") else default_speaker

        records.append(
            {
                "timestamp": _parse_ts(ts_raw, fallback_dt),
                "speaker": speaker,
                "text": body,
            }
        )
    return records


def parse_json_or_jsonl(path: Path, default_speaker: str = "微信好友") -> list[dict[str, str]]:
    text = _read_text_auto(path).strip()
    fallback_dt = datetime.fromtimestamp(path.stat().st_mtime, TZ_SHANGHAI)
    raw_items: list[dict[str, Any]] = []

    if path.suffix.lower() == ".jsonl":
        for line in text.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    raw_items.append(obj)
            except json.JSONDecodeError:
                continue
    else:
        try:
            loaded = json.loads(text)
            if isinstance(loaded, list):
                raw_items = [x for x in loaded if isinstance(x, dict)]
            elif isinstance(loaded, dict):
                for key in ("messages", "data", "items", "records"):
                    if isinstance(loaded.get(key), list):
                        raw_items = [x for x in loaded[key] if isinstance(x, dict)]
                        break
        except json.JSONDecodeError:
            pass

    records: list[dict[str, str]] = []
    for row in raw_items:
        body = _pick_col(row, ("text", "content", "strcontent", "message", "内容", "消息内容"))
        if not body or is_noise(body):
            continue
        ts_raw = _pick_col(row, ("timestamp", "strtime", "createtime", "time", "时间"))
        speaker = _pick_col(row, ("speaker", "sender", "nickname", "remark", "说话人", "发送者", "昵称")) or default_speaker
        records.append(
            {
                "timestamp": _parse_ts(ts_raw, fallback_dt),
                "speaker": speaker,
                "text": body,
            }
        )
    return records


def parse_wechat_file(path: Path) -> list[dict[str, str]]:
    ext = path.suffix.lower()
    fallback_speaker = path.stem[:20] or "微信好友"
    if ext == ".csv":
        return parse_csv(path, default_speaker=fallback_speaker)
    if ext in (".json", ".jsonl"):
        return parse_json_or_jsonl(path, default_speaker=fallback_speaker)
    return parse_txt_or_md(path, default_speaker=fallback_speaker)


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


def import_wechat_folder(
    inbox_dir: Path | None = None,
    source_id: str = "wechat",
    mock_models: bool = True,
    force: bool = False,
    *, rebalance: bool = True,
) -> dict[str, Any]:
    """扫描微信待导入目录，增量解析为 JSONL 写入 data/raw_readonly/<source_id>/ 并重建 Chunk 索引。"""
    inbox = (inbox_dir or DEFAULT_INBOX_DIR).resolve()
    inbox.mkdir(parents=True, exist_ok=True)

    settings = load_settings(PROJECT_ROOT)
    sources = load_sources(PROJECT_ROOT)
    if not sources.get(source_id, {}).get("enabled"):
        raise ValueError(f"数据源不可用：{source_id}")

    raw_root = resolve_path(settings["paths"]["raw_readonly_dir"], PROJECT_ROOT)
    target_dir = raw_root / sources[source_id]["relative_dir"]
    target_dir.mkdir(parents=True, exist_ok=True)

    manifest = _load_manifest()
    imported_map: dict[str, Any] = manifest.setdefault("files", {})

    scanned_files = 0
    imported_files = 0
    skipped_files = 0
    total_messages = 0
    details: list[dict[str, Any]] = []

    for fpath in sorted(inbox.rglob("*")):
        if not fpath.resolve().is_relative_to(inbox) or not fpath.is_file():
            continue
        if fpath.name in ("使用说明.txt", "README.txt", "README.md"):
            continue
        if fpath.suffix.lower() not in SUPPORTED_EXTS:
            continue

        scanned_files += 1
        try:
            sha1 = _file_sha1(fpath)
        except OSError as exc:
            details.append({"file": fpath.name, "status": "read_error", "error": str(exc)})
            continue
        if not force and sha1 in imported_map:
            skipped_files += 1
            details.append({"file": fpath.name, "status": "skipped_already_imported"})
            continue

        try:
            records = parse_wechat_file(fpath)
        except Exception as exc:
            details.append({"file": fpath.name, "status": "parse_error", "error": str(exc)})
            continue
        if not records:
            details.append({"file": fpath.name, "status": "empty_or_unrecognized", "messages": 0})
            continue

        safe_stem = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff-]+", "_", fpath.stem)[:36] or "wechat"
        out_name = f"wx_{safe_stem}_{sha1[:8]}.jsonl"
        out_path = target_dir / out_name
        out_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )

        imported_map[sha1] = {
            "source_name": fpath.name,
            "output_file": out_path.relative_to(raw_root).as_posix(),
            "messages": len(records),
            "imported_at": datetime.now(TZ_SHANGHAI).isoformat(timespec="seconds"),
        }
        imported_files += 1
        total_messages += len(records)
        details.append(
            {
                "file": fpath.name,
                "status": "imported",
                "messages": len(records),
                "output_file": out_path.relative_to(raw_root).as_posix(),
            }
        )

    _save_manifest(manifest)

    rebalance_stats: dict[str, int] | None = None
    if rebalance and imported_files > 0:
        rebalance_stats = run_rebalance(mock_models=mock_models)

    return {
        "ok": True,
        "inbox_dir": str(inbox),
        "scanned_files": scanned_files,
        "imported_files": imported_files,
        "skipped_files": skipped_files,
        "total_messages": total_messages,
        "rebalance_stats": rebalance_stats,
        "details": details,
    }


def parse_wechat_chat_export_session(session_json_path: Path) -> tuple[str, bool, list[dict[str, str]]]:
    """精准解析 wechat-chat-export 导出的单会话 JSON，保留说话人、时间、文本/语音转写/有效卡片标题。"""
    data = json.loads(session_json_path.read_text(encoding="utf-8-sig"))
    chat_name = str(data.get("chat_name") or session_json_path.parent.name).strip()[:36] or "微信会话"
    chat_type = str(data.get("chat_type") or "").lower()
    is_group = (chat_type == "group") or ("@chatroom" in session_json_path.parent.name)
    fallback_dt = datetime.fromtimestamp(session_json_path.stat().st_mtime, TZ_SHANGHAI)

    skip_types = {"动画表情", "系统消息", "图片", "拍一拍"}
    records: list[dict[str, str]] = []
    for msg in data.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        mtype = str(msg.get("type") or "").strip()
        if mtype in skip_types:
            continue

        parts: list[str] = []
        content = str(msg.get("content") or "").strip()
        transcript = str(msg.get("transcript") or "").strip()
        if content and not re.fullmatch(r"\[(?:图片|语音|视频|动画表情|表情)(?:\s*[^\]]{0,16})?\]", content):
            parts.append(content)
        if transcript and transcript not in content:
            parts.append(f"[语音转写] {transcript}")

        body = " ".join(parts).strip()
        if not body or is_noise(body):
            continue

        is_self = bool(msg.get("is_self", False))
        raw_sender = str(msg.get("sender") or "").strip()
        sender = "我" if is_self else (raw_sender or chat_name)
        speaker_label = f"{chat_name}·{sender}" if is_group else (f"我→{chat_name}" if is_self else sender)
        ts_iso = _parse_ts(str(msg.get("time") or ""), fallback_dt)

        records.append(
            {
                "timestamp": ts_iso,
                "speaker": speaker_label[:48],
                "text": body,
            }
        )
    return chat_name, is_group, records


def import_wechat_chat_export_root(
    export_root: Path,
    mock_models: bool = True,
    force: bool = False,
    rebalance: bool = True,
) -> dict[str, Any]:
    """识别 wechat-chat-export 的 all_chats_index.json，去重避免三份重复并自动分流私聊(wechat)/群聊(qa_group)。"""
    root = export_root.expanduser().resolve()
    manifest_file = root / "all_chats_index.json"
    if not manifest_file.exists():
        return {"ok": False, "error": f"未找到 all_chats_index.json：{root}"}

    index_data = json.loads(manifest_file.read_text(encoding="utf-8-sig"))
    chats = index_data.get("chats") or []

    settings = load_settings(PROJECT_ROOT)
    sources = load_sources(PROJECT_ROOT)
    raw_root = resolve_path(settings["paths"]["raw_readonly_dir"], PROJECT_ROOT)
    manifest = _load_manifest()
    imported_map: dict[str, Any] = manifest.setdefault("files", {})

    imported_private = 0
    imported_group = 0
    skipped = 0
    empty_sessions = 0
    total_messages = 0

    for item in chats:
        if not isinstance(item, dict):
            continue
        json_str = str(item.get("json") or "").strip()
        if not json_str:
            continue
        # 索引可能来自另一台电脑。只读取本次选择的导出目录内的会话。
        ref = Path(json_str)
        folder_name = str(item.get("folder") or "")
        candidates = (root / ref, root / folder_name / ref.name)
        s_path = next((p for p in candidates if p.is_relative_to(root)
                       and p.suffix.lower() == ".json" and p.resolve().is_relative_to(root)
                       and p.is_file()), None)
        if s_path is None:
            skipped += 1
            continue

        sha1 = _file_sha1(s_path)
        key = f"wce:{sha1}"
        if not force and key in imported_map:
            skipped += 1
            continue

        try:
            chat_name, is_group_parsed, records = parse_wechat_chat_export_session(s_path)
        except Exception:
            continue

        is_group = bool(item.get("is_group", is_group_parsed))
        if not records:
            empty_sessions += 1
            continue

        target_sid = "qa_group" if is_group else "wechat"
        if not sources.get(target_sid, {}).get("enabled"):
            skipped += 1
            continue
        target_dir = raw_root / sources[target_sid]["relative_dir"]
        target_dir.mkdir(parents=True, exist_ok=True)
        safe_stem = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff-]+", "_", chat_name)[:32] or "chat"
        # 用稳定的会话唯一标识命名，确保日后增量重导时原地覆写更新、不产生新旧重复文件
        stable_id_src = str(item.get("username") or item.get("folder") or chat_name)
        stable_hash = hashlib.sha1(stable_id_src.encode("utf-8")).hexdigest()[:8]
        out_path = target_dir / f"wce_{safe_stem}_{stable_hash}.jsonl"
        out_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
        imported_map[key] = {
            "source_id": target_sid,
            "output_file": out_path.relative_to(raw_root).as_posix(),
            "messages": len(records),
            "imported_at": datetime.now(TZ_SHANGHAI).isoformat(timespec="seconds"),
        }
        if is_group:
            imported_group += 1
        else:
            imported_private += 1
        total_messages += len(records)

    _save_manifest(manifest)
    stats = run_rebalance(mock_models=mock_models) if (rebalance and (imported_private + imported_group) > 0) else None
    return {
        "ok": True,
        "export_root": str(root),
        "total_sessions": len(chats),
        "imported_private_sessions": imported_private,
        "imported_group_sessions": imported_group,
        "imported_files": imported_private + imported_group,
        "skipped_files": skipped,
        "empty_text_sessions": empty_sessions,
        "total_records": total_messages,
        "rebalance_stats": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="批量导入微信导出记录并切分 Chunk 建索引")
    parser.add_argument("--inbox", type=str, default=str(DEFAULT_INBOX_DIR), help="待导入文件夹路径")
    parser.add_argument("--source", type=str, default="wechat", help="目标数据源 ID（默认 wechat，也可填 qa_group）")
    parser.add_argument("--cuda-models", action="store_true", help="使用 RTX 3050 真实语义模型建索引")
    parser.add_argument("--force", action="store_true", help="强制重新导入已处理过的文件")
    args = parser.parse_args()

    load_settings(PROJECT_ROOT)
    use_cuda = args.cuda_models or os.getenv("JARVIS_RETRIEVAL_MODE", "fast") == "cuda"
    res = import_wechat_folder(
        inbox_dir=Path(args.inbox),
        source_id=args.source,
        mock_models=not use_cuda,
        force=args.force,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
