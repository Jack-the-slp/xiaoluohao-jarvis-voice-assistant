"""统一配置加载器（YAML + .env 线程安全读写）。"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        return False


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_LOCK = threading.Lock()

_PLACEHOLDER_KEYS = frozenset(
    {
        "",
        "your_gemini_api_key_here",
        "your_openrouter_api_key_here",
        "your_api_key_here",
        "changeme",
        "replace_me",
    }
)


def is_valid_api_key(val: str | None) -> bool:
    """判断 API Key 是否为非空且非模板占位串。"""
    clean = (val or "").strip()
    if not clean:
        return False
    return clean.lower() not in _PLACEHOLDER_KEYS


def save_env_updates(updates: dict[str, str | None], root: Path | None = None) -> None:
    """线程安全且原子地更新 .env 文件并同步 os.environ（自动剥离换行符防注入）。"""
    if not updates:
        return
    base = root or PROJECT_ROOT
    env_path = base / ".env"

    sanitized: dict[str, str | None] = {}
    for raw_k, raw_v in updates.items():
        clean_k = str(raw_k or "").replace("\r", "").replace("\n", "").strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", clean_k):
            continue
        if raw_v is None:
            sanitized[clean_k] = None
        else:
            sanitized[clean_k] = "".join(str(raw_v).splitlines()).replace("\x00", "").strip()

    if not sanitized:
        return

    with _ENV_LOCK:
        lines: list[str] = []
        if env_path.exists():
            lines = env_path.read_text(encoding="utf-8", errors="replace").splitlines()

        updated_keys: set[str] = set()
        new_lines: list[str] = []
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in line:
                new_lines.append(line)
                continue
            k = line.split("=", 1)[0].strip()
            if k in sanitized:
                updated_keys.add(k)
                val = sanitized[k]
                if val is None:
                    continue
                new_lines.append(f"{k}={val}")
            else:
                new_lines.append(line)

        for k, val in sanitized.items():
            if k not in updated_keys and val is not None:
                new_lines.append(f"{k}={val}")

        env_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = env_path.with_name(".env.tmp")
        try:
            tmp_path.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")
            tmp_path.replace(env_path)
        finally:
            tmp_path.unlink(missing_ok=True)

        for k, val in sanitized.items():
            if val is None or val == "":
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


def refresh_env(root: Path) -> None:
    """与设置保存共用锁，避免过期读操作恢复已清空的密钥。"""
    with _ENV_LOCK:
        try:
            lines = (root / ".env").read_text(encoding="utf-8-sig", errors="replace").splitlines()
        except OSError:
            return
        for line in lines:
            key, sep, raw = line.partition("=")
            key = key.strip()
            if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                continue
            value = raw.strip().strip('"').strip("'")
            if value and "\x00" not in value:
                os.environ[key] = value
            else:
                os.environ.pop(key, None)


def load_settings(root: Path | None = None) -> dict[str, Any]:
    base = root or PROJECT_ROOT
    with _ENV_LOCK:
        load_dotenv(base / ".env")
    with (base / "config" / "settings.yaml").open("r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    # 环境变量覆盖
    if os.getenv("JARVIS_PRIVACY_MODE"):
        settings["app"]["privacy_mode"] = os.environ["JARVIS_PRIVACY_MODE"].strip().lower()
    if os.getenv("JARVIS_REDACT_PII"):
        settings["app"]["redact_pii_before_cloud"] = (
            os.getenv("JARVIS_REDACT_PII", "true").lower() == "true"
        )
    settings["_project_root"] = str(base)
    return settings


def load_sources(root: Path | None = None) -> dict[str, Any]:
    base = root or PROJECT_ROOT
    with (base / "config" / "sources.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)["sources"]


def resolve_path(rel_or_abs: str, root: Path | None = None) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return (root or PROJECT_ROOT) / p
