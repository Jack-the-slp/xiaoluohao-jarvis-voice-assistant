"""统一配置加载器（YAML + .env）。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        return False


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_settings(root: Path | None = None) -> dict[str, Any]:
    base = root or PROJECT_ROOT
    load_dotenv(base / ".env")
    with (base / "config" / "settings.yaml").open("r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    # 环境变量覆盖
    if os.getenv("JARVIS_PRIVACY_MODE"):
        settings["app"]["privacy_mode"] = os.getenv("JARVIS_PRIVACY_MODE")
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
