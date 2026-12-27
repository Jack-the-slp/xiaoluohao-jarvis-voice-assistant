"""本地敏感信息正则脱敏模块（出境前最小化保护）。"""

from __future__ import annotations

import re
from typing import Any

_PATTERNS = [
    # 中国大陆 11 位手机号
    (re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)"), r"\1****\2"),
    # 18 位身份证号
    (re.compile(r"(?<!\d)(\d{6})\d{8}(\d{3}[0-9Xx])(?!\d)"), r"\1********\2"),
    # 16-19 位银行卡号
    (re.compile(r"(?<!\d)(\d{4})\d{8,11}(\d{4})(?!\d)"), r"\1********\2"),
    # 邮箱地址局部脱敏
    (re.compile(r"([A-Za-z0-9._%+-]{2})[A-Za-z0-9._%+-]*(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"), r"\1***\2"),
]


def redact_pii(text: str, enabled: bool = True) -> str:
    """在开启脱敏开关时遮蔽手机号、身份证号、银行卡号与邮箱。"""
    if not enabled or not text:
        return text
    result = text
    for pattern, repl in _PATTERNS:
        result = pattern.sub(repl, result)
    return result


def redact_payload(value: Any, enabled: bool = True) -> Any:
    """脱敏对外发送的结构化文本，保留本机显示的原始引用和数字字段。"""
    if not enabled:
        return value
    if isinstance(value, str):
        return redact_pii(value)
    if isinstance(value, dict):
        return {k: redact_payload(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_payload(v) for v in value]
    return value
