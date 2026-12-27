"""一键将 Echo 回答排版为微信公众号「呼吸感」富文本 HTML 页面（带本地预览与一键复制）。

严格遵循手机端呼吸感排版规范：
- 正文 14.5px 左对齐短段，行距 1.8，内联 font-family 使用单引号防公众号后台截断；
- 多要点/编号列表自动拆分为带虚线分隔的圆角要点卡（bullet_card）；
- 原文回源出处自动包装为青灰提示卡（callout）；
- 外层独立预览页内置「一键复制富文本到公众号」「复制 HTML 源码」按钮。
"""

from __future__ import annotations

import html
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any

TZ_SHANGHAI = timezone(timedelta(hours=8))

_FONT_STACK = "'PingFang SC', 'Microsoft YaHei', 'Hiragino Sans GB', sans-serif"


def _inline_md(text: str) -> str:
    """转义 HTML 并渲染加粗、行内代码与引用标记。"""
    s = html.escape(text)
    s = re.sub(
        r"\*\*(.+?)\*\*",
        r'<strong style="color:#0f172a;font-weight:700;">\1</strong>',
        s,
    )
    s = re.sub(
        r"`([^`]+)`",
        r'<code style="background:#f1f5f9;color:#0f766e;padding:1px 5px;border-radius:4px;font-size:13px;">\1</code>',
        s,
    )
    # 美化 [path:line] 或 (path:line) 出处标签
    s = re.sub(
        r"\[([^\[\]]+\.(?:jsonl|md|pdf|txt|html|docx)[^\]]*)\]",
        r'<span style="display:inline-block;background:#ecfeff;color:#0f766e;border:1px solid #99f6e4;border-radius:4px;padding:0 5px;font-size:11.5px;margin:0 2px;">出处：\1</span>',
        s,
    )
    return s


def _render_bullet_card(items: list[str], ordered: bool = False) -> str:
    rows: list[str] = []
    for idx, raw_item in enumerate(items, start=1):
        border_top = "border-top:1px dashed #cbd5e1;" if idx > 1 else ""
        badge = (
            f'<span style="display:inline-block;min-width:20px;height:20px;line-height:20px;text-align:center;'
            f'border-radius:999px;background:#0f766e;color:#ffffff;font-size:11.5px;font-weight:700;margin-right:8px;vertical-align:top;">{idx}</span>'
            if ordered
            else '<span style="display:inline-block;width:7px;height:7px;border-radius:999px;background:#0f766e;margin:8px 10px 0 2px;vertical-align:top;"></span>'
        )
        rows.append(
            f'<section style="padding:10px 2px;{border_top}display:flex;align-items:flex-start;">'
            f'{badge}'
            f'<span style="flex:1;font-size:14.5px;line-height:1.75;color:#2c2f36;text-align:left;">{_inline_md(raw_item)}</span>'
            f'</section>'
        )
    return (
        '<section style="margin:12px 0;padding:6px 14px;background:#f8fafc;'
        'border:1px solid #e2e8f0;border-radius:12px;">'
        + "".join(rows)
        + "</section>"
    )


def render_wechat_body_html(
    question: str,
    answer: str,
    evidence: list[dict[str, Any]] | None = None,
) -> str:
    """生成可直接粘贴进微信公众号编辑器的纯内联样式 HTML 片段。"""
    now_str = datetime.now(TZ_SHANGHAI).strftime("%Y-%m-%d %H:%M")
    brand = (os.getenv("JARVIS_ASSISTANT_NAME", "小螺号-贾维斯") or "小螺号-贾维斯").strip()
    title = (question or f"{brand} 知识整理").strip()[:42]

    blocks: list[str] = []
    # 顶部杂志感题头
    blocks.append(
        f'<section style="margin:0 0 16px;padding:16px 18px;background:linear-gradient(135deg,#f0fdfa 0%,#f8fafc 100%);'
        f'border-left:4px solid #0f766e;border-radius:10px;">'
        f'<p style="margin:0 0 6px;font-size:11.5px;font-weight:700;color:#0f766e;letter-spacing:1px;">{html.escape(brand)} · 知识整理卡片</p>'
        f'<h2 style="margin:0 0 6px;font-size:18px;line-height:1.45;color:#0f172a;font-weight:700;">{html.escape(title)}</h2>'
        f'<p style="margin:0;font-size:12px;color:#64748b;">整理时间：{now_str}</p>'
        f'</section>'
    )

    lines = (answer or "").replace("\r\n", "\n").split("\n")
    list_buf: list[str] = []
    list_ordered = False

    def flush_list() -> None:
        nonlocal list_buf
        if list_buf:
            blocks.append(_render_bullet_card(list_buf, ordered=list_ordered))
            list_buf = []

    for raw in lines:
        s = raw.strip()
        if not s:
            flush_list()
            continue

        # 标题
        m_h = re.match(r"^(#{1,3})\s+(.+)$", s)
        if m_h:
            flush_list()
            lvl = len(m_h.group(1))
            size = "17px" if lvl == 1 else "15.5px"
            blocks.append(
                f'<h3 style="margin:18px 0 8px;font-size:{size};line-height:1.5;color:#0f172a;'
                f'font-weight:700;padding-left:10px;border-left:3px solid #0f766e;">{_inline_md(m_h.group(2))}</h3>'
            )
            continue

        # 有序列表
        m_ol = re.match(r"^\d+[\.、\)]\s+(.+)$", s)
        if m_ol:
            if list_buf and not list_ordered:
                flush_list()
            list_ordered = True
            list_buf.append(m_ol.group(1))
            continue

        # 无序列表
        m_ul = re.match(r"^[-*•]\s+(.+)$", s)
        if m_ul:
            if list_buf and list_ordered:
                flush_list()
            list_ordered = False
            list_buf.append(m_ul.group(1))
            continue

        # 引用行
        if s.startswith(">"):
            flush_list()
            qtext = s.lstrip(">").strip()
            blocks.append(
                f'<section style="margin:12px 0;padding:11px 14px;background:#fefce8;'
                f'border:1px solid #fde68a;border-left:3px solid #d97706;border-radius:10px;">'
                f'<p style="margin:0;font-size:14px;line-height:1.75;color:#78350f;text-align:left;">{_inline_md(qtext)}</p>'
                f'</section>'
            )
            continue

        flush_list()
        blocks.append(
            f'<p style="margin:0 0 12px;font-size:14.5px;line-height:1.8;color:#2c2f36;text-align:left;letter-spacing:0.2px;">{_inline_md(s)}</p>'
        )

    flush_list()

    # 原文回源出处提示卡（若有）
    ev_list = [e for e in (evidence or []) if isinstance(e, dict) and e.get("citation")]
    if ev_list:
        ev_items: list[str] = []
        for idx, ev in enumerate(ev_list[:5], start=1):
            btop = "border-top:1px dashed #cbd5e1;" if idx > 1 else ""
            cite = html.escape(str(ev.get("citation", "")))
            excerpt = html.escape(str(ev.get("text", ""))[:220])
            ev_items.append(
                f'<section style="padding:8px 0;{btop}">'
                f'<p style="margin:0 0 3px;font-size:11.5px;color:#0f766e;font-weight:700;word-break:break-all;">{cite}</p>'
                f'<p style="margin:0;font-size:12.5px;line-height:1.65;color:#475569;text-align:left;">{excerpt}</p>'
                f'</section>'
            )
        blocks.append(
            '<section style="margin:18px 0 6px;padding:12px 15px;background:#f0fdfa;'
            'border:1px solid #ccfbf1;border-radius:12px;">'
            '<p style="margin:0 0 6px;font-size:12.5px;font-weight:700;color:#0f766e;">✓ 原文回源出处核验</p>'
            + "".join(ev_items)
            + "</section>"
        )

    blocks.append(
        f'<p style="margin:16px 0 0;font-size:11.5px;color:#94a3b8;text-align:center;">— 由 {html.escape(brand)} 自动排版生成 —</p>'
    )

    return (
        f'<section style="max-width:677px;margin:0 auto;padding:4px 2px;font-family:{_FONT_STACK};color:#2c2f36;">'
        + "".join(blocks)
        + "</section>"
    )


def render_standalone_preview_page(
    question: str,
    answer: str,
    evidence: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """返回 (full_preview_html_page, wechat_body_html_fragment)。"""
    body_html = render_wechat_body_html(question, answer, evidence)
    brand = (os.getenv("JARVIS_ASSISTANT_NAME", "小螺号-贾维斯") or "小螺号-贾维斯").strip()
    safe_title = html.escape((question or f"{brand} 公众号排版预览").strip()[:48])

    page_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{safe_title} · 公众号排版预览</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 0;
      background: #f4f3ef;
      font-family: {_FONT_STACK};
      color: #18181b;
    }}
    .toolbar {{
      position: sticky;
      top: 0;
      z-index: 20;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 12px 20px;
      background: rgba(255, 255, 255, 0.94);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid #e2e8f0;
      flex-wrap: wrap;
    }}
    .toolbar-title {{ font-size: 14px; font-weight: 700; color: #0f172a; }}
    .toolbar-actions {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .btn {{
      border: 1px solid #cbd5e1;
      background: #ffffff;
      color: #0f172a;
      border-radius: 9px;
      padding: 7px 14px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }}
    .btn:hover {{ background: #f1f5f9; }}
    .btn-primary {{ background: #0f766e; border-color: #0f766e; color: #ffffff; }}
    .btn-primary:hover {{ background: #0d9488; }}
    .phone-frame {{
      max-width: 440px;
      margin: 22px auto 40px;
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 20px;
      padding: 20px 18px;
      box-shadow: 0 14px 40px rgba(15, 23, 42, 0.08);
    }}
    .toast {{
      position: fixed;
      bottom: 22px;
      left: 50%;
      transform: translateX(-50%);
      background: #0f172a;
      color: #fff;
      padding: 9px 18px;
      border-radius: 999px;
      font-size: 13px;
      display: none;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    }}
  </style>
</head>
<body>
  <div class="toolbar">
    <div class="toolbar-title">📱 公众号手机端排版预览</div>
    <div class="toolbar-actions">
      <button class="btn btn-primary" onclick="copyRich()">📋 一键复制富文本（粘到公众号）</button>
      <button class="btn" onclick="copySource()">复制 HTML 源码</button>
    </div>
  </div>
  <main class="phone-frame" id="articleRoot">{body_html}</main>
  <div class="toast" id="toast">已复制！可直接粘贴到公众号后台</div>
  <script>
    function showToast(msg) {{
      const t = document.getElementById('toast');
      t.textContent = msg;
      t.style.display = 'block';
      setTimeout(() => {{ t.style.display = 'none'; }}, 2200);
    }}
    async function copyRich() {{
      const el = document.getElementById('articleRoot');
      const htmlStr = el.innerHTML;
      const textStr = el.innerText;
      try {{
        if (navigator.clipboard && window.ClipboardItem) {{
          const item = new ClipboardItem({{
            'text/html': new Blob([htmlStr], {{ type: 'text/html' }}),
            'text/plain': new Blob([textStr], {{ type: 'text/plain' }}),
          }});
          await navigator.clipboard.write([item]);
          showToast('✓ 已复制富文本！直接 Ctrl+V 粘贴到公众号后台');
          return;
        }}
      }} catch (_) {{}}
      const range = document.createRange();
      range.selectNodeContents(el);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      document.execCommand('copy');
      sel.removeAllRanges();
      showToast('✓ 已复制富文本！直接 Ctrl+V 粘贴到公众号后台');
    }}
    async function copySource() {{
      const htmlStr = document.getElementById('articleRoot').innerHTML;
      try {{
        await navigator.clipboard.writeText(htmlStr);
        showToast('✓ 已复制 HTML 源码');
      }} catch (_) {{
        showToast('请手动选中复制');
      }}
    }}
  </script>
</body>
</html>
"""
    return page_html, body_html
