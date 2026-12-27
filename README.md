# 小螺号-贾维斯-本地化知识库语音助手（v2.0.24 开源框架版）

![小螺号-贾维斯 Banner](docs/images/hero-banner.png)

运行在 Windows 桌面上的 **全双工中文语音 + 本地私有知识库 + 长期记忆 + 1080P 双轨录课** AI 个人助手框架。

> **快速导航**：
> **[📥 详细安装与 API 配置指南 (docs/INSTALL.md)](docs/INSTALL.md)** · **[📘 完整使用说明书 (docs/USAGE.md)](docs/USAGE.md)** · **[🛡 MIT License](LICENSE)**

> **隐私声明**：本开源仓库仅包含完整程序框架、配置模板与一键安装脚本，**不包含任何 API 密钥、聊天记录、个人知识库资料、本地模型权重或录屏文件**。密钥和本地资料分别保存在 `.env` 与 `data/`，默认不纳入版本控制。使用云端推理、实时语音或联网检索时，相应的提问、上下文、音频或检索片段会发送至所选服务。正则脱敏只能覆盖部分格式，无法保证匿名。

### v2.0.24 使用提示

[下载 Windows 安装包](https://github.com/Jack-the-slp/xiaoluohao-jarvis-voice-assistant/releases/download/v2.0.24/xiaoluohao-jarvis-voice-assistant-v2.0.24-windows.zip) · [查看更新说明和 SHA256](https://github.com/Jack-the-slp/xiaoluohao-jarvis-voice-assistant/releases/tag/v2.0.24)

- 升级前结束对话和录屏，停止旧后台并备份配置和资料。启动后打开 [本机健康检查](http://127.0.0.1:8765/api/health)，确认版本为 `2.0.24`。若旧版停止脚本仍留下后台，可把新版 `scripts/stop.ps1` 更新到原安装目录，再运行「停止服务.bat」。
- **已有资料库请选好检索模式后点击一次「重建索引」。** 旧向量没有模型标记，在完成重建之前保留全文检索。日后切换检索模式或更换向量模型，也请重建一次。新版的资料与微信导入命令会沿用桌面检索模式。
- 深度语义建库会把超长记录分段编码，再按长度合并。显存不足导致编码中断时保留原索引。后续重建可从 LanceDB 复用模型、文件、行号和正文均匹配的向量。全文索引与近期摘要仍会刷新。
- 选择专业书籍等资料来源后，仍可输入「帮我记一个待办：整理本周资料」。输入法选词不会触发发送。检索会逐行核对日期和发言人，换话题时不会直接套用上一次的引用。
- 自定义文字接口使用 `127.0.0.1`、`localhost` 或 `[::1]` 时，普通文字问答停用自动联网补充，接口失败也不会自动改用 Gemini。混合模式仍可主动搜索网页或开启云端语音。更换自定义接口或 Magpie 地址时，请填入对应的新密钥，或明确勾选清除旧密钥。
- 语音对话中更换设备会请求重连。设备列表未加载完成时保存设置，原来的麦克风和扬声器选择会保留。

- 如需只在本地进行文字推理，在 `.env` 中设置 `JARVIS_PRIVACY_MODE=offline` 并重启。请先在本机准备 Ollama 和配置中的模型。此模式停用云端实时语音、网络搜索和在线模型列表刷新。
- 默认混合模式下可在设置中关闭自动联网补充。指定数据源时只检索所选范围。清空历史后，先前仍在处理的文字回复不会重新写回历史。
- 录屏转码失败时保留原始 WebM 和已生成的独立 WAV。升级已有安装时请保留自己的 `.env` 和 `data/`，勿用模板覆盖。旧版模板中的 `CUSTOM_*` 请改用 `CUSTOM_OPENAI_*`，文字模型使用 `JARVIS_REASONING_MODEL`。


---

## 界面预览

### 1. 三栏展开视图（知识库 + 文字对话 + 神经网络舞台，支持左右拖动调宽）

![小螺号-贾维斯 三栏展开视图](docs/images/ui-preview.png)

### 2. 全屏巨幕神经网模式（收起知识库与文字区，专注沉浸式语音对话）

![小螺号-贾维斯 全屏巨幕神经网模式](docs/images/ui-cinema.png)

### 3. 核心工作流

![核心工作流：本地知识库 · 实时语音对话 · 1080P 双轨录课](docs/images/workflow-visual.png)

---

## 核心功能

- **实时全双工语音对话**：接入 Gemini Live API，支持连续多轮自然对话、原生语义断句、**自适应外放抗回声语音打断**（含耳机模式与句间轻声打断）。
- **本地私有知识库**：支持一键导入 PDF、Word（.docx）、Markdown、HTML、TXT、CSV、JSON、Obsidian 笔记库及聊天记录导出包，本地切块并毫秒级溯源页码/行号。
- **多通道推理模型切换**：支持 Google Gemini、OpenRouter、本机 Magpie 网关，以及任意 **OpenAI 兼容接口（如本地 Ollama / LM Studio）**。
- **三栏可拖拽记忆布局**：左侧知识库 | 中间对话文字区 | 右侧神经网络动效舞台，支持左右拖动调宽、刷新自动记住、双击复位、收起为全屏巨幕模式。
- **1080P 双轨抗回声录课**：悬浮可拖动/缩放摄像头 + 一键选取窗口录课，后端直采「麦克风人声 + 助手语音」双轨并做单调时间轴抗回声混音，输出 1080P MP4。
- **长期记忆与高效工具**：本地 Markdown 长期记忆档案（自动去重 + 敏感信息拦截）、语音控制切换模型/音色/形象/主题、待办事项、回答一键排版为公众号精致 HTML。
- **自定义形象与主题**：内置原创矢量机甲及男/女写实头像，支持右上角「📷 换自定义图」一键上传任意头像（自动居中裁剪为 `512×512` PNG）。

---

## 环境要求

| 项目 | 最低要求 | 推荐配置 |
| --- | --- | --- |
| 操作系统 | Windows 10 / 11（64 位） | Windows 11 |
| Python | 3.11 或 3.12（安装脚本可自动安装） | Python 3.12 |
| 内存 | 8 GB | 16 GB |
| 显卡（GPU） | **无需显卡**（默认快速 CPU 模式） | NVIDIA RTX 3050 及以上（开启本地深度语义模型用） |
| FFmpeg（可选） | 不装也能正常语音与问答 | 安装后支持「开始录课」导出 1080P MP4 |
| 浏览器 | Chrome / Edge | 最新版 Edge / Chrome |

---

## 联网、API 与本地模型说明（必读）

| 能力模块 | 是否需要联网 / API | 说明与获取方式 |
| --- | --- | --- |
| **本地知识库检索（默认 `fast` 模式）** | ❌ **纯本地离线** | 使用本地 SQLite FTS5 + 分词索引，零显存、零大模型下载，安装即用。 |
| **实时全双工语音对话** | ✅ **需要联网 + Gemini API Key** | 依赖 Google Gemini Live API。前往 [Google AI Studio](https://aistudio.google.com/apikey) 创建 Key，在右上角 **⚙ 设置** 填入即可。 |
| **默认文字问答与总结** | ✅ Gemini / OpenRouter **或** ❌ 本地 Ollama | 支持在 **⚙ 设置 → 文字推理通道** 自由切换。 |
| **纯本地文字大模型（可选）** | ❌ **纯本地离线** | 安装 [Ollama](https://ollama.com/) 或 [LM Studio](https://lmstudio.ai/)，拉取模型（如 `ollama run qwen3:4b`），在 **⚙ 设置** 填 `http://127.0.0.1:11434/v1` + 模型名即可。 |
| **深度语义检索模型（可选）** | 首次联网下载，之后纯本地离线 | 需 NVIDIA GPU（≥6GB 显存），运行 `requirements-local-ml.txt` 启用 `google/embeddinggemma-2` + `BAAI/bge-reranker-v2.5-gemma2-lightweight`。 |

详细分步教程与报错排查请见 **[docs/INSTALL.md](docs/INSTALL.md)**。

---

## 三步傻瓜式快速开始

1. **双击 `一键安装.bat`** — 自动检测 Python 3.12 与 FFmpeg，创建 `.venv` 并安装依赖，生成 `.env` 模板与桌面快捷方式 **`小螺号-贾维斯`**。
2. **双击桌面图标 `小螺号-贾维斯`**（或 `一键启动.bat`）— 自动启动服务并打开浏览器 `http://127.0.0.1:8765/`；停止服务请双击 `停止服务.bat`。
3. **右上角 `⚙ 设置` 填 Key + 左侧 `+ 导入资料`** — 即可开始实时语音对话与本地私有知识库问答！更多操作技巧详见 **[docs/USAGE.md](docs/USAGE.md)**。

---

## 技术参数与系统架构

> **GitHub 完全开源（MIT License）**：全部源代码开放、零遥测、零后端云存储，允许自由修改、定制与二次开发。

```mermaid
flowchart LR
    U["用户（麦克风 / 文字 / 窗口）"] --> G["实时语音网关<br/>(sounddevice + Gemini Live)"]
    U --> W["Web GUI<br/>(Starlette + 原生 Canvas/JS)"]
    G --> R["双轨抗回声录音器<br/>(单调时间轴 + -40dB 压制)"]
    W --> O["多通道调度引擎<br/>(Gemini / OpenRouter / Ollama)"]
    G --> O
    O --> K["本地混合检索引擎<br/>(FTS5 + LanceDB + 重排)"]
    O --> M["本地长期记忆 & 待办<br/>(Markdown + JSON)"]
    R --> F["FFmpeg 1080P MP4 合成"]
```

| 子系统 | 关键技术参数 |
| --- | --- |
| **后端与前端栈** | Python 3.11/3.12 · Starlette + Uvicorn (ASGI) · WebSocket 全双工推送 · 单文件零构建原生 HTML/CSS/Canvas/JS（支持浅/深色主题、三栏 `pointer` 拖拽与 `localStorage` 记忆） |
| **实时语音网关** | 输入采样率 `16 kHz` mono PCM16（块大小 `1024` 帧 / `64ms`，`latency="high"` 防溢出）；输出采样率 `24 kHz` mono PCM16（块大小 `1440` 帧 / `60ms`）；**`300ms` 抗网络抖动初始预缓冲 + 句中欠载 `550ms` 内无缝续播 + `4ms` 边缘淡入淡出**；云端原生语义断句 + **声学耦合自适应外放防自回声打断**（`0.70s` 外放尾音门控、起声 `0.40s` 保护、`4` 帧连击防单帧误断、`2` 帧 `preroll` 防回声回灌、耳机模式 `0.014` 轻声秒断）+ **`8s` 响应看门狗 / `2.0s` 丢弃保护自动释放 / `25s` 检索超时兜底** |
| **本地混合检索引擎** | SQLite FTS5（预限流 CTE + `64MB` 缓存 + 中英双语扩展）+ LanceDB 列式向量库（零常驻内存）+ 多源 `ThreadPoolExecutor` 并行召回；可选 GPU 模式支持 `google/embeddinggemma-2`（`bfloat16`，`256d` MRL 截断）+ `BAAI/bge-reranker-v2.5-gemma2-lightweight`（`Q4` 量化重排、微批推理 `batch_size=4, max_length=512` 与 CUDA OOM 自动释放降级保护） |
| **资料切块档位** | 精准档（聊天/字幕/转写）：`200–500` 字，`overlap 50`；紧凑档（书籍/长文/笔记）：`1000–1400` 字，`overlap 100`；热上下文分层：近 `2` 天热数据直预热 + `2–30` 天温数据短路径召回 |
| **1080P 双轨抗回声录课** | 视频：`getDisplayMedia`（`1920×1080` @ `30–60fps`，`8Mbps` VP9，`audio: false` 杜绝重复系统音）；音频：后端双轨直采 + **单调游标重建**（消除突发回调重叠爆音）+ **先压制后均衡的外放 `-40 dB` 深压制**（`+600ms` 滑动峰值包络）+ 纯人声帧 USB 麦均衡（`1.0–2.6x`）；封装：`H.264 (CRF 18, yuv420p) + 48kHz mono 192kbps AAC MP4` |
| **多模型通道** | Google Gemini（Live + 文本） · OpenRouter（多模型聚合） · 本机 Magpie 网关 · 任意 OpenAI 兼容接口（**Ollama** `127.0.0.1:11434/v1` / **LM Studio** `127.0.0.1:1234/v1`） |
| **长期记忆与隐私安全** | 本地 Markdown 记忆档案（自动去重 + 尾部永不截断 + 跨重连对话衔接）；出境前正则自动脱敏（手机号 / 身份证号 / 银行卡号）；自动拦截 `sk-` / `AIza` / 密码 / 验证码等敏感信息写入记忆 |
| **默认本地端口** | `http://127.0.0.1:8765`（仅绑定本机回环地址，不对外网暴露） |

---

## 目录结构

```text
小螺号-贾维斯-语音小助手/
├── 一键安装.bat              # Windows 傻瓜式一键安装入口
├── 一键启动.bat              # 启动服务并自动打开浏览器
├── 停止服务.bat              # 停止本目录启动的后台服务
├── requirements.txt          # 核心依赖（CPU 可快速安装）
├── requirements-local-ml.txt # 可选 GPU 深度语义模型依赖
├── .env.example              # 环境变量配置模板（不含任何密钥）
├── .gitignore                # 严格隔离 .env / data / 模型权重
├── docs/                     # 安装说明、使用说明与 README 配图
│   ├── INSTALL.md            # 详细安装、API 与本地模型配置指南
│   ├── USAGE.md              # 完整功能使用说明书
│   └── images/               # hero-banner / ui-preview / workflow-visual
├── config/                   # 通用配置模板（settings.yaml / sources.yaml）
├── scripts/                  # 安装、启动、快捷方式创建与辅助脚本
├── src/                      # 完整源代码框架
├── data/                     # 本地私有数据目录（开源时仅保留 .gitkeep）
└── tests/                    # 基础管线测试
```

---

## 开源与安全说明

- **严禁提交 `.env` 与 `data/` 目录**：本项目 `.gitignore` 已默认屏蔽所有密钥、聊天记录、个人笔记、知识库索引、录屏与缓存文件。
- 发布到 GitHub 前，建议先运行 `git status` 检查暂存区，确认不包含任何 `.env` 或真实个人文件。

## License

[MIT License](LICENSE)
