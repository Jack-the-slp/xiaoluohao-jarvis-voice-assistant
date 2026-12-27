# 安装与配置指南（Windows 10 / 11）

本文手把手带你在 **5 分钟内** 完成「小螺号-贾维斯」的本地安装、API 接入、可选本地模型配置以及桌面快捷方式创建。

---

## 一、环境要求

| 项目 | 最低要求 | 推荐配置 |
| --- | --- | --- |
| 操作系统 | Windows 10 / 11（64 位） | Windows 11 |
| Python | **3.11 或 3.12**（安装脚本可自动安装） | Python 3.12 |
| 内存 | 8 GB | 16 GB |
| 磁盘空间 | 1 GB（纯 CPU 轻量模式） | 10 GB+（如启用本地深度语义模型） |
| 显卡（GPU） | **无需显卡** | NVIDIA RTX 3050 及以上（≥6GB 显存） |
| FFmpeg（可选） | 不装也能正常语音与问答 | 安装后支持「开始录课」导出 1080P MP4 |
| 浏览器 | Chrome / Edge | 最新版 Edge / Chrome |

---

## 二、傻瓜式一键安装（推荐）

下载或克隆本仓库到本地（建议放到英文或普通中文路径，如 `D:\小螺号-贾维斯-语音小助手`），然后双击根目录的：

```text
一键安装.bat
```

安装脚本会自动完成以下 5 步：

1. **检测 Python 3.11 / 3.12**：若未安装，会自动询问是否通过 `winget` 一键安装 Python 3.12。
2. **检测 FFmpeg**：若未安装，可按提示一键安装（或回车跳过，仅影响 1080P MP4 录课转码）。
3. **创建 `.venv` 虚拟环境并安装核心依赖**：默认使用清华 PyPI 镜像加速，若网络波动会自动回退官方 PyPI。
4. **初始化配置与空数据目录**：自动由 `.env.example` 生成 `.env`，并创建 `data/` 子目录。
5. **创建桌面快捷方式**：在桌面生成 **`小螺号-贾维斯`** 图标，以后双击它即可一键启动并自动打开浏览器。

> 安装完成后，如需随时关闭后台服务，双击项目根目录的 **`停止服务.bat`** 即可。

---

## 三、联网、API 与本地模型配置（必看）

不同功能模块对网络和 API 的要求如下：

| 模块 | 是否联网 | 需要的配置 |
| --- | --- | --- |
| **本地私有知识库检索（默认 `fast` 模式）** | ❌ 纯本地离线 | 无需任何 Key 或大模型下载，导入资料即可秒查 |
| **实时全双工语音对话** | ✅ 需要联网 | **Google Gemini API Key** |
| **文字问答与知识库总结** | ✅ 云端 **或** ❌ 本地 | Gemini / OpenRouter / **本地 Ollama / LM Studio** |
| **深度语义检索模型（可选）** | 首次联网下载，之后离线 | NVIDIA GPU（≥6GB）+ `requirements-local-ml.txt` |

### 1. 配置 Google Gemini API Key（开启实时语音对话）

1. 访问 [Google AI Studio API Key 页面](https://aistudio.google.com/apikey) 登录并创建一个 API Key。
2. 启动小螺号-贾维斯后，点击浏览器右上角 **⚙ 设置**。
3. 在 **Gemini API Key** 输入框粘贴你的 Key，点击 **保存设置**（Key 仅保存在你本机的 `.env` 文件中，界面不回显明文）。

> **网络提示**：在国内网络环境下，访问 Google Gemini API 需要本机具备可正常连接 Google 服务的网络环境。若只使用本地知识库 + 本地 Ollama 文字问答，则完全无需外网。

### 2. 配置 OpenRouter（可选，多模型聚合）

1. 前往 [OpenRouter](https://openrouter.ai/keys) 获取 API Key。
2. 在右上角 **⚙ 设置 → 文字推理通道** 选择 `OpenRouter`，填入 Key 并选择模型即可。

### 3. 接入纯本地文字大模型（Ollama / LM Studio，零 API 费用）

自定义文字接口指向本机回环地址（如 `127.0.0.1`、`localhost` 或 `[::1]`）时，普通文字问答不会自动搜索网页，接口失败时也不会自动调用 Gemini。局域网地址或外部服务不适用这项限制。混合模式仍允许主动联网搜索、在线模型列表和云端语音。

1. **安装 Ollama**：前往 [https://ollama.com/](https://ollama.com/) 下载安装。
2. **拉取适合你显卡的模型**（以常见 6–8GB 显存为例）：
   ```powershell
   ollama run qwen3:4b
   ```
   （显存 ≥12GB 可选更大参数如 `qwen2.5:14b`；纯 CPU 可选 `qwen3:1.7b` / `qwen3:4b`。）
3. **在小螺号-贾维斯中连接**：
   - 打开右上角 **⚙ 设置 → 文字推理通道**，选择 **自定义 OpenAI 兼容接口（`custom`）**。
   - **Base URL**：`http://127.0.0.1:11434/v1`（如用 LM Studio 默认为 `http://127.0.0.1:1234/v1`）。
   - **模型名称**：填入 `qwen3:4b`（需与本地已下载模型名一致）。
   - **API Key** 可按本机服务要求填写或留空。若原地址已配置密钥，切换地址时请填写新密钥，或勾选清除原密钥后保存。

如需限制为本地文字推理，先准备好 Ollama 与模型。将 `config/settings.yaml` 下的 `models.reasoning.offline_fallback` 设成本机实际模型名（如 `qwen3:4b`），将 `.env` 的 `JARVIS_PRIVACY_MODE` 改为 `offline`，保留 `fast` 检索模式并重启。此时直接使用本机 Ollama 的 `/api/generate`，忽略自定义云端通道和自动联网选项，停用云端实时语音及云端音频转写。切回 `hybrid` 并重启可恢复。

---

## 四、可选：开启 GPU 深度语义检索模型

默认的 `fast` 模式（SQLite FTS5 + 分词）在纯 CPU 上已经可以毫秒级启动与检索。如果你有 **NVIDIA GPU（≥6GB 显存）** 并希望开启更强的语义理解与重排：

在项目根目录打开 PowerShell，依次执行：

```powershell
# 1. 安装对应 CUDA 版本的 PyTorch（示例为 CUDA 12.4）
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. 安装可选语义模型依赖
.\.venv\Scripts\python.exe -m pip install -r requirements-local-ml.txt
```

完成后重启应用，在 **⚙ 设置 → 个人知识库检索模式** 中切换为深度语义模式即可。首次使用会自动下载 `google/embeddinggemma-2` 与 `BAAI/bge-reranker-v2.5-gemma2-lightweight` 到 `data/hf_cache`。

---

## 五、从旧版本升级

1. 结束录屏和语音对话，在原安装目录运行 `停止服务.bat`。仅关闭浏览器窗口会保留后台进程。
2. 备份 `.env`、`data/` 和自行修改的 `config/` 文件。解压新版安装包，将程序文件更新到原安装目录，保留个人配置和资料。自定义配置请按需合并，确保 `config/settings.yaml` 的 `app.version` 与新版一致。
3. 已安装依赖的 v2.0.22 用户可直接运行 `一键启动.bat`。在浏览器打开 [健康检查](http://127.0.0.1:8765/api/health)，返回的 `service` 应为 `jarvis`，`version` 应为 `2.0.23`。若仍提示旧后台，请检查是否从另一个目录启动了旧版本。
4. 已有资料库建议点击「重建索引」，以更新跨来源去重和倒序记录的时间范围。若导入后提示「资料已保存」，只需在排除磁盘空间或模型配置问题后重建索引，无需重复上传。

## 六、常见问题排查（FAQ）

| 现象 | 解决方法 |
| --- | --- |
| 提示「未检测到 Python」 | 前往 [python.org](https://www.python.org/downloads/) 安装 Python 3.12，**务必勾选 `Add python.exe to PATH`** 后重开 `一键安装.bat`。 |
| 依赖安装很慢或超时 | 脚本已内置清华镜像与官方源自动切换；如仍失败，检查网络代理或防火墙后重试。 |
| 浏览器提示 `127.0.0.1:8765` 无法访问 | 查看黑框启动窗口是否有报错；若端口被占用，先双击 `停止服务.bat` 或关闭占用 8765 端口的程序。 |
| 实时语音提示连接中断 | 检查 **⚙ 设置** 中的 Gemini API Key 是否有效、本机网络是否能连接 Google 服务。 |
| 录课提示未生成 MP4 | 说明本机未安装 FFmpeg（程序会自动保留 `.webm` 兜底不丢录像）。安装 FFmpeg 后即可输出 1080P MP4。 |
| 麦克风没声音 | 检查 Windows「设置 → 隐私和安全性 → 麦克风」是否允许桌面应用访问，并在右上角 **⚙ 设置** 选对麦克风设备。 |
