# 小螺号-贾维斯 语音小助手 — Windows 一键安装脚本
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host ""
Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host "   小螺号-贾维斯 语音小助手 v2.0.20 · 一键安装向导" -ForegroundColor Cyan
Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host "安装目录：$ProjectRoot" -ForegroundColor DarkGray
Write-Host ""

# 1. 检测 Python 3.11 / 3.12
function Find-Python {
    $candidates = @(
        @{ cmd = "py"; args = @("-3.12") },
        @{ cmd = "py"; args = @("-3.11") },
        @{ cmd = "python"; args = @() }
    )
    foreach ($c in $candidates) {
        if (Get-Command $c.cmd -ErrorAction SilentlyContinue) {
            try {
                $ver = & $c.cmd @($c.args) -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
                if ($LASTEXITCODE -eq 0 -and $ver -and ($ver.Trim() -match '^3\.(11|12|13)$')) {
                    return @{ cmd = $c.cmd; args = $c.args; ver = $ver.Trim() }
                }
            } catch {}
        }
    }
    return $null
}

$py = Find-Python
if (-not $py) {
    Write-Host "[1/5] 未检测到 Python 3.11/3.12。" -ForegroundColor Yellow
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        $ans = Read-Host "是否使用 winget 自动安装 Python 3.12？(Y/N)"
        if ($ans -match '^[Yy]') {
            winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
            $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
            $py = Find-Python
        }
    }
}
if (-not $py) {
    Write-Host "请先前往 https://www.python.org/downloads/ 安装 Python 3.12（安装时务必勾选 Add python.exe to PATH），然后重新双击 一键安装.bat。" -ForegroundColor Red
    exit 1
}
Write-Host "[1/5] 检测到 Python $($py.ver) ($($py.cmd))" -ForegroundColor Green

# 2. 检查 FFmpeg（录屏转 1080P MP4 可选依赖）
$hasFfmpeg = [bool](Get-Command ffmpeg -ErrorAction SilentlyContinue)
if (-not $hasFfmpeg) {
    $wingetLink = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links\ffmpeg.exe"
    if (Test-Path $wingetLink) { $hasFfmpeg = $true }
}
if ($hasFfmpeg) {
    Write-Host "[2/5] 检测到 FFmpeg（支持 1080P MP4 录课转码）" -ForegroundColor Green
} else {
    Write-Host "[2/5] 未检测到 FFmpeg（仅「开始录课」导出 1080P MP4 需要，不影响语音与知识库功能）。" -ForegroundColor Yellow
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        $ffAns = Read-Host "是否顺便安装 FFmpeg？(Y/N，直接回车跳过)"
        if ($ffAns -match '^[Yy]') {
            winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
        }
    }
}

# 3. 创建虚拟环境并安装核心依赖（失败自动切换清华镜像）
$venvPy = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "[3/5] 正在创建独立 Python 虚拟环境 (.venv)..." -ForegroundColor Cyan
    & $py.cmd @($py.args) -m venv (Join-Path $ProjectRoot ".venv")
    if (-not (Test-Path $venvPy)) {
        Write-Host "创建虚拟环境失败，请检查目录写入权限。" -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "[3/5] 已存在虚拟环境 (.venv)，继续更新依赖..." -ForegroundColor Green
}

Write-Host "[3/5] 正在安装核心运行依赖（首次约 1-3 分钟）..." -ForegroundColor Cyan
& $venvPy -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple --quiet 2>$null
if ($LASTEXITCODE -ne 0) {
    & $venvPy -m pip install --upgrade pip --quiet
}
& $venvPy -m pip install -r (Join-Path $ProjectRoot "requirements.txt") -i https://pypi.tuna.tsinghua.edu.cn/simple
if ($LASTEXITCODE -ne 0) {
    Write-Host "清华镜像安装出现异常，正在切换官方 PyPI 重试..." -ForegroundColor Yellow
    & $venvPy -m pip install -r (Join-Path $ProjectRoot "requirements.txt")
    if ($LASTEXITCODE -ne 0) {
        Write-Host "依赖安装失败，请检查网络连接后重试 一键安装.bat。" -ForegroundColor Red
        exit 1
    }
}
Write-Host "[3/5] 核心依赖安装完成！" -ForegroundColor Green

# 4. 初始化 .env 与空数据目录
$envFile = Join-Path $ProjectRoot ".env"
$envExample = Join-Path $ProjectRoot ".env.example"
if (-not (Test-Path $envFile) -and (Test-Path $envExample)) {
    Copy-Item $envExample $envFile
}
foreach ($d in 'inbox','index','history','memory','recordings','exports','logs','hf_cache') {
    $dir = Join-Path $ProjectRoot "data\$d"
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
}
Write-Host "[4/5] 配置文件 (.env) 与本地数据目录已就绪。" -ForegroundColor Green

# 5. 创建桌面快捷方式
& (Join-Path $PSScriptRoot "create_shortcut.ps1")
Write-Host "[5/5] 安装全部完成！" -ForegroundColor Green
Write-Host ""
Write-Host "-------------------- 下一步使用说明 --------------------" -ForegroundColor Cyan
Write-Host "1. 以后直接双击桌面图标「小螺号-贾维斯」即可启动。" -ForegroundColor White
Write-Host "2. 首次打开浏览器后，请点击右上角「⚙ 设置」：" -ForegroundColor White
Write-Host "   - 实时语音对话：填入 Google Gemini API Key" -ForegroundColor Gray
Write-Host "     (获取地址: https://aistudio.google.com/apikey)" -ForegroundColor DarkGray
Write-Host "   - 纯本地文字模型：可安装 Ollama 后将通道改为 custom" -ForegroundColor Gray
Write-Host "     (地址: http://127.0.0.1:11434/v1)" -ForegroundColor DarkGray
Write-Host "3. 点击左侧「+ 导入资料」把 PDF/Markdown/Obsidian 笔记导入即可检索。" -ForegroundColor White
Write-Host "4. 如需 GPU 深度语义检索模型，详见 README.md 安装 requirements-local-ml.txt。" -ForegroundColor White
Write-Host "--------------------------------------------------------" -ForegroundColor Cyan
Write-Host ""

$launchAns = Read-Host "是否现在立即启动小螺号-贾维斯？(Y/N)"
if ($launchAns -match '^[Yy]') {
    & (Join-Path $PSScriptRoot "start.ps1")
}
