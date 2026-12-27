# 小螺号-贾维斯 语音小助手 — 一键启动脚本
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$VenvPy = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Url = "http://127.0.0.1:8765/"

if (-not (Test-Path $VenvPy)) {
    Write-Host "尚未安装运行环境，请先双击运行「一键安装.bat」！" -ForegroundColor Red
    Read-Host "按回车键退出"
    exit 1
}

$ExpectedVersion = $null
$versionLine = Select-String -LiteralPath (Join-Path $ProjectRoot 'config\settings.yaml') -Pattern '^\s*version:\s*["'']?(\d+\.\d+\.\d+)\b' | Select-Object -First 1
if ($versionLine) { $ExpectedVersion = $versionLine.Matches[0].Groups[1].Value }

function Get-JarvisServiceState {
    param([string]$BaseUrl)
    $base = $BaseUrl.TrimEnd('/')
    $port = ([uri]$base).Port
    try {
        $listeners = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
        $bound = $listeners | Where-Object { $_.Port -eq $port -and $_.Address.ToString() -in @('127.0.0.1', '0.0.0.0', '::') }
        if (-not $bound) { return 'Stopped' }
        $health = Invoke-RestMethod -UseBasicParsing -Uri "$base/api/health" -TimeoutSec 2 -MaximumRedirection 0 -ErrorAction Stop
        if ($health.service -eq 'jarvis' -and $health.ok -eq $true) {
            if ($ExpectedVersion -and $health.version -ne $ExpectedVersion) { return 'Legacy' }
            return 'Ready'
        }
    } catch {
        # 旧后台没有健康接口。只读静态首页标记，避免调用包含个人数据的状态接口。
        if ($_.Exception.Response -and [int]$_.Exception.Response.StatusCode -eq 404) {
            try {
                $page = Invoke-WebRequest -UseBasicParsing -Uri "$base/" -TimeoutSec 2 -MaximumRedirection 0 -ErrorAction Stop
                if ($page.Content -match 'id="chatInput"' -and $page.Content -match 'id="voiceToggleBtn"' -and $page.Content -match 'id="mainStage"') {
                    return 'Legacy'
                }
            } catch {}
        }
    }
    return 'Occupied'
}

$serviceState = Get-JarvisServiceState $Url
if ($serviceState -eq 'Stopped') {
    $proc = Start-Process -FilePath $VenvPy -ArgumentList '-m', 'src.gui.app', '--host', '127.0.0.1', '--port', '8765' -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Milliseconds 500
        $serviceState = Get-JarvisServiceState $Url
        if ($serviceState -in @('Ready', 'Legacy') -or $proc.HasExited) { break }
    }
}
if ($serviceState -eq 'Legacy') {
    Write-Host "后台版本与本目录不一致，将打开现有服务。结束对话和录屏后请重启后台，使更新生效。" -ForegroundColor Yellow
} elseif ($serviceState -ne 'Ready') {
    Write-Host "后台尚未就绪，或 8765 端口被其他程序占用。请稍后重试或检查端口。" -ForegroundColor Red
    Read-Host "按回车键退出"
    exit 1
}
Write-Host "正在打开贾维斯界面..." -ForegroundColor Green
Start-Process $Url
