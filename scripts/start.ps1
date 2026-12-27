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

# 若服务已在运行，直接打开浏览器即可
try {
    $null = Invoke-RestMethod -Uri "http://127.0.0.1:8765/api/health" -TimeoutSec 2
    Write-Host "检测到服务已在运行，正在打开界面..." -ForegroundColor Green
    Start-Process $Url
    exit 0
} catch {}

Write-Host "正在启动 小螺号-贾维斯 语音小助手 ($Url) ..." -ForegroundColor Cyan
$proc = Start-Process -FilePath $VenvPy -ArgumentList "-m", "src.gui.app", "--host", "127.0.0.1", "--port", "8765" -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru

$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Milliseconds 500
    if ($proc.HasExited) {
        Write-Host "服务启动失败（进程已退出，退出码 $($proc.ExitCode)）。" -ForegroundColor Red
        Read-Host "按回车键退出"
        exit 1
    }
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:8765/api/health" -TimeoutSec 2
        $ready = $true
        break
    } catch {}
}

if ($ready) {
    Write-Host "服务已就绪，正在自动打开浏览器..." -ForegroundColor Green
    Start-Process $Url
} else {
    Write-Host "启动等待超时，请手动访问 $Url 查看状态。" -ForegroundColor Yellow
    Start-Process $Url
}
