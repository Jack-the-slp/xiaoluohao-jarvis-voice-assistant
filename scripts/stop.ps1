# 小螺号-贾维斯 语音小助手 — 停止本目录后台服务脚本
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$NormalizedRoot = $ProjectRoot.TrimEnd('\')

$procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    $_.CommandLine -and
    ($_.CommandLine -like '*src.gui.app*') -and
    (
        ($_.CommandLine -like "*$NormalizedRoot*") -or
        ($_.ExecutablePath -and $_.ExecutablePath -like "$NormalizedRoot*")
    ) -and
    ($_.ProcessId -ne $PID)
}

$stopped = 0
foreach ($p in $procs) {
    Write-Host "正在停止服务进程 PID $($p.ProcessId) ..." -ForegroundColor Yellow
    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
    $stopped += 1
}

if ($stopped -gt 0) {
    Write-Host "已停止 $stopped 个小螺号-贾维斯服务进程。" -ForegroundColor Green
} else {
    Write-Host "当前未检测到本目录运行中的小螺号-贾维斯服务。" -ForegroundColor Gray
}
