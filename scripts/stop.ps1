# 小螺号-贾维斯 语音小助手 — 仅停止本安装目录的后台服务
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

function Get-JarvisProcesses {
    param([string]$InstallRoot)
    $venvPy = Join-Path $InstallRoot '.venv\Scripts\python.exe'
    $processes = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object {
        $_.CommandLine -match '\s-m\s+"?src\.gui\.app"?(?:\s|$)'
    })
    # Windows 的 venv 启动器可能再拉起系统 Python。子进程不含安装路径，须核对父进程。
    $parents = @($processes | Where-Object { $_.ExecutablePath -eq $venvPy })
    foreach ($p in $processes) {
        if ($p.ExecutablePath -eq $venvPy) { continue }
        foreach ($parent in $parents) {
            if ($p.ParentProcessId -eq $parent.ProcessId -and $p.CreationDate -ge $parent.CreationDate) {
                $p
                break
            }
        }
    }
    $parents
}

$targets = @(Get-JarvisProcesses (Split-Path -Parent $PSScriptRoot))
if (-not $targets.Count) {
    Write-Host '当前未检测到本目录运行中的小螺号-贾维斯服务。' -ForegroundColor Gray
    exit 0
}
foreach ($target in $targets) {
    # 先结束实际服务。虚拟环境父进程通常会随之退出。
    $proc = Get-Process -Id $target.ProcessId -ErrorAction SilentlyContinue
    if (-not $proc -or $proc.HasExited) { continue }
    if ([Math]::Abs(($proc.StartTime - $target.CreationDate).TotalSeconds) -gt 0.1) {
        throw '进程已更换，停止操作已中止，请重新检查服务状态。'
    }
    Stop-Process -InputObject $proc -Force
    if (-not $proc.WaitForExit(5000)) { throw '服务尚未退出，请稍后重试。' }
    Start-Sleep -Milliseconds 200
}
Write-Host '已确认本目录的小螺号-贾维斯后台进程退出。' -ForegroundColor Green
