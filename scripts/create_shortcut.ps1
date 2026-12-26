# 创建桌面快捷方式：小螺号-贾维斯
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$TargetBat = Join-Path $ProjectRoot "一键启动.bat"
$IconPath = Join-Path $ProjectRoot "src\gui\static\echo_ironman.ico"
$DesktopDir = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $DesktopDir "小螺号-贾维斯.lnk"

$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $TargetBat
$Shortcut.WorkingDirectory = $ProjectRoot
$Shortcut.Description = "启动 小螺号-贾维斯-本地化知识库语音助手"
if (Test-Path $IconPath) {
    $Shortcut.IconLocation = "$IconPath,0"
}
$Shortcut.Save()
Write-Host "已创建桌面快捷方式：$ShortcutPath" -ForegroundColor Green
