# Puts "Patent Asistani" on the desktop and into the start menu.
#   powershell -ExecutionPolicy Bypass -File desktop/install.ps1

$app = Join-Path $PSScriptRoot "app.ps1"
$shell = New-Object -ComObject WScript.Shell
foreach ($folder in [Environment]::GetFolderPath("Desktop"), [Environment]::GetFolderPath("Programs")) {
    $shortcut = $shell.CreateShortcut((Join-Path $folder "Patent Asistani.lnk"))
    $shortcut.TargetPath = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
    $shortcut.Arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$app`""
    $shortcut.WorkingDirectory = Split-Path $PSScriptRoot -Parent
    $shortcut.IconLocation = Join-Path $PSScriptRoot "icon.ico"
    $shortcut.WindowStyle = 7  # minimised
    $shortcut.Description = "Patent Asistani"
    $shortcut.Save()
}
Write-Host "Patent Asistani is on your desktop." -ForegroundColor Green
