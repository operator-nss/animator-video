$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$pin = Read-Host "Введите PIN-код для доступа к серверу из сети (пусто — отключить PIN)"
$cfg = @{}
if (Test-Path .ui-config.json) {
  try { $cfg = Get-Content .ui-config.json -Raw | ConvertFrom-Json } catch { $cfg = @{} }
}
if ($pin) {
  $cfg | Add-Member -Force NoteProperty pin $pin
} else {
  $cfg | Add-Member -Force NoteProperty pin $null
}
$cfg | ConvertTo-Json | Set-Content .ui-config.json -Encoding UTF8
if ($pin) { Write-Host "PIN установлен. Перезапустите сервер (.\start-ui.ps1)." -ForegroundColor Green }
else { Write-Host "PIN отключён." -ForegroundColor Yellow }
