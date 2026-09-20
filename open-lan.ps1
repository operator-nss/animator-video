$ErrorActionPreference = 'Stop'
# Открывает доступ к интерфейсу из локальной сети (только профиль Private).
# Запускать от имени администратора.
$rule = "animator-video UI"
$existing = netsh advfirewall firewall show rule name="$rule" 2>$null
if ($existing) {
  netsh advfirewall firewall delete rule name="$rule" | Out-Null
}
netsh advfirewall firewall add rule name="$rule" dir=in action=allow protocol=TCP localport=8788 profile=private | Out-Null
Write-Host "Готово: TCP 8788 открыт для частной сети." -ForegroundColor Green
$ip = (Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike "127.*" -and $_.PrefixOrigin -ne "WellKnown" } | Select-Object -First 1).IPAddress
if ($ip) { Write-Host "Откройте с другого устройства: http://$ip`:8788" -ForegroundColor Cyan }
