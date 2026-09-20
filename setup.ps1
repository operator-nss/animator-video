$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

if (-not (Test-Path .venv)) {
  Write-Host "Создаю Python-окружение (.venv)..." -ForegroundColor Cyan
  py -3.13 -m venv .venv
}

Write-Host "Ставлю минимальные зависимости интерфейса..." -ForegroundColor Cyan
& "$PSScriptRoot\.venv\Scripts\python.exe" -m pip install --disable-pip-version-check --quiet aiohttp pillow numpy imageio-ffmpeg

Write-Host ""
Write-Host "Готово. Открываю интерфейс (http://127.0.0.1:8788)..." -ForegroundColor Green
Write-Host "При первом запуске модалка сама скачает и установит всё остальное (ComfyUI, PyTorch, модели)."
& "$PSScriptRoot\.venv\Scripts\python.exe" scripts\ui.py
