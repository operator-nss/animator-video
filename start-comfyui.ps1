$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
& "$PSScriptRoot/.venv/Scripts/python.exe" "$PSScriptRoot/runtime/ComfyUI/main.py" --listen 127.0.0.1 --port 8188 --reserve-vram 2 --output-directory "$PSScriptRoot/outputs"
