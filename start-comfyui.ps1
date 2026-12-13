$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$py = "$PSScriptRoot/.venv/Scripts/python.exe"
$comfyMain = "$PSScriptRoot/runtime/ComfyUI/main.py"
$cliArgsFile = "$PSScriptRoot/runtime/ComfyUI/comfy/cli_args.py"

$cfg = $null
$cfgFile = "$PSScriptRoot/.ui-config.json"
if (Test-Path $cfgFile) {
    try { $cfg = Get-Content $cfgFile -Raw | ConvertFrom-Json } catch { $cfg = $null }
}

function Get-CfgBool($obj, [string]$key, [bool]$defaultVal) {
    if ($null -ne $obj -and $null -ne $obj.PSObject.Properties[$key]) {
        return [bool]$obj.PSObject.Properties[$key].Value
    }
    return $defaultVal
}

$useFast = Get-CfgBool $cfg 'accel_fast_fp16' $true
$useCache = Get-CfgBool $cfg 'accel_cache_lru' $true
$useSage = Get-CfgBool $cfg 'accel_sage' $true

$argsList = @($comfyMain, '--listen', '127.0.0.1', '--port', '8188', '--reserve-vram', '2', '--output-directory', "$PSScriptRoot/outputs")
$cliText = if (Test-Path $cliArgsFile) { Get-Content $cliArgsFile -Raw } else { '' }

if ($useFast -and $cliText -match '--fast') {
    $argsList += @('--fast', 'fp16_accumulation')
}
if ($useCache -and $cliText -match '--cache-lru') {
    $argsList += @('--cache-lru', '2')
}
if ($useSage -and $cliText -match '--use-sage-attention') {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $py -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('sageattention') else 1)" 2>$null
        if ($LASTEXITCODE -eq 0) {
            $argsList += '--use-sage-attention'
        }
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

& $py @argsList
