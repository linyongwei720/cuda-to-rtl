param(
    [string]$Distribution = 'Ubuntu-24.04',
    [string]$ToolchainRoot = '',
    [string]$ReportPath = ''
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
if (!$ReportPath) { $ReportPath = Join-Path $projectRoot 'build/toolchain-report.json' }
$ReportPath = [IO.Path]::GetFullPath($ReportPath)
New-Item -ItemType Directory -Force (Split-Path $ReportPath -Parent) | Out-Null
function Convert-ToWslPath([string]$Path) {
    $converted = & wsl.exe -d $Distribution --exec wslpath -a -u $Path.Replace('\', '/')
    if ($LASTEXITCODE -ne 0) { throw "Cannot map path into WSL: $Path" }
    return ($converted | Out-String).Trim()
}
$probe = Convert-ToWslPath (Join-Path $projectRoot 'compiler/toolchain_probe.py')
$lock = Convert-ToWslPath (Join-Path $projectRoot 'compiler/toolchain.lock.json')
$report = Convert-ToWslPath $ReportPath
$arguments = @('-d', $Distribution, '--exec', 'python3', $probe, '--lock', $lock, '--report', $report)
if ($ToolchainRoot) { $arguments += @('--root', $ToolchainRoot) }
& wsl.exe @arguments
if ($LASTEXITCODE -ne 0) { throw "LLVM development toolchain validation failed. Report: $ReportPath" }
Write-Output "Report: $ReportPath"
