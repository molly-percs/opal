<#
.SYNOPSIS
    Builds Opal (UI, desktop app and MCP server) on Windows x64 or ARM64.

.DESCRIPTION
    1. Checks that node, npm and cargo are on PATH.
    2. Installs UI dependencies with `npm ci` (skip with -SkipInstall) and builds ui/dist.
    3. Builds opal.exe and opal-mcp.exe with cargo (release by default).
    4. Prints the binary paths and an MCP stdio config snippet.

.PARAMETER SkipInstall
    Skip `npm ci` and reuse the existing ui/node_modules.

.PARAMETER DebugBuild
    Build the debug profile instead of release.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\build.ps1
    powershell -ExecutionPolicy Bypass -File scripts\build.ps1 -SkipInstall -DebugBuild
#>
#Requires -Version 5.1
[CmdletBinding()]
param(
    [switch]$SkipInstall,
    [switch]$DebugBuild
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$Root = Split-Path -Parent $PSScriptRoot
$UiDir = Join-Path $Root 'ui'
$BuildProfile = if ($DebugBuild) { 'debug' } else { 'release' }

function Write-Step([string]$Message) {
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Assert-Command([string]$Name, [string]$Hint) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "'$Name' was not found on PATH. $Hint"
    }
}

function Invoke-Native([string]$Exe, [string[]]$Arguments, [string]$WorkDir) {
    Push-Location $WorkDir
    try {
        & $Exe @Arguments
        if ($LASTEXITCODE -ne 0) {
            throw "'$Exe $($Arguments -join ' ')' failed with exit code $LASTEXITCODE."
        }
    } finally {
        Pop-Location
    }
}

Write-Step 'Checking prerequisites'
Assert-Command 'node' 'Install Node.js 22 or newer from https://nodejs.org.'
Assert-Command 'npm.cmd' 'npm ships with Node.js; reinstall Node.js if it is missing.'
Assert-Command 'cargo' 'Install Rust from https://rustup.rs.'
$arch = $env:PROCESSOR_ARCHITECTURE
Write-Host "    node $(node --version) | $(cargo --version) | $arch"

if ($SkipInstall) {
    Write-Step 'Skipping npm ci (-SkipInstall)'
} else {
    Write-Step 'Installing UI dependencies (npm ci)'
    Invoke-Native 'npm.cmd' @('ci') $UiDir
}

Write-Step 'Building UI (ui/dist)'
Invoke-Native 'npm.cmd' @('run', 'build') $UiDir

$cargoArgs = @('build', '-p', 'opal-app', '-p', 'opal-mcp')
if (-not $DebugBuild) { $cargoArgs += '--release' }
Write-Step "Building opal.exe and opal-mcp.exe ($BuildProfile)"
Invoke-Native 'cargo' $cargoArgs $Root

# Respect CARGO_TARGET_DIR if it is set (resolving relative paths against the repository root).
$TargetDir = if ($env:CARGO_TARGET_DIR) {
    if ([IO.Path]::IsPathRooted($env:CARGO_TARGET_DIR)) { $env:CARGO_TARGET_DIR } else { Join-Path $Root $env:CARGO_TARGET_DIR }
} else {
    Join-Path $Root 'target'
}
$OutDir = Join-Path $TargetDir $BuildProfile
$OpalExe = Join-Path $OutDir 'opal.exe'
$McpExe = Join-Path $OutDir 'opal-mcp.exe'

foreach ($exe in @($OpalExe, $McpExe)) {
    if (-not (Test-Path -LiteralPath $exe)) {
        throw "Build finished but '$exe' is missing."
    }
}
$OpalExe = (Resolve-Path -LiteralPath $OpalExe).Path
$McpExe = (Resolve-Path -LiteralPath $McpExe).Path

# JSON needs escaped backslashes.
$McpJsonPath = $McpExe -replace '\\', '\\'

Write-Host ''
Write-Host 'Build complete.' -ForegroundColor Green
Write-Host "  App:        $OpalExe"
Write-Host "  MCP server: $McpExe"
Write-Host ''
Write-Host 'Start opal.exe first. Then register opal-mcp.exe as a stdio MCP server:'
Write-Host ''
Write-Host @"
{
  "mcpServers": {
    "opal": {
      "command": "$McpJsonPath",
      "args": []
    }
  }
}
"@
