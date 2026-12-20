param(
    [switch]$Flash
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $ScriptDir "build"
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

$Xc8Bin = "C:\Program Files\Microchip\xc8\v2.36\bin"
$Cc = Join-Path $Xc8Bin "xc8-cc.exe"
$ObjCopy = Join-Path $Xc8Bin "avr-objcopy.exe"

if (-not (Test-Path $Cc)) {
    throw "Microchip XC8 compiler not found at $Cc"
}

$Src = Join-Path $ScriptDir "main.c"
$Elf = Join-Path $BuildDir "xmega_daq.elf"
$Hex = Join-Path $BuildDir "xmega_daq.hex"

Write-Host "Compiling $Src for ATxmega256A3BU..."
& $Cc -mcpu=ATxmega256A3BU -O2 -Wall -Wextra -o $Elf $Src
if ($LASTEXITCODE -ne 0) {
    throw "Compilation failed with exit code $LASTEXITCODE"
}

& $ObjCopy -O ihex -R .eeprom $Elf $Hex
if ($LASTEXITCODE -ne 0) {
    throw "avr-objcopy failed with exit code $LASTEXITCODE"
}

$HexInfo = Get-Item $Hex
Write-Host "Built successfully: $Hex ($($HexInfo.Length) bytes)"

if ($Flash) {
    Write-Host "Flashing ATxmega256A3BU via dfu-programmer (hold SW0 during USB plug-in for DFU mode)..."
    dfu-programmer atxmega256a3bu erase
    if ($LASTEXITCODE -ne 0) { throw "dfu-programmer erase failed" }
    dfu-programmer atxmega256a3bu flash $Hex
    if ($LASTEXITCODE -ne 0) { throw "dfu-programmer flash failed" }
    dfu-programmer atxmega256a3bu reset
    Write-Host "Flash & reset complete."
}
