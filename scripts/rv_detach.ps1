#Requires -Version 7
# RV (docs/orders/rv-scale500-order.md §0): runs one step of scripts/rv_ladder.sh detached, the way scripts/n7_detach.ps1
# does: a process WMI creates is no child of this shell, so a shell tool that ends its call or a closed session does not kill
# a step of days.
#   $env:OBRUSSA_KERNEL_EXE = "<repo>\build\rv\kernel\obrussa-kernel.exe"
#   pwsh scripts/rv_detach.ps1 build
#   pwsh scripts/rv_detach.ps1 measure
# Writes $RV_LOGS (default build/rv-logs)/<time>-<step>.cmd, .log (the ladder's own output) and .exit (its exit code, when
# it has ended), and prints the pid. The environment is written into the .cmd: a process WMI creates has the user's
# environment, not this shell's.
param(
  [Parameter(Mandatory, ValueFromRemainingArguments)][string[]]$Step
)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Split-Path $PSScriptRoot -Parent)).Path
$bash = "C:\Program Files\Git\usr\bin\bash.exe"
if (-not (Test-Path $bash)) { throw "no Git Bash at $bash" }
if ($Step[0] -in @("build", "measure")) {
  if (-not $env:OBRUSSA_KERNEL_EXE) { throw "set OBRUSSA_KERNEL_EXE to a copy of the kernel" }
  if (-not (Test-Path $env:OBRUSSA_KERNEL_EXE)) { throw "no kernel at $env:OBRUSSA_KERNEL_EXE" }
}
# The python of this shell goes first on the step's PATH: the user's environment WMI gives a process has the system PATH
# first, and there C:\Python314 (no ortools) comes before miniconda3 (N-1 §2.3).
$py = (Get-Command python -ErrorAction Stop).Source
& $py -c "import numpy, ortools, scipy" 2>$null
if ($LASTEXITCODE -ne 0) { throw "$py has no numpy, ortools or scipy" }
$pyDir = Split-Path $py -Parent
$pyPath = (@("", "\Library\mingw-w64\bin", "\Library\usr\bin", "\Library\bin", "\Scripts", "\bin") |
  ForEach-Object { "$pyDir$_" }) -join ';'
$logs = if ($env:RV_LOGS) { $env:RV_LOGS } else { "build/rv-logs" }
$base4 = if ($env:RV_BASE) { $env:RV_BASE } else { "build/rv" }
$logsAbs = [IO.Path]::GetFullPath((Join-Path $Repo $logs))
New-Item -ItemType Directory $logsAbs -Force | Out-Null
$base = "$logsAbs\$(Get-Date -Format yyyyMMdd-HHmmss)-$($Step[0])"
if (Test-Path "$base.cmd") { throw "exists: $base.cmd" }
$repoSh = ($Repo -replace '\\', '/') -replace '^([A-Za-z]):', { "/" + $_.Groups[1].Value.ToLower() }
$args1 = ($Step | ForEach-Object { "'$_'" }) -join ' '
[IO.File]::WriteAllLines("$base.cmd", @(
  '@echo off',
  "set `"PATH=$pyPath;%PATH%`"",
  "set `"OBRUSSA_KERNEL_EXE=$env:OBRUSSA_KERNEL_EXE`"",
  "set `"RV_BASE=$base4`"",
  "set `"RV_LOGS=$logs`"",
  "`"$bash`" -lc `"cd '$repoSh' && bash scripts/rv_ladder.sh $args1`" > `"$base.log`" 2>&1",
  ">`"$base.exit`" echo %ERRORLEVEL%"
))
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
  CommandLine = "cmd.exe /d /c `"$base.cmd`""; CurrentDirectory = $Repo
}
if ($r.ReturnValue -ne 0) { throw "Win32_Process.Create failed: $($r.ReturnValue)" }
"pid $($r.ProcessId) log $base.log exit $base.exit"
