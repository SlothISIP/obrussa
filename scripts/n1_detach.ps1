#Requires -Version 7
# N-1 (docs/orders/n1-slots-order.md §3.8): runs one step of scripts/n1_ladder.sh detached, the way scripts/bench.ps1 runs
# the bench: a process WMI creates is no child of this shell, so a shell tool that ends its call or a closed session does not
# kill a step of many hours (M-3e §10.6: a closed session killed a kernel check and it ran again from the start).
#   pwsh scripts/n1_detach.ps1 build
#   pwsh scripts/n1_detach.ps1 measure
#   pwsh scripts/n1_detach.ps1 verify f1-n25-s9 f2-n100-s10
# Writes $N1_LOGS (default build/n1-logs)/<time>-<step>.cmd, .log (the ladder's own output) and .exit (its exit code, when
# it has ended), and prints the pid. The environment is written into the .cmd: a process WMI creates has the user's
# environment, not this shell's.
param(
  [Parameter(Mandatory, ValueFromRemainingArguments)][string[]]$Step
)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Split-Path $PSScriptRoot -Parent)).Path
if (-not $env:OBRUSSA_KERNEL_EXE) { throw "set OBRUSSA_KERNEL_EXE to a copy of the kernel" }
if (-not (Test-Path $env:OBRUSSA_KERNEL_EXE)) { throw "no kernel at $env:OBRUSSA_KERNEL_EXE" }
$bash = "C:\Program Files\Git\usr\bin\bash.exe"
if (-not (Test-Path $bash)) { throw "no Git Bash at $bash" }
# The python of this shell goes first on the step's PATH: the user's environment WMI gives a process has the system PATH
# first, and there C:\Python314 (no ortools) comes before miniconda3 (2026-11-02, a usage step of the ladder).
$py = (Get-Command python -ErrorAction Stop).Source
& $py -c "import ortools" 2>$null
if ($LASTEXITCODE -ne 0) { throw "$py has no ortools" }
$pyDir = Split-Path $py -Parent
$pyPath = (@("", "\Library\mingw-w64\bin", "\Library\usr\bin", "\Library\bin", "\Scripts", "\bin") |
  ForEach-Object { "$pyDir$_" }) -join ';'
$logs = if ($env:N1_LOGS) { $env:N1_LOGS } else { "build/n1-logs" }
$root = if ($env:N1_ROOT) { $env:N1_ROOT } else { "build/n1" }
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
  "set `"N1_ROOT=$root`"",
  "set `"N1_LOGS=$logs`"",
  "`"$bash`" -lc `"cd '$repoSh' && bash scripts/n1_ladder.sh $args1`" > `"$base.log`" 2>&1",
  ">`"$base.exit`" echo %ERRORLEVEL%"
))
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
  CommandLine = "cmd.exe /d /c `"$base.cmd`""; CurrentDirectory = $Repo
}
if ($r.ReturnValue -ne 0) { throw "Win32_Process.Create failed: $($r.ReturnValue)" }
"pid $($r.ProcessId) log $base.log exit $base.exit"
