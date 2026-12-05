#Requires -Version 7
# RW (docs/orders/rw-finish500-order.md §0): runs `python -B scripts/rl_finish500.py --out build/rw-finish500` detached,
# the way scripts/rv_detach.ps1 runs a ladder step: a process WMI creates (Win32_Process.Create) is no child of this shell,
# so a shell tool that ends its call or a closed session does not kill the run.
#   pwsh scripts/rw_detach.ps1
# Writes $RW_LOGS (default build/rw-logs)/<time>-driver.cmd, .log (the driver's own output) and .exit (its exit code, when
# it has ended), and prints the pid. Refuses a dirty tree and an existing output directory (the driver refuses both too).
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Split-Path $PSScriptRoot -Parent)).Path
$out = "build/rw-finish500"
# The python of this shell goes first on the run's PATH: the user's environment WMI gives a process has the system PATH
# first, and there C:\Python314 (no ortools) comes before miniconda3 (N-1 §2.3).
$py = (Get-Command python -ErrorAction Stop).Source
& $py -c "import numpy, ortools, scipy, sklearn" 2>$null
if ($LASTEXITCODE -ne 0) { throw "$py has no numpy, ortools, scipy or sklearn" }
$pyDir = Split-Path $py -Parent
$pyPath = (@("", "\Library\mingw-w64\bin", "\Library\usr\bin", "\Library\bin", "\Scripts", "\bin") |
  ForEach-Object { "$pyDir$_" }) -join ';'
if (git -C $Repo status --porcelain) { throw "tree is dirty" }
if (Test-Path (Join-Path $Repo $out)) { throw "exists: $out" }
$logs = if ($env:RW_LOGS) { $env:RW_LOGS } else { "build/rw-logs" }
$logsAbs = [IO.Path]::GetFullPath((Join-Path $Repo $logs))
New-Item -ItemType Directory $logsAbs -Force | Out-Null
$base = "$logsAbs\$(Get-Date -Format yyyyMMdd-HHmmss)-driver"
if (Test-Path "$base.cmd") { throw "exists: $base.cmd" }
[IO.File]::WriteAllLines("$base.cmd", @(
  '@echo off',
  "set `"PATH=$pyPath;%PATH%`"",
  "cd /d `"$Repo`"",
  "`"$py`" -B scripts/rl_finish500.py --out $out > `"$base.log`" 2>&1",
  ">`"$base.exit`" echo %ERRORLEVEL%"
))
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
  CommandLine = "cmd.exe /d /c `"$base.cmd`""; CurrentDirectory = $Repo
}
if ($r.ReturnValue -ne 0) { throw "Win32_Process.Create failed: $($r.ReturnValue)" }
"pid $($r.ProcessId) log $base.log exit $base.exit"
