#Requires -Version 7
# N-3 (docs/orders/n3-geo-order.md §3.8): runs one step of scripts/n3_ladder.sh detached, the way scripts/n2_detach.ps1
# does: a process WMI creates is no child of this shell, so a shell tool that ends its call or a closed session does not kill
# a step of hours.
#   pwsh scripts/n3_detach.ps1 make 6
#   pwsh scripts/n3_detach.ps1 check 6
#   pwsh scripts/n3_detach.ps1 repeat f5-n25-s11 f5-n100-s10
#   pwsh scripts/n3_detach.ps1 read
# Writes $N3_LOGS (default build/n3-logs)/<time>-<step>.cmd, .log (the ladder's own output) and .exit (its exit code, when
# it has ended), and prints the pid. The environment is written into the .cmd: a process WMI creates has the user's
# environment, not this shell's.
param(
  [Parameter(Mandatory, ValueFromRemainingArguments)][string[]]$Step
)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Split-Path $PSScriptRoot -Parent)).Path
$bash = "C:\Program Files\Git\usr\bin\bash.exe"
if (-not (Test-Path $bash)) { throw "no Git Bash at $bash" }
# The python of this shell goes first on the step's PATH: the user's environment WMI gives a process has the system PATH
# first, and there C:\Python314 (no ortools) comes before miniconda3 (N-1 §2.3).
$py = (Get-Command python -ErrorAction Stop).Source
& $py -c "import numpy, ortools, scipy" 2>$null
if ($LASTEXITCODE -ne 0) { throw "$py has no numpy, ortools or scipy" }
$pyDir = Split-Path $py -Parent
$pyPath = (@("", "\Library\mingw-w64\bin", "\Library\usr\bin", "\Library\bin", "\Scripts", "\bin") |
  ForEach-Object { "$pyDir$_" }) -join ';'
$logs = if ($env:N3_LOGS) { $env:N3_LOGS } else { "build/n3-logs" }
$n3 = if ($env:N3_ROOT) { $env:N3_ROOT } else { "build/n3" }
$n2 = if ($env:N2_ROOT) { $env:N2_ROOT } else { "build/n2" }
$n1 = if ($env:N1_ROOT) { $env:N1_ROOT } else { "build/n1" }
$m0b = if ($env:M0B_ROOT) { $env:M0B_ROOT } else { "build/m0b" }
$logsAbs = [IO.Path]::GetFullPath((Join-Path $Repo $logs))
New-Item -ItemType Directory $logsAbs -Force | Out-Null
$base = "$logsAbs\$(Get-Date -Format yyyyMMdd-HHmmss)-$($Step[0])"
if (Test-Path "$base.cmd") { throw "exists: $base.cmd" }
$repoSh = ($Repo -replace '\\', '/') -replace '^([A-Za-z]):', { "/" + $_.Groups[1].Value.ToLower() }
$args1 = ($Step | ForEach-Object { "'$_'" }) -join ' '
[IO.File]::WriteAllLines("$base.cmd", @(
  '@echo off',
  "set `"PATH=$pyPath;%PATH%`"",
  "set `"N1_ROOT=$n1`"",
  "set `"M0B_ROOT=$m0b`"",
  "set `"N2_ROOT=$n2`"",
  "set `"N3_ROOT=$n3`"",
  "set `"N3_LOGS=$logs`"",
  "`"$bash`" -lc `"cd '$repoSh' && bash scripts/n3_ladder.sh $args1`" > `"$base.log`" 2>&1",
  ">`"$base.exit`" echo %ERRORLEVEL%"
))
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
  CommandLine = "cmd.exe /d /c `"$base.cmd`""; CurrentDirectory = $Repo
}
if ($r.ReturnValue -ne 0) { throw "Win32_Process.Create failed: $($r.ReturnValue)" }
"pid $($r.ProcessId) log $base.log exit $base.exit"
