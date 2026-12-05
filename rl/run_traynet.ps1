#Requires -Version 7
# Splits TrayNetEnum into shards by scene and runs them detached in several processes (docs/orders/rl-traynet-order.md).
#   pwsh rl/run_traynet.ps1 -Start tn-pilot -Dir build/traynet-pilot -K 8 -NoBase
#   pwsh rl/run_traynet.ps1 -Wait -Name tn-pilot     # waits up to 5 minutes; call it again on TN RUNNING
# When they finish it merges the shards and leaves rows.jsonl and manifest.json (rl/traynet_report.py merge).
# Processes, not threads: there is one document write lock and one thread_local memo per process.
# Do not run a build, tests or a bench while it runs. The default RecommendRun (base) uses the solver's wall-clock
# cuts (1 s and 8 s), so CPU contention can reach the result. A via sequence that ends inside the A* limit is not affected.
param(
  [string]$Start,
  [switch]$Wait,
  [string]$Name,
  [int]$MaxMinutes = 5,
  [int]$Shards = 12,
  [string]$Dir = "build/traynet/train",
  [int]$K = 32,
  [int]$MaxPair = 0,
  [switch]$NoBase,
  [string[]]$Scenes = @(),
  [string]$Repo = (Split-Path $PSScriptRoot -Parent)
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$Repo = (Resolve-Path $Repo).Path
# pwsh -File passes -Scenes a,b as one string.
$Scenes = @($Scenes | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$kernel = "$Repo\build\kernel\obrussa-kernel.exe"
$occt = "$Repo\.deps\occt\Library\bin"

function Get-Now { [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() }
function Test-Alive($p, $started) {
  $q = Get-Process -Id $p -ErrorAction SilentlyContinue
  $q -and ([DateTimeOffset]$q.StartTime).ToUnixTimeSeconds() -ge $started - 10
}

if ($Start) {
  if ($Start -notmatch '^[A-Za-z0-9._-]+$') { throw "a name may hold [A-Za-z0-9._-] only: $Start" }
  $out = "$Repo\build\rl\$Start"
  if (Test-Path $out) { throw "already there: $out. Do not delete it; use another name" }
  if (-not (Test-Path $kernel)) { throw "not found: $kernel" }
  $corpus = (Resolve-Path (Join-Path $Repo $Dir)).Path -replace '\\', '/'
  New-Item -ItemType Directory $out -Force | Out-Null
  $started = Get-Now
  $procs = @()
  for ($i = 0; $i -lt $Shards; $i++) {
    $payload = [ordered]@{
      dir = $corpus; out = "$out\shard.$i.jsonl" -replace '\\', '/'; shard = $i; n_shard = $Shards
      k = $K; base = (-not $NoBase); max_pair = $MaxPair
    }
    if ($Scenes.Count) { $payload.scenes = @($Scenes) }
    $json = ($payload | ConvertTo-Json -Compress) -replace '"', '\"'
    $cmd = "$out\shard.$i.cmd"
    # cmd reads a > right after a digit as a handle number. The redirection goes first.
    [IO.File]::WriteAllLines($cmd, @(
      '@echo off',
      "set `"PATH=$occt;%PATH%`"",
      "`"$kernel`" --oneshot TrayNetEnum `"$json`" > `"$out\shard.$i.out`" 2>&1",
      ">`"$out\shard.$i.exit`" echo %ERRORLEVEL%"
    ))
    # As in run_env.ps1: a process started through WMI keeps running after this shell ends.
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
      CommandLine = "cmd.exe /d /c `"$cmd`""; CurrentDirectory = $Repo
    }
    if ($r.ReturnValue -ne 0) { throw "Win32_Process.Create failed: $($r.ReturnValue)" }
    $procs += [int]$r.ProcessId
  }
  [ordered]@{
    name = $Start; shards = $Shards; pids = $procs; started = $started; dir = $Dir; scenes = @($Scenes)
    k = $K; base = (-not $NoBase); max_pair = $MaxPair
    exe_sha256 = (Get-FileHash $kernel -Algorithm SHA256).Hash.ToLower()
    head = (git -C $Repo rev-parse --short HEAD)
    dirty = [bool](git -C $Repo status --porcelain --untracked-files=no)
  } | ConvertTo-Json | Set-Content "$out\state.json" -Encoding utf8
  "TN STARTED $Start shards=$Shards k=$K base=$(-not $NoBase) head=$(git -C $Repo rev-parse --short HEAD)"
  "Call 'pwsh rl/run_traynet.ps1 -Wait -Name $Start' again until it prints TN DONE. Run no build, test or bench meanwhile."
  exit 0
}

if (-not $Wait -or -not $Name) { throw "-Start <name> or -Wait -Name <name>" }
$out = "$Repo\build\rl\$Name"
$s = Get-Content "$out\state.json" -Raw | ConvertFrom-Json
$deadline = (Get-Date).AddMinutes($MaxMinutes)
while ($true) {
  $left = @(0..($s.shards - 1) | Where-Object { -not (Test-Path "$out\shard.$_.exit") })
  if (-not $left.Count) { break }
  $dead = @($left | Where-Object { -not (Test-Alive $s.pids[$_] $s.started) })
  if ($dead.Count) {
    Start-Sleep 2
    $dead = @($dead | Where-Object { -not (Test-Path "$out\shard.$_.exit") })
    if ($dead.Count) { "TN DIED $Name shards $($dead -join ',')"; exit 1 }
  }
  if ((Get-Date) -gt $deadline) {
    "TN RUNNING $Name $([int](((Get-Now) - $s.started) / 60)) min, shards left $($left.Count). Call it again"
    exit 0
  }
  Start-Sleep 5
}
$bad = @(0..($s.shards - 1) | Where-Object { (Get-Content "$out\shard.$_.exit" -Raw).Trim() -ne '0' })
$secs = (Get-Now) - $s.started
if ($bad.Count) {
  "TN FAILED $Name shards $($bad -join ',') (${secs} s)"
  foreach ($i in $bad) { Get-Content "$out\shard.$i.out" -Tail 5 }
  exit 1
}
python "$Repo\rl\traynet_report.py" merge $out
if ($LASTEXITCODE -ne 0) { exit 1 }
"TN DONE $Name ${secs} s out=build/rl/$Name/rows.jsonl"
