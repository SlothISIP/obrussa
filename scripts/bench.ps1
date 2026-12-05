#Requires -Version 7
# The bench (~23 min with the build) is not tied to one shell call: it runs detached, and short calls ask if it is done.
#   pwsh scripts/bench.ps1 -Start after-F1   # builds and runs BenchCorpus detached, and returns at once
#   pwsh scripts/bench.ps1 -Wait             # waits up to 5 minutes; call it again on BENCH RUNNING
# At the end it keeps <Dir>/report.json as report.<name>.json and prints the headline. G11: the corpus (build/bench) only.
# For a scene directory outside the corpus, give -Dir together with -Test, the test that runs over it (since ER-1):
#   pwsh scripts/bench.ps1 -Start er1-head -Dir build/er -Test "BenchCorpus er writes report.json"
# Do not run another build or test while the bench runs. The solver has wall-clock cuts (1 s and 8 s), so
# sharing the CPU changes the result.
param(
  [string]$Start,
  [switch]$Wait,
  [int]$MaxMinutes = 5,
  [string]$Test = "BenchCorpus writes report.json",
  [string]$Dir = "build/bench",
  [string]$Repo = (Split-Path $PSScriptRoot -Parent)
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$Repo = (Resolve-Path $Repo).Path
# PowerShell variables are case-insensitive: writing $dir would overwrite the parameter -Dir.
$runDir = "$Repo\build\bench-run"
$stateFile = "$runDir\state.json"
$corpusDir = "$Repo\build\bench"

function Get-State { if (Test-Path $stateFile) { Get-Content $stateFile -Raw | ConvertFrom-Json } }
function Get-Now { [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() }
# A pid is reused. A process that started before the recorded time is a stranger with the same pid.
function Test-Alive($s) {
  $p = Get-Process -Id $s.pid -ErrorAction SilentlyContinue
  $p -and ([DateTimeOffset]$p.StartTime).ToUnixTimeSeconds() -ge $s.started - 10
}

if ($Start) {
  if ($Start -notmatch '^[A-Za-z0-9._-]+$') { throw "a snapshot name may hold [A-Za-z0-9._-] only: $Start" }
  $outDir = [IO.Path]::GetFullPath((Join-Path $Repo $Dir)).TrimEnd('\')
  if (-not (Test-Path $outDir -PathType Container)) { throw "no such directory: $outDir" }
  $snap = "$outDir\report.$Start.json"
  if (Test-Path $snap) { throw "already there: $snap. Do not delete it; use another name" }
  $s = Get-State
  if ($s -and -not (Test-Path $s.exit_file) -and (Test-Alive $s)) {
    throw "a bench is already running: $($s.snapshot), pid $($s.pid). Wait for its end with -Wait"
  }
  $bat = "$Repo\build\_test_kernel.bat"
  if (-not (Test-Path $bat)) { throw "not found: $bat" }
  New-Item -ItemType Directory $runDir -Force | Out-Null
  $base = "$runDir\$(Get-Date -Format yyyyMMdd-HHmmss)-$Start"
  # cmd reads a > right after a digit as a handle number (echo 0> f). The redirection goes first.
  [IO.File]::WriteAllLines("$base.cmd", @(
    '@echo off',
    "call `"$bat`" `"$Test`" > `"$base.log`" 2>&1",
    ">`"$base.exit`" echo %ERRORLEVEL%"
  ))
  # A process started through WMI is neither a child of this shell nor a member of its job object. The bench keeps
  # running when the calling shell ends the call or kills the process tree on a timeout.
  $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = "cmd.exe /d /c `"$base.cmd`""; CurrentDirectory = $Repo
  }
  if ($r.ReturnValue -ne 0) { throw "Win32_Process.Create failed: $($r.ReturnValue)" }
  $state = [ordered]@{
    snapshot = $Start
    pid = [int]$r.ProcessId
    started = Get-Now
    head = (git -C $Repo rev-parse --short HEAD)
    dirty = [bool](git -C $Repo status --porcelain --untracked-files=no)
    out_dir = $outDir
    log = "$base.log"
    exit_file = "$base.exit"
  }
  $state | ConvertTo-Json | Set-Content $stateFile -Encoding utf8
  "BENCH STARTED $Start pid=$($state.pid) head=$($state.head) dirty=$($state.dirty) dir=$outDir"
  "Call 'pwsh scripts/bench.ps1 -Wait' again until it prints BENCH DONE. Run no build and no test meanwhile."
  exit 0
}

if (-not $Wait) { throw "-Start <name> or -Wait" }
$s = Get-State
if (-not $s) { throw "no bench on record. Start one with -Start <name>" }
$deadline = (Get-Date).AddMinutes($MaxMinutes)
while (-not (Test-Path $s.exit_file)) {
  if (-not (Test-Alive $s)) {
    Start-Sleep 2  # the exit code file may be being written right now
    if (Test-Path $s.exit_file) { break }
    "BENCH DIED $($s.snapshot): the process is gone and left no exit code. End of the log:"
    Get-Content $s.log -Tail 30 -ErrorAction SilentlyContinue
    exit 1
  }
  if ((Get-Date) -ge $deadline) {
    "BENCH RUNNING $($s.snapshot) $([int](((Get-Now) - $s.started) / 60)) min. Call 'pwsh scripts/bench.ps1 -Wait' again"
    exit 0
  }
  Start-Sleep 10
}

$code = [int](Get-Content $s.exit_file -Raw).Trim()
$t0 = [DateTimeOffset]::FromUnixTimeSeconds($s.started).UtcDateTime
$secs = [int]((Get-Item $s.exit_file).LastWriteTimeUtc - $t0).TotalSeconds
# A state file from before ER-1 has no out_dir. It was the corpus then.
$outDir = $s.out_dir ?? $corpusDir
$report = "$outDir\report.json"
$snap = "$outDir\report.$($s.snapshot).json"
# A report.json older than this run means the bench did not write it. Old numbers are not kept under a new name.
$fresh = (Test-Path $snap) -or ((Test-Path $report) -and (Get-Item $report).LastWriteTimeUtc -gt $t0)
"BENCH DONE $($s.snapshot) exit=$code ${secs} s head=$($s.head) dirty=$($s.dirty)"
if ($code -ne 0 -or -not $fresh) {
  if (-not $fresh) { "report.json was not written by this run." }
  "End of the log:"
  Get-Content $s.log -Tail 30 -ErrorAction SilentlyContinue
  exit ($code -ne 0 ? $code : 1)
}
if (-not (Test-Path $snap)) { Copy-Item $report $snap }
"snapshot=$($snap.Substring($Repo.Length + 1) -replace '\\', '/')"

$j = Get-Content $snap -Raw | ConvertFrom-Json -AsHashtable
$sv = $j.solver; $c = $j.compared
# The comparison stays in parentheses. The comma binds before -gt, so without them it becomes an array filter.
$g = @(
  , @("baseline.illegal>0", $j.baseline.illegal, ($j.baseline.illegal -gt 0))
  , @("solver.illegal==0", $sv.illegal, ($sv.illegal -eq 0))
  , @("n_pair>=100", $c.n_pair, ($c.n_pair -ge 100))
  , @("solver_missed==0", $c.solver_missed, ($c.solver_missed -eq 0))
  , @("median_len", "$($c.solver_median_length_mm)<=$($c.baseline_median_length_mm)",
      ($c.solver_median_length_mm -le $c.baseline_median_length_mm))
  , @("median_bends", "$($c.solver_median_bends)<=$($c.baseline_median_bends)",
      ($c.solver_median_bends -le $c.baseline_median_bends))
)
$ok = @($g | Where-Object { $_[2] }).Count
# G11 is the headline of the corpus. Thresholds such as n_pair>=100 do not fit another scene directory.
if ($outDir -eq $corpusDir) {
  "G11 $ok/$($g.Count): " + (($g | ForEach-Object { "$($_[0]) $($_[1]) $($_[2] ? 'ok' : 'FAIL')" }) -join " | ")
}
"solver solved=$($sv.solved) illegal=$($sv.illegal) fail=$($sv.fail | ConvertTo-Json -Compress)"
# Since R-1a: the corpus version and the headline of each half of the frozen split. Old reports do not have them.
if ($j.corpus) {
  "corpus ver=$($j.corpus.ver) n_v1=$($j.corpus.n_v1) n_v2=$($j.corpus.n_v2) trays=$($j.corpus.trays | ConvertTo-Json -Compress)"
}
if ($j.split) {
  $halves = foreach ($k in 'train', 'test', 'none') {
    if ($j.split[$k]) { $b = $j.split[$k]; "$k scenes=$($b.n_scene) pairs=$($b.n_pair) solved=$($b.solved) illegal=$($b.illegal)" }
  }
  "split $($j.split.id) fnv=$($j.split.fnv) | " + ($halves -join ' | ')
}
# Since R-2: a bench of one half only (split) and one with the ranker on (ranker). A bench with it off has neither key.
if ($j.split_only) { "split_only $($j.split_only)" }
if ($j.ranker) {
  $r = $j.ranker
  "ranker id=$($r.id) tau=$($r.tau) ran=$($r.ran) fired=$($r.fired) alt=$($r.alt | ConvertTo-Json -Compress) gain_sum=$($r.gain_sum) took=$(@($r.took_at).Count)"
}
exit 0
