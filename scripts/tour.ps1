# Films a tour: obrussa-cad --tour <screenplay.json> <outdir> drives the real window and saves what it showed.
#   pwsh scripts/tour.ps1 docs/demo/intro.tour.json build/intro-video/take1
# Then scripts/tour_video.py turns <outdir> into a video.
#
# The window is frameless and sits off the screen (the screenplay's "pos"); its dialogs open over it, and neither
# takes the desktop's keyboard. So nothing on the desktop gets into the frames, and the person at the machine can
# go on working: what they type or click does not reach the program. -Scale 2 renders the window at twice its
# size: the frames are 3840x1920 for a 1920x960 window, and a 1080p video is a 2:1 reduction of them.
#
# No LLM: both variables are removed from this process before the program starts, so the AI command dock runs
# on the rule grammar alone and nothing leaves the machine. The program refuses a tour with the key set.
#
# Documents a screenplay opens are copies ("docs": [{from, to}], paths from the repository root): opening a
# document writes -shm and -wal files next to it, and the originals under build/ are frozen results.
param(
  [Parameter(Mandatory = $true)][string]$Script,
  [Parameter(Mandatory = $true)][string]$Out,
  [string]$Scale = "2",
  [int]$TimeoutSec = 1800
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$exe = Join-Path $root "build\ui\obrussa-cad.exe"
if (-not (Test-Path $exe)) { throw "no $exe - build the UI first" }
$Script = (Resolve-Path $Script).Path
if (-not [IO.Path]::IsPathRooted($Out)) { $Out = Join-Path (Get-Location).Path $Out }

$busy = Get-Process obrussa-cad, obrussa-kernel -ErrorAction SilentlyContinue
if ($busy) { throw "already running: $(($busy | ForEach-Object { "$($_.ProcessName) $($_.Id)" }) -join ', ') - a tour films one program at a time" }
if (Test-Path (Join-Path $Out "frames")) { throw "$Out already holds a take - give a new folder" }

$play = Get-Content $Script -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($d in @($play.docs)) {
  if (-not $d) { continue }
  $from = Join-Path $root $d.from
  $to = Join-Path $root $d.to
  if (-not (Test-Path $from)) { throw "no document $from" }
  New-Item -ItemType Directory -Force (Split-Path $to -Parent) | Out-Null
  foreach ($x in @($to, "$to-shm", "$to-wal")) { if (Test-Path $x) { Remove-Item $x -Force } }
  Copy-Item $from $to
  "copied $($d.from) -> $($d.to)"
}

# The same paths run_obrussa_cad.bat sets: OCCT and Qt DLLs, Qt's plugins, desktop OpenGL.
$env:PATH = "$root\.deps\occt\Library\bin;$env:USERPROFILE\miniconda3\Library\bin;$env:PATH"
$env:QT_PLUGIN_PATH = "$env:USERPROFILE\miniconda3\Library\lib\qt6\plugins"
$env:QT_OPENGL = "desktop"
if ($Scale -and $Scale -ne "1") { $env:QT_SCALE_FACTOR = $Scale } else { Remove-Item Env:QT_SCALE_FACTOR -ErrorAction SilentlyContinue }
Remove-Item Env:ANTHROPIC_API_KEY -ErrorAction SilentlyContinue
Remove-Item Env:OBRUSSA_LLM_URL -ErrorAction SilentlyContinue

New-Item -ItemType Directory -Force $Out | Out-Null
$so = Join-Path $Out "tour.out.txt"
$se = Join-Path $Out "tour.err.txt"
$sw = [Diagnostics.Stopwatch]::StartNew()
$p = Start-Process -FilePath $exe -ArgumentList "--tour `"$Script`" `"$Out`"" -PassThru -NoNewWindow -RedirectStandardOutput $so -RedirectStandardError $se
$timed_out = -not $p.WaitForExit($TimeoutSec * 1000)
if ($timed_out) { try { $p.Kill() } catch {} }
$sw.Stop()
"exit=$($p.ExitCode) secs=$([math]::Round($sw.Elapsed.TotalSeconds,1)) key_set=$([bool]$env:ANTHROPIC_API_KEY) timed_out=$timed_out"
"--- stdout"
Get-Content $so -Encoding UTF8
"--- stderr (tail)"
Get-Content $se -Encoding UTF8 -Tail 8
"--- leftover"
Get-Process obrussa-cad, obrussa-kernel -ErrorAction SilentlyContinue | ForEach-Object { "$($_.ProcessName) $($_.Id)" }
if ($timed_out -or $p.ExitCode -ne 0) { exit 2 }
