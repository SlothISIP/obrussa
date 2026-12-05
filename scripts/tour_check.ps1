# The tour mode's two refusals, a passing step and keep_going (ui/src/tour.h): four short runs of the real program,
# its window off the screen.
#   red    a step whose "expect" names what the window does not show: exit 2, the tour says which, timeline ok false
#   green  the same step with what the window shows: exit 0, TOUR ok
#   keep   "keep_going" and two such steps: both are named, the step after them still runs, exit 2 (Round SD)
#   key    ANTHROPIC_API_KEY set and no "allow_llm" in the screenplay: exit 2 before anything is made, no output folder
# The key leg's value is not a key and its OBRUSSA_LLM_URL is the loopback discard port, so nothing could leave the
# machine even with the refusal broken; the two variables exist only in that one child process.
#   pwsh scripts/tour_check.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$exe = Join-Path $root "build\ui\obrussa-cad.exe"
if (-not (Test-Path $exe)) { throw "no $exe - build the UI first" }
$busy = Get-Process obrussa-cad, obrussa-kernel -ErrorAction SilentlyContinue
if ($busy) { throw "already running: $(($busy | ForEach-Object { "$($_.ProcessName) $($_.Id)" }) -join ', ') - one program at a time" }
$dir = Join-Path $root "build\tour-check"
if (Test-Path $dir) { Remove-Item $dir -Recurse -Force }
New-Item -ItemType Directory -Force $dir | Out-Null

# "runs 0" is what the HUD shows: the demo scene has no run until one is asked for.
function Screenplay([string]$hud) {
  @"
{"title": "tour check", "fps": 30, "size": [1920, 960], "pos": [-9000, 0],
 "steps": [{"op": "demo", "kind": "demo", "expect": {"hud": "$hud"}}, {"op": "wait", "ms": 300}]}
"@
}
[IO.File]::WriteAllText("$dir\red.tour.json", (Screenplay 'runs 99'))
[IO.File]::WriteAllText("$dir\green.tour.json", (Screenplay 'runs 0'))
[IO.File]::WriteAllText("$dir\keep.tour.json", @"
{"title": "tour check", "fps": 30, "size": [1920, 960], "pos": [-9000, 0], "keep_going": true,
 "steps": [{"op": "demo", "kind": "demo", "expect": {"hud": "runs 99"}}, {"op": "wait", "ms": 100, "expect": {"hud": "runs 98"}},
           {"op": "wait", "ms": 300, "expect": {"hud": "runs 0"}}]}
"@)

function Tour([string]$name, [string]$play, [bool]$key) {
  $psi = [Diagnostics.ProcessStartInfo]::new($exe)
  foreach ($a in @("--tour", $play, "$dir\$name")) { $psi.ArgumentList.Add($a) }
  $psi.UseShellExecute = $false
  $psi.RedirectStandardOutput = $true
  $psi.RedirectStandardError = $true
  $psi.StandardOutputEncoding = [Text.Encoding]::UTF8
  # The same paths run_obrussa_cad.bat sets: OCCT and Qt DLLs, Qt's plugins, desktop OpenGL.
  $e = $psi.Environment
  $e["PATH"] = "$root\.deps\occt\Library\bin;$env:USERPROFILE\miniconda3\Library\bin;$env:PATH"
  $e["QT_PLUGIN_PATH"] = "$env:USERPROFILE\miniconda3\Library\lib\qt6\plugins"
  $e["QT_OPENGL"] = "desktop"
  foreach ($v in @("QT_SCALE_FACTOR", "ANTHROPIC_API_KEY", "OBRUSSA_LLM_URL")) { [void]$e.Remove($v) }
  if ($key) {
    $e["ANTHROPIC_API_KEY"] = "not-a-key"
    $e["OBRUSSA_LLM_URL"] = "http://127.0.0.1:9/"
  }
  $p = [Diagnostics.Process]::Start($psi)
  $out = $p.StandardOutput.ReadToEndAsync()
  $err = $p.StandardError.ReadToEndAsync()
  if (-not $p.WaitForExit(120000)) {
    $p.Kill()
    throw "${name}: no end after 120 s"
  }
  [void]$err.Result
  [pscustomobject]@{ code = $p.ExitCode; out = $out.Result }
}

$failed = 0
function Hold([string]$what, [bool]$ok) {
  if ($ok) { "ok    $what" } else { "FAIL  $what"; $script:failed++ }
}

$r = Tour "red" "$dir\red.tour.json" $false
Hold "red: exit 2 (got $($r.code))" ($r.code -eq 2)
Hold "red: the tour names the expectation" ($r.out -match 'TOUR FAIL .*expect hud: wanted')
Hold "red: timeline ok false" ((Get-Content "$dir\red\timeline.json" -Raw | ConvertFrom-Json).ok -eq $false)

$g = Tour "green" "$dir\green.tour.json" $false
Hold "green: exit 0 (got $($g.code))" ($g.code -eq 0)
Hold "green: TOUR ok" ($g.out -match '(?m)^TOUR ok ')
$tl = Get-Content "$dir\green\timeline.json" -Raw | ConvertFrom-Json
Hold "green: timeline ok true, llm_key_set false" ($tl.ok -eq $true -and $tl.info.llm_key_set -eq $false)

$kg = Tour "keep" "$dir\keep.tour.json" $false
Hold "keep: exit 2 (got $($kg.code))" ($kg.code -eq 2)
Hold "keep: the tour names both expectations" ($kg.out -match 'TOUR FAIL .*step 0: expect hud: wanted "runs 99".* \| step 1: expect hud: wanted "runs 98"')
$tk = Get-Content "$dir\keep\timeline.json" -Raw | ConvertFrom-Json
Hold "keep: the third step ran, timeline ok false" ((@($tk.events | Where-Object { $_.i -eq 2 }).Count -eq 1) -and $tk.ok -eq $false)

$k = Tour "key" "$dir\green.tour.json" $true
Hold "key: exit 2 (got $($k.code))" ($k.code -eq 2)
Hold "key: the tour names the variable" ($k.out -match 'TOUR FAIL ANTHROPIC_API_KEY is set')
Hold "key: no output folder" (-not (Test-Path "$dir\key"))

Hold "no program left running" (-not (Get-Process obrussa-cad, obrussa-kernel -ErrorAction SilentlyContinue))
if ($failed) {
  "tour check FAILED ($failed)"
  exit 1
}
"tour check OK"
