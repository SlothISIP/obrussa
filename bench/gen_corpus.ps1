$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$kernel = Join-Path $root 'build\kernel\obrussa-kernel.exe'
if (-not (Test-Path $kernel)) { throw "missing $kernel" }
# The kernel links OCCT; without its DLLs on PATH every GenScene dies before it writes a file.
$env:PATH = (Join-Path $root '.deps\occt\Library\bin') + ';' + $env:PATH
$out = Join-Path $root 'build\bench'
New-Item -ItemType Directory -Force $out | Out-Null
$kinds = @(
  'ship_tanker','ship_ferry','ship_workboat','ship_naval',
  'car_sedan','car_ev','car_truck','car_bus',
  'bld_house','bld_apt','bld_factory','bld_office'
)
$maxSeed = 19
if ($env:OBRUSSA_BENCH_MAX_SEED) { $maxSeed = [int]$env:OBRUSSA_BENCH_MAX_SEED }
foreach ($k in $kinds) {
  for ($s = 0; $s -le $maxSeed; $s++) {
    $path = (Join-Path $out ("{0}_{1:D2}.obrussa" -f $k, $s)) -replace '\\', '/'
    # gen_ver 2 keeps trays out of the equipment (docs/orders/rl-split-order.md). GenScene refuses an
    # existing scene unless told to overwrite; this script is the one place that does.
    $payload = "{`"kind`":`"$k`",`"seed`":$s,`"gen_ver`":2,`"overwrite`":true,`"out_path`":`"$path`"}"
    & $kernel --oneshot GenScene $payload
    if ($LASTEXITCODE -ne 0) { throw "GenScene $k $s" }
  }
}
