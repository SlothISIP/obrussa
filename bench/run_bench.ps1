$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$kernel = Join-Path $root 'build\kernel\obrussa-kernel.exe'
if (-not (Test-Path $kernel)) { throw "missing $kernel" }
$dir = (Join-Path $root 'build\bench') -replace '\\', '/'
if (-not (Test-Path $dir)) { throw "missing $dir — run bench/gen_corpus.ps1 first" }
$payload = "{`"dir`":`"$dir`"}"
& $kernel --oneshot BenchCorpus $payload
if ($LASTEXITCODE -ne 0) { throw "BenchCorpus failed" }
$report = Join-Path $root 'build\bench\report.json'
if (-not (Test-Path $report)) { throw "missing $report" }
Write-Host $report
