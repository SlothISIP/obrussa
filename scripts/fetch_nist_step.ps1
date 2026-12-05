$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root 'build\nist'
New-Item -ItemType Directory -Force $dest | Out-Null
$zip = Join-Path $dest 'NIST-PMI-STEP-Files.zip'
$urls = @(
  'https://github.com/usnistgov/SFA/raw/master/Release/NIST-PMI-STEP-Files.zip',
  'https://github.com/usnistgov/SFA/raw/refs/heads/master/Release/NIST-PMI-STEP-Files.zip'
)
if (-not (Test-Path $zip) -or (Get-Item $zip).Length -lt 1000) {
  $ok = $false
  foreach ($u in $urls) {
    try {
      Invoke-WebRequest -Uri $u -OutFile $zip -UseBasicParsing
      if ((Get-Item $zip).Length -gt 1000) { $ok = $true; break }
    } catch { Write-Host "fetch fail $u : $_" }
  }
  if (-not $ok) { throw 'NIST PMI STEP zip download failed' }
}
$extract = Join-Path $dest 'files'
if (-not (Test-Path $extract)) { New-Item -ItemType Directory -Force $extract | Out-Null }
Expand-Archive -Path $zip -DestinationPath $extract -Force
$step = Get-ChildItem -Path $extract -Recurse -Include *.stp,*.step,*.STP,*.STEP |
  Sort-Object FullName |
  Select-Object -First 1
if (-not $step) { throw 'zip had no .stp/.step' }
$out = Join-Path $dest 'nist_pmi.stp'
Copy-Item $step.FullName $out -Force
Write-Host $out
