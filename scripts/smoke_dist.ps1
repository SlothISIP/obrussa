$ErrorActionPreference = "Stop"
$zip = "dist/obrussa-win64.zip"
$out = "$env:TEMP/obrussa-smoke-$(Get-Random)"
Expand-Archive $zip $out -Force
$exe = "$out/obrussa-win64/obrussa-cad.exe"

# Removes every path of the development machine. If it dies here, the zip is incomplete.
$env:PATH = "$env:SystemRoot\system32;$env:SystemRoot"
Remove-Item Env:QT_PLUGIN_PATH -ErrorAction SilentlyContinue
Remove-Item Env:OBRUSSA_OCCT_RESOURCES -ErrorAction SilentlyContinue

foreach ($f in @("--obrussa-roundtrip","--cand-prove","--pick-prove","--nl-prove","--llm-http-prove","--sketch-prove")) {
  & $exe $f
  if ($LASTEXITCODE -ne 0) { throw "smoke $f exit $LASTEXITCODE" }
}
Write-Host "dist smoke OK"
