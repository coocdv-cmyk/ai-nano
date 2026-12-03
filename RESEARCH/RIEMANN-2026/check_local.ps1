# Local statement check for the 2026 Riemann Hypothesis challenge.
#
# This typechecks the five theorem *statements* in Challenge.lean against the
# pinned Mathlib. It does NOT verify the 61.57 GB proof, which needs ~100 GB RAM.
#
# Prerequisites: Elan (https://github.com/leanprover/elan) and Git.
# First run downloads Mathlib and its build cache (several GB).
#
# Usage:  powershell -ExecutionPolicy Bypass -File .\check_local.ps1

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $here

try {
    $elanBin = Join-Path $env:USERPROFILE '.elan\bin'
    if (Test-Path $elanBin) { $env:Path = "$elanBin;$env:Path" }

    if (-not (Get-Command lake -ErrorAction SilentlyContinue)) {
        throw "Lake not found. Install Elan, then reopen the shell."
    }

    Write-Host "== toolchain =="
    lake --version
    lean --version

    if (-not (Test-Path '.lake\packages\mathlib')) {
        Write-Host "== fetching Mathlib (first run only) =="
        lake update
    }

    Write-Host "== fetching Mathlib build cache =="
    lake exe cache get

    Write-Host "== typechecking the five statements =="
    lake env lean Challenge.lean
    $code = $LASTEXITCODE
    if ($code -ne 0) { throw "Challenge.lean failed to elaborate (exit $code)" }

    Write-Host ""
    Write-Host "OK: the five statements elaborate against Mathlib at the pinned revision."
    Write-Host "Reminder: this checks the statement, not the proof."
}
finally {
    Pop-Location
}
