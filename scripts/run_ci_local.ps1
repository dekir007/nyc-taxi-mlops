# Local CI simulation script (mirrors .github/workflows/ci.yml)
$ErrorActionPreference = "Stop"

Write-Host "=== Step 1: Ruff Linter ===" -ForegroundColor Cyan
.\.venv\Scripts\ruff.exe check src tests

Write-Host "`n=== Step 2: Pytest (Unit + Data Contract Tests) ===" -ForegroundColor Cyan
.\.venv\Scripts\pytest.exe -v

Write-Host "`nALL CI CHECKS PASSED!" -ForegroundColor Green
