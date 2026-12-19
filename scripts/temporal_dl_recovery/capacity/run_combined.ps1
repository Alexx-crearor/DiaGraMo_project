param([int]$AfterPid=0,[int]$SessionMinutes=105)
$ErrorActionPreference='Stop'
Set-Location (Join-Path $PSScriptRoot '../../..')
$python='.venv/Scripts/python.exe'
$branch='study/temporal-dl-recovery'
$results='results/temporal_dl_recovery'
$logroot='data/derived/temporal_dl_recovery'
if ((git branch --show-current) -ne $branch) { throw 'Wrong branch' }
$only=[IO.File]::Open((Join-Path $logroot 'combined.lock'),[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
try {
    if ($AfterPid) { Wait-Process -Id $AfterPid -ErrorAction SilentlyContinue }
    while ($true) {
        & $python scripts/temporal_dl_recovery/capacity/combined_report.py
        if ($LASTEXITCODE) { throw 'Combined report failed' }
        foreach ($candidate in (Get-ChildItem $results -Directory | Where-Object Name -match '^(combined|completed_V3-.*)$')) {
            $rel="$results/$($candidate.Name)"
            if (Test-Path "$rel/RUN_STATUS.json") {
                if (!(git ls-tree HEAD -- "$rel/RUN_STATUS.json")) {
                    git add -- "$rel"
                    if ($LASTEXITCODE) { throw 'Git add failed' }
                    git diff --cached --check
                    if ($LASTEXITCODE) { throw 'Git diff check failed' }
                    git commit -m "Record DiaGraMo $($candidate.Name) results" -- "$rel"
                    if ($LASTEXITCODE) { throw 'Git commit failed' }
                }
                git push origin $branch
                if ($LASTEXITCODE) { Write-Warning 'Git push failed and will retry in the next cycle' }
            }
        }
        if (Test-Path "$results/combined/RUN_STATUS.json") {
            $state=Get-Content "$results/combined/RUN_STATUS.json" -Raw | ConvertFrom-Json
            if ($state.status -eq 'COMPLETED') { break }
        }
        & $python scripts/temporal_dl_recovery/capacity/combined_train.py --minutes $SessionMinutes
        if ($LASTEXITCODE) {
            Write-Warning "Worker exited with code $LASTEXITCODE. Retrying once from checkpoint."
            Start-Sleep -Seconds 30
            & $python scripts/temporal_dl_recovery/capacity/combined_train.py --minutes $SessionMinutes
            if ($LASTEXITCODE) { throw 'Repeated combined worker failure. See error log.' }
        }
    }
} finally { $only.Dispose() }
