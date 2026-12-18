param([ValidateSet('phase1','phase2')][string]$Phase='phase1',[int]$Epochs=150,[int]$SessionMinutes=105,[switch]$Commit)
$ErrorActionPreference='Stop'
Set-Location (Join-Path $PSScriptRoot '../..')
if ((git branch --show-current) -ne 'study/temporal-dl-recovery') { throw 'Wrong branch' }
$python='.venv/Scripts/python.exe'
$local='data/derived/temporal_dl_recovery'
$results='results/temporal_dl_recovery'
New-Item -ItemType Directory -Force $local | Out-Null
$guard=[IO.File]::Open((Join-Path $local 'queue.lock'),[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
try {
    & $python scripts/temporal_dl_recovery/qa.py
    if ($LASTEXITCODE) { throw 'QA gate failed' }
    $phases=if ($Phase -eq 'phase1') { @('phase1','phase2') } else { @('phase2') }
    foreach ($name in $phases) {
        & $python scripts/temporal_dl_recovery/report.py $name --epochs $Epochs
        if ($LASTEXITCODE) { throw 'Status report failed' }
        $status=Join-Path $results "$name/RUN_STATUS.json"
        while ((Get-Content -LiteralPath $status -Raw | ConvertFrom-Json).status -ne 'COMPLETED') {
            & $python scripts/temporal_dl_recovery/recovery_train.py $name --epochs $Epochs --minutes $SessionMinutes
            if ($LASTEXITCODE) { throw "$name training failed with exit $LASTEXITCODE" }
            & $python scripts/temporal_dl_recovery/report.py $name --epochs $Epochs
            if ($LASTEXITCODE) { throw "$name report failed" }
        }
        if ($Commit) {
            git add -- "$results/$name"
            if ($LASTEXITCODE) { throw 'git add failed' }
            git diff --cached --check
            if ($LASTEXITCODE) { throw 'git diff failed' }
            if (git diff --cached --name-only) {
                git commit -m "Complete DiaGraMo Temporal DL Recovery $name"
                if ($LASTEXITCODE) { throw 'git commit failed' }
            }
        }
    }
} finally {
    $guard.Dispose()
}
