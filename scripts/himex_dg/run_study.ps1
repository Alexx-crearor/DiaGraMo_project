param([ValidateSet('P1','P2','P3','P4')][string]$Start = 'P1')
$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '../..'))
$branch = 'study/hierarchical-cross-task-motor'
if ((git branch --show-current) -ne $branch) { throw 'Select the HiMEX-DG branch before running' }
$private = 'data/derived/himex_dg'
New-Item -ItemType Directory -Force $private | Out-Null
$lockPath = Join-Path $private 'workflow.lock'
$lock = [IO.File]::Open((Join-Path (Get-Location).Path $lockPath),[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
$phases = @('P1','P2','P3','P4')
try {
    foreach ($phase in $phases[([Array]::IndexOf($phases,$Start))..3]) {
        if ((git branch --show-current) -ne $branch) { throw 'The selected branch changed during research' }
        $result = "results/himex_dg/$phase"
        $status = "$result/RUN_STATUS.json"
        $complete = (Test-Path $status) -and ((Get-Content -Raw $status | ConvertFrom-Json).status -eq 'COMPLETED')
        if (-not $complete) {
            $tag = Get-Date -Format 'yyyyMMdd-HHmmss'
            $entry = if ($phase -eq 'P1') { @('scripts/himex_dg/p1.py') } else { @('scripts/himex_dg/features_experiment.py',$phase) }
            $phaseProcess = Start-Process -FilePath '.venv/Scripts/python.exe' -ArgumentList $entry -WindowStyle Hidden -Wait -PassThru `
                -RedirectStandardOutput "$private/$phase-$tag.stdout.log" -RedirectStandardError "$private/$phase-$tag.stderr.log"
            if ($phaseProcess.ExitCode -ne 0) { throw "$phase failed. Check $private/$phase-$tag.stderr.log" }
        }
        if ((Get-Content -Raw $status | ConvertFrom-Json).status -ne 'COMPLETED') { throw "$phase has incomplete coverage" }
        if (@(git diff --cached --name-only).Count) { throw 'The index contains other staged work' }
        $paths = @($result)
        if ($phase -eq 'P1') { $paths += @('scripts/himex_dg/p1.py','scripts/himex_dg/nested.py','scripts/himex_dg/plot_report.py','scripts/himex_dg/run_study.ps1','scripts/himex_dg/requirements-extra.txt') }
        if ($phase -eq 'P2') { $paths += @('scripts/himex_dg/representations.py','scripts/himex_dg/features_experiment.py','scripts/himex_dg/residuals.py') }
        git add -- @paths
        if ($LASTEXITCODE) { throw 'git add failed' }
        git diff --cached --check
        if ($LASTEXITCODE) { throw 'git diff --check failed' }
        if (@(git diff --cached --name-only).Count) {
            git commit -m "Complete HiMEX-DG $phase evaluation"
            if ($LASTEXITCODE) { throw 'git commit failed' }
        }
        git push origin $branch
        if ($LASTEXITCODE) { throw 'git push failed' }
    }
} finally {
    $lock.Dispose()
}
