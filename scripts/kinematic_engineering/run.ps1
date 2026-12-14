param([ValidateSet('E0','E1','E2','E3','E4')][string]$Start = 'E0')
$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '../..'))
$private = 'data/derived/kinematic_engineering'
New-Item -ItemType Directory -Force $private | Out-Null
$lock = [IO.File]::Open((Join-Path (Get-Location).Path "$private/workflow.lock"),[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
$env:OMP_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$phases=@('E0','E1','E2','E3','E4')
try {
    foreach ($phase in $phases[([Array]::IndexOf($phases,$Start))..4]) {
        if ((git branch --show-current) -ne 'study/kinematic-engineering-optimization') { throw 'Engineering branch is required' }
        $path = "results/kinematic_engineering/$phase/RUN_STATUS.json"
        if ((Test-Path $path) -and ((Get-Content -Raw $path | ConvertFrom-Json).status -eq 'COMPLETED')) { continue }
        $tag = Get-Date -Format 'yyyyMMdd-HHmmss'
        $entry = if ($phase -eq 'E0') { @('scripts/kinematic_engineering/diagnostics.py') } else { @('scripts/kinematic_engineering/engineering.py',$phase) }
        $worker = Start-Process -FilePath '.venv/Scripts/python.exe' -ArgumentList $entry -WindowStyle Hidden -Wait -PassThru `
            -RedirectStandardOutput "$private/$phase-$tag.stdout.log" -RedirectStandardError "$private/$phase-$tag.stderr.log"
        if ($worker.ExitCode -ne 0) { throw "$phase failed. Check $private/$phase-$tag.stderr.log" }
        if ($phase -eq 'E2') {
            & '.venv/Scripts/python.exe' 'scripts/kinematic_engineering/feature_details.py'
            if ($LASTEXITCODE) { throw 'E2 feature-level audit failed' }
        }
    }
} finally { $lock.Dispose() }
