param([int]$TunePid = 0, [int]$CachePid = 0, [int]$TuneWorkers = 4, [switch]$Publish)
$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '../..'))
$branch='study/advanced-signal-processing'
if ((git branch --show-current) -ne $branch) { throw 'Select the advanced signal research branch' }
$dir='data/derived/advanced_signal'
New-Item -ItemType Directory -Force $dir | Out-Null
$guard=[IO.File]::Open((Join-Path (Get-Location).Path "$dir/workflow.lock"),[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
$env:OPENBLAS_NUM_THREADS='2'; $env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:NUMBA_NUM_THREADS='4'
$phases=@('A1','A2','A3','A4')
$done=@{}
function Launch($key,$entry) {
    $tag=Get-Date -Format 'yyyyMMdd-HHmmss'
    Start-Process -FilePath '.venv/Scripts/python.exe' -ArgumentList $entry -WindowStyle Hidden -WorkingDirectory (Get-Location).Path -PassThru `
        -RedirectStandardOutput "$dir/$key-$tag.stdout.log" -RedirectStandardError "$dir/$key-$tag.stderr.log"
}
function Complete($phase) {
    $path="results/advanced_signal/$phase/RUN_STATUS.json"
    (Test-Path $path) -and ((Get-Content -Raw $path | ConvertFrom-Json).status -eq 'COMPLETED')
}
function PublishPhase($phase) {
    if ((git branch --show-current) -ne $branch) { throw 'Research branch changed' }
    if (@(git diff --cached --name-only).Count) { throw 'Git index already contains staged work' }
    $paths=@("results/advanced_signal/$phase",'results/advanced_signal/PROTOCOL_VI.md','scripts/advanced_signal/shared.py','scripts/advanced_signal/run.ps1','scripts/advanced_signal/requirements-extra.txt')
    if ($phase -eq 'A1') { $paths+=@('scripts/advanced_signal/tune.py') }
    if ($phase -in @('A2','A3')) { $paths+=@('scripts/advanced_signal/signals.py','scripts/advanced_signal/benchmark.py','scripts/advanced_signal/fidelity.py') }
    if ($phase -eq 'A4') { $paths+=@('scripts/advanced_signal/explain.py') }
    git add -- @paths
    if ($LASTEXITCODE) { throw 'git add failed' }
    git diff --cached --check
    if ($LASTEXITCODE) { throw 'whitespace check failed' }
    if (@(git diff --cached --name-only).Count) {
        git commit -m "Complete DiaGraMo advanced signal study $phase"
        if ($LASTEXITCODE) { throw 'git commit failed' }
    }
    git push -u origin $branch
    if ($LASTEXITCODE) { throw 'git push failed' }
}
try {
    if (-not (Complete 'A1') -and -not $TunePid) { $TunePid=(Launch 'tune' @('scripts/advanced_signal/tune.py','--workers',$TuneWorkers.ToString())).Id }
    if (-not (Complete 'A2') -and -not $CachePid) { $CachePid=(Launch 'signals' @('scripts/advanced_signal/signals.py','--workers','2')).Id }
    $signalProcess=$null
    $signalPhase=$null
    while ($done.Count -lt 4) {
        foreach ($phase in $phases) {
            if (!$done.ContainsKey($phase) -and (Complete $phase)) {
                if ($Publish) { PublishPhase $phase }
                $done[$phase]=$true
            }
        }
        if (!$done.ContainsKey('A1') -and -not (Get-Process -Id $TunePid -ErrorAction SilentlyContinue)) {
            throw 'A1 stopped; inspect tune stderr and rerun to resume.'
        }
        if ($signalProcess -and $signalProcess.HasExited) {
            $signalProcess.WaitForExit()
            if (-not (Complete $signalPhase)) { throw "$signalPhase stopped; inspect its stderr (exit $($signalProcess.ExitCode))." }
            $signalProcess=$null
        }
        if (!$signalProcess -and ($CachePid -eq 0 -or -not (Get-Process -Id $CachePid -ErrorAction SilentlyContinue))) {
            $next=@('A2','A3','A4') | Where-Object { !$done.ContainsKey($_) } | Select-Object -First 1
            if ($next) {
                if ($next -eq 'A2' -and @(Get-ChildItem "$dir/raw_cache" -Filter '*.npz' -ErrorAction SilentlyContinue).Count -ne 258) { throw 'Raw cache incomplete; inspect signals stderr.' }
                $signalPhase=$next
                $entry=if ($next -eq 'A4') { @('scripts/advanced_signal/explain.py','--workers','2') } else { @('scripts/advanced_signal/benchmark.py',$next) }
                $signalProcess=Launch $next $entry
            }
        }
        if ($done.Count -lt 4) { Start-Sleep -Seconds 10 }
    }
} finally { $guard.Dispose() }
