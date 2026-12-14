param([ValidateSet('GPU','CPU','Scaling')][string]$Queue,[switch]$Publish,[int]$AfterPid)
$ErrorActionPreference='Stop'
Set-Location (Join-Path $PSScriptRoot '../..')
$branch='study/temporal-engineering-optimization'
if ((git branch --show-current) -ne $branch) { throw "Expected $branch" }
$local='data/derived/temporal_engineering'
$p='.venv/Scripts/python.exe'

function Run($script,[string[]]$arguments=@()) {
    & $p "scripts/temporal_engineering/$script.py" @arguments
    if ($LASTEXITCODE) { throw "$script returned $LASTEXITCODE" }
}
function Save-Phase($name,[string[]]$files) {
    $out="results/temporal_engineering/$name"
    if (-not (Test-Path "$out/RUN_STATUS.json")) { throw "Missing completion marker for $name" }
    if (!$Publish) { return }
    if (git ls-tree HEAD -- "$out/RUN_STATUS.json") { return }
    $lock=Join-Path $local 'publish.lock'
    $guard=$null
    $deadline=[DateTime]::UtcNow.AddMinutes(2)
    while (!$guard) {
        try { $guard=[IO.File]::Open($lock,[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None) }
        catch [IO.IOException] { if ([DateTime]::UtcNow -gt $deadline) { throw }; Start-Sleep -Seconds 1 }
    }
    try {
        $paths=@($out)+@($files | ForEach-Object { "scripts/temporal_engineering/$_" })
        git add -- @paths
        if ($LASTEXITCODE) { throw 'git add failed' }
        git diff --cached --check
        if ($LASTEXITCODE) { throw 'git diff failed' }
        if (@(git diff --cached --name-only).Count) {
            git commit -m "Complete DiaGraMo Temporal engineering $name"
            if ($LASTEXITCODE) { throw 'git commit failed' }
        }
        git push origin $branch
        if ($LASTEXITCODE) { throw 'git push failed' }
    } finally {
        $guard.Dispose()
    }
}
if ($Queue -eq 'Scaling') {
    if ($AfterPid) {
        while (Get-Process -Id $AfterPid -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 10 }
    }
    if (!(Test-Path 'results/temporal_engineering/D2/RUN_STATUS.json')) { throw 'D2 must finish before scaling' }
    if (!(Test-Path 'results/temporal_engineering/D4/RUN_STATUS.json')) { throw 'D4 must finish before scaling' }
    $scaling=@('scale_study.py','scaling_model.py','scaling_data.py','scaling_train.py','scaling_probes.py','run.ps1')
    if (!(Test-Path 'results/temporal_engineering/D5_Pilot/RUN_STATUS.json')) { Run scale_study @('--pilot') }
    Save-Phase D5_Pilot $scaling
    if (!(Test-Path 'results/temporal_engineering/D5/RUN_STATUS.json')) { Run scale_study }
    Save-Phase D5 $scaling
} elseif ($Queue -eq 'CPU') {
    if (!(Test-Path 'results/temporal_engineering/D3_Convolution/RUN_STATUS.json')) {
        Run convolution @('cache')
        if (!(Test-Path "$local/convolution_pilot.json")) { Run convolution @('pilot') }
        Run convolution @('cv')
    }
    Save-Phase D3_Convolution @('convolution.py')
} else {
    if (!(Test-Path 'results/temporal_engineering/D1/RUN_STATUS.json')) {
        Run panels
        if (!(Test-Path "$local/pilot.json")) { Run diagnostics @('--pilot') }
        Run replay
        Run diagnostics
    }
    Save-Phase D1 @('run.ps1','panels.py','replay.py','model.py','train.py','diagnostics.py')
    if (!(Test-Path 'results/temporal_engineering/D2/RUN_STATUS.json')) {
        if (!(Test-Path "$local/micro_batch.json")) { Run throughput }
        Run tuning
    }
    Save-Phase D2 @('tuning.py','train.py','model.py','throughput.py','study.py','run.ps1')
    if (!(Test-Path 'results/temporal_engineering/D3_Representation/RUN_STATUS.json')) {
        if (!(Test-Path "$local/long_window_pilot.json")) { Run long_window_profile }
        Run representation
    }
    Save-Phase D3_Representation @('representation.py','long_window_profile.py','model.py','train.py','run.ps1')
    if (!(Test-Path 'results/temporal_engineering/D4/RUN_STATUS.json')) { Run self_supervised }
    Save-Phase D4 @('self_supervised.py')
}
