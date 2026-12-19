param([Parameter(Mandatory=$true)][int]$QueuePid,[string]$Log='combined.stdout.log')
$ErrorActionPreference='Stop'
Set-Location (Join-Path $PSScriptRoot '../../..')
$root='data/derived/temporal_dl_recovery'
$latest=Join-Path $root 'combined_live.json'
$source=Join-Path $root $Log
$worker=Get-Process -Id $QueuePid
$started=$worker.StartTime
while ($true) {
    $worker=Get-Process -Id $QueuePid -ErrorAction SilentlyContinue
    if (!$worker -or $worker.StartTime -ne $started) { break }
    $tail=if (Test-Path $source) { @(Get-Content -LiteralPath $source -Tail 500) } else { @() }
    $epochPattern='^(V3-\S+)\s+(\d+)\s+(\S+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+(\S+)$'
    $records=foreach ($line in $tail) {
        if ($line -match $epochPattern) {
            [pscustomobject]@{model=$Matches[1];outer_fold=[int]$Matches[2];fit=$Matches[3];
                epoch=[int]$Matches[4];train_seconds=[double]$Matches[5];train_bce=[double]$Matches[6];
                validation_bce=$Matches[7]}
        }
    }
    $part=$records | Select-Object -Last 1
    $done=[ordered]@{}
    foreach ($name in 'V3-Small','V3-Base','V3-Large') {
        $done[$name]=@(Get-ChildItem "$root/combined/$name-?.json" -ErrorAction SilentlyContinue).Count
    }
    $checkpoint=Get-ChildItem "$root/fits/V3-*.pt" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1 -ExpandProperty Name
    $gpu=& nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits
    $currentEta=$null
    if ($part -and $part.fit -like '*-inner*' -and $part.epoch -lt 8) {
        $currentEta=[math]::Round((8-$part.epoch)*$part.train_seconds)
    }
    $status=[ordered]@{updated=(Get-Date).ToString('o');queue=$QueuePid;last_epoch=$part;completed_outer_folds=$done;
        last_checkpoint=$checkpoint;recent_pauses=@($tail | Where-Object { $_ -match '^(PAUSED|RESOURCE HOLD|WARNING: Worker)' } |
            Select-Object -Last 5 | ForEach-Object { $_.ToString() });
        gpu_mib_total_util_temperature=[string]$gpu;estimated_training_seconds_to_epoch8=$currentEta}
    [IO.File]::WriteAllText((Join-Path (Get-Location) "$latest.tmp"),($status | ConvertTo-Json -Depth 5))
    Move-Item -LiteralPath "$latest.tmp" -Destination $latest -Force
    Start-Sleep -Seconds 30
}
