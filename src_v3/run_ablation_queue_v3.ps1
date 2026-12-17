param(
    [int]$CooldownMinutes = 10,
    [string[]]$OnlyRuns = @(),
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$ProjectDir = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).ProviderPath
$RunScript = Join-Path $ProjectDir 'run.ps1'
$QueueRoot = Join-Path $ProjectDir 'outputs_v3\ablations'
New-Item -ItemType Directory -Force -Path $QueueRoot | Out-Null
$LogFile = Join-Path $QueueRoot 'queue_status.log'

function Write-QueueLog {
    param([string]$Message)
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $Message"
    Write-Host $line
    if ($DryRun) { return }
    Add-Content -LiteralPath $LogFile -Value $line -Encoding UTF8
}

$Common = @(
    '--model', 'phdnet', '--train_compression', 'c23',
    '--batch_size', '64', '--num_workers', '4', '--prefetch_factor', '2',
    '--epochs', '20', '--min_epochs', '12', '--early_stop_patience', '8', '--warmup_epochs', '2',
    '--stage2_loc_epochs', '6'
)

$Jobs = @(
    @{ Name = '00_full';           Seed = 42;   Extra = @('--ablation', 'full') },
    @{ Name = '01_no_qpc';         Seed = 42;   Extra = @('--ablation', 'no_qpc') },
    @{ Name = '02_no_lfg';         Seed = 42;   Extra = @('--ablation', 'no_lfg') },
    @{ Name = '03_classical_freq'; Seed = 42;   Extra = @('--ablation', 'classical_freq') },
    @{ Name = '04_no_dfsc';        Seed = 42;   Extra = @('--ablation', 'no_dfsc') },
    @{ Name = '05_no_ccm';         Seed = 42;   Extra = @('--ablation', 'no_ccm') },
    @{ Name = '06_no_p7';          Seed = 42;   Extra = @('--ablation', 'full', '--lambda_rrr', '0.0', '--lambda_weak_mask', '0.0') },
    @{ Name = '08_no_loc';         Seed = 42;   Extra = @('--ablation', 'full', '--lambda_dice', '0.0', '--lambda_rrr', '0.0', '--lambda_weak_mask', '0.0', '--stage2_loc_epochs', '0') },
    @{ Name = '09_monochrome_pc';  Seed = 42;   Extra = @('--ablation', 'monochrome_pc') },
    @{ Name = '10_no_sbi';         Seed = 42;   Extra = @('--ablation', 'full', '--sbi_mode', 'none') },
    @{ Name = '11_sbi_full_face';  Seed = 42;   Extra = @('--ablation', 'full', '--sbi_mode', 'full_face') },
    @{ Name = '12_no_freqdrop';    Seed = 42;   Extra = @('--ablation', 'full', '--freq_drop_prob', '0.0') },
    @{ Name = '13_no_her';         Seed = 42;   Extra = @('--ablation', 'full', '--disable_her') },
    @{ Name = '14_no_edge_guide';  Seed = 42;   Extra = @('--ablation', 'full', '--disable_edge_guide') },
    @{ Name = '15_bce_dice';       Seed = 42;   Extra = @('--ablation', 'full', '--loc_loss_mode', 'bce_dice') },
    @{ Name = '16_baseline';       Seed = 42;   Extra = @('--ablation', 'baseline', '--lambda_dice', '0.0', '--lambda_ccm', '0.0', '--lambda_rrr', '0.0', '--lambda_weak_mask', '0.0', '--stage2_loc_epochs', '0') },
    @{ Name = '00_full';           Seed = 123;  Extra = @('--ablation', 'full') },
    @{ Name = '00_full';           Seed = 456;  Extra = @('--ablation', 'full') },
    @{ Name = '00_full';           Seed = 789;  Extra = @('--ablation', 'full') },
    @{ Name = '00_full';           Seed = 1024; Extra = @('--ablation', 'full') }
)

$OnlyRuns = @($OnlyRuns | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
if ($OnlyRuns.Count -gt 0) {
    $Jobs = @($Jobs | Where-Object { $OnlyRuns -contains "$($_.Name)/seed$($_.Seed)" -or $OnlyRuns -contains $_.Name })
}

Push-Location $ProjectDir
try {
    if (-not $DryRun) {
        & podman ps | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-QueueLog 'Podman not reachable, trying podman machine start...'
            & podman machine start | Out-Null
            Start-Sleep -Seconds 5
            & podman ps | Out-Null
            if ($LASTEXITCODE -ne 0) { throw 'Could not reach the Podman machine.' }
        }
    }
    Write-QueueLog "Queue started: $($Jobs.Count) runs, cooldown $CooldownMinutes min"
    $ranAny = $false
    foreach ($job in $Jobs) {
        $tag = "$($job.Name)/seed$($job.Seed)"
        $relDir = "outputs_v3/ablations/$($job.Name)/seed$($job.Seed)"
        $absDir = Join-Path $ProjectDir ($relDir -replace '/', '\')
        $doneMarker = Join-Path $absDir 'COMPLETED'
        if (Test-Path -LiteralPath $doneMarker) {
            Write-QueueLog "[$tag] already completed, skipping."
            continue
        }
        $trainArgs = @('-ExecutionPolicy', 'Bypass', '-File', $RunScript, '-Gpu', 'src_v3/train_v3.py') + $Common + $job.Extra + @('--seed', "$($job.Seed)", '--output_dir', $relDir)
        if (Test-Path -LiteralPath (Join-Path $absDir 'latest.pt')) {
            $trainArgs += @('--resume', 'auto')
            Write-QueueLog "[$tag] resuming from latest.pt"
        } else {
            Write-QueueLog "[$tag] starting"
        }
        if ($DryRun) {
            Write-Host ("powershell " + ($trainArgs -join ' '))
            continue
        }
        if ($ranAny -and $CooldownMinutes -gt 0) {
            Write-QueueLog "GPU cooldown ($CooldownMinutes min)..."
            Start-Sleep -Seconds ($CooldownMinutes * 60)
        }
        $ranAny = $true
        New-Item -ItemType Directory -Force -Path $absDir | Out-Null
        & powershell @trainArgs
        if ($LASTEXITCODE -ne 0) {
            Write-QueueLog "[$tag] FAILED (exit=$LASTEXITCODE). Queue stopped."
            exit $LASTEXITCODE
        }
        Set-Content -LiteralPath $doneMarker -Value (Get-Date -Format o) -Encoding UTF8
        Write-QueueLog "[$tag] completed."
    }
    Write-QueueLog 'Queue finished.'
} finally {
    Pop-Location
}
