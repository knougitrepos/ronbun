param(
    [Parameter(Mandatory=$true)]
    [int] $DevelopmentProcessId,
    [switch] $KeepRawResults
)

$ErrorActionPreference = 'Stop'
$repository = 'C:/ronbun'
$trainingRepo = 'F:/FaceX-Zoo/fine-tune'
$runRoot = 'F:/models/facex/diagnostics/survface_clean_v3_transfer_controls_v1/clean-v3-controls-s8972-v1'
$phaseArguments = @()
if ($KeepRawResults) { $phaseArguments += '--keep-raw-results' }

function Get-CleanV3DevelopmentComplete {
    $knownHeads = @('adaface','magface')
    $controls = @('C0_clean_v3_baseline','A2_backbone_lr_1e5','A3_backbone_frozen',
                  'B1_aspect_pad','B2_pfld_5pt_fallback','B3_lowres_degradation_aug')
    foreach ($head in $knownHeads) {
        foreach ($control in $controls) {
            $jobPath = Join-Path $runRoot "development/$head/$control"
            if (-not (Test-Path -LiteralPath (Join-Path $jobPath 'COMPLETED'))) { return $false }
        }
    }
    return (-not (Test-Path -LiteralPath (Join-Path $runRoot 'development.lock')))
}

try {
    Write-Output "$(Get-Date -Format o) Watching development Python PID $DevelopmentProcessId"
    while (-not (Get-CleanV3DevelopmentComplete)) {
        $running = Get-CimInstance Win32_Process -Filter "ProcessId=$DevelopmentProcessId"
        if (-not $running -or $running.CommandLine -notlike '*modules.survface_clean_v3_controls*development*') {
            if (Get-CleanV3DevelopmentComplete) { break }
            throw "Development stopped before all twelve controls completed. Read the training receipts before resuming."
        }
        Start-Sleep -Seconds 30
    }
    Write-Output "$(Get-Date -Format o) Resolving the sealed development gate and starting full-ID training."
    Push-Location -LiteralPath $trainingRepo
    try {
        py -3.11 -B -u -m modules.survface_clean_v3_promotion full @phaseArguments
        if ($LASTEXITCODE -ne 0) { throw "Full-ID training failed with exit code $LASTEXITCODE." }
    } finally {
        Pop-Location
    }
    Write-Output "$(Get-Date -Format o) Starting official compression and calibration evaluation."
    Push-Location -LiteralPath $repository
    try {
        $bundle = ''
        py -3.11 -B -u -m research.experiments.facex_clean_v3_transfer @phaseArguments | ForEach-Object {
            Write-Output $_
            if ($_ -like '*clean_v3_transfer_study_v1*clean-v3-*' -and (Test-Path -LiteralPath $_ -PathType Container)) {
                $bundle = $_
            }
        }
        if ($LASTEXITCODE -ne 0 -or -not $bundle) { throw "Official compression evaluation did not publish a bundle." }
        py -3.11 -B -u -m research.experiments.facex_clean_v3_report "$bundle"
        if ($LASTEXITCODE -ne 0) { throw "Final report and protected-artifact audit failed." }
    } finally {
        Pop-Location
    }
    Write-Output "$(Get-Date -Format o) Training, evaluation, report, and retention complete."
} catch {
    Write-Error $_
    exit 1
}
