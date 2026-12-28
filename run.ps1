$ErrorActionPreference = 'Stop'
$Build = $false
$Gpu = $false
$Offline = $false
$Port = 0
$Arguments = [System.Collections.Generic.List[string]]::new()
foreach ($Argument in $args) { $Arguments.Add([string]$Argument) }

while ($Arguments.Count -gt 0) {
    if ($Arguments[0] -in @('-Build', '--build')) {
        $Build = $true
        $Arguments.RemoveAt(0)
    } elseif ($Arguments[0] -in @('-Gpu', '--gpu')) {
        $Gpu = $true
        $Arguments.RemoveAt(0)
    } elseif ($Arguments[0] -in @('-Offline', '--offline')) {
        $Offline = $true
        $Arguments.RemoveAt(0)
    } elseif ($Arguments[0] -in @('-Port', '--port') -and $Arguments.Count -gt 1) {
        $Port = [int]$Arguments[1]
        $Arguments.RemoveRange(0, 2)
    } else {
        break
    }
}

if ($Arguments.Count -lt 1) {
    throw 'Kullanım: run.ps1 [-Build] [-Gpu] [-Offline | -Port N] src/phdnet/cli.py <komut> [argümanlar...]'
}

if ($Offline -and $Port) { throw '-Offline ve -Port birlikte kullanılamaz.' }

$ScriptPath = $Arguments[0]
$ScriptArgs = @()
if ($Arguments.Count -gt 1) {
    $ScriptArgs = $Arguments.GetRange(1, $Arguments.Count - 1).ToArray()
}

$ProjectDir = (Resolve-Path -LiteralPath $PSScriptRoot).ProviderPath
$Image = if ($env:PHD_NET_IMAGE) { $env:PHD_NET_IMAGE } else { 'localhost/phd-net-dev:latest' }

if (-not (Get-Command podman -ErrorAction SilentlyContinue)) {
    throw 'Podman bulunamadı. Podman Desktop kurulumunu ve Podman makinesinin çalıştığını kontrol edin.'
}

$ProjectDatasets = Join-Path $ProjectDir 'datasets'
if ($env:PHD_NET_DATASETS) {
    $DatasetsHost = $env:PHD_NET_DATASETS
} else {
    $DatasetsHost = $ProjectDatasets
}

if ($env:PHD_NET_DATASETS -and -not (Test-Path -LiteralPath $DatasetsHost -PathType Container)) {
    throw "PHD_NET_DATASETS dizini bulunamadı: $DatasetsHost"
}
if (Test-Path -LiteralPath $DatasetsHost -PathType Container) {
    $DatasetsHost = (Resolve-Path -LiteralPath $DatasetsHost).ProviderPath
}

$ImageExists = $false
& podman image exists $Image
if ($LASTEXITCODE -eq 0) { $ImageExists = $true }

if ($Build -or -not $ImageExists) {
    & podman build --file (Join-Path $ProjectDir 'Containerfile') --tag $Image $ProjectDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$PodmanArgs = @(
    'run', '--rm',
    '--shm-size', '4g',
    '--volume', "${ProjectDir}:/workspace",
    '--workdir', '/workspace',
    '--env', 'PYTHONPATH=/workspace/src:/workspace',
    # Blocks over 1 MB go straight back to the system. Otherwise the per-batch mask buffers fragment
    # the glibc heap: +200 KB per frame, 22 GB on the 109k frames of DFD, and the VM hangs.
    '--env', 'MALLOC_MMAP_THRESHOLD_=1048576',
    # Persistent Hugging Face cache (timm pretrained backbones). Without it every --rm container
    # downloads the weights again, and a failed download used to fall back to random init.
    '--env', 'HF_HOME=/workspace/models/hf_cache'
)

if (Test-Path -LiteralPath $DatasetsHost -PathType Container) {
    $PodmanArgs += @('--volume', "${DatasetsHost}:/datasets:ro")
    $DatasetsContainer = '/datasets'
} else {
    $DatasetsContainer = '/workspace/datasets'
}
$PodmanArgs += @('--env', "PHD_NET_DATASETS=$DatasetsContainer")

$FfppHost = $null
if ($env:PHD_NET_FFPP) {
    if (-not (Test-Path -LiteralPath $env:PHD_NET_FFPP -PathType Container)) {
        throw "PHD_NET_FFPP dizini bulunamadı: $($env:PHD_NET_FFPP)"
    }
    $FfppHost = $env:PHD_NET_FFPP
}

if ($FfppHost -and (Test-Path -LiteralPath $FfppHost -PathType Container)) {
    $FfppResolved = (Resolve-Path -LiteralPath $FfppHost).ProviderPath
    $PodmanArgs += @('--volume', "${FfppResolved}:/datasets_ffpp:ro")
    $PodmanArgs += @('--env', 'PHD_NET_FFPP=/datasets_ffpp')
}

$CelebdfHost = $null
if ($env:PHD_NET_CELEBDF) {
    if (-not (Test-Path -LiteralPath $env:PHD_NET_CELEBDF -PathType Container)) {
        throw "PHD_NET_CELEBDF dizini bulunamadı: $($env:PHD_NET_CELEBDF)"
    }
    $CelebdfHost = $env:PHD_NET_CELEBDF
}

if ($CelebdfHost -and (Test-Path -LiteralPath $CelebdfHost -PathType Container)) {
    $CelebdfResolved = (Resolve-Path -LiteralPath $CelebdfHost).ProviderPath
    $PodmanArgs += @('--volume', "${CelebdfResolved}:/datasets_celebdf:ro")
    $PodmanArgs += @('--env', 'PHD_NET_CELEBDF=/datasets_celebdf')
}

if ($Gpu) {
    $PodmanArgs += @(
        '--device', '/dev/dxg',
        '--volume', '/usr/lib/wsl:/usr/lib/wsl:ro',
        '--env', 'LD_LIBRARY_PATH=/usr/lib/wsl/lib:/opt/conda/lib'
    )
}

# -Offline: no network at all. -Port N: the page of the demo server, reachable only from this computer.
if ($Offline) { $PodmanArgs += @('--network', 'none', '--env', 'HF_HUB_OFFLINE=1') }
if ($Port) { $PodmanArgs += @('--init', '--publish', "127.0.0.1:${Port}:${Port}", '--env', 'HF_HUB_OFFLINE=1') }

$ContainerScript = $ScriptPath.Replace('\', '/')
$PodmanArgs += @($Image, 'python3', $ContainerScript)
if ($ScriptArgs) { $PodmanArgs += $ScriptArgs }

& podman @PodmanArgs
exit $LASTEXITCODE
