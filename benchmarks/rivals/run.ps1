# Runs rivals.py in the sota-bench image. No network: the rival code is third-party. Options go to `phdnet measure`.
$ErrorActionPreference = 'Stop'
$Project = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).ProviderPath
$Sota = if ($env:SOTA_BENCH_DIR) { $env:SOTA_BENCH_DIR } else { 'D:\sota_benchmarks' }
$Datasets = if ($env:PHD_NET_DATASETS) { $env:PHD_NET_DATASETS } else { Join-Path $Project 'datasets' }
& podman run --rm --network none --shm-size 4g `
    --volume "${Project}:/workspace" --volume "${Sota}:/sota:ro" --volume "${Datasets}:/datasets:ro" --workdir /workspace `
    --env PYTHONPATH=/workspace/src --env PHD_NET_DATASETS=/datasets --env MALLOC_MMAP_THRESHOLD_=1048576 `
    --env PYTHONDONTWRITEBYTECODE=1 --env NO_ALBUMENTATIONS_UPDATE=1 `
    --device /dev/dxg --volume /usr/lib/wsl:/usr/lib/wsl:ro --env LD_LIBRARY_PATH=/usr/lib/wsl/lib:/opt/conda/lib `
    localhost/sota-bench:latest python3 benchmarks/rivals/rivals.py @args
exit $LASTEXITCODE
