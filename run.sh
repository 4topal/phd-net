#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${PHD_NET_IMAGE:-localhost/phd-net-dev:latest}"
USE_GPU=0
BUILD_IMAGE=0

while (($#)); do
    case "$1" in
        --gpu)
            USE_GPU=1
            shift
            ;;
        --build)
            BUILD_IMAGE=1
            shift
            ;;
        *)
            break
            ;;
    esac
done

if (($# < 1)); then
    echo "Kullanım: ./run.sh [--build] [--gpu] src/phdnet/cli.py <komut> [argümanlar...]" >&2
    exit 2
fi

if ! command -v podman >/dev/null 2>&1; then
    echo "Podman bulunamadı. Önce Podman'ı kurup çalışır duruma getirin." >&2
    exit 127
fi

if [[ -n "${PHD_NET_DATASETS:-}" ]]; then
    DATASETS_HOST="${PHD_NET_DATASETS}"
    if [[ "${DATASETS_HOST}" == "~/"* ]]; then
        DATASETS_HOST="${HOME}/${DATASETS_HOST#\~/}"
    fi
else
    DATASETS_HOST="${PROJECT_DIR}/datasets"
fi

if [[ -n "${PHD_NET_DATASETS:-}" && ! -d "${DATASETS_HOST}" ]]; then
    echo "PHD_NET_DATASETS dizini bulunamadı: ${DATASETS_HOST}" >&2
    exit 2
fi
if [[ -d "${DATASETS_HOST}" ]]; then
    DATASETS_HOST="$(cd "${DATASETS_HOST}" && pwd)"
fi

if ((BUILD_IMAGE)) || ! podman image exists "${IMAGE}"; then
    podman build --file "${PROJECT_DIR}/Containerfile" --tag "${IMAGE}" "${PROJECT_DIR}"
fi

MOUNT_ARGS=(--volume "${PROJECT_DIR}:/workspace:z")
DATASETS_CONTAINER="/workspace/datasets"
if [[ -d "${DATASETS_HOST}" ]]; then
    MOUNT_ARGS+=(--volume "${DATASETS_HOST}:/datasets:ro,z")
    DATASETS_CONTAINER="/datasets"
fi

FFPP_HOST=""
if [[ -n "${PHD_NET_FFPP:-}" ]]; then
    if [[ ! -d "${PHD_NET_FFPP}" ]]; then
        echo "PHD_NET_FFPP dizini bulunamadı: ${PHD_NET_FFPP}" >&2
        exit 2
    fi
    FFPP_HOST="${PHD_NET_FFPP}"
fi

CELEBDF_HOST=""
if [[ -n "${PHD_NET_CELEBDF:-}" ]]; then
    if [[ ! -d "${PHD_NET_CELEBDF}" ]]; then
        echo "PHD_NET_CELEBDF dizini bulunamadı: ${PHD_NET_CELEBDF}" >&2
        exit 2
    fi
    CELEBDF_HOST="${PHD_NET_CELEBDF}"
fi

EXTRA_ENV_ARGS=()
if [[ -n "${FFPP_HOST}" && -d "${FFPP_HOST}" ]]; then
    FFPP_HOST="$(cd "${FFPP_HOST}" && pwd)"
    MOUNT_ARGS+=(--volume "${FFPP_HOST}:/datasets_ffpp:ro,z")
    EXTRA_ENV_ARGS+=(--env "PHD_NET_FFPP=/datasets_ffpp")
fi
if [[ -n "${CELEBDF_HOST}" && -d "${CELEBDF_HOST}" ]]; then
    CELEBDF_HOST="$(cd "${CELEBDF_HOST}" && pwd)"
    MOUNT_ARGS+=(--volume "${CELEBDF_HOST}:/datasets_celebdf:ro,z")
    EXTRA_ENV_ARGS+=(--env "PHD_NET_CELEBDF=/datasets_celebdf")
fi

GPU_ARGS=()
if ((USE_GPU)); then
    GPU_ARGS+=(--device nvidia.com/gpu=all)
fi

exec podman run --rm \
    --shm-size 4g \
    ${GPU_ARGS[@]+"${GPU_ARGS[@]}"} \
    "${MOUNT_ARGS[@]}" \
    --workdir /workspace \
    --env PYTHONPATH=/workspace/src:/workspace \
    --env "PHD_NET_DATASETS=${DATASETS_CONTAINER}" \
    ${EXTRA_ENV_ARGS[@]+"${EXTRA_ENV_ARGS[@]}"} \
    "${IMAGE}" \
    python3 "$@"
