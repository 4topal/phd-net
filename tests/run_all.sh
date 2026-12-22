#!/usr/bin/env bash
# Whole test suite in the container as independent parallel parts (~5 min; needs the GPU and real data).
# Usage: bash tests/run_all.sh [log folder]
cd "$(dirname "$0")/.." || exit 1
LOGS=${1:-outputs_v3/test_logs}
mkdir -p "$LOGS"
E=tests/equivalence
CATALOG_A="ffpp or real_on_real or train or splits or every or faceshifter"
FAILED=0
PIDS=()
part() {
  local name=$1 start=$SECONDS; shift
  powershell -ExecutionPolicy Bypass -File ./run.ps1 "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "$name rc=$rc $((SECONDS - start))s: $(grep -E '^[0-9]+ (passed|failed)|^=.* (passed|failed|error)' "$LOGS/$name.log" | tail -1)"
  return $rc
}
T="tests/run_pytest.py -q -p no:cacheprovider"
wait_all() {
  for pid in "${PIDS[@]}"; do wait "$pid" || FAILED=1; done
  PIDS=()
}
# Three waves: all parts at once run the container VM out of memory (each data part loads whole manifests).
part manifests $T $E/test_manifests_current.py & PIDS+=($!)
part pipeline $T $E/test_pipeline_vs_src_v3.py & PIDS+=($!)
part catalog_ffpp $T $E/test_catalog_vs_src_v3.py -k "$CATALOG_A" & PIDS+=($!)
part catalog_rest $T $E/test_catalog_vs_src_v3.py -k "not ($CATALOG_A)" & PIDS+=($!)
wait_all
part light $T tests/unit $E/test_paths.py $E/test_reference_untouched.py $E/test_metrics_vs_src_v3.py $E/test_stats_vs_src_v3.py & PIDS+=($!)
part extract -Gpu $T $E/test_extract_vs_src_v3.py $E/test_models_gpu.py & PIDS+=($!)
part models $T $E/test_models_vs_src.py & PIDS+=($!)
part predict $T $E/test_predict_vs_src_v3.py & PIDS+=($!)
wait_all
part checkpoints $T $E/test_checkpoints.py & PIDS+=($!)
part xai $T $E/test_xai_vs_src_v3.py & PIDS+=($!)
wait_all
exit $FAILED
