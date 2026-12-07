#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 5 ]]; then
  echo "Usage: $0 PATH_TO_VENV_BIN DATASET BASELINE_WEIGHTS CANDIDATE_WEIGHTS OUT" >&2
  exit 2
fi
bin="$(realpath "$1")"
dataset="$(realpath "$2")"
models=("$(realpath "$3")" "$(realpath "$4")")
kit="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$5"
out="$(realpath "$5")"
export YOLO_CONFIG_DIR="$out/yolo-config"
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$YOLO_CONFIG_DIR"
mkdir -p "$out/reference"
"$bin/agentic-mlops" evaluate --dataset-path "$dataset" --data-yaml "$dataset/holdout.yaml" \
  --weights-path "${models[0]}" --runner local-yolo --evaluation-config "$kit/reference_eval.yaml" \
  --output-dir "$out/reference" \
  >"$out/reference/evaluate.log" 2>&1
for i in 0 1; do
  name=baseline
  [[ "$i" == 1 ]] && name=candidate
  dir="$out/$name"
  mkdir -p "$dir"
  # The project evaluator returns nonzero for a candidate that fails its policy.
  set +e
  "$bin/agentic-mlops" evaluate --dataset-path "$dataset" --data-yaml "$dataset/holdout.yaml" \
    --weights-path "${models[$i]}" --runner local-yolo --evaluation-config "$kit/eval.yaml" \
    --promotion-policy "$kit/demo_policy.yaml" --output-dir "$dir" >"$dir/evaluate.log" 2>&1
  status=$?
  set -e
  "$bin/python" - "$dir/evaluation_report.json" "$status" <<'PY'
import json, sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text())
assert data["runner"] == "local-yolo" and data["recommendation"], data
assert bool(data["success"]) == (int(sys.argv[2]) == 0), data
PY
  "$bin/python" "$kit/measure.py" "$dataset" "${models[$i]}" "$dir/benchmark.json"
  ms="$("$bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["p95_ms"])' "$dir/benchmark.json")"
  "$bin/agentic-mlops" model-decision "$dir/evaluation_report.json" \
    --promotion-policy "$kit/demo_policy.yaml" --evaluation-config "$kit/eval.yaml" \
    --baseline-report "$out/reference/evaluation_report.json" --measured-latency-ms "$ms" \
    --output-dir "$dir/decision" >"$dir/decision.log" 2>&1
  "$bin/python" "$kit/replay.py" "$dir/evaluation_report.json" "$out/reference/evaluation_report.json" \
    "$kit/demo_policy.yaml" "$kit/eval.yaml" "$out/runs" "$name" --latency "$ms"
done
"$bin/python" "$kit/replay.py" "$out/candidate/evaluation_report.json" \
  "$out/reference/evaluation_report.json" "$kit/demo_policy.yaml" "$kit/eval.yaml" \
  "$out/runs" candidate_missing_latency
