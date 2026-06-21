#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

BACKEND=${BACKEND:-pytorch_cpu}
CPU_TAG=${CPU_TAG:-xeon6133_16c}
THREADS=${THREADS:-16}
INTEROP_THREADS=${INTEROP_THREADS:-1}
CPUSET=${CPUSET:-0-15}
PEAK_TFLOPS=${PEAK_TFLOPS:-2.56}
REPEAT=${REPEAT:-3}
WARMUP=${WARMUP:-1}
PYTHON_BIN=${PYTHON_BIN:-"${SCRIPT_DIR}/../.venv/bin/python"}
MODELS=${MODELS:-}
WORKLOAD="${SCRIPT_DIR}/workloads.csv"

RESULT_DIR="${SCRIPT_DIR}/results"
CSV="${RESULT_DIR}/${BACKEND}_llm_fp32_${CPU_TAG}_repeat${REPEAT}.csv"
SUMMARY_CSV="${RESULT_DIR}/summary_llm_fp32_${BACKEND}_${CPU_TAG}_repeat${REPEAT}.csv"
SUMMARY_MD="${RESULT_DIR}/summary_llm_fp32_${BACKEND}_${CPU_TAG}_repeat${REPEAT}.md"
OP_SUMMARY_CSV="${RESULT_DIR}/op_summary_llm_fp32_${BACKEND}_${CPU_TAG}_repeat${REPEAT}.csv"
OP_SUMMARY_MD="${RESULT_DIR}/op_summary_llm_fp32_${BACKEND}_${CPU_TAG}_repeat${REPEAT}.md"

MODEL_ARGS=()
if [[ -n "${MODELS}" ]]; then
  MODEL_ARGS=(--models "${MODELS}")
fi

mkdir -p "${RESULT_DIR}"

export OPENBLAS_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export OMP_NUM_THREADS="${THREADS}"
export OMP_DYNAMIC=FALSE
export MKL_DYNAMIC=FALSE
export MKL_THREADING_LAYER=${MKL_THREADING_LAYER:-INTEL}

taskset -c "${CPUSET}" "${PYTHON_BIN}" "${SCRIPT_DIR}/pytorch/torch_llm_cpu_fp32_sweep.py" \
  --warmup "${WARMUP}" \
  --repeat "${REPEAT}" \
  --threads "${THREADS}" \
  --interop-threads "${INTEROP_THREADS}" \
  --peak-tflops "${PEAK_TFLOPS}" \
  --backend-name "${BACKEND}" \
  --workload "${WORKLOAD}" \
  "${MODEL_ARGS[@]}" \
  --output "${CSV}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_llm_results.py" \
  --inputs "${CSV}" \
  --output-csv "${SUMMARY_CSV}" \
  --output-md "${SUMMARY_MD}" \
  --repeat "${REPEAT}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_llm_ops.py" \
  --inputs "${CSV}" \
  --output-csv "${OP_SUMMARY_CSV}" \
  --output-md "${OP_SUMMARY_MD}" \
  --repeat "${REPEAT}"

echo "Wrote:"
echo "  ${CSV}"
echo "  ${SUMMARY_CSV}"
echo "  ${SUMMARY_MD}"
echo "  ${OP_SUMMARY_CSV}"
echo "  ${OP_SUMMARY_MD}"
