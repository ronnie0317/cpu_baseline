#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

BACKEND=${BACKEND:-openblas}
CPU_TAG=${CPU_TAG:-xeon6133_16c}
THREADS=${THREADS:-16}
CPUSET=${CPUSET:-0-15}
PEAK_TFLOPS=${PEAK_TFLOPS:-2.56}
SIZES=${SIZES:-128,256,512,1024,2048,4096,8192,16384,32768}
WARMUP=${WARMUP:-}
REPEAT=${REPEAT:-}
PYTHON_BIN=${PYTHON_BIN:-python3}

RESULT_DIR="${SCRIPT_DIR}/results"
BUILD_DIR="${SCRIPT_DIR}/blas/build-${BACKEND}"
CSV="${RESULT_DIR}/${BACKEND}_fp32_${CPU_TAG}.csv"
SUMMARY_CSV="${RESULT_DIR}/summary_fp32_${BACKEND}_${CPU_TAG}.csv"
SUMMARY_MD="${RESULT_DIR}/summary_fp32_${BACKEND}_${CPU_TAG}.md"

mkdir -p "${RESULT_DIR}"

if [[ "${BACKEND}" == "mkl" ]]; then
  export MKLROOT=${MKLROOT:-"${SCRIPT_DIR}/.venv"}
  export LD_LIBRARY_PATH="${MKLROOT}/lib:${LD_LIBRARY_PATH:-}"
fi

cmake -S "${SCRIPT_DIR}/blas" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release -DBLAS_BACKEND="${BACKEND}"
cmake --build "${BUILD_DIR}" -j

ARGS=(
  --sizes "${SIZES}"
  --threads "${THREADS}"
  --peak-tflops "${PEAK_TFLOPS}"
  --backend-name "${BACKEND}"
  --output "${CSV}"
)

if [[ -n "${WARMUP}" ]]; then
  ARGS+=(--warmup "${WARMUP}")
fi
if [[ -n "${REPEAT}" ]]; then
  ARGS+=(--repeat "${REPEAT}")
fi

export OPENBLAS_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export OMP_NUM_THREADS="${THREADS}"
export OMP_DYNAMIC=FALSE
export MKL_DYNAMIC=FALSE
export MKL_THREADING_LAYER=${MKL_THREADING_LAYER:-INTEL}

taskset -c "${CPUSET}" "${BUILD_DIR}/cpu_sgemm_sweep" "${ARGS[@]}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_square_results.py" \
  --inputs "${CSV}" \
  --output-csv "${SUMMARY_CSV}" \
  --output-md "${SUMMARY_MD}"

echo "Wrote:"
echo "  ${CSV}"
echo "  ${SUMMARY_CSV}"
echo "  ${SUMMARY_MD}"
