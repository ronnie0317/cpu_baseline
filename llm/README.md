# LLM GEMM CPU Baseline

This directory benchmarks the same strict-FP32 LLM GEMM workload shapes as
`gpu_baseline/llm`.

The workload file is `workloads.csv`:

```text
model,op,m,k,n,count
```

Each op computes:

```text
C[M, N] = A[M, K] @ B[K, N]
```

`count` is the number of same-shape GEMMs in one workload-timed iteration.

## Run

OpenBLAS, fixed 16-core baseline:

```bash
BACKEND=openblas THREADS=16 CPUSET=0-15 WARMUP=1 REPEAT=3 \
  bash cpu_baseline/llm/run_llm_baseline.sh
```

MKL, fixed 16-core baseline:

```bash
BACKEND=mkl THREADS=16 CPUSET=0-15 WARMUP=1 REPEAT=3 \
  MKLROOT=/data/coding/cpu_baseline/.venv \
  bash cpu_baseline/llm/run_llm_baseline.sh
```

PyTorch CPU, fixed 16-core baseline:

```bash
THREADS=16 CPUSET=0-15 WARMUP=1 REPEAT=3 \
  bash cpu_baseline/llm/run_pytorch_llm_baseline.sh
```

Smoke test:

```bash
BACKEND=openblas THREADS=16 CPUSET=0-15 WARMUP=1 REPEAT=1 MODELS=LLaMA-7B \
  bash cpu_baseline/llm/run_llm_baseline.sh
```

## Output

For `CPU_TAG=xeon6133_16c` and `REPEAT=3`, outputs are:

```text
llm/results/openblas_llm_fp32_xeon6133_16c_repeat3.csv
llm/results/mkl_llm_fp32_xeon6133_16c_repeat3.csv
llm/results/pytorch_cpu_llm_fp32_xeon6133_16c_repeat3.csv
llm/results/summary_llm_fp32_all_xeon6133_16c_repeat3.csv
llm/results/summary_llm_fp32_all_xeon6133_16c_repeat3.md
llm/results/op_summary_llm_fp32_all_xeon6133_16c_repeat3.csv
llm/results/op_summary_llm_fp32_all_xeon6133_16c_repeat3.md
```
