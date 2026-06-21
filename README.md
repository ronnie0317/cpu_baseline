# GEMM CPU Baseline

This directory mirrors `gpu_baseline` with strict-FP32 CPU GEMM baselines.

The primary run in this workspace is fixed to 16 physical cores on one socket:

```text
CPU: Intel(R) Xeon(R) Gold 6133 CPU @ 2.50GHz
threads = 16
CPU affinity = 0-15
```

The current container exposes 80 logical CPUs, but its cgroup CPU quota is about
18.33 cores. The 16-core setting is therefore the main CPU baseline.

## Square GEMM

The square sweep matches the GPU baseline shapes:

```text
C = A @ B
M = N = K
alpha = 1
beta = 0
sizes = 128, 256, 512, ..., 32768
```

Build and run OpenBLAS:

```bash
BACKEND=openblas THREADS=16 CPUSET=0-15 bash cpu_baseline/run_square_baseline.sh
```

Build and run MKL:

```bash
BACKEND=mkl THREADS=16 CPUSET=0-15 MKLROOT=/data/coding/cpu_baseline/.venv \
  bash cpu_baseline/run_square_baseline.sh
```

Run PyTorch CPU:

```bash
THREADS=16 CPUSET=0-15 bash cpu_baseline/run_pytorch_square_baseline.sh
```

Useful smoke test:

```bash
BACKEND=openblas THREADS=16 CPUSET=0-15 SIZES=1024,2048,4096 REPEAT=1 WARMUP=1 \
  bash cpu_baseline/run_square_baseline.sh
```

## Metrics

The CPU CSV keeps the GPU baseline core columns and appends CPU metadata:

```text
backend,dtype,strict_fp32,tf32_enabled,m,n,k,alpha,beta,warmup_iters,repeat_iters,
latency_ms,tflops,peak_tflops,hardware_utilization_pct,...,status,error,
thread_count,cpu_name,cpu_quota_cores,cpuset_cpus,affinity_cpus,numa_nodes
```

The default CPU `peak_tflops` is `2.56`, computed as 16 cores times 2.5 GHz
times 64 FP32 FLOP/cycle for AVX-512 FMA. Override it if you want a different
clock assumption.

## Backends

The completed evaluation uses:

```text
OpenBLAS 0.3.26
Intel oneMKL 2026.0 from the local venv
PyTorch 2.12.1+cpu, built with MKL and MKL-DNN
```

The local venv is `cpu_baseline/.venv`. The MKL wheel installs headers in
`cpu_baseline/.venv/include` and libraries in `cpu_baseline/.venv/lib`.

Combined square results are written to:

```text
cpu_baseline/results/summary_fp32_all_xeon6133_16c.csv
cpu_baseline/results/summary_fp32_all_xeon6133_16c.md
```
