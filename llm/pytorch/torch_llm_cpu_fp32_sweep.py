#!/usr/bin/env python3
"""Strict-FP32 PyTorch CPU GEMM sweep for LLM workload shapes."""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import Iterable

import torch


DEFAULT_PEAK_TFLOPS = 2.56
DEFAULT_WORKLOAD = Path(__file__).resolve().parents[1] / "workloads.csv"
CSV_FIELDS = [
    "model",
    "op",
    "backend",
    "dtype",
    "strict_fp32",
    "tf32_enabled",
    "m",
    "k",
    "n",
    "count",
    "beta",
    "warmup_iters",
    "repeat_iters",
    "single_latency_ms",
    "count_latency_ms",
    "single_tflops",
    "weighted_tflops",
    "peak_tflops",
    "hardware_utilization_pct",
    "single_cycle_estimate",
    "count_cycle_estimate",
    "sm_clock_khz",
    "gpu_name",
    "cuda_version",
    "library_version",
    "algo_id",
    "workspace_mb",
    "status",
    "error",
    "thread_count",
    "interop_thread_count",
    "cpu_name",
    "cpu_quota_cores",
    "cpuset_cpus",
    "affinity_cpus",
    "numa_nodes",
]


def fmt(value: float | int | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        return f"{value:.10g}"
    return str(value)


def parse_models(value: str | None) -> set[str]:
    if not value:
        return set()
    return {item.strip() for item in value.split(",") if item.strip()}


def read_workloads(path: Path, model_filter: set[str]) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if model_filter:
        rows = [row for row in rows if row["model"] in model_filter]
    if not rows:
        raise ValueError("no workload ops matched the requested filters")
    return rows


def read_first_line(path: str) -> str:
    try:
        return Path(path).read_text().splitlines()[0].strip()
    except Exception:
        return ""


def proc_status_value(key: str) -> str:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(f"{key}:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return ""


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return ""


def cpu_quota_cores() -> str:
    line = read_first_line("/sys/fs/cgroup/cpu.max")
    if not line:
        return ""
    parts = line.split()
    if len(parts) != 2 or parts[0] == "max":
        return "max" if parts and parts[0] == "max" else ""
    try:
        return fmt(float(parts[0]) / float(parts[1]))
    except Exception:
        return ""


def numa_nodes() -> int:
    root = Path("/sys/devices/system/node")
    try:
        return sum(1 for p in root.iterdir() if p.is_dir() and p.name.startswith("node"))
    except Exception:
        return 0


def library_version() -> str:
    return "; ".join(
        [
            f"torch {torch.__version__}",
            f"mkl={torch.backends.mkl.is_available()}",
            f"mkldnn={torch.backends.mkldnn.is_available()}",
        ]
    )


def base_row(args: argparse.Namespace, op: dict[str, str]) -> dict[str, str]:
    return {
        "model": op["model"],
        "op": op["op"],
        "backend": args.backend_name,
        "dtype": "fp32",
        "strict_fp32": "true",
        "tf32_enabled": "false",
        "m": op["m"],
        "k": op["k"],
        "n": op["n"],
        "count": op["count"],
        "beta": "0",
        "warmup_iters": str(args.warmup),
        "repeat_iters": str(args.repeat),
        "single_latency_ms": "",
        "count_latency_ms": "",
        "single_tflops": "",
        "weighted_tflops": "",
        "peak_tflops": fmt(args.peak_tflops),
        "hardware_utilization_pct": "",
        "single_cycle_estimate": "",
        "count_cycle_estimate": "",
        "sm_clock_khz": "",
        "gpu_name": "",
        "cuda_version": "",
        "library_version": library_version(),
        "algo_id": "",
        "workspace_mb": "",
        "status": "ok",
        "error": "",
        "thread_count": str(torch.get_num_threads()),
        "interop_thread_count": str(torch.get_num_interop_threads()),
        "cpu_name": cpu_name(),
        "cpu_quota_cores": cpu_quota_cores(),
        "cpuset_cpus": read_first_line("/sys/fs/cgroup/cpuset.cpus.effective"),
        "affinity_cpus": proc_status_value("Cpus_allowed_list"),
        "numa_nodes": str(numa_nodes()),
    }


def error_row(args: argparse.Namespace, op: dict[str, str], status: str, error: str) -> dict[str, str]:
    row = base_row(args, op)
    row["status"] = status
    row["error"] = error.replace("\n", " ")
    return row


def run_one(args: argparse.Namespace, op: dict[str, str]) -> dict[str, str]:
    try:
        row = base_row(args, op)
        m = int(op["m"])
        k = int(op["k"])
        n = int(op["n"])
        count = int(op["count"])

        a = torch.empty((m, k), dtype=torch.float32)
        b = torch.empty((k, n), dtype=torch.float32)
        c = torch.empty((m, n), dtype=torch.float32)
        a.zero_()
        b.zero_()
        c.zero_()

        with torch.no_grad():
            for _ in range(args.warmup):
                for _ in range(count):
                    torch.mm(a, b, out=c)

            start = time.perf_counter()
            for _ in range(args.repeat):
                for _ in range(count):
                    torch.mm(a, b, out=c)
            stop = time.perf_counter()

        count_latency_ms = (stop - start) * 1000.0 / args.repeat
        single_latency_ms = count_latency_ms / count
        single_flops = 2.0 * m * k * n
        count_flops = single_flops * count
        single_tflops = single_flops / (single_latency_ms * 1.0e-3) / 1.0e12
        weighted_tflops = count_flops / (count_latency_ms * 1.0e-3) / 1.0e12
        utilization_pct = 100.0 * weighted_tflops / args.peak_tflops

        row["single_latency_ms"] = fmt(single_latency_ms)
        row["count_latency_ms"] = fmt(count_latency_ms)
        row["single_tflops"] = fmt(single_tflops)
        row["weighted_tflops"] = fmt(weighted_tflops)
        row["hardware_utilization_pct"] = fmt(utilization_pct)
        return row
    except RuntimeError as exc:
        status = "oom" if "out of memory" in str(exc).lower() else "error"
        return error_row(args, op, status, str(exc))
    except Exception as exc:
        return error_row(args, op, "error", str(exc))


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strict-FP32 PyTorch CPU LLM GEMM workload sweep.")
    parser.add_argument("--workload", type=Path, default=DEFAULT_WORKLOAD, help="CSV workload file.")
    parser.add_argument("--models", help="Optional comma-separated model filter.")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup workload iterations per op.")
    parser.add_argument("--repeat", type=int, default=3, help="Timed workload iterations per op.")
    parser.add_argument("--threads", type=int, default=16, help="PyTorch intra-op thread count.")
    parser.add_argument("--interop-threads", type=int, default=1, help="PyTorch inter-op thread count.")
    parser.add_argument("--peak-tflops", type=float, default=DEFAULT_PEAK_TFLOPS, help="CPU FP32 peak used for utilization.")
    parser.add_argument("--backend-name", default="pytorch_cpu", help="Backend label written to CSV.")
    parser.add_argument("--output", help="Write CSV to file instead of stdout.")
    parser.add_argument("--no-header", action="store_true", help="Omit CSV header.")
    args = parser.parse_args(list(argv))
    if args.warmup <= 0:
        parser.error("--warmup must be positive")
    if args.repeat <= 0:
        parser.error("--repeat must be positive")
    if args.threads <= 0:
        parser.error("--threads must be positive")
    if args.interop_threads <= 0:
        parser.error("--interop-threads must be positive")
    if args.peak_tflops <= 0:
        parser.error("--peak-tflops must be positive")
    return args


def main(argv: Iterable[str]) -> int:
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.interop_threads)
    torch.set_grad_enabled(False)
    workloads = read_workloads(args.workload, parse_models(args.models))

    output = open(args.output, "w", newline="") if args.output else sys.stdout
    try:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        if not args.no_header:
            writer.writeheader()
        for op in workloads:
            writer.writerow(run_one(args, op))
            output.flush()
    finally:
        if args.output:
            output.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
