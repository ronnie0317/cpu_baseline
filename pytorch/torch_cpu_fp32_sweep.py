#!/usr/bin/env python3
"""Strict-FP32 PyTorch CPU GEMM sweep."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path
from typing import Iterable

import torch


DEFAULT_SIZES = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
DEFAULT_PEAK_TFLOPS = 2.56
CSV_FIELDS = [
    "backend",
    "dtype",
    "strict_fp32",
    "tf32_enabled",
    "m",
    "n",
    "k",
    "alpha",
    "beta",
    "warmup_iters",
    "repeat_iters",
    "latency_ms",
    "tflops",
    "peak_tflops",
    "hardware_utilization_pct",
    "cycle_estimate",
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


def parse_sizes(value: str) -> list[int]:
    sizes = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not sizes or any(size <= 0 for size in sizes):
        raise argparse.ArgumentTypeError("sizes must be positive integers")
    return sizes


def auto_warmup(n: int) -> int:
    if n <= 2048:
        return 3
    if n <= 8192:
        return 2
    return 1


def auto_repeat(n: int) -> int:
    if n <= 512:
        return 100
    if n <= 1024:
        return 30
    if n <= 2048:
        return 10
    if n <= 4096:
        return 3
    return 1


def fmt(value: float | int | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        return f"{value:.10g}"
    return str(value)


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
    parts = [f"torch {torch.__version__}"]
    parts.append(f"mkl={torch.backends.mkl.is_available()}")
    parts.append(f"mkldnn={torch.backends.mkldnn.is_available()}")
    return "; ".join(parts)


def base_row(args: argparse.Namespace, n: int, warmup: int, repeat: int) -> dict[str, str]:
    return {
        "backend": args.backend_name,
        "dtype": "fp32",
        "strict_fp32": "true",
        "tf32_enabled": "false",
        "m": str(n),
        "n": str(n),
        "k": str(n),
        "alpha": "1",
        "beta": "0",
        "warmup_iters": str(warmup),
        "repeat_iters": str(repeat),
        "latency_ms": "",
        "tflops": "",
        "peak_tflops": fmt(args.peak_tflops),
        "hardware_utilization_pct": "",
        "cycle_estimate": "",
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


def error_row(args: argparse.Namespace, n: int, warmup: int, repeat: int, status: str, error: str) -> dict[str, str]:
    row = base_row(args, n, warmup, repeat)
    row["status"] = status
    row["error"] = error.replace("\n", " ")
    return row


def run_one(args: argparse.Namespace, n: int) -> dict[str, str]:
    warmup = args.warmup if args.warmup is not None else auto_warmup(n)
    repeat = args.repeat if args.repeat is not None else auto_repeat(n)
    try:
        row = base_row(args, n, warmup, repeat)
        a = torch.empty((n, n), dtype=torch.float32)
        b = torch.empty((n, n), dtype=torch.float32)
        c = torch.empty((n, n), dtype=torch.float32)
        a.zero_()
        b.zero_()
        c.zero_()

        with torch.no_grad():
            for _ in range(warmup):
                torch.mm(a, b, out=c)

            start = time.perf_counter()
            for _ in range(repeat):
                torch.mm(a, b, out=c)
            stop = time.perf_counter()

        latency_ms = (stop - start) * 1000.0 / repeat
        flops = 2.0 * n * n * n
        tflops = flops / (latency_ms * 1.0e-3) / 1.0e12
        utilization_pct = 100.0 * tflops / args.peak_tflops
        row["latency_ms"] = fmt(latency_ms)
        row["tflops"] = fmt(tflops)
        row["hardware_utilization_pct"] = fmt(utilization_pct)
        return row
    except RuntimeError as exc:
        status = "oom" if "out of memory" in str(exc).lower() else "error"
        return error_row(args, n, warmup, repeat, status, str(exc))
    except Exception as exc:
        return error_row(args, n, warmup, repeat, "error", str(exc))


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strict-FP32 PyTorch CPU GEMM sweep.")
    parser.add_argument("--sizes", type=parse_sizes, default=DEFAULT_SIZES, help="Comma-separated square GEMM sizes.")
    parser.add_argument("--warmup", type=int, default=None, help="Warmup iterations per size; default is auto.")
    parser.add_argument("--repeat", type=int, default=None, help="Timed iterations per size; default is auto.")
    parser.add_argument("--threads", type=int, default=16, help="PyTorch intra-op thread count.")
    parser.add_argument("--interop-threads", type=int, default=1, help="PyTorch inter-op thread count.")
    parser.add_argument("--peak-tflops", type=float, default=DEFAULT_PEAK_TFLOPS, help="CPU FP32 peak used for utilization.")
    parser.add_argument("--backend-name", default="pytorch_cpu", help="Backend label written to CSV.")
    parser.add_argument("--output", help="Write CSV to file instead of stdout.")
    parser.add_argument("--no-header", action="store_true", help="Omit CSV header.")
    args = parser.parse_args(list(argv))
    if args.warmup is not None and args.warmup <= 0:
        parser.error("--warmup must be positive")
    if args.repeat is not None and args.repeat <= 0:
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

    output = open(args.output, "w", newline="") if args.output else sys.stdout
    try:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        if not args.no_header:
            writer.writeheader()
        for n in args.sizes:
            writer.writerow(run_one(args, n))
            output.flush()
    finally:
        if args.output:
            output.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
