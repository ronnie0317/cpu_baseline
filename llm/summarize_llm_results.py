#!/usr/bin/env python3
"""Create model-level summaries from CPU LLM GEMM benchmark CSV files."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable


CSV_FIELDS = [
    "model",
    "backend",
    "thread_count",
    "total_ops",
    "total_gemm_count",
    "total_latency_ms",
    "total_work_tflop",
    "avg_tflops",
    "avg_utilization_pct",
    "peak_tflops",
    "cpu_name",
    "cpu_quota_cores",
    "status",
]


def fmt(value: float | int | str) -> str:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        return f"{value:.10g}"
    return str(value)


def read_rows(paths: Iterable[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open(newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    groups: dict[tuple[str, str, str], dict[str, float | int | str]] = defaultdict(
        lambda: {
            "total_ops": 0,
            "total_gemm_count": 0,
            "total_latency_ms": 0.0,
            "total_flops": 0.0,
            "peak_tflops": 0.0,
            "cpu_name": "",
            "cpu_quota_cores": "",
            "status": "ok",
        }
    )

    for row in rows:
        key = (row["model"], row["backend"], row.get("thread_count", ""))
        group = groups[key]
        group["total_ops"] = int(group["total_ops"]) + 1
        group["peak_tflops"] = float(row.get("peak_tflops") or group["peak_tflops"] or 0.0)
        group["cpu_name"] = row.get("cpu_name") or group["cpu_name"]
        group["cpu_quota_cores"] = row.get("cpu_quota_cores") or group["cpu_quota_cores"]
        if row.get("status") != "ok":
            group["status"] = "has_error"
            continue

        m = int(row["m"])
        k = int(row["k"])
        n = int(row["n"])
        count = int(row["count"])
        group["total_gemm_count"] = int(group["total_gemm_count"]) + count
        group["total_latency_ms"] = float(group["total_latency_ms"]) + float(row["count_latency_ms"])
        group["total_flops"] = float(group["total_flops"]) + 2.0 * m * k * n * count

    output = []
    for (model, backend, thread_count), group in sorted(groups.items()):
        total_latency_ms = float(group["total_latency_ms"])
        total_flops = float(group["total_flops"])
        peak_tflops = float(group["peak_tflops"])
        avg_tflops = total_flops / (total_latency_ms * 1.0e-3) / 1.0e12 if total_latency_ms > 0 else 0.0
        avg_util = 100.0 * avg_tflops / peak_tflops if peak_tflops > 0 else 0.0
        output.append(
            {
                "model": model,
                "backend": backend,
                "thread_count": thread_count,
                "total_ops": fmt(int(group["total_ops"])),
                "total_gemm_count": fmt(int(group["total_gemm_count"])),
                "total_latency_ms": fmt(total_latency_ms),
                "total_work_tflop": fmt(total_flops / 1.0e12),
                "avg_tflops": fmt(avg_tflops),
                "avg_utilization_pct": fmt(avg_util),
                "peak_tflops": fmt(peak_tflops),
                "cpu_name": str(group["cpu_name"]),
                "cpu_quota_cores": str(group["cpu_quota_cores"]),
                "status": str(group["status"]),
            }
        )
    return output


def write_markdown(path: Path, rows: list[dict[str, str]], repeat: str) -> None:
    headers = [
        "model",
        "backend",
        "threads",
        "ops",
        "gemm count",
        "latency ms",
        "work TFLOP",
        "avg TFLOP/s",
        "util %",
        "status",
    ]
    with path.open("w") as f:
        f.write(f"# CPU LLM FP32 GEMM Summary, repeat={repeat}\n\n")
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for row in rows:
            f.write(
                "| "
                + " | ".join(
                    [
                        row["model"],
                        row["backend"],
                        row["thread_count"],
                        row["total_ops"],
                        row["total_gemm_count"],
                        row["total_latency_ms"],
                        row["total_work_tflop"],
                        row["avg_tflops"],
                        row["avg_utilization_pct"],
                        row["status"],
                    ]
                )
                + " |\n"
            )


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize CPU LLM GEMM benchmark CSV files.")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True, help="Input op-level CSV files.")
    parser.add_argument("--output-csv", type=Path, required=True, help="Output model summary CSV.")
    parser.add_argument("--output-md", type=Path, required=True, help="Output model summary Markdown.")
    parser.add_argument("--repeat", default="3", help="Repeat value used in the benchmark, for the Markdown title.")
    return parser.parse_args(list(argv))


def main(argv: Iterable[str]) -> int:
    args = parse_args(argv)
    rows = summarize(read_rows(args.inputs))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_markdown(args.output_md, rows, args.repeat)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
