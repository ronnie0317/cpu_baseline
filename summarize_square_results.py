#!/usr/bin/env python3
"""Create square GEMM summaries from CPU benchmark CSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable


CSV_FIELDS = [
    "size",
    "backend",
    "thread_count",
    "latency_ms",
    "tflops",
    "peak_tflops",
    "utilization_pct",
    "warmup_iters",
    "repeat_iters",
    "cpu_name",
    "cpu_quota_cores",
    "status",
]


def read_rows(paths: Iterable[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open(newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for row in rows:
        output.append(
            {
                "size": row["m"],
                "backend": row["backend"],
                "thread_count": row.get("thread_count", ""),
                "latency_ms": row.get("latency_ms", ""),
                "tflops": row.get("tflops", ""),
                "peak_tflops": row.get("peak_tflops", ""),
                "utilization_pct": row.get("hardware_utilization_pct", ""),
                "warmup_iters": row.get("warmup_iters", ""),
                "repeat_iters": row.get("repeat_iters", ""),
                "cpu_name": row.get("cpu_name", ""),
                "cpu_quota_cores": row.get("cpu_quota_cores", ""),
                "status": row.get("status", ""),
            }
        )
    return sorted(output, key=lambda r: (int(r["size"]), r["backend"], int(r["thread_count"] or 0)))


def write_markdown(path: Path, rows: list[dict[str, str]]) -> None:
    headers = [
        "size",
        "backend",
        "threads",
        "latency ms",
        "TFLOP/s",
        "util %",
        "repeat",
        "status",
    ]
    with path.open("w") as f:
        f.write("# CPU FP32 GEMM Summary\n\n")
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for row in rows:
            f.write(
                "| "
                + " | ".join(
                    [
                        row["size"],
                        row["backend"],
                        row["thread_count"],
                        row["latency_ms"],
                        row["tflops"],
                        row["utilization_pct"],
                        row["repeat_iters"],
                        row["status"],
                    ]
                )
                + " |\n"
            )


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize CPU square GEMM benchmark CSV files.")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True, help="Input CSV files.")
    parser.add_argument("--output-csv", type=Path, required=True, help="Output summary CSV.")
    parser.add_argument("--output-md", type=Path, required=True, help="Output summary Markdown.")
    return parser.parse_args(list(argv))


def main(argv: Iterable[str]) -> int:
    args = parse_args(argv)
    rows = summarize(read_rows(args.inputs))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_markdown(args.output_md, rows)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
