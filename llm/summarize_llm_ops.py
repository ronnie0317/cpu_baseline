#!/usr/bin/env python3
"""Create operator-level summaries from CPU LLM GEMM benchmark CSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable


CSV_FIELDS = [
    "model",
    "op",
    "backend",
    "thread_count",
    "m",
    "k",
    "n",
    "count",
    "single_latency_ms",
    "count_latency_ms",
    "weighted_tflops",
    "util_pct",
    "status",
]


def read_rows(paths: Iterable[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open(newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    output = []
    for row in rows:
        output.append(
            {
                "model": row["model"],
                "op": row["op"],
                "backend": row["backend"],
                "thread_count": row.get("thread_count", ""),
                "m": row["m"],
                "k": row["k"],
                "n": row["n"],
                "count": row["count"],
                "single_latency_ms": row.get("single_latency_ms", ""),
                "count_latency_ms": row.get("count_latency_ms", ""),
                "weighted_tflops": row.get("weighted_tflops", ""),
                "util_pct": row.get("hardware_utilization_pct", ""),
                "status": row.get("status", ""),
            }
        )
    return sorted(output, key=lambda r: (r["model"], r["op"], r["backend"], int(r["thread_count"] or 0)))


def write_markdown(path: Path, rows: list[dict[str, str]], repeat: str) -> None:
    headers = [
        "model",
        "op",
        "backend",
        "threads",
        "shape [M,K,N]xcount",
        "count ms",
        "TFLOP/s",
        "util %",
        "status",
    ]
    with path.open("w") as f:
        f.write(f"# CPU LLM FP32 GEMM Op Summary, repeat={repeat}\n\n")
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for row in rows:
            shape = f"[{row['m']},{row['k']},{row['n']}]x{row['count']}"
            f.write(
                "| "
                + " | ".join(
                    [
                        row["model"],
                        row["op"],
                        row["backend"],
                        row["thread_count"],
                        shape,
                        row["count_latency_ms"],
                        row["weighted_tflops"],
                        row["util_pct"],
                        row["status"],
                    ]
                )
                + " |\n"
            )


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize CPU LLM GEMM op-level CSV files.")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True, help="Input op-level CSV files.")
    parser.add_argument("--output-csv", type=Path, required=True, help="Output op summary CSV.")
    parser.add_argument("--output-md", type=Path, required=True, help="Output op summary Markdown.")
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
