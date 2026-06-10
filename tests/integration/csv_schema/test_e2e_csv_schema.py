#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path


COMMON_SCHEMA = [
    "pass_rate",
    "n_vectors",
    "dim",
    "n_clusters",
    "n_query",
    "batch_size",
    "n_probes",
    "topk",
    "pipeline_overlap",
    "load_data_ms",
    "load_base_ms",
    "kmeans_ms",
    "cpu_ms",
    "gpu_ms",
    "query_preprocess_ms",
    "coarse_search_ms",
    "probe_metadata_ms",
    "cpu_fine_ms",
    "cpu_fine_candidate_vectors",
    "cpu_fine_avg_candidates_per_query",
    "cpu_fine_max_candidates_per_query",
    "cpu_fine_max_probe_list_size",
    "speedup",
    "recall",
    "cpu_gpu_match",
    "duplicates",
]

EXPECTED_SCHEMAS = {
    "sift": COMMON_SCHEMA,
    "deep": COMMON_SCHEMA,
    "text": COMMON_SCHEMA,
}

SOURCE_FILES = {
    dataset: Path("tests/benchmark/ivfflat_search/ivfflat_benchmark_common.cuh")
    for dataset in EXPECTED_SCHEMAS
}


def extract_source_schema(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return re.findall(r'add\("([^"]+)"\s*,', text)


def read_csv_header(path: Path) -> list[str]:
    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        try:
            return next(reader)
        except StopIteration:
            raise ValueError(f"{path} is empty") from None


def check_schema(name: str, actual: list[str], expected: list[str], source: str) -> list[str]:
    errors: list[str] = []
    if actual != expected:
        errors.append(
            f"{name} {source} schema mismatch\n"
            f"  expected: {expected}\n"
            f"  actual:   {actual}"
        )
    if len(actual) != len(set(actual)):
        duplicates = sorted({col for col in actual if actual.count(col) > 1})
        errors.append(f"{name} {source} schema has duplicate columns: {duplicates}")
    return errors


def infer_dataset_from_name(path: Path) -> str | None:
    lowered = path.name.lower()
    for dataset in EXPECTED_SCHEMAS:
        if dataset in lowered:
            return dataset
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate InSituANN E2E CSV schemas.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--csv",
        type=Path,
        action="append",
        default=[],
        help="Optional real E2E CSV file to validate by header.",
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    errors: list[str] = []

    for dataset, rel_path in SOURCE_FILES.items():
        source_path = repo_root / rel_path
        actual = extract_source_schema(source_path)
        expected = EXPECTED_SCHEMAS[dataset]
        errors.extend(check_schema(dataset, actual, expected, str(rel_path)))

    for csv_path in args.csv:
        dataset = infer_dataset_from_name(csv_path)
        if dataset is None:
            errors.append(f"cannot infer dataset from CSV path: {csv_path}")
            continue
        try:
            header = read_csv_header(csv_path)
        except OSError as exc:
            errors.append(f"cannot read CSV {csv_path}: {exc}")
            continue
        except ValueError as exc:
            errors.append(str(exc))
            continue
        errors.extend(check_schema(dataset, header, EXPECTED_SCHEMAS[dataset], str(csv_path)))

    if errors:
        print("[InSituANN csv_schema] FAIL", file=sys.stderr)
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    for dataset, schema in EXPECTED_SCHEMAS.items():
        print(f"[InSituANN csv_schema] {dataset}: {len(schema)} columns")
    print("[InSituANN csv_schema] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
