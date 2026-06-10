#!/usr/bin/env python3
"""Run Faiss-CPU IVF-Flat E2E experiments for the bishe matrix.

The script keeps result files under:
  bishe/01_experiments/raw_results/faiss_cpu/e2e/

It is intentionally conservative about memory:
  - base vectors are added to Faiss in chunks;
  - training can be capped with --train-size;
  - --max-vectors/--max-queries provide smoke-test mode.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


DATA_ROOTS = {
    "SIFT": Path("/data/raw_dataset/sift1b"),
    "DEEP": Path("/data/raw_dataset/deep1b"),
    "TEXT": Path("/data/raw_dataset/text1b"),
}

DATASET_DIMS = {
    "SIFT": 128,
    "DEEP": 96,
    # Keep TEXT configurable because different local TEXT dumps may use 100/200.
    "TEXT": 200,
}

BASE_FILES = {
    "SIFT": "bigann_base.bvecs",
    "DEEP": "base.1B.fbin",
    "TEXT": "base.1B.fbin",
}

QUERY_FILES = {
    "SIFT": "bigann_query.bvecs",
    "DEEP": "query.public.10K.fbin",
    "TEXT": "query.public.100K.fbin",
}

DATASET_METRIC = "euclidean"
KMEANS_ALGO_TAG = "kmeans-full-op-kmeans-prec-tf32-iters20"


@dataclass(frozen=True)
class MatrixCase:
    dataset: str
    scale: str
    batch_size: int
    topk: int
    nlist: int
    nprobes: tuple[int, ...]


def parse_matrix(path: Path) -> list[MatrixCase]:
    cases: list[MatrixCase] = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if "Faiss-CPU" not in row["systems"].split(";"):
                continue
            cases.append(
                MatrixCase(
                    dataset=row["dataset"],
                    scale=row["scale"],
                    batch_size=int(row["batch_size"]),
                    topk=int(row["topk"]),
                    nlist=int(row["nlist"]),
                    nprobes=tuple(int(x) for x in row["nprobe_list"].split(";") if x),
                )
            )
    return cases


def scale_to_n(scale: str) -> int:
    scale = scale.upper()
    if scale.endswith("M"):
        return int(scale[:-1]) * 1_000_000
    if scale.endswith("B"):
        return int(scale[:-1]) * 1_000_000_000
    return int(scale)


def read_fbin_header(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        n, d = struct.unpack("II", f.read(8))
    return n, d


def memmap_fbin(path: Path, max_vectors: int | None = None) -> np.ndarray:
    n, d = read_fbin_header(path)
    if max_vectors is not None:
        n = min(n, max_vectors)
    return np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(n, d))



def read_bvecs(path: Path, n: int | None = None, offset: int = 0) -> np.ndarray:
    with path.open("rb") as f:
        dim = struct.unpack("i", f.read(4))[0]
    item_size = 4 + dim
    file_size = path.stat().st_size
    total = file_size // item_size
    if n is None:
        n = total - offset
    n = min(n, total - offset)
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=offset * item_size, shape=(n, item_size))
    return np.asarray(raw[:, 4:], dtype=np.float32)


def read_ivecs(path: Path, max_rows: int | None = None) -> np.ndarray:
    with path.open("rb") as f:
        dim = struct.unpack("i", f.read(4))[0]
    item_size = 4 + dim * 4
    total = path.stat().st_size // item_size
    if max_rows is not None:
        total = min(total, max_rows)
    raw = np.memmap(path, dtype=np.int32, mode="r", shape=(total, dim + 1))
    return np.asarray(raw[:, 1:], dtype=np.int64)


def read_fvecs(path: Path, max_rows: int | None = None) -> np.ndarray:
    with path.open("rb") as f:
        dim = struct.unpack("i", f.read(4))[0]
    item_size = 4 + dim * 4
    total = path.stat().st_size // item_size
    if max_rows is not None:
        total = min(total, max_rows)
    raw = np.memmap(path, dtype=np.float32, mode="r", shape=(total, dim + 1))
    return np.asarray(raw[:, 1:], dtype=np.float32)


def read_ibin(path: Path, max_rows: int | None = None) -> np.ndarray:
    with path.open("rb") as f:
        n, d = struct.unpack("II", f.read(8))
    if max_rows is not None:
        n = min(n, max_rows)
    arr = np.memmap(path, dtype=np.int32, mode="r", offset=8, shape=(n, d))
    return np.asarray(arr, dtype=np.int64)


def read_groundtruth_fbin(path: Path, max_rows: int | None = None) -> np.ndarray:
    return np.asarray(memmap_fbin(path, max_rows), dtype=np.float32)


def load_queries(dataset: str, max_queries: int | None = None) -> np.ndarray:
    root = DATA_ROOTS[dataset]
    path = root / QUERY_FILES[dataset]
    if dataset == "SIFT":
        return np.ascontiguousarray(read_bvecs(path, max_queries), dtype=np.float32)
    arr = memmap_fbin(path, max_queries)
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_ground_truth(dataset: str, scale: str, max_queries: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    root = DATA_ROOTS[dataset]
    if dataset == "SIFT":
        gt = read_ivecs(root / "gnd" / f"idx_{scale}.ivecs", max_queries)
        dist = read_fvecs(root / "gnd" / f"dis_{scale}.fvecs", max_queries)
        return gt, dist
    prefix = "deep" if dataset == "DEEP" else "text"
    idx_path = root / "gnd" / f"idx_{scale}.ibin"
    dist_path = root / "gnd" / f"dis_{scale}.fbin"
    # Local exporters use idx_100M.ibin. Keep prefix variable for future naming variants.
    if not idx_path.exists():
        idx_path = root / "gnd" / f"{prefix}{scale.lower()}_idx.ibin"
        dist_path = root / "gnd" / f"{prefix}{scale.lower()}_dis.fbin"
    return read_ibin(idx_path, max_queries), read_groundtruth_fbin(dist_path, max_queries)


def iter_base_chunks(dataset: str, n_vectors: int, chunk_size: int) -> Iterable[tuple[int, np.ndarray]]:
    root = DATA_ROOTS[dataset]
    path = root / BASE_FILES[dataset]
    if dataset == "SIFT":
        for start in range(0, n_vectors, chunk_size):
            count = min(chunk_size, n_vectors - start)
            yield start, np.ascontiguousarray(read_bvecs(path, count, start), dtype=np.float32)
    else:
        base = memmap_fbin(path, n_vectors)
        for start in range(0, n_vectors, chunk_size):
            end = min(start + chunk_size, n_vectors)
            yield start, np.ascontiguousarray(base[start:end], dtype=np.float32)


def load_training_vectors(dataset: str, n_vectors: int, train_size: int) -> np.ndarray:
    train_size = min(train_size, n_vectors)
    root = DATA_ROOTS[dataset]
    path = root / BASE_FILES[dataset]
    if dataset == "SIFT":
        return np.ascontiguousarray(read_bvecs(path, train_size), dtype=np.float32)
    return np.ascontiguousarray(memmap_fbin(path, train_size), dtype=np.float32)


def recall_at_k(found: np.ndarray, gt: np.ndarray, k: int) -> float:
    kk = min(k, found.shape[1], gt.shape[1])
    hits = 0
    for i in range(found.shape[0]):
        hits += len(set(found[i, :kk].tolist()) & set(gt[i, :kk].tolist()))
    return hits / float(found.shape[0] * kk)


def threshold_recall_at_k(distances: np.ndarray, gt_distances: np.ndarray, k: int) -> float:
    kk = min(k, distances.shape[1], gt_distances.shape[1])
    thresholds = np.sqrt(np.maximum(gt_distances[: distances.shape[0], kk - 1], 0.0)) + 1e-3
    result_distances = np.sqrt(np.maximum(distances[:, :kk], 0.0))
    hits = result_distances <= thresholds[:, None]
    return float(np.count_nonzero(hits)) / float(distances.shape[0] * kk)


def load_selected_base_vectors(dataset: str, ids: np.ndarray, n_vectors: int) -> tuple[np.ndarray, dict[int, int]]:
    root = DATA_ROOTS[dataset]
    path = root / BASE_FILES[dataset]
    ids = np.asarray(ids, dtype=np.int64)
    ids = ids[(ids >= 0) & (ids < n_vectors)]
    if ids.size == 0:
        raise ValueError("no valid ids for exact recall")
    ids = np.unique(ids)

    if dataset == "SIFT":
        with path.open("rb") as f:
            dim = struct.unpack("i", f.read(4))[0]
        item_size = 4 + dim
        raw = np.memmap(path, dtype=np.uint8, mode="r")
        vectors = np.empty((ids.size, dim), dtype=np.float32)
        for out_idx, base_id in enumerate(ids.tolist()):
            start = base_id * item_size + 4
            vectors[out_idx] = raw[start : start + dim].astype(np.float32, copy=False)
    else:
        base = memmap_fbin(path, n_vectors)
        vectors = np.ascontiguousarray(base[ids], dtype=np.float32)

    offsets = {int(base_id): out_idx for out_idx, base_id in enumerate(ids.tolist())}
    return vectors, offsets


def exact_l2_distance_sq(query: np.ndarray, base: np.ndarray) -> float:
    diff = query - base
    return float(np.dot(diff, diff))


def load_exact_recall_helper(repo_root: Path):
    lib_path = repo_root / "build" / "libinsituann_exact_recall_helper.so"
    if not lib_path.exists():
        raise FileNotFoundError(f"exact recall helper not found: {lib_path}")
    lib = ctypes.CDLL(str(lib_path))
    fn = lib.insituann_exact_threshold_recall_l2_selected
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    fn.restype = ctypes.c_float
    return fn


def exact_threshold_recall_from_disk(
    helper,
    dataset: str,
    n_vectors: int,
    queries: np.ndarray,
    indices: np.ndarray,
    gt: np.ndarray,
    topk: int,
) -> float:
    kk = min(topk, indices.shape[1], gt.shape[1], 10)
    if kk <= 0:
        return 0.0

    needed_ids = np.concatenate([indices[:, :kk].reshape(-1), gt[:, :kk].reshape(-1)])
    base_vectors, base_offsets = load_selected_base_vectors(dataset, needed_ids, n_vectors)
    selected_ids = np.fromiter(base_offsets.keys(), dtype=np.int64, count=len(base_offsets))
    order = np.argsort(selected_ids)
    selected_ids = np.ascontiguousarray(selected_ids[order], dtype=np.int64)
    base_vectors = np.ascontiguousarray(base_vectors[order], dtype=np.float32)
    return float(
        helper(
            queries.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            base_vectors.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            selected_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
            int(selected_ids.shape[0]),
            np.ascontiguousarray(indices[:, :kk], dtype=np.int64).ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
            np.ascontiguousarray(gt[:, :kk], dtype=np.int64).ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
            int(queries.shape[0]),
            int(queries.shape[1]),
            int(kk),
        )
    )


def search_batched(index, queries: np.ndarray, batch_size: int, topk: int) -> tuple[np.ndarray, np.ndarray, float]:
    all_d: list[np.ndarray] = []
    all_i: list[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, len(queries), batch_size):
        q = np.ascontiguousarray(queries[start : start + batch_size], dtype=np.float32)
        d, i = index.search(q, topk)
        all_d.append(d)
        all_i.append(i)
    elapsed = time.perf_counter() - t0
    return np.vstack(all_d), np.vstack(all_i), elapsed


def run_dataset(dataset: str, cases: list[MatrixCase], args: argparse.Namespace, out_dir: Path) -> list[dict[str, object]]:
    import faiss

    repo_root = Path(__file__).resolve().parents[3]
    exact_recall_helper = load_exact_recall_helper(repo_root)
    n_vectors = min(scale_to_n(cases[0].scale), args.max_vectors or scale_to_n(cases[0].scale))
    max_queries = args.max_queries
    dim = DATASET_DIMS[dataset]
    nlist = args.nlist_override or cases[0].nlist
    if dataset == "TEXT" and args.text_dim:
        dim = args.text_dim

    print(f"[faiss-cpu] dataset={dataset} n_vectors={n_vectors} dim={dim}")
    queries = load_queries(dataset, max_queries)
    gt, gt_distances = load_ground_truth(dataset, cases[0].scale, len(queries))
    if len(gt) < len(queries):
        print(f"[faiss-cpu] truncating queries from {len(queries)} to {len(gt)} to match ground truth")
        queries = queries[: len(gt)]
        gt_distances = gt_distances[: len(gt)]
    if queries.shape[1] != dim:
        print(f"[faiss-cpu] detected dim={queries.shape[1]} overrides configured dim={dim}")
        dim = queries.shape[1]

    quantizer = faiss.IndexFlatL2(dim)
    index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_L2)

    centroid_source = "faiss_train"
    precomputed_lists = None
    train_size = min(args.train_size, n_vectors)
    if train_size < nlist:
        raise ValueError(f"train_size ({train_size}) must be >= nlist ({nlist}); use --train-size or --nlist-override")
    print(f"[faiss-cpu] training nlist={nlist} train_size={train_size}")
    t0 = time.perf_counter()
    train = load_training_vectors(dataset, n_vectors, train_size)
    index.train(train)
    train_elapsed = time.perf_counter() - t0
    del train

    print(f"[faiss-cpu] adding base vectors chunk_size={args.add_chunk_size}")
    t0 = time.perf_counter()
    for start, xb in iter_base_chunks(dataset, n_vectors, args.add_chunk_size):
        ids = np.arange(start, start + len(xb), dtype=np.int64)
        if precomputed_lists is None:
            index.add_with_ids(xb, ids)
        else:
            lists = np.ascontiguousarray(precomputed_lists[start : start + len(xb)], dtype=np.int64)
            index.add_core(
                len(xb),
                faiss.swig_ptr(xb),
                faiss.swig_ptr(ids),
                faiss.swig_ptr(lists),
            )
        print(f"[faiss-cpu] added {start + len(xb)}/{n_vectors}", flush=True)
    add_elapsed = time.perf_counter() - t0

    rows: list[dict[str, object]] = []
    seen: set[tuple[int, int, int]] = set()
    for case in cases:
        for nprobe in case.nprobes:
            key = (case.batch_size, case.topk, nprobe)
            if key in seen:
                continue
            seen.add(key)
            index.nprobe = nprobe
            distances, indices, search_elapsed = search_batched(index, queries, case.batch_size, case.topk)
            recall = exact_threshold_recall_from_disk(
                helper=exact_recall_helper,
                dataset=dataset,
                n_vectors=n_vectors,
                queries=queries,
                indices=indices,
                gt=gt,
                topk=case.topk,
            )
            qps = len(queries) / search_elapsed if search_elapsed > 0 else 0.0
            row = {
                "dataset": dataset,
                "scale": case.scale,
                "system": "Faiss-CPU",
                "n_vectors": n_vectors,
                "n_queries": len(queries),
                "dim": dim,
                "nlist": nlist,
                "nprobe": nprobe,
                "batch_size": case.batch_size,
                "topk": case.topk,
                "centroid_source": centroid_source,
                "assignment_source": "faiss_add",
                "train_seconds": train_elapsed,
                "add_seconds": add_elapsed,
                "search_seconds": search_elapsed,
                "qps": qps,
                "recall_at_k": recall,
            }
            print(json.dumps(row, ensure_ascii=False), flush=True)
            rows.append(row)

            np.savez_compressed(
                out_dir / f"{dataset}_{case.scale}_bs{case.batch_size}_nprobe{nprobe}_indices.npz",
                indices=indices.astype(np.int64),
                distances=distances.astype(np.float32),
            )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    repo_root = Path(__file__).resolve().parents[3]
    parser.add_argument("--matrix", type=Path, default=repo_root / "bishe/01_experiments/configs/e2e_matrix.csv")
    parser.add_argument("--out-dir", type=Path, default=repo_root / "bishe/01_experiments/raw_results/faiss_cpu/e2e")
    parser.add_argument("--datasets", nargs="+", choices=["SIFT", "DEEP", "TEXT"], default=["SIFT", "DEEP", "TEXT"])
    parser.add_argument("--max-vectors", type=int, default=None, help="Smoke-test cap for base vectors.")
    parser.add_argument("--max-queries", type=int, default=10_000, help="Query cap; all 100M E2E runs use 10K queries.")
    parser.add_argument("--train-size", type=int, default=1_000_000)
    parser.add_argument("--add-chunk-size", type=int, default=1_000_000)
    parser.add_argument("--nlist-override", type=int, default=None, help="Smoke-test only; default uses matrix nlist.")
    parser.add_argument("--text-dim", type=int, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases = parse_matrix(args.matrix)
    rows: list[dict[str, object]] = []
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    for dataset in args.datasets:
        dataset_cases = [c for c in cases if c.dataset == dataset]
        if dataset_cases:
            rows.extend(run_dataset(dataset, dataset_cases, args, args.out_dir))
            write_csv(args.out_dir / f"faiss_cpu_e2e_{timestamp}.csv", rows)

    write_csv(args.out_dir / "faiss_cpu_e2e_latest.csv", rows)
    print(f"[faiss-cpu] wrote {len(rows)} rows to {args.out_dir}")


if __name__ == "__main__":
    main()
